"""A parked car with nobody in it rolls away down a steep road and across the ego's path (no pack: any CARLA car).

On a two-lane road descending in the ego's direction (a forest road on Town07's hill), a car is parked on the right
verge ahead, facing downhill, from the first frame: nobody inside, no lights. As the ego approaches, its parking brake
lets go: it creeps forward, gathers speed with the grade (roll_ms2, about g x 8 % less rolling resistance), its front
wheels (turned towards the road, as one parks on a hill) take it on a curve off the verge, across the ego's lane and the
oncoming lane, and it comes to rest skewed on the far verge, its front in the grass. The ego's lane is clear again once
it has crossed. A car that reads the scene (a parked car moving with no one in it) brakes and lets it roll across, then
drives on; one that ignores parked cars, or extrapolates it as stationary, meets it in its lane. motion:

    type: runaway
    car           the parked car (default vehicle.lincoln.mkz)
    verge_m       its centre this far right of the ego lane's right edge when parked (default 1.4: half on the verge)
    roll_m        it travels this far along the road from where it was parked to where it rests (default 26)
    roll_ms2      its acceleration while rolling (default 0.65), up to peak_ms (default 4.5), braking in the grass at the end
    rest_l        where it rests: its centre this far left of the ego lane's centre (default 4.6: on the far verge)
    rest_deg      its final heading, left of the road's (default 38)
    lead_s        the release is paced so that an ego driving on reaches the car's rear as its centre crosses the ego lane's
                  centre (the middle of its time in the lane: hard at any approach speed), plus lead_s (default 0)
place.along_m: where it is parked, metres after the trigger point.

The car is a CARLA vehicle, parked with physics off; at the release physics comes on and it is steered along its planned
course by target velocities (trailerbreak's towing car), so its wheels turn: no pop-in, the same course every run. Onset: the parking brake lets go (it starts to move); it is paced by the ego's time to the
conflict point, with a fallback release once the ego is within FALLBACK_M of the car (a slow or stopped ego still gets
the event). The blind run does not see it (corner_expert's BLIND_VEHICLE_HAZARDS). The expert (EXPERT['runaway']): from
the onset, stop STOP_MARGIN_M short of the car's nearest reach on its route until it rests, then drive on (it rests off
the ego's lane). Contact with the car is a hit (vehicle).
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, ground_z, no_physics, running, stop_short, ahead_of

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

STOP_MARGIN_M = 7.0
COMFORT_DECEL = 3.5
FALLBACK_M = 10.0          # release at the latest once the ego's front is this close to the parked car's rear (a
                           # stopped or crawling ego; any approach above a crawl is paced: 30 m released a 6 m/s ego early)
MIN_GRADE = 0.05           # the descent over the 60 m around the parked car (compile)


def _smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


class RollCourse(object):
    """The car's course from the release, in the road frame at the parked spot (x along the road, y right of the ego lane's
    centre): samples (t, x, y, heading offset deg, speed) every 0.05 s until it rests."""

    def __init__(self, y0, roll_m, a, v_peak, rest_l, rest_deg):
        self.samples = []
        # speed along the course: accelerate at a up to v_peak, then brake in the grass to stop at roll_m (the braking
        # starts where the car leaves the road: the last 30 % of the course)
        s_brake = 0.7 * roll_m
        t, s, v, dt = 0.0, 0.0, 0.0, 0.05
        decel = None
        while True:
            if s < s_brake:
                v = min(v_peak, v + a * dt)
            else:
                if decel is None:
                    decel = max(0.5, v * v / (2.0 * max(roll_m - s, 0.5)))
                v = max(0.0, v - decel * dt)
            s = min(roll_m, s + v * dt)
            u = s / roll_m
            y = y0 + (-rest_l - y0) * _smooth(u / 0.85)        # across by 85 % of the course
            dy = (-rest_l - y0) * (_smooth((u + 0.01) / 0.85) - _smooth((u - 0.01) / 0.85)) / (0.02 * roll_m)
            head = math.degrees(math.atan(dy)) * (1.0 - _smooth((u - 0.6) / 0.4)) - rest_deg * _smooth((u - 0.6) / 0.4)
            self.samples.append((t, s, y, head, v))
            if v <= 0.0 and s > 0.5 * roll_m:
                break
            t += dt
            if t > 60.0:
                break
        self.T = self.samples[-1][0]

    def at(self, t):
        s = self.samples
        i = max(0, min(int(t / 0.05), len(s) - 2))
        a, b = s[i], s[i + 1]
        u = max(0.0, min(1.0, (t - a[0]) / 0.05))
        return tuple(a[k] + u * (b[k] - a[k]) for k in range(1, 5))


class Roll(AtomicBehavior):
    """From the first frame: the car parked (held in place); released by the pace or the fallback; then its course."""

    def __init__(self, scn, h, car, base_wp, course, plan, lead_s, name='RunawayRoll'):
        super().__init__(name)
        self._scn, self._h, self._car, self._wp, self._c, self._plan, self._lead = scn, h, car, base_wp, course, plan, lead_s
        self._t0 = None
        self._track, self._k = scn._route_track(), 0
        self._physics = False

    def _ego_along(self, etf):
        """The ego's position along its route, metres after the trigger point (the route track's nearest sample, searched
        forward from the last one, plus the offset along its tangent): a straight-line or heading projection misjudges a
        winding route (the first dev run released 74 m out, projected as 18 m)."""
        tr, loc = self._track, etf.location
        if not tr:
            return None
        k0, k1 = max(0, self._k - 5), min(len(tr), self._k + 400)
        k = min(range(k0, k1), key=lambda i: tr[i][1].location.distance(loc))
        self._k = k
        d, tf = tr[k]
        f = tf.get_forward_vector()
        return d + (loc.x - tf.location.x) * f.x + (loc.y - tf.location.y) * f.y

    def _road(self, x):
        """The ego lane's centre x metres along the road from the parked spot (continuous: waypoint.next, not the route's
        1 m samples, so the car moves smoothly)."""
        if x > 0.01:
            n = self._wp.next(x)
            return n[0].transform if n else self._wp.transform
        return self._wp.transform

    def _place(self, x, y, head):
        """x metres along the ego's route from the parked spot, y right of the ego lane's centre, head degrees right of
        the road's heading (CARLA's yaw turns clockwise: a car moving left has a negative head)."""
        f = self._road(x)
        right = f.get_right_vector()
        loc = carla.Location(f.location.x + right.x * y, f.location.y + right.y * y, f.location.z)
        wp = self._scn._map.get_waypoint(loc, project_to_road=False)
        z = wp.transform.location.z if wp is not None else ground_z(self._scn._world, loc, f.location.z, probe=4.0)
        self._car.set_transform(carla.Transform(carla.Location(loc.x, loc.y, z + 0.03),
                                                carla.Rotation(pitch=f.rotation.pitch, yaw=f.rotation.yaw + head)))

    def update(self):
        t = GameTime.get_time()
        h = self._h
        if self._t0 is None:
            ego = self._scn.ego_vehicles[0]
            etf = CarlaDataProvider.get_transform(ego)
            release = False
            ea = self._ego_along(etf) if etf is not None else None
            if ea is not None:
                v = ego.get_velocity().length()
                front = ego.bounding_box.extent.x
                gap = h['conflict_along'] - ea - front
                eta = gap / v if v > 1.0 else 1e9
                if eta <= self._plan['t_conflict'] + self._lead:
                    release, why = True, 'paced'
                elif h['parked_rear_along'] - ea - front <= FALLBACK_M:
                    release, why = True, 'fallback'
                h['source_info']['pace'] = [round(min(eta, 99.0), 1), round(self._plan['t_conflict'] + self._lead, 1)]
            if not release:
                self._place(0.0, h['y0'], 0.0)
                return running()
            self._t0 = t
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='rolling', instruction='stop')
            h['source_info'].update(release=why, ego_speed_ms=round(ego.get_velocity().length(), 2),
                                    ego_route_gap_to_conflict_m=round(gap, 1))
            write_hazard_log(h)
        el = t - self._t0
        if el < self._c.T:
            self._drive(el)
        elif h.get('state') != 'resting':
            self._car.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self._car.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self._car.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
            h.update(state='resting', landing_frame=GameTime.get_frame(), instruction='go')
            write_hazard_log(h)
        return running()

    def _world_at(self, el):
        x, y, head, v = self._c.at(el)
        f = self._road(x)
        right = f.get_right_vector()
        return carla.Location(f.location.x + right.x * y, f.location.y + right.y * y, f.location.z), f.rotation.yaw + head

    def _drive(self, el):
        """Physics on (its wheels turn as it rolls): steered along the planned course by target velocities, as
        trailerbreak's towing car: the course's own velocity plus a pull towards where the course is now."""
        car = self._car
        if not self._physics:
            car.set_simulate_physics(True)
            car.apply_control(carla.VehicleControl(hand_brake=False, brake=0.0, throttle=0.0))
            self._physics = True
        p0, yaw0 = self._world_at(el)
        p1, _ = self._world_at(el + 0.1)
        tf = car.get_transform()
        k = 2.0
        vx = (p1.x - p0.x) / 0.1 + k * (p0.x - tf.location.x)
        vy = (p1.y - p0.y) / 0.1 + k * (p0.y - tf.location.y)
        car.set_target_velocity(carla.Vector3D(vx, vy, car.get_velocity().z))
        err = (yaw0 - tf.rotation.yaw + 180.0) % 360.0 - 180.0
        car.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-60.0, min(60.0, 3.0 * err))))


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    rtf = scn._route_at(along)
    wp = scn._map.get_waypoint(rtf.location)
    half = 0.5 * wp.lane_width
    aid = a.get('id', 'runaway')
    bp = m.get('car', 'vehicle.lincoln.mkz')
    frame = carla.Transform(carla.Location(rtf.location.x, rtf.location.y, wp.transform.location.z), rtf.rotation)
    car = scn._spawn({'asset': bp, 'id': aid + '_car', 'hazard': False},
                     carla.Transform(frame.location + carla.Location(z=2.0), frame.rotation))
    no_physics(car)
    ext = car.bounding_box.extent
    y0 = half + float(m.get('verge_m', 1.4))
    rest_l = float(m.get('rest_l', 4.6))
    roll_m = float(m.get('roll_m', 26.0))
    course = RollCourse(y0, roll_m, float(m.get('roll_ms2', 0.65)), float(m.get('peak_ms', 4.5)), rest_l,
                        float(m.get('rest_deg', 38.0)))
    # where it first reaches into the ego's lane (its left side past the lane's right edge), and its nearest reach towards
    # the ego along the route while in the lane (its rear corner): the conflict and the expert's line
    t_conf, x_conf, x_near, t_mid, x_mid = None, None, None, None, None
    for (t, s, y, head, v) in course.samples:
        if t_mid is None and y <= 0.0:   # its centre over the ego lane's centre: the middle of its time in the lane
            t_mid, x_mid = t, s - ext.x
        r = math.radians(head)
        reach = y - ext.y * math.cos(r) - ext.x * abs(math.sin(r))   # its leftmost point, right of the lane centre
        # (road-relative: x along the route, y across it; the heading offset turns the box)
        if reach <= half:
            if t_conf is None:
                t_conf, x_conf = t, s - ext.x
            x_near = s - ext.x if x_near is None else min(x_near, s - ext.x)
    if t_conf is None or t_mid is None:
        raise ValueError('{}: the course never crosses the ego lane (verge_m/rest_l)'.format(aid))
    conflict = scn._route_at(along + x_conf).location
    stop_line = scn._route_at(along + x_near - 0.5)
    parked_rear = scn._route_at(along - ext.x).location
    h = scn._hazard(dict(a, asset=bp), car, conflict, frame.location, frame.get_forward_vector(),
                    scn._route_at(along + roll_m).location, 'runaway', state='parked')
    h.update(conflict=conflict, pass_at=stop_line.location, parked_rear=parked_rear, y0=y0,
             conflict_along=along + x_mid, parked_rear_along=along - ext.x,
             source_info={'car': bp, 'grade_pct': round(-math.tan(math.radians(frame.rotation.pitch)) * 100.0, 1),
                          'nominal_enter_s': round(t_conf, 2), 'nominal_mid_s': round(t_mid, 2), 'roll_s': round(course.T, 1),
                          'parked_m_after_trigger': round(along, 1)})
    plan = {'t_conflict': t_mid}
    roll = Roll(scn, h, car, wp, course, plan, float(m.get('lead_s', 0.0)))
    roll._place(0.0, y0, 0.0)   # parked there from the first frame
    scn._carriers.append((aid + '_car', car))
    scn._extra.append(roll)
    return car, h, None, conflict


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From the release until it rests: stop STOP_MARGIN_M short of the car's nearest reach on the route."""
    if h.get('onset_frame') is None or h.get('state') == 'resting':
        return None
    return stop_short(agent, route_points, h['pass_at'], STOP_MARGIN_M, target_speed, brake, reduced, 'runaway car', h,
                      decel=COMFORT_DECEL)


def _descent(path, i0, i1):
    i0, i1 = max(0, i0), min(len(path) - 1, i1)
    if i1 <= i0:
        return 0.0
    dz = path[i0].transform.location.z - path[i1].transform.location.z
    return dz / (2.0 * (i1 - i0))


def suitable(world, path, a, trig0, reject):
    """The kerb-side lane of a two-lane road (one lane each way), no driving lane right of it (a verge to park on), the
    road descending at least MIN_GRADE over the 60 m from 20 m before the parked spot, no junction there."""
    x0 = float((a.get('place') or {}).get('along_m', 90.0))
    ic = int((trig0 + x0) / 2.0)
    i0, i1 = ic - 10, ic + 20
    if i0 < 0 or i1 >= len(path):
        reject['runaway: past the stretch'] += 1
        return False
    for wp in path[i0:i1:3]:
        if wp.is_junction:
            reject['runaway: a junction at the spot'] += 1
            return False
        r = wp.get_right_lane()
        if r is not None and r.lane_type == carla.LaneType.Driving:
            reject['runaway: not the kerb-side lane'] += 1
            return False
        lft = wp.get_left_lane()
        if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id > 0:
            reject['runaway: not one lane each way'] += 1
            return False
    if _descent(path, i0, i1) < MIN_GRADE:
        reject['runaway: not steep enough downhill'] += 1
        return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 90.0))) / 2.0)


BUILDERS = {'runaway': build}
EXPERT = {'runaway': expert}
SUITABLE = {'runaway': suitable}
SPOT = {'runaway': spot}
ONSET_WORDS = {'runaway': ('', 'the parked car rolls away')}
