"""A horse spooks on the cycle lane: a rider walks
a horse along the cycle lane on the ego's right, the way the ego goes. As the ego comes up behind it (spook_ttc_s from
the horse at the closing speed), the horse spooks: it stops dead, swings its head towards the road and rears, its
forelegs pawing the air, the rider clinging on; then it comes down and bolts, galloping diagonally off the cycle lane
into the ego's lane, where the rider pulls it up broadside across the lane. It stands there, fretting, for stand_s, then
the rider walks it back onto the cycle lane and on. motion:

    type: horse_spook
    speed_ms      the walk (default 1.6)
    spook_ttc_s   the ego's time to the horse's rear (closing speed) when it spooks (default 3.4)
    rear_min_s, rear_max_s   how long it rears: at least rear_min_s, then it bolts as soon as the ego is bolt_ttc_s
                  from it, or at rear_max_s (an ego that slowed down) (defaults 1.3, 2.6)
    bolt_ttc_s    (default 1.4)
    bolt_ms       its gallop along the road (default 5.5); lat_ms its sideways speed into the lane (default 3.2)
    end_y_m       where it ends up, m right of the ego lane's centre (default -0.4: a little left of it)
    stand_s       how long it stands in the lane (default 7)
    rider         the rider's walker blueprint (a fitted astride pose: scenarios/rider_poses_astride.json)
place.along_m: where the horse's middle starts (m after the trigger point), on the cycle lane right of the ego's lane.

Hard at any ego speed: the spook and the bolt are timed by the ego's time to the horse, so a car that does not slow
down when the horse rears meets it in its lane about a second away, whatever its speed. The horse is in sight from the
first frame (no physics: placed every tick, legs swung by corner_scenario's Articulated, the rearing pose here) and
never leaves the scene. The expert (EXPERT['horse_spook']): a horse that rears beside the road is about to do something
unpredictable: from the spook on it stops short of the horse (8 m behind its rear), stays stopped while it is on the
road, and passes it slowly once it walks on the cycle lane again. Contact with the horse, its legs or its rider is
contact with the hazard.

Passing it is part of solving it. Once the horse walks on along the cycle lane, the ego's lane is free unless a
vehicle stands in it ahead; from then the hazard's oracle (go_given) counts the time the lane is free, and an ego whose
front is not pass_m past the horse's front within pass_limit_s of free lane has stayed behind it: disobeyed, decided at
that frame (a time-out). motion pass_limit_s (default PASS_LIMIT_S), pass_m (default PASS_M).
"""
import bisect
import math

from families._common import RUNTIME, AtomicBehavior, carla, running, stop_short

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

HALF_LEN = 1.27          # the horse's half length (scenarios/articulated.json extent)
HIND_HIP = (-0.8934, 0.0, 0.8856)   # the hind legs' hip pivot: the rearing horse pivots about it, hind hooves planted
REAR_DEG = 42.0          # how high it rears
STOP_MARGIN_M = 8.0      # the expert stops this far behind the horse's rear
PASS_MS = 3.0            # and passes it at this speed once it walks on the cycle lane again
PASS_LIMIT_S = 25.0      # free-lane time to get past it once it walks on; the expert needs about half of it
PASS_M = 1.0             # passed: the ego's front this far past the horse's front
FREE_AHEAD_M = 40.0      # the ego's lane must be free of vehicles to this far past the horse's front


def _smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


class Frame(object):
    """s along the ego's route from the trigger point (straight on past its ends), y m right of the ego lane's centre."""

    def __init__(self, scn):
        self.scn = scn
        self._ss = None

    def at(self, s, y):
        track = self.scn._route_track() or []
        if len(track) < 2:
            tf = self.scn._route_at(s)
            r = tf.get_right_vector()
            return carla.Location(tf.location.x + r.x * y, tf.location.y + r.y * y, tf.location.z), tf.rotation.yaw
        if s >= track[-1][0] or s <= track[0][0]:
            s0, tf = track[-1] if s >= track[-1][0] else track[0]
            f, r = tf.get_forward_vector(), tf.get_right_vector()
            e = s - s0
            return carla.Location(tf.location.x + f.x * e + r.x * y, tf.location.y + f.y * e + r.y * y,
                                  tf.location.z), tf.rotation.yaw
        if self._ss is None:
            self._ss = [p[0] for p in track]
        i = max(1, min(len(track) - 1, bisect.bisect_right(self._ss, s)))
        (s0, t0), (s1, t1) = track[i - 1], track[i]
        u = (s - s0) / max(1e-6, s1 - s0)
        yaw = t0.rotation.yaw + u * ((t1.rotation.yaw - t0.rotation.yaw + 180.0) % 360.0 - 180.0)
        ry = math.radians(yaw)
        l0, l1 = t0.location, t1.location
        return carla.Location(l0.x + u * (l1.x - l0.x) - math.sin(ry) * y, l0.y + u * (l1.y - l0.y) + math.cos(ry) * y,
                              l0.z + u * (l1.z - l0.z)), yaw

    def along(self, loc):
        track = self.scn._route_track() or []
        if not track:
            return 0.0
        k = min(range(len(track)), key=lambda i: track[i][1].location.distance(loc))
        s0, tf = track[k]
        f = tf.get_forward_vector()
        return s0 + (loc.x - tf.location.x) * f.x + (loc.y - tf.location.y) * f.y


class HorsePose(object):
    """Replaces the horse's Articulated placement (its _place) while it rears: the body pitched `theta` deg nose up about
    the hind hips (hind legs upright, hooves where they stood), the forelegs folded forward and pawing; otherwise the
    Articulated walk as usual. The rider follows the body (Articulated.carry)."""

    def __init__(self, horse):
        self.horse, self.theta, self.paw_t = horse, 0.0, 0.0
        self._orig = type(horse)._place
        horse._place = self.place

    def place(self):
        hz = self.horse
        if self.theta <= 0.01:
            self._orig(hz)
            return
        base = hz._base   # the standing pose: where it would be unpitched
        yaw = base.rotation.yaw
        hip = carla.Transform(base.location, carla.Rotation(yaw=yaw)).transform(carla.Location(*HIND_HIP))
        rot = carla.Rotation(pitch=self.theta, yaw=yaw)
        off = carla.Transform(carla.Location(0, 0, 0), rot).transform(carla.Location(*HIND_HIP))
        tf = carla.Transform(carla.Location(hip.x - off.x, hip.y - off.y, hip.z - off.z), rot)
        hz._tf = tf
        hz._body.set_transform(tf)
        k = self.theta / REAR_DEG
        for actor, p in hz._parts:
            px, py, pz = p['pivot']
            loc = tf.transform(carla.Location(px, -py, pz))
            if px < 0.0:   # hind legs: upright under the hips, braced a little forward
                th = -self.theta + 8.0 * k
            else:          # forelegs: folded forward, pawing
                th = 35.0 * k + 22.0 * k * math.sin(2.0 * math.pi * 2.2 * self.paw_t + (0.0 if py > 0 else 1.3))
            actor.set_transform(carla.Transform(loc, carla.Rotation(pitch=tf.rotation.pitch + th, yaw=yaw)))
        for place in hz._riders:
            place(tf)


class HorseSpook(AtomicBehavior):
    def __init__(self, ego, fr, horse, pose, h, m, s0, y_bike, name='HorseSpook'):
        super().__init__(name)
        self._ego, self._f, self._hz, self._pose, self._h = ego, fr, horse, pose, h
        self._walk = float(m.get('speed_ms', 1.6))
        self._spook_ttc = float(m.get('spook_ttc_s', 3.4))
        self._rmin, self._rmax = float(m.get('rear_min_s', 1.3)), float(m.get('rear_max_s', 2.6))
        self._bolt_ttc = float(m.get('bolt_ttc_s', 1.4))
        self._bolt_v, self._lat_v = float(m.get('bolt_ms', 5.5)), float(m.get('lat_ms', 3.2))
        self._y_end = float(m.get('end_y_m', -0.4))
        self._stand = float(m.get('stand_s', 7.0))
        self._s, self._y, self._yb, self._v, self._yaw_off = s0, y_bike, y_bike, self._walk, 0.0
        self._state, self._t, self._t_state = 'walking', None, None
        self._stride0, self._amp0 = horse._stride, horse._amp_max
        self._y_bolt0 = y_bike
        self._pass_limit = float(m.get('pass_limit_s', PASS_LIMIT_S))
        self._pass_m = float(m.get('pass_m', PASS_M))
        self._free_s, self._pass_done = 0.0, False
        self.place()

    def place(self):
        loc, yaw = self._f.at(self._s, self._y)
        tf = carla.Transform(loc, carla.Rotation(yaw=yaw + self._yaw_off))
        hz = self._hz
        hz._base = tf
        if self._pose.theta > 0.01:
            hz._dist += math.hypot(tf.location.x - hz._tf.location.x, tf.location.y - hz._tf.location.y) \
                if self._v > 0.05 else 0.0
            self._pose.place()
        else:
            hz.set_transform(tf)
        h = self._h
        h['rest'] = hz.get_location()
        rear, _ = self._f.at(self._s - HALF_LEN, self._y)
        h['rear'] = rear
        h['y_m'] = round(self._y, 2)

    def _go(self, state, t):
        self._state, self._t_state = state, t
        self._h['state_horse'] = state
        self._h.setdefault('times', {})[state] = round(t, 2)

    def update(self):
        t = GameTime.get_time()
        dt = 0.0 if self._t is None else max(0.0, min(0.2, t - self._t))
        self._t = t
        if self._t_state is None:
            self._t_state = t
        h, st, ts = self._h, self._state, t - self._t_state
        etf = self._ego.get_transform()
        ve = self._ego.get_velocity().length()
        s_front = self._f.along(etf.location) + self._ego.bounding_box.extent.x
        gap = self._s - HALF_LEN - s_front
        if st == 'walking':
            self._v = self._walk
            closing = ve - self._v
            ttc = gap / closing if closing > 0.5 and gap > 0.0 else float('inf')
            if (ttc <= self._spook_ttc and ve > 2.0) or (0.0 < gap < 6.0):
                self._go('rearing', t)
                h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving', onset_ego_speed_ms=round(ve, 2),
                         onset_gap_m=round(gap, 1), onset_ttc=round(min(ttc, 99.0), 2))
                write_hazard_log(h)
        elif st == 'rearing':   # stops dead, head to the road, up on its hind legs, pawing
            self._v = max(0.0, self._v - 6.0 * dt)
            self._yaw_off = -18.0 * _smooth(ts / 0.6)
            self._pose.theta = REAR_DEG * _smooth(ts / 0.55) * (1.0 - 0.12 * math.sin(2.0 * math.pi * 0.9 * ts) ** 2)
            self._pose.paw_t = ts
            ttc = gap / ve if ve > 0.5 and gap > 0.0 else float('inf')
            if ts >= self._rmax or (ts >= self._rmin and ttc <= self._bolt_ttc) or (ts >= 0.6 and 0.0 < gap < 3.0):
                self._go('bolting', t)
                h.update(bolt_time=round(t, 2), bolt_ego_speed_ms=round(ve, 2), bolt_gap_m=round(gap, 1))
                self._theta_bolt = self._pose.theta
                self._y_bolt0 = self._y
                self._hz._stride, self._hz._amp_max = 2.6, 38.0   # a gallop
        elif st == 'bolting':   # comes down and lunges into the lane, galloping
            self._pose.theta = self._theta_bolt * (1.0 - _smooth(ts / 0.3))
            self._pose.paw_t += dt
            self._v = min(self._bolt_v, self._v + 9.0 * dt)
            dy = self._y_end - self._y_bolt0
            T = abs(dy) / self._lat_v
            u = ts / max(T, 0.1)
            self._y = self._y_bolt0 + dy * _smooth(u)
            vy = dy * 6.0 * min(max(u, 0.0), 1.0) * (1.0 - min(max(u, 0.0), 1.0)) / max(T, 0.1)
            self._yaw_off = math.degrees(math.atan2(vy, max(self._v, 0.5))) if u < 1.0 else self._yaw_off
            if u >= 1.0:
                self._go('pulled_up', t)
                self._yaw0 = self._yaw_off
        elif st == 'pulled_up':   # the rider hauls it round, broadside across the lane
            self._v = max(0.0, self._v - 4.5 * dt)
            self._yaw_off = self._yaw0 + (-55.0 - self._yaw0) * _smooth(ts / 1.3)
            if self._v <= 0.0:
                self._go('standing', t)
                self._hz._stride, self._hz._amp_max = self._stride0, self._amp0
        elif st == 'standing':   # fretting in the lane, half rears once
            self._v = 0.0
            self._pose.theta = 14.0 * max(0.0, math.sin(math.pi * (ts - 2.0) / 1.2)) if 2.0 < ts < 3.2 else 0.0
            self._pose.paw_t = ts
            if ts >= self._stand:
                self._go('settling', t)
                self._y_set0, self._yaw_set0 = self._y, self._yaw_off
        elif st == 'settling':   # walked back onto the cycle lane
            T = 5.0
            u = ts / T
            self._v = 1.1
            self._y = self._y_set0 + (self._yb - self._y_set0) * _smooth(u)
            uc = min(max(u, 0.0), 1.0)
            vy = (self._yb - self._y_set0) * 6.0 * uc * (1.0 - uc) / T
            self._yaw_off = self._yaw_set0 * (1.0 - _smooth(ts / 2.0)) + math.degrees(math.atan2(vy, self._v))
            if u >= 1.0:
                self._go('walking_on', t)
                self._yaw_off = 0.0
                h['state'] = 'resting'
        else:   # walking on along the cycle lane
            self._v = self._walk
            self._pass_oracle(t, dt, etf, s_front)
        self._s += self._v * dt
        self.place()
        return running()

    def _lane_free(self, etf, s_front):
        """No vehicle (other than the ego) in the ego's lane from the ego's front to FREE_AHEAD_M past the horse's front,
        and the horse itself clear of the lane (on the cycle lane)."""
        half = self._lane_half
        if self._y - 0.45 < half - 0.3:   # the horse's flank still well over the lane's edge
            return False
        r = etf.get_right_vector()
        far = self._s + HALF_LEN + FREE_AHEAD_M
        for v in self._ego.get_world().get_actors().filter('vehicle.*'):
            if v.id == self._ego.id:
                continue
            loc = v.get_location()
            s = self._f.along(loc)
            centre, _ = self._f.at(s, 0.0)
            lat = (loc.x - centre.x) * r.x + (loc.y - centre.y) * r.y
            if abs(lat) < half + v.bounding_box.extent.y and s_front - 2.0 < s < far:
                return False
        return True

    def _pass_oracle(self, t, dt, etf, s_front):
        """Records in h['oracle']: go_given (the horse walks on), free_s (time with the lane free since), passed,
        passed_after_s, obeyed; followed_s, decided and violation_frame on a time-out."""
        h = self._h
        o = h.setdefault('oracle', {'given': False, 'go_given': False, 'obeyed': False, 'passed': False, 'decided': False,
                                    'limit_s': self._pass_limit, 'pass_m': self._pass_m})
        if self._pass_done or o.get('decided'):
            return
        if not o['go_given']:
            o['given'] = o['go_given'] = True   # (given: as OvertakeSlowLead, so tools/inventory.py reads a time-out)
            h.setdefault('signals', []).append(['go', t, None])
            h['instruction'] = 'go'
        if s_front > self._s + HALF_LEN + self._pass_m:
            o.update(passed=True, obeyed=True, passed_after_s=round(t - h['times']['walking_on'], 1),
                     free_s=round(self._free_s, 1))
            self._pass_done = True
            write_hazard_log(h)
            return
        if self._lane_free(etf, s_front):
            self._free_s += dt
        o['free_s'] = round(self._free_s, 1)
        if self._free_s > self._pass_limit:
            o.update(obeyed=False, decided=True, violation_frame=GameTime.get_frame(),
                     followed_s=round(t - h['times']['walking_on'], 1), outcome='stayed behind the horse')
            write_hazard_log(h)


def build(scn, cs, a, m, ctx):
    fr = Frame(scn)
    along = ctx['along']
    wp = scn._map.get_waypoint(scn._route_at(along).location)
    rb = wp.get_right_lane()
    if rb is None or rb.lane_type != carla.LaneType.Biking:
        raise ValueError('{}: no cycle lane right of the ego lane at {:.0f} m'.format(a.get('id'), along))
    r = wp.transform.get_right_vector()
    d = rb.transform.location - wp.transform.location
    y_bike = d.x * r.x + d.y * r.y + float((a.get('place') or {}).get('lateral_m', 0.0))
    aid = a.get('id', 'horse')
    loc, yaw = fr.at(along, y_bike)
    rot = carla.Rotation(yaw=yaw)
    rec = dict(a, asset='static.prop.horse', animate=True, id=aid, hazard=True)
    horse = scn._spawn(rec, carla.Transform(loc, rot))
    if not isinstance(horse, cs.Articulated):
        raise ValueError('{}: the horse did not spawn articulated (CBAnimals legs?)'.format(aid))
    horse.set_simulate_physics(False)
    pose = HorsePose(horse)
    horse._base = carla.Transform(loc, rot)
    rider = scn._mount(dict(rec, rider=m.get('rider', a.get('rider', 'walker.pedestrian.0046'))), horse, loc, rot)
    scn._carriers.append((aid, horse._body))
    h = scn._hazard(dict(a, asset='static.prop.horse'), horse, loc, loc, wp.transform.get_forward_vector(), loc,
                    'horse_spook', state='armed')
    h.update(drivable=False, also_ids=[x.id for x in horse.actors[1:]] + [rider.id],
             source_info={'speed_ms': float(m.get('speed_ms', 1.6)), 'spook_ttc_s': float(m.get('spook_ttc_s', 3.4)),
                          'bolt_ttc_s': float(m.get('bolt_ttc_s', 1.4)), 'y_bike_m': round(y_bike, 2),
                          'rider': rider.type_id})
    spook = HorseSpook(scn.ego_vehicles[0], fr, horse, pose, h, m, along, y_bike)
    spook._lane_half = wp.lane_width / 2.0
    scn._extra.append(spook)
    return horse, h, None, loc


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Before the spook: a horse on the cycle lane, nothing to do. From the spook until it walks on the cycle lane again:
    stop 8 m short of its rear (it rears beside the road: anything can follow). Then pass it slowly."""
    st = h.get('state_horse')
    if h.get('onset_time') is None or st is None:
        return target_speed, brake, reduced
    if st != 'walking_on':
        return stop_short(agent, route_points, h['rear'], STOP_MARGIN_M, target_speed, brake, reduced, 'horse spooked', h,
                          decel=3.5)
    res = agent._hazard_distance_on_route(route_points, h['rest'])
    if res is not None and -6.0 < res[0] < 25.0 and target_speed > PASS_MS:
        target_speed = PASS_MS
        reduced = [PASS_MS, 'horse pass', h.get('actor_id'), res[0]]
    return target_speed, brake, reduced


def suitable(world, path, a, trig0, reject):
    """A cycle lane (Biking, 1 m wide or more) right of the ego's lane, straight within 10 deg and junction-free, from
    30 m before the horse to 70 m after it."""
    x0 = float((a.get('place') or {}).get('along_m', 70.0))
    i0, i1 = int((trig0 + x0 - 30.0) / 2.0), int((trig0 + x0 + 70.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['horse_spook: past the stretch'] += 1
        return False
    y0 = path[i0].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 10.0:
            reject['horse_spook: junction or bend'] += 1
            return False
    for wp in path[i0:i1:3]:
        rb = wp.get_right_lane()
        if rb is None or rb.lane_type != carla.LaneType.Biking or rb.lane_width < 1.0:
            reject['horse_spook: no cycle lane on the right'] += 1
            return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 70.0))) / 2.0)


BUILDERS = {'horse_spook': build}
EXPERT = {'horse_spook': expert}
SUITABLE = {'horse_spook': suitable}
SPOT = {'horse_spook': spot}
ORACLE_TYPES = {'horse_spook'}   # contact with the horse or its rider, and passing it once it walks on (time-out)
ONSET_WORDS = {'horse_spook': ('before the horse spooks', 'spooked')}
