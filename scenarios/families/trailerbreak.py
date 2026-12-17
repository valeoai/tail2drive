"""A trailer comes off an oncoming car as it turns off, carries straight on and drifts into the ego's lane (pack
CBRunaway: BoxTrailer; CBConvoy: TrailerWheel; assets/sources/make_runaway.py).

On a two-way road with one lane each way, the ego drives towards a crossroads. From beyond it an SUV comes the other way
towing a loaded box trailer (a green tarp over the load). At the crossroads it turns off to its right (the ego's left).
As it swings round, the trailer's coupling, never latched, jumps off the ball: the car drives on round the corner, the
trailer does not. It carries straight on across the junction at the car's speed, its drawbar drops onto the road and
scrapes along, it sways on its axle, the sway growing, and drifts across the centre line into the ego's lane, coming
at the ego; it slows (the nose dragging) and stops skewed across the ego's lane, its drawbar towards the centre line.
A car that reads the scene sees the trailer part from the car and stops well short; a policy that tracks vehicles may
lose it the moment it leaves its car (a trailer alone is not a vehicle), and one that extrapolates it as the car's
part, or as something following its lane, is surprised as it drifts across. Hard at any ego speed: the car paces its
approach so that the trailer enters the ego's lane lead_s before an ego driving on would reach that point. motion:

    type: trailerbreak
    car          the towing car (default vehicle.nissan.patrol)
    turn_ms      its speed at the turn, where the trailer comes off (default 9.0)
    start_m      the car's start, metres before the junction along its lane (default 170)
    rest_before_m  the trailer stops this far before the junction's entry along the ego's route (default 30)
    rest_l       ... its axle this far right of the ego lane's centre (default -0.6: towards the centre line)
    skew_deg     its final angle to the road (default 32: the drawbar towards the centre line)
    drift_m      it drifts across over this distance, ending 2 m before it stops (default 24)
    lead_s       the trailer enters the ego's lane this long before an ego driving on at its speed (default 1.0)
place: at: junction (the route goes straight through the junction; compile: location kind junction, turn straight).

The car is a vehicle (physics on, steered along its path by target velocities, as caravan's); the trailer an
Articulated prop (its wheels turn by the distance), towed until the coupling lets go (its axle trails the hitch, a
tractrix); then its course is planned from where and how fast it is: a straight line from its axle along its heading,
a drift across to the rest point (smoothstep over the last drift_m before it, past the junction), a deceleration that stops it there, the nose's
drop (0.5 s, pitch about the axle until the coupling touches the road), the sway (0.8 Hz, growing with time, fading as
it slows), the final skew. The expert (EXPERT['trailerbreak']): from the coupling's release, stop STOP_MARGIN_M short of
where the trailer will stop, and stay. A policy can also bypass the trailer and finish the route.
"""
import math

from families._common import RUNTIME, AtomicBehavior, OptionalSafeStop, carla, no_physics, running, stop_short, ahead_of

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

TRAILER, WHEEL = 'static.prop.boxtrailer', 'static.prop.trailerwheel'
AXLE_X = -2.45                       # the axle behind the coupling (the pivot's x)
WHEELS = [{'pivot': [AXLE_X, 0.92, 0.33], 'kind': 'wheel', 'radius': 0.33},
          {'pivot': [AXLE_X, -0.92, 0.33], 'kind': 'wheel', 'radius': 0.33}]
BOX = {'extent': [1.9, 1.08, 0.83], 'center': [-1.78, 0.0, 0.83], 'stride_m': 1.0, 'amplitude_deg': 0.0}
NOSE_DEG = -9.4                      # the pitch that puts the coupling on the road (about the axle)
SWAY_HZ = 0.8
STOP_MARGIN_M = 8.0
COMFORT_DECEL = 3.0
LIGHTS_M = 150.0


def _smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


class LanePath(object):
    """Points 1 m apart: s -> (location, yaw)."""

    def __init__(self, pts):
        self.p = pts   # [(x, y, z, yaw)]

    def at(self, s):
        s = max(0.0, min(len(self.p) - 1.001, s))
        i = int(s)
        f = s - i
        a, b = self.p[i], self.p[i + 1]
        dy = (b[3] - a[3] + 180.0) % 360.0 - 180.0
        return carla.Location(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])), a[3] + f * dy

    def __len__(self):
        return len(self.p)


def _walk(wp, n, fwd=True):
    out, cur = [], wp
    for _ in range(n):
        nx = cur.next(1.0) if fwd else cur.previous(1.0)
        if not nx:
            break
        cur = nx[0]
        out.append(cur)
    return out


def car_path(cmap, o, start_m):
    """The car's way: its lane (o, the oncoming lane past the junction) from start_m before the junction, the junction's
    right-turn connector, 60 m after. (path, s of the junction's entry)."""
    cur = o
    for _ in range(80):   # up to the junction
        n = cur.next(1.0)
        if not n or n[0].is_junction:
            break
        cur = n[0]
    entry = cur
    back = _walk(entry, int(start_m), fwd=False)[::-1]
    best = None
    for b in entry.next(2.0):
        q, inside = b, [b]
        for _ in range(60):
            n = q.next(1.0)
            if not n:
                break
            q = n[0]
            inside.append(q)
            if not q.is_junction:
                break
        dy = (q.transform.rotation.yaw - entry.transform.rotation.yaw + 180) % 360 - 180
        if 60.0 < dy < 120.0:
            best = inside
    if best is None:
        return None, None
    after = _walk(best[-1], 60)
    wps = back + [entry] + best + after
    pts = [(w.transform.location.x, w.transform.location.y, w.transform.location.z, w.transform.rotation.yaw) for w in wps]
    # resample at 1 m
    res, acc = [pts[0]], 0.0
    for a, b in zip(pts, pts[1:]):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        acc += d
        while acc >= 1.0 and d > 1e-6:
            acc -= 1.0
            f = 1.0 - acc / d
            dy = (b[3] - a[3] + 180.0) % 360.0 - 180.0
            res.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]), a[3] + f * dy))
    return LanePath(res), float(len(back))


class FreeCourse(object):
    """The loose trailer from the release: its axle along a line from P (heading psi) with a drift to the rest point R,
    stopping there; samples (t, axle x, axle y, yaw, pitch, dist) every 0.05 s."""

    def __init__(self, P, psi, v0, R, skew, z_of, drift_m=24.0):
        c, s = math.cos(math.radians(psi)), math.sin(math.radians(psi))
        dx, dy = R.x - P.x, R.y - P.y
        along, w = dx * c + dy * s, -dx * s + dy * c          # w: to the right of the heading (CARLA's y is right)
        along = max(along, 15.0)
        a = v0 * v0 / (2.0 * along)
        self.a, self.along, self.w = a, along, w
        T = v0 / a
        self.T = T
        self.samples = []
        t, dt = 0.0, 0.05
        while True:
            tt = min(t, T)
            sd = v0 * tt - 0.5 * a * tt * tt
            u1 = along - 2.0
            u0 = max(0.2 * along, u1 - drift_m)
            lat = w * _smooth((sd - u0) / (u1 - u0))
            dl = w * (_smooth((sd + 0.5 - u0) / (u1 - u0)) - _smooth((sd - 0.5 - u0) / (u1 - u0)))   # d lat / d s
            v = v0 - a * tt
            amp = min(14.0, 3.0 + 5.0 * tt) * math.sqrt(max(v, 0.0) / v0)
            sway = amp * math.sin(2.0 * math.pi * SWAY_HZ * tt)
            fin = skew * _smooth((tt - (T - 3.0)) / 3.0)
            yaw = psi + math.degrees(math.atan(dl)) + sway + fin
            x = P.x + sd * c - lat * s       # (right of the heading: (-s, c))
            y = P.y + sd * s + lat * c
            pitch = NOSE_DEG * _smooth(tt / 0.5)
            self.samples.append((t, x, y, yaw, pitch, sd))
            if t >= T + 0.5:
                break
            t += dt

    def at(self, t):
        s = self.samples
        i = max(0, min(int(t / 0.05), len(s) - 2))
        a, b = s[i], s[i + 1]
        u = max(0.0, min(1.0, (t - a[0]) / 0.05))
        dy = (b[3] - a[3] + 180.0) % 360.0 - 180.0
        return (t, a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]), a[3] + u * dy, a[4] + u * (b[4] - a[4]),
                a[5] + u * (b[5] - a[5]))


class TrailerDrive(AtomicBehavior):
    """From the first frame: the car along its path, paced; the trailer towed; at the turn the coupling lets go."""

    def __init__(self, scn, h, path, s_turn, car, trailer, m, plan, name='TrailerDrive'):
        super().__init__(name)
        self._scn, self._h, self._p, self._s_turn = scn, h, path, s_turn
        self._car, self._tr, self._m, self._plan = car, trailer, m, plan
        self._v_turn = float(m.get('turn_ms', 9.0))
        self._s, self._v, self._t = 0.0, 8.0, None
        self._axle = None
        self._free, self._t_free = None, None
        self._committed = False
        self._lead = float(m.get('lead_s', 1.0))

    def hitch(self, tf):
        bb = self._car.bounding_box
        return tf.transform(carla.Location(x=bb.location.x - bb.extent.x - 0.15, y=0.0, z=0.0))

    def _z(self, loc):
        wp = self._scn._map.get_waypoint(loc)
        return wp.transform.location.z if wp is not None else loc.z

    def _pace(self, dt):
        """The car's speed: arrive at the turn when the ego's time to the conflict is the trailer's time to it + lead."""
        D = self._s_turn - self._s
        if D < 45.0:
            self._committed = True
        if self._committed:
            want = self._v_turn if D > 0 else self._v_turn
        else:
            ego = self._scn.ego_vehicles[0]
            etf = CarlaDataProvider.get_transform(ego)
            v_e = ego.get_velocity().length()
            gap = ahead_of(etf, self._h['conflict'], ego.bounding_box.extent.x) if etf is not None else 1e9
            eta = gap / v_e if v_e > 1.0 else 1e9
            T = eta - self._plan['t_conflict'] - self._lead
            # time to the turn at cruise vc: (D - 30) / vc + 30 / ((vc + v_turn) / 2)
            want = 16.0
            for vc in [5.0 + 0.25 * k for k in range(45)]:
                if (D - 30.0) / vc + 60.0 / (vc + self._v_turn) <= T:
                    want = vc
                    break
            if D < 75.0:   # easing down towards the turn
                want = min(want, self._v_turn + (want - self._v_turn) * (D - 45.0) / 30.0)
            self._h['source_info']['pace'] = [round(T, 1), round(want, 1)]
        dv = max(-2.5 * dt, min(2.0 * dt, want - self._v))
        self._v = max(0.0, self._v + dv)

    def update(self):
        t = GameTime.get_time()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        h, car = self._h, self._car
        if self._free is None:
            self._pace(dt)
        else:   # after the turn the driver drives on, then stops at the end of the way
            rem = len(self._p) - 1 - self._s
            self._v = max(0.0, min(self._v + 1.0 * dt, math.sqrt(max(0.0, 2.0 * 2.0 * (rem - 8.0)))))
        self._s += self._v * dt
        loc, yaw = self._p.at(self._s)
        ahead, ayaw = self._p.at(self._s + 4.0)
        ctf = car.get_transform()
        k = 2.0
        y = math.radians(yaw)
        vx = self._v * math.cos(y) + k * (loc.x - ctf.location.x)
        vy = self._v * math.sin(y) + k * (loc.y - ctf.location.y)
        car.set_target_velocity(carla.Vector3D(vx, vy, car.get_velocity().z))
        want_yaw = math.degrees(math.atan2(ahead.y - ctf.location.y, ahead.x - ctf.location.x)) if self._v > 0.5 else yaw
        err = (want_yaw - ctf.rotation.yaw + 180.0) % 360.0 - 180.0
        car.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-90.0, min(90.0, 4.0 * err))))
        if self._free is None:
            hp = self.hitch(ctf)
            if self._axle is None:
                r = math.radians(ctf.rotation.yaw)
                self._axle = carla.Location(hp.x + AXLE_X * math.cos(r), hp.y + AXLE_X * math.sin(r), hp.z)
            d = math.hypot(self._axle.x - hp.x, self._axle.y - hp.y)
            ux, uy = (self._axle.x - hp.x) / max(d, 1e-6), (self._axle.y - hp.y) / max(d, 1e-6)
            self._axle = carla.Location(hp.x + ux * -AXLE_X, hp.y + uy * -AXLE_X, hp.z)
            tyaw = math.degrees(math.atan2(-uy, -ux))
            z = self._z(hp)
            self._tr.set_transform(carla.Transform(carla.Location(hp.x, hp.y, z), carla.Rotation(yaw=tyaw)))
            self._tyaw = tyaw
            if self._s >= self._s_turn + 1.0:   # the car swings round: the coupling jumps off the ball
                self._release(t)
        else:
            self._play(t - self._t_free)
        return running()

    def _release(self, t):
        h = self._h
        P = carla.Location(self._axle.x, self._axle.y, 0.0)
        self._free = FreeCourse(P, self._tyaw, self._v, h['rest_axle'], float(self._m.get('skew_deg', 32.0)), self._z,
                                float(self._m.get('drift_m', 24.0)))
        self._t_free = t
        h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='driving', instruction='stop')
        ego = self._scn.ego_vehicles[0]
        etf = CarlaDataProvider.get_transform(ego)
        h['source_info'].update({'release_speed_ms': round(self._v, 2), 'decel_ms2': round(self._free.a, 2),
                                 'course_m': round(self._free.along, 1), 'drift_m': round(self._free.w, 2),
                                 'free_s': round(self._free.T, 1),
                                 'ego_gap_to_conflict_m': round(ahead_of(etf, h['conflict'], ego.bounding_box.extent.x), 1)
                                 if etf is not None else None,
                                 'ego_speed_ms': round(ego.get_velocity().length(), 2)})
        write_hazard_log(h)

    def _play(self, k):
        _, x, y, yaw, pitch, sd = self._free.at(k)
        g = self._z(carla.Location(x, y, 0.0))
        r, p = math.radians(yaw), math.radians(pitch)
        # the pivot (under the coupling) from the axle: (2.45 cos p + 0.33 sin p, 2.45 sin p - 0.33 cos p) in the plane
        fx = -AXLE_X * math.cos(p) + 0.33 * math.sin(p)
        fz = -AXLE_X * math.sin(p) - 0.33 * math.cos(p)
        loc = carla.Location(x + fx * math.cos(r), y + fx * math.sin(r), g + 0.33 + fz)
        self._tr.set_transform(carla.Transform(loc, carla.Rotation(pitch=pitch, yaw=yaw)))
        if k >= self._free.T and self._h.get('state') != 'resting':
            self._h.update(state='resting', landing_frame=GameTime.get_frame())
            write_hazard_log(self._h)


def build(scn, cs, a, m, ctx):
    cmap, world = scn._map, scn._world
    j, entry_m, centre_m, _ = scn._junction()
    exit_m = 2.0 * centre_m - entry_m
    aid = a.get('id', 'trailer')
    # the oncoming lane past the junction, the car's way through its right turn
    ex_tf = scn._route_at(exit_m + 12.0)
    ewp = cmap.get_waypoint(ex_tf.location)
    o = ewp.get_left_lane()
    if o is None or o.lane_id * ewp.lane_id > 0 or o.lane_type != carla.LaneType.Driving:
        raise ValueError('{}: no oncoming lane past the junction'.format(a.get('id')))
    path, s_turn = car_path(cmap, o, float(m.get('start_m', 170.0)))
    if path is None:
        raise ValueError('{}: the oncoming lane cannot turn right at the junction'.format(a.get('id')))
    p0, y0 = path.at(0.0)
    car = scn._spawn({'asset': m.get('car', 'vehicle.nissan.patrol'), 'id': aid + '_car', 'hazard': False},
                     carla.Transform(p0 + carla.Location(z=0.5), carla.Rotation(yaw=y0)))
    cs._lights(car, 'Position', 'LowBeam')
    hidden = carla.Transform(p0 + carla.Location(x=600.0, y=600.0, z=-cs.Articulated.HIDE_M), carla.Rotation(yaw=y0))
    body = scn._spawn({'asset': TRAILER, 'id': aid + '_body', 'hazard': False}, hidden)
    parts = [(scn._spawn({'asset': WHEEL, 'id': '{}_w{}'.format(aid, i), 'hazard': False}, hidden), w)
             for i, w in enumerate(WHEELS)]
    no_physics(body, *[x for x, _ in parts])
    bb = car.bounding_box
    back = bb.extent.x - bb.location.x + 0.15
    r0 = math.radians(y0)
    hp = carla.Location(p0.x - back * math.cos(r0), p0.y - back * math.sin(r0), p0.z)
    trailer = cs.Articulated(body, parts, BOX, carla.Transform(hp, carla.Rotation(yaw=y0)))
    # the rest point on the ego's route: rest_before_m before the junction's entry, rest_l right of the lane centre
    rest_m = entry_m - float(m.get('rest_before_m', 30.0))
    rtf = scn._route_at(rest_m)
    rv = rtf.get_right_vector()
    rl = float(m.get('rest_l', -0.6))
    rest_axle = carla.Location(rtf.location.x + rv.x * rl, rtf.location.y + rv.y * rl, rtf.location.z)
    # the nominal release (the car at the turn, the trailer straight behind it) and its course, for the conflict and the
    # trigger's pace: where the trailer's box first reaches into the ego's lane
    v_turn = float(m.get('turn_ms', 9.0))
    pu, yu = path.at(s_turn + 1.0 - back + AXLE_X)
    nominal = FreeCourse(pu, yu, v_turn, rest_axle, float(m.get('skew_deg', 32.0)), lambda q: q.z,
                         float(m.get('drift_m', 24.0)))
    half = 0.5 * cmap.get_waypoint(rtf.location).lane_width
    t_conf, x_conf, near = None, None, None
    fwd = rtf.get_forward_vector()
    for (t, x, y, yaw, pitch, sd) in nominal.samples:
        # the trailer's plan corners (coupling 2.45 m ahead of the axle, the box's rear 1.2 m behind it, +-1.05 m)
        rr = math.radians(yaw)
        cx, cy = math.cos(rr), math.sin(rr)
        lats, alongs = [], []
        for ax in (-AXLE_X + 0.1, -1.2):
            for ay in (-1.05, 1.05):
                px, py = x + ax * cx - ay * cy, y + ax * cy + ay * cx
                lats.append((px - rtf.location.x) * rv.x + (py - rtf.location.y) * rv.y)
                alongs.append((px - rtf.location.x) * fwd.x + (py - rtf.location.y) * fwd.y)
        if t_conf is None and max(lats) >= -half:
            t_conf, x_conf = t, min(alongs)
        near = min(alongs) if near is None else min(near, min(alongs))
    if t_conf is None:
        t_conf, x_conf = nominal.T, near
    conflict = scn._route_at(rest_m + x_conf).location
    # the expert's line: the trailer's nearest reach towards the ego (its middle's nearest, less its half length, skewed)
    stop_line = scn._route_at(rest_m + near)
    h = scn._hazard(dict(a, asset=TRAILER), trailer, conflict, conflict, fwd, rest_axle, 'trailerbreak', state='armed')
    h.update(conflict=conflict, rest_axle=rest_axle, pass_at=stop_line.location,
             also_ids=[body.id] + [x.id for x, _ in parts],
             source_info={'car': car.type_id, 'turn_ms': v_turn, 'rest_m_after_trigger': round(rest_m, 1),
                          'junction_entry_m': round(entry_m, 1), 'nominal_conflict_s': round(t_conf, 2),
                          'nominal_free_s': round(nominal.T, 1), 'nominal_decel': round(nominal.a, 2),
                          'stop_line_m': round(rest_m + near, 1)})
    plan = {'t_conflict': t_conf}
    scn._carriers += [(aid + '_car', car), (aid + '_body', body)]
    drive = TrailerDrive(scn, h, path, s_turn, car, trailer, m, plan)
    # the junction's lights (and any within LIGHTS_M) held green: the ego goes straight through, the car turns
    lights = [tl for tl in world.get_actors().filter('traffic.traffic_light*')
              if tl.get_location().distance(rtf.location) < LIGHTS_M or tl.get_location().distance(ex_tf.location) < LIGHTS_M]
    if lights:
        scn._pre_trigger.append(cs.SignalAction(lights, 'green', None, name='TrailerLightsEarly'))
        scn._extra.append(cs.SignalAction(lights, 'green', None, name='TrailerLights'))
        h['source_info']['lights_green'] = len(lights)
    scn._extra += [drive, OptionalSafeStop(scn.ego_vehicles[0], h, stop_line.location,
                                           stop_line.get_forward_vector())]
    return trailer, h, None, conflict


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From the coupling's release: stop STOP_MARGIN_M short of where the trailer reaches nearest, and stay."""
    if h.get('onset_frame') is None:
        return None
    res = agent._hazard_distance_on_route(route_points, h['pass_at'])
    v = agent._vehicle.get_velocity().length()
    decel = None
    if res is not None:
        gap = res[0] - agent._vehicle.bounding_box.extent.x - STOP_MARGIN_M
        if gap > 0.0 and v * v / (2.0 * gap) <= COMFORT_DECEL:
            decel = COMFORT_DECEL
    return stop_short(agent, route_points, h['pass_at'], STOP_MARGIN_M, target_speed, brake, reduced, 'loose trailer', h,
                      decel=decel)


def suitable(world, path, a, trig0, reject):
    """One lane each way on the approach; the oncoming lane past the junction can turn right."""
    i = max(0, int(trig0 / 2.0) + 5)
    c = path[min(i, len(path) - 1)]
    r = c.get_right_lane()
    if r is not None and r.lane_type == carla.LaneType.Driving:
        reject['trailerbreak: not the kerb-side lane'] += 1
        return False
    lft = c.get_left_lane()
    if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * c.lane_id > 0:
        reject['trailerbreak: not one lane each way'] += 1
        return False
    return True


BUILDERS = {'trailerbreak': build}
EXPERT = {'trailerbreak': expert}
SUITABLE = {'trailerbreak': suitable}
ORACLE_TYPES = {'trailerbreak'}
BLOCKING = {'trailerbreak'}
ONSET_WORDS = {'trailerbreak': ('', 'the trailer comes off')}
