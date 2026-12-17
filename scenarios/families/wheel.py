"""A runaway truck wheel: an oncoming truck sheds a rear dual wheel that bounces across the road into the ego's lane
(pack CBConvoy: HaulTractor, StepDeckTrailer, HaulWheelDual; assets/sources/make_convoy.py).

On a wide boulevard (two lanes each way, a raised median), the ego in the kerb-side lane, a truck (a tractor and an
empty step-deck trailer) comes the other way in its inner lane at speed_ms, from the first frame. Its trailer's rear
dual on the median's side (the truck's left) is loose: for the last wobble_s before it comes off it wobbles on its hub.
Then it leaves the hub and runs on by itself: a first hop as the hub drops away, then it rolls on at the truck's speed,
wobbling and leaning, curving towards its lean; it jumps the median's kerb, crosses the median, drops off its far kerb,
crosses the ego's outer lane into the ego's lane, wobbling harder and slowing, topples onto its side and lies flat
there. The truck drives on, its trailer dipped a little on the side that lost the wheel. Good behaviour: brake early,
keep well back of where it is going, then pass the wheel lying in the lane through the next lane. Contact with the
wheel (rolling or lying) is a hit. motion:

    type: wheel
    speed_ms     the truck's speed, kept (default 11: 40 km/h)
    truck_m      the truck's front at the start, metres after the trigger point along the ego's road (default 180)
    truck_lane   inner (default) or outer: the oncoming lane it drives in
    after_s      the wheel comes off when the ego, at its current speed, is the wheel's time to topple plus after_s
                 from where it will lie (default 1.0: an ego driving on reaches it just as it has fallen in its lane; hard at
                 any ego speed: the wobble starts wobble_s before, both closing at their speeds)
    wobble_s     the loose wheel's wobble before it comes off (default 2.5)
    near_xy      compile: the place within 20 m of this point
place.along_m: the nominal place (metres after the trigger) where the wheel lies, for the compiler's checks.

Physics (scenarios/families/_wheel_sim.py, run when it comes off, from where the hub is and the truck's speed, on the
ground's profile across the road measured by ray casts at build time): the spin is always the distance rolled over its
radius (in the air it keeps its rate), the hops are ballistic with restitution, the turn follows the lean (g tan(lean)
/ v), a kerb throws it up, the fall is a topple about the tread's edge. The launch (angle, lean drift) is picked over a
grid so that it comes to lie on the ego lane's centre line; it comes off with its wobble upright, so the run is the
one planned. Its pose every tick is interpolated between 20 Hz samples.
The expert (EXPERT['wheel']): once it is off, it stops STOP_MARGIN_M before where the wheel will lie; once it lies
still, the generic logic passes it in the next lane.
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, carriageway, no_physics, running, stop_short
from families._wheel_sim import R as WR, W as WW, plan, simulate, axes, euler, OUT_DT
from families.wideload import (Path, _yaw, WHEELBASE, FIFTH, TRACTOR_WHEELS, TRACTOR_BOX, TRAILER_WHEELS, TRAILER_BOX,
                               TRACTOR, TRAILER, DUAL)

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

LOOSE = 2                         # TRAILER_WHEELS' rear dual on the truck's left (x -14.4, Blender +y: CARLA -y)
STOP_MARGIN_M = 7.0
COMFORT_DECEL = 3.0
TILT_DEG = 0.8                    # the trailer's dip on the side that lost its rear dual


class WheelProxy(object):
    """The wheel as the monitor and the expert see it: its centre, turned to its heading (not its spin), a box that
    fits the disc as it leans (upright: R x W/2 x R; flat: R x R x W/2)."""

    def __init__(self, actor):
        self._a = actor
        self.heading, self.lean, self.loc = 0.0, 0.0, None

    def __getattr__(self, name):
        return getattr(self._a, name)

    @property
    def id(self):
        return self._a.id

    @property
    def bounding_box(self):
        c, s = math.cos(math.radians(self.lean)), abs(math.sin(math.radians(self.lean)))
        return carla.BoundingBox(carla.Location(0.0, 0.0, 0.0),
                                 carla.Vector3D(WR, 0.5 * WW * c + WR * s, WR * c + 0.5 * WW * s))

    def get_transform(self):
        tf = self._a.get_transform()
        loc = self.loc or tf.location
        return carla.Transform(loc, carla.Rotation(yaw=self.heading))

    def get_location(self):
        return self.get_transform().location


class RunawayWheel(AtomicBehavior):
    """See the module's docstring. From the first frame: the truck along its path at its speed; the loose wheel on its
    hub (wobbling for the last wobble_s), then off and on its own trajectory."""

    def __init__(self, scn, h, path, s0, m, tractor, trailer, wheel, proxy, frame, profile, name='RunawayWheel'):
        super().__init__(name)
        self._scn, self._h, self._p, self._s = scn, h, path, s0
        self._v = float(m.get('speed_ms', 11.0))
        self._after = float(m.get('after_s', 1.0))
        self._wob = float(m.get('wobble_s', 2.5))
        self._tractor, self._trailer, self._wheel, self._proxy = tractor, trailer, wheel, proxy
        self._f, self._prof = frame, profile   # frame: (origin transform, its along, lane width, road heights)
        self._t, self._t_off, self._traj, self._tilt = None, None, None, 0.0
        self._hub_lean, self._hub_spin = 0.0, 0.0
        self._rest_dx = None
        self._wob_t0, self._ph_prev, self._prm = None, None, None
        self.place(0.0)

    # ---- the road frame: x along the ego's road from the frame's origin, l to its right
    def to_road(self, loc):
        tf = self._f[0]
        fw, rv = tf.get_forward_vector(), tf.get_right_vector()
        dx, dy = loc.x - tf.location.x, loc.y - tf.location.y
        return dx * fw.x + dy * fw.y, dx * rv.x + dy * rv.y

    def to_world(self, x, l, z):
        tf = self._f[0]
        fw, rv = tf.get_forward_vector(), tf.get_right_vector()
        return carla.Location(tf.location.x + fw.x * x + rv.x * l, tf.location.y + fw.y * x + rv.y * l,
                              tf.location.z + z)

    def _road_vec(self, v):
        tf = self._f[0]
        fw, rv = tf.get_forward_vector(), tf.get_right_vector()
        return (fw.x * v[0] + rv.x * v[1], fw.y * v[0] + rv.y * v[1], v[2])

    def place(self, t):
        p = self._p
        front, rear = p.at(self._s), p.at(self._s - WHEELBASE)
        tyaw = _yaw(front, rear)
        self._tractor.set_transform(carla.Transform(rear, carla.Rotation(yaw=tyaw)))
        ty = math.radians(tyaw)
        king = carla.Location(rear.x + math.cos(ty) * FIFTH, rear.y + math.sin(ty) * FIFTH, rear.z)
        axles = p.at(self._s - WHEELBASE + FIFTH + TRAILER_AXLES_MID)
        ryaw = _yaw(king, axles)
        # (after the wheel is off: the trailer dips a little on its left, eased in)
        ttf = carla.Transform(king, carla.Rotation(yaw=ryaw, roll=-self._tilt))
        self._trailer.set_transform(ttf)
        if self._traj is None:   # the loose dual on its hub, turning with the others, wobbling before it comes off
            px, py, pz = TRAILER_WHEELS[LOOSE]['pivot']
            loc = ttf.transform(carla.Location(px, -py, pz))
            th = math.degrees(self._trailer._dist / WR)
            wob = 0.0
            if self._wob_t0 is not None:
                k = min(1.0, (t - self._wob_t0) / max(self._wob, 0.1))
                wob = (1.0 + 2.5 * k) * math.sin(2.0 * math.pi * 3.0 * (t - self._wob_t0))
            hd = ryaw
            f, r, u = axes(0.0, wob, th)            # in the trailer's frame, then turned to its heading
            c, s = math.cos(math.radians(hd)), math.sin(math.radians(hd))
            rot = lambda v: (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])
            pitch, yaw, roll = euler(rot(f), rot(r), rot(u))
            self._wheel.set_transform(carla.Transform(loc, carla.Rotation(pitch=pitch, yaw=yaw, roll=roll)))
            self._proxy.loc, self._proxy.heading, self._proxy.lean = loc, hd, wob
            self._hub_lean, self._hub_spin = wob, th
        return king

    def _hub(self):
        ttf = self._trailer.get_transform()
        px, py, pz = TRAILER_WHEELS[LOOSE]['pivot']
        return ttf.transform(carla.Location(px, -py, pz))

    def _ego_front_along(self):
        ego = self._scn.ego_vehicles[0]
        etf = CarlaDataProvider.get_transform(ego)
        x, _ = self.to_road(etf.location)
        return x + ego.bounding_box.extent.x, ego.get_velocity().length()

    def _come_off(self, t):
        h = self._h
        hub = self._hub()
        x0, l0 = self.to_road(hub)
        # (the hub's lean is to the truck's right, -l; the simulation's to +l)
        # the launch chosen beforehand (_rest_off), from the hub's lateral; it comes off with the wobble upright
        self._rest_off()
        traj, marks = simulate(x0, l0, self._v, self._prof, theta0=self._prm[0], lean_rate=self._prm[1], spin0=self._hub_spin)
        prm = self._prm
        self._traj, self._t_off = traj, t
        last = traj[-1]
        rest = self.to_world(last[1], last[2], 0.0)
        e, v = self._ego_front_along()
        h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='rolling', rest=rest, impact=rest,
                 rest_xl=(round(last[1], 2), round(last[2], 2)))
        h['source_info'].update({'off_at_road_x': round(x0, 1), 'off_l': round(l0, 2),
                                 'rest_x': round(last[1], 1), 'rest_l': round(last[2], 2),
                                 'ego_gap_to_rest_m': round(last[1] - e, 1), 'ego_speed_ms': round(v, 2),
                                 'kerbs_s': marks['t_kerbs'], 'fall_s': marks['t_fall'], 'flat_s': marks['t_flat'],
                                 'launch': prm,
                                 'enter_lane_s': next((s[0] for s in traj if s[2] + WR >= -0.5 * self._f[2]), None)})
        write_hazard_log(h)

    def _play(self, t):
        tr = self._traj
        k = t - self._t_off
        if k >= tr[-1][0]:
            p = tr[-1]
            if self._h.get('state') != 'resting':
                self._h.update(state='resting', landing_frame=GameTime.get_frame())
                write_hazard_log(self._h)
        else:
            i = min(int(k / OUT_DT), len(tr) - 2)
            a, b = tr[i], tr[i + 1]
            u = min(max((k - a[0]) / max(b[0] - a[0], 1e-6), 0.0), 1.0)
            p = tuple(a[j] * (1.0 - u) + b[j] * u for j in range(7))
        _, x, l, z, hd, lean, spin = p
        f, r, up = axes(hd, -lean, spin)   # (the simulation's lean is towards +l: the left of a wheel heading -x)
        pitch, yaw, roll = euler(self._road_vec(f), self._road_vec(r), self._road_vec(up))
        loc = self.to_world(x, l, z + self._ground(x))
        self._wheel.set_transform(carla.Transform(loc, carla.Rotation(pitch=pitch, yaw=yaw, roll=roll)))
        self._proxy.loc = loc
        self._proxy.heading = self._f[0].rotation.yaw + hd
        self._proxy.lean = lean
        self._h['wheel_xl'] = (round(x, 2), round(l, 2))

    def _ground(self, x):
        """The road's height at x along the frame, from the ego's route (a straight road may still rise)."""
        zs = self._f[3]
        if not zs:
            return 0.0
        a = self._f[1] + x
        lo = max([p for p in zs if p[0] <= a], default=zs[0], key=lambda p: p[0])
        hi = min([p for p in zs if p[0] >= a], default=zs[-1], key=lambda p: p[0])
        if hi[0] - lo[0] < 1e-3:
            return lo[1]
        u = (a - lo[0]) / (hi[0] - lo[0])
        return lo[1] * (1 - u) + hi[1] * u

    def update(self):
        t = GameTime.get_time()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        h = self._h
        self._s += self._v * dt
        if self._traj is not None:
            self._tilt = min(TILT_DEG, self._tilt + TILT_DEG * dt / 0.4)
        self.place(t)
        if self._traj is None:
            e, v = self._ego_front_along()
            hx, _ = self.to_road(self._hub())
            gap = hx + self._rest_off() - e       # the ego's front to where the wheel would lie, were it off now
            want = self._eta_off()                 # the ego's time to there when it comes off
            eta = gap / v if v > 1.0 else float('inf')
            h['source_info']['eta_now'] = round(min(eta, 99.0), 2)
            # the wobble starts so that, both closing at their speeds, the ego is `want` from it wobble_s later
            ahead = gap - (v + self._v) * self._wob
            if self._wob_t0 is None and (ahead <= want * v or ahead <= 30.0):
                self._wob_t0 = t
            if self._wob_t0 is not None:
                k = t - self._wob_t0
                ph = math.sin(2.0 * math.pi * 3.0 * k)
                zero = self._ph_prev is not None and (ph >= 0.0) != (self._ph_prev >= 0.0)   # the wobble upright
                self._ph_prev = ph
                due = (k >= 1.0 and (gap <= want * v or gap <= 30.0)) or k >= self._wob + 1.5
                if due and zero:
                    self._come_off(t)
        if self._traj is not None:
            self._play(t)
        return running()

    def _eta_off(self):
        """The ego's time to where the wheel will lie when it comes off: the wheel's time to topple plus after_s."""
        self._rest_off()
        return self._fall_t + self._after

    def _rest_off(self):
        """Where the wheel would lie, m along the road from its hub (simulated once, from the hub's lateral now)."""
        if self._rest_dx is None:
            _, l0 = self.to_road(self._hub())
            tr, mk, self._prm = plan(0.0, l0, self._v, self._prof)
            self._rest_dx, self._fall_t = tr[-1][1], mk['t_fall']
            self._h['source_info']['rest_dx_m'] = round(self._rest_dx, 1)
        return self._rest_dx


TRAILER_AXLES_MID = -13.8
S0_M = 22.0                       # the truck's path starts this far behind its front (the trailer's axles on it)


def _oncoming(wp):
    """The driving lanes the other way beside wp (across a median or shoulders), the nearest first."""
    x, flipped, out = wp, False, []
    for _ in range(14):
        n = x.get_right_lane() if flipped else x.get_left_lane()
        if n is None:
            break
        if not flipped and n.lane_id * wp.lane_id < 0:
            flipped = True
        elif flipped and n.lane_id * wp.lane_id > 0:
            break
        if flipped and n.lane_type == carla.LaneType.Driving:
            out.append(n)
        elif flipped and out:
            break
        x = n
    return out


def measure_profile(world, tf, lo=-22.0, hi=10.0, step=0.1):
    """The ground across the road at tf (lateral, right +), as raised steps [(l_from, l_to, dz)] over 5 cm above the
    lane (a median, the kerbs), dz to the cm; ray casts from 5 m above."""
    rv = tf.get_right_vector()
    segs, cur = [], None
    k = lo
    while k <= hi + 1e-6:
        p = carla.Location(tf.location.x + rv.x * k, tf.location.y + rv.y * k, tf.location.z + 5.0)
        hit = world.cast_ray(p, carla.Location(p.x, p.y, p.z - 12.0))
        dz = round(hit[0].location.z - tf.location.z, 2) if hit else 0.0
        dz = dz if 0.05 < dz < 0.5 else 0.0
        if cur is not None and abs(cur[2] - dz) < 0.02:
            cur[1] = k + 0.5 * step
        else:
            if cur is not None and cur[2] > 0.0:
                segs.append(tuple(cur))
            cur = [k - 0.5 * step, k + 0.5 * step, dz]
        k += step
    if cur is not None and cur[2] > 0.0:
        segs.append(tuple(cur))
    return segs


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    cmap = scn._map
    wp = cmap.get_waypoint(tf.location)
    left, right = carriageway(wp)
    # the oncoming kerb-side lane, truck_m after the trigger point
    truck_m = float(m.get('truck_m', 180.0))
    fw = tf.get_forward_vector()
    far = carla.Location(tf.location.x + fw.x * (truck_m - along), tf.location.y + fw.y * (truck_m - along), tf.location.z)
    fwp = cmap.get_waypoint(far)
    onc = _oncoming(fwp)
    if not onc:
        raise ValueError('{}: no oncoming lane at {:.0f} m'.format(a.get('id'), truck_m))
    opp = onc[0] if m.get('truck_lane', 'inner') == 'inner' else onc[-1]
    up = opp.previous(S0_M)
    start = up[0] if up else opp
    s0 = S0_M if up else 0.0
    path = Path(start, s0 + truck_m + 200.0, 0.0)
    aid = a.get('id', 'wheel')
    hidden = carla.Transform(ctx['loc'] + carla.Location(z=-cs.Articulated.HIDE_M), ctx['rot'])

    def spawn(bp, tag):
        q = scn._spawn({'asset': bp, 'id': '{}_{}'.format(aid, tag), 'hazard': False}, hidden)
        no_physics(q)
        return q
    tr_body = spawn(TRACTOR, 'tractor')
    tr_parts = [(spawn(w['bp'], 'tw%d' % i), w) for i, w in enumerate(TRACTOR_WHEELS)]
    tl_body = spawn(TRAILER, 'trailer')
    tl_parts = [(spawn(w['bp'], 'lw%d' % i), w) for i, w in enumerate(TRAILER_WHEELS) if i != LOOSE]
    wheel = spawn(DUAL, 'loose')
    p0, p1 = path.at(s0 - WHEELBASE), path.at(s0)
    tractor = cs.Articulated(tr_body, tr_parts, TRACTOR_BOX, carla.Transform(p0, carla.Rotation(yaw=_yaw(p1, p0))))
    trailer = cs.Articulated(tl_body, tl_parts, TRAILER_BOX, carla.Transform(p0, carla.Rotation(yaw=_yaw(p1, p0))))
    scn._carriers += [(aid + '_tractor', tr_body), (aid + '_trailer', tl_body)]
    proxy = WheelProxy(wheel)
    # the road frame at the nominal place: the ego lane's centre; the road's height along the route
    track = scn._route_track() or []
    zs = [(d, t.location.z - tf.location.z) for d, t in track]
    frame = (tf, along, wp.lane_width, zs)
    rest = carla.Location(tf.location.x, tf.location.y, tf.location.z)
    h = scn._hazard(dict(a, asset=DUAL), proxy, rest, rest, fw, rest, 'wheel', state='armed')
    h.update(moving_state='rolling', also_ids=[tr_body.id, tl_body.id],
             source_info={'speed_ms': float(m.get('speed_ms', 11.0)), 'truck_m': truck_m,
                          'carriageway': [round(left, 2), round(right, 2)], 'lane_width': round(wp.lane_width, 2)})
    prof = measure_profile(scn._world, tf)
    h['source_info']['profile'] = [[round(a_, 2), round(b_, 2), z_] for a_, b_, z_ in prof]
    drive = RunawayWheel(scn, h, path, s0, m, tractor, trailer, wheel, proxy, frame, prof)
    scn._extra.append(drive)
    # background traffic leaves the road clear ahead of the ego past the place
    scn._items.append(({'id': aid + '_far', 'place': {'along_m': along + 40.0}}, None, None, None, None))
    return proxy, h, None, rest


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Once the wheel is off: stop STOP_MARGIN_M before where it will lie (gently when there is room), until it lies
    still; then the generic logic passes it in the next lane."""
    if h.get('state') != 'rolling':
        return None
    res = agent._hazard_distance_on_route(route_points, h['rest'])
    v = agent._vehicle.get_velocity().length()
    decel = None
    if res is not None:
        gap = res[0] - agent._vehicle.bounding_box.extent.x - STOP_MARGIN_M
        if gap > 0.0 and v * v / (2.0 * gap) <= COMFORT_DECEL:
            decel = COMFORT_DECEL
    return stop_short(agent, route_points, h['rest'], STOP_MARGIN_M, target_speed, brake, reduced, 'runaway wheel', h,
                      decel=decel)


# ---- compile: the kerb-side lane of a straight two-way road with two lanes each way

def _x0(a, trig0):
    return trig0 + float((a.get('place') or {}).get('along_m', 130.0))


def suitable(world, path, a, trig0, reject):
    """Straight within 4 deg from the trigger to 40 m past the place, no junction there; the ego in the kerb-side lane
    with a lane beside it its way and two lanes the other way."""
    x0 = _x0(a, trig0)
    i0, ic, i1 = int(trig0 / 2.0), int(x0 / 2.0), int((x0 + 40.0) / 2.0)
    if i1 >= len(path):
        reject['wheel: past the route'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 4.0:
            reject['wheel: bend'] += 1
            return False
        if wp.is_junction:
            reject['wheel: junction'] += 1
            return False
    c = path[ic]
    near = (a.get('motion') or {}).get('near_xy')
    if near and math.hypot(c.transform.location.x - float(near[0]), c.transform.location.y - float(near[1])) > 20.0:
        reject['wheel: not near near_xy'] += 1
        return False
    r = c.get_right_lane()
    if r is not None and r.lane_type == carla.LaneType.Driving:
        reject['wheel: not the kerb-side lane'] += 1
        return False
    lft = c.get_left_lane()
    if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * c.lane_id < 0:
        reject['wheel: no second lane its way'] += 1
        return False
    if len(_oncoming(c)) < 2:
        reject['wheel: not two lanes the other way'] += 1
        return False
    return True


def verify(world, path, a, trig0, reject):
    """The oncoming kerb-side lane straight and junction-free from the truck's start to 30 m behind the ego's start."""
    m = a.get('motion') or {}
    c = path[int(_x0(a, trig0) / 2.0)]
    tf = c.transform
    fw = tf.get_forward_vector()
    d = float(m.get('truck_m', 180.0)) + trig0 - _x0(a, trig0)
    far = carla.Location(tf.location.x + fw.x * d, tf.location.y + fw.y * d, tf.location.z)
    wp = world.get_map().get_waypoint(far)
    if wp is None or wp.is_junction or abs((wp.transform.rotation.yaw - tf.rotation.yaw + 180) % 360 - 180) > 4.0:
        reject['wheel: the truck starts off the road'] += 1
        return False
    onc = _oncoming(wp)
    if not onc:
        reject['wheel: no oncoming lane at the truck'] += 1
        return False
    lft = onc[0].previous(S0_M)
    lft = lft[0] if lft else onc[0]
    if lft.is_junction:
        reject['wheel: the truck starts in a junction'] += 1
        return False
    run = 0.0
    x = lft
    while run < d + _x0(a, trig0) + S0_M:
        nx = x.next(2.0)   # (an oncoming lane: its own way is towards the ego)
        if not nx:
            break
        x, run = nx[0], run + 2.0
        if x.is_junction:
            reject['wheel: junction on the truck\'s way'] += 1
            return False
    return True


def spot(a, trig0):
    return int(_x0(a, trig0) / 2.0)


BUILDERS = {'wheel': build}
EXPERT = {'wheel': expert}
SUITABLE = {'wheel': suitable}
SPOT = {'wheel': spot}
VERIFY = {'wheel': verify}
BLOCKING = {'wheel'}
ONSET_WORDS = {'wheel': ('', 'the wheel comes off')}
