"""A forklift crossing an industrial street with its load raised (unusual road users). On a straight street between two
yards, a counterbalance forklift (pack CBForklift: assets/sources/make_forklift.py, with collision) stands loading in
the yard gate on the ego's right, its forks towards the yard, its amber beacon flashing, behind a lorry parked on the
verge just before the gate. As the ego comes it reverses out of the gate swinging its tail downstream, then drives
forward turning left and straight across the street to the yard opposite, its pallet of cartons raised 1.3 m on the
forks: the load is first into the road, at windscreen height, ahead of the machine. Its driver does not look. A warning
sign FORKLIFTS CROSSING stands before the gates.

Contact with the forklift or its load is a hit (the prop has collision; the monitor reads its true box, forks and load
included). The right response is to slow on seeing it move and stop until it is across. The expert stops short of
where it crosses from its release until its tail is out of the ego's lane; PDM-Lite alone does not see it (a prop).

Pacing: the whole manoeuvre starts when an ego that keeps its speed would arrive t_enter + lead_s later (t_enter: from
the start to the load entering the ego's lane at the nominal speeds); during the forward turn and the crossing its speed
is re-paced (CROSS_VMIN..CROSS_VMAX) so the load enters the ego's lane lead_s before the ego gets there, whatever the
ego's speed; a waiting ego (stopped within FALLBACK_M) releases it.

    type: forklift
    lead_s    the load enters the ego's lane this long before an ego that keeps its speed (default 0.6)
    sign_m    the FORKLIFTS CROSSING sign this far before the gate (default 45; false: none)
place.along_m: the yard gate's centre line, m after the trigger point.
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, carriageway, clear_parked, ground_z, no_physics, offset,
                              running, stop_short)
from families._events import BoxProxy
from families.trolley import OpenFootprint, _inside

FENCE_MAX_M = 26.0         # a yard's fence across the gate is opened (hidden) if no longer than this

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

FORKLIFT, BEACON, SIGN = 'static.prop.forkliftloaded', 'static.prop.forkliftbeacon', 'static.prop.forkliftsign'
LORRY = 'vehicle.carlacola.actors'
# the forklift's true box in its frame (pivot on the ground under the drive axle, +x the forks): chassis -2.05..+0.5,
# forks and load to +1.8, 1.2 m wide, 2.4 m tall
BOX = ((1.93, 0.62, 1.2), (-0.13, 0.0, 1.2))
FRONT_X, REAR_X = 1.80, -2.05
BEACON_AT = (-1.30, 0.0, 2.24)
BLINK_S = 0.35
START_IN_M = 4.5          # the drive axle this far beyond the pavement's outer edge at the start (forks to the yard)
R_REV, R_FWD = 2.4, 2.6   # the turning radii (m) reversing out and turning across
V_REV, V_TURN = 1.4, 2.2  # nominal speeds (m/s)
CROSS_VMIN, CROSS_VMAX = 1.2, 4.0
ACCEL = 1.2
END_OUT_M = 3.5           # it stops with its tail this far beyond the far pavement's outer edge
STOP_MARGIN_M = 6.0
COMFORT_DECEL = 3.5
FALLBACK_M = 25.0


def _smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


class Path(object):
    """The manoeuvre in the road's frame (s along the route from the gate's line, y right of the ego lane's centre),
    by distance travelled d: (s, y, heading deg from +s towards +y, direction +1 forward / -1 reverse, phase), every
    5 cm. Phases: 'reverse' (out of the gate, tail swinging downstream: heading 90 -> 0), 'turn' (forward, left: 0 ->
    -90), 'cross' (straight across to the far yard)."""

    def __init__(self, s0, y0, y_end):
        pts, d, step = [], 0.0, 0.05
        s, y, th = s0, y0, 90.0
        while th > 0.0:   # reversing: moving against the heading, turning so the tail swings to +s
            r = math.radians(th)
            s -= math.cos(r) * step
            y -= math.sin(r) * step
            th -= math.degrees(step / R_REV)
            d += step
            pts.append((d, s, y, max(th, 0.0), -1, 'reverse'))
        th = 0.0
        self.d_rev = d
        while th > -90.0:
            r = math.radians(th)
            s += math.cos(r) * step
            y += math.sin(r) * step
            th -= math.degrees(step / R_FWD)
            d += step
            pts.append((d, s, y, max(th, -90.0), 1, 'turn'))
        self.d_turn = d
        while y > y_end:
            y -= step
            d += step
            pts.append((d, s, y, -90.0, 1, 'cross'))
        self.pts, self.L = pts, d
        self.s_cross = s

    def at(self, d):
        i = max(0, min(len(self.pts) - 1, int(d / 0.05)))
        return self.pts[i]


def _corner_y(s, y, th, x, w):
    """y of the point (x forward, w to the forklift's right) of a forklift at (s, y, heading th)."""
    r = math.radians(th)
    return y + math.sin(r) * x + math.cos(r) * w


class OpenGate(OpenFootprint):
    """OpenFootprint, also opening the yard's fence across the gate (its segments no longer than FENCE_MAX_M)."""

    def __init__(self, world, corners, name='ForkliftOpenGate'):
        super().__init__(world, corners, name=name)
        xs, ys = [c.x for c in corners], [c.y for c in corners]
        try:
            objs = world.get_environment_objects(carla.CityObjectLabel.Fences)
        except RuntimeError:
            objs = []
        new = set()
        for o in objs:
            bb = o.bounding_box
            c = bb.location
            if 2.0 * max(bb.extent.x, bb.extent.y) > FENCE_MAX_M:
                continue
            if not (min(xs) - 2 < c.x < max(xs) + 2 and min(ys) - 2 < c.y < max(ys) + 2):
                continue
            if _inside(corners, c, margin=1.0 + max(bb.extent.x, bb.extent.y)):
                new.add(o.id)
        if new:
            world.enable_environment_objects(new, False)
            self.ids |= new


class Manoeuvre(AtomicBehavior):
    """From the first frame: the forklift standing in the gate, beacon flashing; released by the pace or the fallback,
    it drives its Path (kinematic: placed every tick), its speed re-paced from the forward turn on. Publishes 'parked',
    'crossing' (from the release), 'clear' (its tail out of the ego's lane), 'gone'."""

    def __init__(self, scn, h, st, name='ForkliftManoeuvre'):
        super().__init__(name)
        self._scn, self._h, self.st = scn, h, st
        self._track, self._k = scn._route_track(), 0

    def _ego_along(self, etf):
        tr, loc = self._track, etf.location
        if not tr:
            return None
        k0, k1 = max(0, self._k - 5), min(len(tr), self._k + 400)
        k = min(range(k0, k1), key=lambda i: tr[i][1].location.distance(loc))
        self._k = k
        d, tf = tr[k]
        f = tf.get_forward_vector()
        return d + (loc.x - tf.location.x) * f.x + (loc.y - tf.location.y) * f.y

    def place(self, s, y, th, t):
        st = self.st
        p = offset(st['frame'], s, y)
        z = st['heights'](y)
        tf = carla.Transform(carla.Location(p.x, p.y, z), carla.Rotation(yaw=st['frame'].rotation.yaw + th))
        st['forklift'].set_transform(tf)
        b = tf.transform(carla.Location(*BEACON_AT))
        on = int(t / BLINK_S) % 2 == 0
        st['beacon'].set_transform(carla.Transform(carla.Location(b.x, b.y, b.z if on else b.z - 50.0), tf.rotation))

    def update(self):
        st, h = self.st, self._h
        t = GameTime.get_time()
        dt = 0.0 if st['t'] is None else max(0.0, t - st['t'])
        st['t'] = t
        ego = self._scn.ego_vehicles[0]
        etf = CarlaDataProvider.get_transform(ego)
        ea = self._ego_along(etf) if etf is not None else None
        v_e = ego.get_velocity().length()
        gap = (st['enter_along'] - ea - ego.bounding_box.extent.x) if ea is not None else None
        P = st['path']
        if h['state'] == 'parked':
            if gap is not None:
                eta = gap / v_e if v_e > 1.0 else 1e9
                h['source_info']['pace'] = [round(min(eta, 99.0), 1), round(st['t_enter'] + st['lead'], 1)]
                why = 'paced' if eta <= st['t_enter'] + st['lead'] else (
                    'fallback' if (v_e < 0.5 and 0.0 < gap < FALLBACK_M) else None)
                if why:
                    h.update(state='crossing', onset_frame=GameTime.get_frame(), onset_time=t)
                    h['source_info'].update(release=why, ego_speed_at_release_ms=round(v_e, 2),
                                            ego_gap_at_release_m=round(gap, 1))
                    write_hazard_log(h)
            if h['state'] == 'parked':
                d0 = P.pts[0]
                self.place(d0[1], d0[2] - 0.0, 90.0, t)
                return running()
        _, s, y, th, dirn, phase = P.at(st['d'])
        if h.get('contact'):   # it stops where it hit (or was hit): the driver brakes
            st['v'] = 0.0
            self.place(s, y, th, t)
            return running()
        # moving: the target speed by phase; from the forward turn until the load is in the ego's lane, re-paced
        load_y = _corner_y(s, y, th, FRONT_X, -0.5)
        if phase == 'reverse':
            want = V_REV
        elif not st['entered'] and gap is not None and gap > 0.0 and v_e > 1.0:
            d_left = max(0.0, st['d_enter'] - st['d'])
            want = max(CROSS_VMIN, min(CROSS_VMAX, d_left / max(0.4, gap / v_e - st['lead'])))
        else:
            want = st['v_cross'] if phase == 'cross' else V_TURN
        if phase == 'reverse' and st['d'] > P.d_rev - 0.6:
            want = 0.6   # slowing to change direction
        a = ACCEL if want > st['v'] else -2.0
        st['v'] = want if abs(want - st['v']) < abs(a) * dt else st['v'] + a * dt
        if not st['entered'] and load_y <= st['half'] + 0.05:
            st['entered'] = True
            st['v_cross'] = max(st['v'], 2.2)
            h.setdefault('source_info', {}).update(load_in_lane_time=round(t - h['onset_time'], 2),
                                                   ego_gap_at_entry_m=round(gap, 1) if gap is not None else None,
                                                   ego_speed_at_entry_ms=round(v_e, 2))
        st['d'] = min(P.L, st['d'] + st['v'] * dt)
        _, s, y, th, dirn, phase = P.at(st['d'])
        self.place(s, y, th, t)
        tail_y = max(_corner_y(s, y, th, REAR_X, w) for w in (-0.62, 0.62))
        if h['state'] == 'crossing' and phase == 'cross' and tail_y < -st['half'] - 0.6:
            h.update(state='clear', landing_frame=GameTime.get_frame())
            write_hazard_log(h)
        if st['d'] >= P.L and h['state'] != 'gone':
            h.update(state='gone')
            write_hazard_log(h)
        return running()


def _pavement(wp, side):
    """The width of the first sidewalk lane on that side (right +1 / left -1) beyond the carriageway, or 0. Leftwards
    the walk crosses the centre line, then goes on by the oncoming lanes' right (their left points back)."""
    o = wp
    if side > 0:
        step = lambda x: x.get_right_lane()
    else:
        for _ in range(6):
            nb = o.get_left_lane()
            if nb is None:
                return 0.0
            if nb.lane_id * wp.lane_id < 0:   # the oncoming side: from here outwards is its right
                o = nb
                if o.lane_type == carla.LaneType.Sidewalk:
                    return o.lane_width
                break
            o = nb
            if o.lane_type == carla.LaneType.Sidewalk:
                return o.lane_width
        step = lambda x: x.get_right_lane()
    for _ in range(6):
        o = step(o)
        if o is None:
            return 0.0
        if o.lane_type == carla.LaneType.Sidewalk:
            return o.lane_width
    return 0.0


def _edges(world, tf, s_list=(0.0,)):
    """(left kerb, left yard, right kerb, right yard) as lateral offsets from tf (right positive), by ground labels
    scanned out from the lane: the road ends at the first non-road label, the pavement at the first non-sidewalk one
    (carriageway() stops at the centre line where a dual carriageway's two sides are separate roads: the far yard's
    dressing stood in the oncoming lanes, forklift-0001 v1, 16 Dec). None where the scan finds no edge within 40 m."""
    f, r = tf.get_forward_vector(), tf.get_right_vector()
    out = []
    for side in (-1, 1):
        kerbs, yards = [], []
        for s in s_list:
            kerb = yard = None
            for k in range(2, 160):
                y = side * 0.25 * k
                p = carla.Location(tf.location.x + f.x * s + r.x * y, tf.location.y + f.y * s + r.y * y, tf.location.z + 15.0)
                g = world.ground_projection(p, 30.0)
                lab = str(g.label).split('.')[-1] if g is not None else 'None'
                if kerb is None:
                    if lab not in ('Roads', 'RoadLines'):
                        kerb = y
                        if lab != 'Sidewalks':
                            yard = y
                            break
                elif lab != 'Sidewalks':
                    yard = y
                    break
            kerbs.append(kerb)
            yards.append(yard)
        if None in kerbs or None in yards:
            return None
        pick = min if side > 0 else max   # the innermost over the samples
        out += [pick(kerbs), pick(yards)] if side < 0 else [pick(kerbs), pick(yards)]
    return tuple(out)


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    rtf = scn._route_at(along)
    wp = scn._map.get_waypoint(rtf.location)
    road_z = wp.transform.location.z
    frame = carla.Transform(carla.Location(rtf.location.x, rtf.location.y, road_z), rtf.rotation)
    aid = a.get('id', 'forklift')
    half = 0.5 * wp.lane_width
    e = _edges(scn._world, frame, (-3.0, 0.0, 3.0))
    if e is None:
        raise ValueError('forklift: no kerbs found either side at {:.0f} m'.format(along))
    left, y_far, right, y_foot = e
    pave_r, pave_l = y_foot - right, left - y_far
    y_end = y_far - END_OUT_M + REAR_X   # the drive axle there: its tail END_OUT_M beyond the far pavement
    path = Path(0.0, y_foot + START_IN_M, y_end - REAR_X * 0.0)
    # heights: the yards and pavements level with the kerb tops, dropped kerbs at the gates (over 0.6 m)
    zr = ground_z(scn._world, offset(frame, 0.0, y_foot + 1.0, 1.5), road_z + 0.15, probe=4.0)
    zl = ground_z(scn._world, offset(frame, path.s_cross, left - pave_l - 1.0, 1.5), road_z + 0.15, probe=4.0)

    def heights(y):
        if y >= right + 0.3:
            return zr
        if y >= right - 0.3:
            return road_z + (zr - road_z) * _smooth((y - (right - 0.3)) / 0.6)
        if y >= left + 0.3:
            return road_z
        if y >= left - 0.3:
            return road_z + (zl - road_z) * _smooth(((left + 0.3) - y) / 0.6)
        return zl
    # the footprints the forklift sweeps (both yards, the pavements): the map's trees, posts, bins there hidden
    s_lo, s_hi = min(p[1] for p in path.pts) - 2.6, max(p[1] for p in path.pts) + 2.6
    quad = lambda y0, y1: [offset(frame, s_lo, y0), offset(frame, s_hi, y0), offset(frame, s_hi, y1), offset(frame, s_lo, y1)]
    opened = [OpenGate(scn._world, [offset(frame, -12.0, right + 0.2), offset(frame, s_hi, right + 0.2),
                                         offset(frame, s_hi, y_foot + START_IN_M + 2.6), offset(frame, -12.0, y_foot + START_IN_M + 2.6)]),
              OpenGate(scn._world, quad(y_end - 2.6, left - 0.2))]
    clear_parked(scn, [(offset(frame, d, y), 4.5) for d in (-12.0, -6.0, 0.0, 6.0, 12.0) for y in (right, left)])
    props = []
    # the lorry parked on the verge before the gate (its rear 2.5 m before the gate's upstream post): the forklift's
    # screen
    lorry = None
    try:
        lorry = scn._spawn({'asset': m.get('lorry', LORRY), 'id': aid + '_lorry', 'hazard': False},
                           carla.Transform(offset(frame, -2.6 - 4.2, right + 1.55, zr - road_z + 0.05), carla.Rotation(yaw=frame.rotation.yaw)))
        props.append((aid + '_lorry', lorry))
    except (RuntimeError, ValueError):
        lorry = None
    # the yards' dressing: a skip, stacked pallets, crates, drums; in the right yard the loaded pallets the forklift
    # is fetching from, in front of its forks
    def dress(bp, sv, yv, yaw, tag, dz=0.0):
        z = zr if yv > 0 else zl
        try:
            x = scn._spawn({'asset': bp, 'id': '%s_%s' % (aid, tag), 'hazard': False},
                           carla.Transform(offset(frame, sv, yv, z - road_z + dz), carla.Rotation(yaw=frame.rotation.yaw + yaw)))
            props.append(('%s_%s' % (aid, tag), x))
        except (RuntimeError, ValueError):
            pass
    y_fl = y_foot + START_IN_M
    yd = y_fl + FRONT_X + 0.9                       # the pallets it fetches, beyond its forks
    for k, sv in enumerate((-0.7, 0.7)):
        dress('static.prop.pallet', sv, yd, 90.0, 'srcpal%d' % k)
        for j in range(2):
            dress('static.prop.crate', sv, yd, 90.0, 'srccrate%d_%d' % (k, j), dz=0.144 + 0.6 * j)
    dress('static.prop.container', 7.5, y_fl + 1.5, 90.0, 'skip_r')
    for j in range(4):
        dress('static.prop.pallet', -4.0, y_fl + 2.5, 0.0, 'palstack_r%d' % j, dz=0.144 * j)
    for k, (sv, yv) in enumerate(((5.0, y_foot + 1.2), (5.6, y_foot + 1.3), (5.3, y_foot + 1.8))):
        dress('static.prop.barrel', sv, yv, 0.0, 'drum%d' % k)
    yl = left - pave_l
    dress('static.prop.container', path.s_cross + 6.5, yl - 3.0, 90.0, 'skip_l')
    for j in range(3):
        dress('static.prop.pallet', path.s_cross - 4.5, yl - 2.0, 0.0, 'palstack_l%d' % j, dz=0.144 * j)
    for k in range(3):
        dress('static.prop.cardboardbox', path.s_cross - 5.5 + 0.7 * k, yl - 4.0, 15.0 * k, 'carton%d' % k)
    d0 = path.pts[0]
    fl = scn._spawn({'asset': FORKLIFT, 'id': aid + '_forklift', 'hazard': False},
                    carla.Transform(offset(frame, d0[1], d0[2], zr - road_z), carla.Rotation(yaw=frame.rotation.yaw + 90.0)))
    bc = scn._spawn({'asset': BEACON, 'id': aid + '_beacon', 'hazard': False}, carla.Transform(offset(frame, 0, 0, -50.0)))
    no_physics(fl, bc, *[x for _, x in props])
    try:
        bc.set_collisions(False)
    except (AttributeError, RuntimeError):
        pass
    props += [(aid + '_forklift', fl), (aid + '_beacon', bc)]
    sign_m = m.get('sign_m', 45.0)
    if sign_m:
        s_along = max(5.0, along - float(sign_m))
        stf = scn._route_at(s_along)
        swp = scn._map.get_waypoint(stf.location)
        _l, srt = carriageway(swp)
        sp = offset(stf, 0.0, srt + 0.9)
        sz = ground_z(scn._world, carla.Location(sp.x, sp.y, swp.transform.location.z + 1.5), swp.transform.location.z + 0.15, probe=4.0)
        clear_parked(scn, [(sp, 3.0)])
        sg = scn._spawn({'asset': SIGN, 'id': aid + '_sign', 'hazard': False}, carla.Transform(carla.Location(sp.x, sp.y, sz), stf.rotation))
        sg.set_simulate_physics(False)
        props.append((aid + '_sign', sg))
    scn._carriers += props
    # where the load enters the ego's lane (the pace) and where the forklift crosses (the expert's line)
    d_enter, s_enter = None, None
    for (d, s, y, th, dirn, ph) in path.pts:
        if dirn > 0 and _corner_y(s, y, th, FRONT_X, -0.5) <= half + 0.05:
            d_enter, s_enter = d, s + math.cos(math.radians(th)) * FRONT_X
            break
    t_enter = path.d_rev / V_REV + 1.5 + (d_enter - path.d_rev) / V_TURN
    s_near = min(p[1] for p in path.pts if p[5] != 'reverse') - 1.0
    proxy = BoxProxy(fl, *BOX)
    conflict = offset(frame, path.s_cross, 0.0)
    h = scn._hazard(dict(a, asset=FORKLIFT), proxy, conflict, offset(frame, d0[1], d0[2]), frame.get_forward_vector(),
                    offset(frame, path.s_cross, y_end), 'forklift', state='parked')
    h.update(pass_at=scn._route_at(along + s_near).location, enter_along=along + s_enter,
             also_ids=[fl.id],
             source_info={'pavement_r_m': round(pave_r, 2), 'pavement_l_m': round(pave_l, 2),
                          'carriageway_m': round(right - left, 2), 'path_m': round(path.L, 1),
                          'nominal_enter_s': round(t_enter, 1), 'cross_s_m': round(path.s_cross, 2),
                          'lorry': lorry.type_id if lorry is not None else None,
                          'map_objects_hidden': sum(len(o.ids) for o in opened), 'sign_m_before': sign_m,
                          # the film's hazard camera (along, LEFT, up from the crossing point): on the far pavement downstream, looking back at the gate
                          'camera': {'at': [14.0, -left + 1.0, 4.5], 'aim': [-3.0, -(right + 2.0), 1.2]}})
    st = {'t': None, 'frame': frame, 'path': path, 'heights': heights, 'forklift': fl, 'beacon': bc, 'd': 0.0, 'v': 0.0,
          'v_cross': 2.2, 'entered': False, 'half': half, 'd_enter': d_enter, 'enter_along': along + s_enter,
          't_enter': t_enter, 'lead': float(m.get('lead_s', 0.6))}
    pre, run = Manoeuvre(scn, h, st, name='ForkliftEarly'), Manoeuvre(scn, h, st)
    pre.place(d0[1], d0[2], 90.0, 0.0)
    scn._pre_trigger.append(pre)
    scn._extra += opened + [run]
    return proxy, h, None, conflict


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From the release until its tail is out of the ego's lane: stop short of where it crosses."""
    if h.get('state') != 'crossing':
        return None
    return stop_short(agent, route_points, h['pass_at'], STOP_MARGIN_M, target_speed, brake, reduced, 'forklift', h,
                      decel=COMFORT_DECEL)


def suitable(world, path, a, trig0, reject):
    """A straight street (at most two lanes each way, 15 m of carriageway), junction-free from 90 m before the
    gate to 30 m after it, pavements both sides, the ego in the kerb-side lane."""
    x0 = float((a.get('place') or {}).get('along_m', 120.0))
    i0, ic, i1 = int((trig0 + x0 - 90.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 30.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['forklift: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 6.0:
            reject['forklift: junction or bend'] += 1
            return False
    c = path[ic]
    rgt = c.get_right_lane()
    if rgt is not None and rgt.lane_type == carla.LaneType.Driving:
        reject['forklift: not the kerb-side lane'] += 1
        return False
    left, right = carriageway(c)
    if right - left > 15.0:
        reject['forklift: carriageway over 15 m'] += 1
        return False
    if not (_pavement(c, 1) and _pavement(c, -1)):
        reject['forklift: no pavement both sides'] += 1
        return False
    return True


def verify(world, path, a, trig0, reject):
    """Room for the yards: no building, wall or long fence (a short one is opened as the gate) over either yard footprint (the gate 8 m wide, 8 m deep beyond
    the pavements), the ground there level with the pavement within 0.6 m."""
    x0 = float((a.get('place') or {}).get('along_m', 120.0))
    wp = path[int((trig0 + x0) / 2.0)]
    tf = wp.transform
    f, r = tf.get_forward_vector(), tf.get_right_vector()
    at = lambda s, y: carla.Location(tf.location.x + f.x * s + r.x * y, tf.location.y + f.y * s + r.y * y, tf.location.z)
    e = _edges(world, tf, (-3.0, 0.0, 3.0))
    if e is None:
        reject['forklift: no kerb found by the ground labels'] += 1
        return False
    left, y_far, right, y_foot = e
    if right - left > 16.0 or y_foot - right > 6.0 or left - y_far > 6.0:
        reject['forklift: street over 16 m or pavements over 6 m'] += 1
        return False
    yards = [(y_foot, y_foot + 8.0), (y_far - 8.0, y_far)]
    for (ya, yb) in yards:
        zs = []
        for s in (-3.0, 0.0, 3.0, 6.0, 9.0):
            for y in (ya + 0.5, 0.5 * (ya + yb), yb - 0.5):
                p = at(s, y)
                g = world.ground_projection(carla.Location(p.x, p.y, p.z + 20.0), 40.0)
                if g is None:
                    reject['forklift: no ground for a yard'] += 1
                    return False
                lab = str(g.label).split('.')[-1]
                if lab in ('Buildings', 'Walls', 'Water', 'Bridge', 'RailTrack', 'GuardRail'):
                    reject['forklift: no room for a yard (%s)' % lab] += 1
                    return False
                if lab in ('Ground', 'Terrain', 'Sidewalks', 'Roads', 'RoadLines'):
                    zs.append(g.location.z)
        if len(zs) < 8 or max(zs) - min(zs) > 0.6 or abs(min(zs) - tf.location.z) > 0.8:
            reject['forklift: a yard is not level with the street'] += 1
            return False
        corners = [at(-4.0, ya), at(10.0, ya), at(10.0, yb), at(-4.0, yb)]
        for lab in (carla.CityObjectLabel.Buildings, carla.CityObjectLabel.Walls, carla.CityObjectLabel.Fences):
            try:
                boxes = world.get_level_bbs(lab)
            except RuntimeError:
                continue
            for bb in boxes:
                if abs(bb.location.z - tf.location.z) > 20.0:
                    continue
                if lab == carla.CityObjectLabel.Fences and 2.0 * max(bb.extent.x, bb.extent.y) <= FENCE_MAX_M:
                    continue   # opened as the yard's gate (OpenGate)
                if _inside(corners, bb.location, margin=min(bb.extent.x, bb.extent.y)):
                    reject['forklift: no room for a yard (a %s box)' % str(lab).split('.')[-1]] += 1
                    return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 120.0))) / 2.0)


BUILDERS = {'forklift': build}
EXPERT = {'forklift': expert}
SUITABLE = {'forklift': suitable}
SPOT = {'forklift': spot}
VERIFY = {'forklift': verify}
ONSET_WORDS = {'forklift': ('', 'forklift crossing with its load raised')}
