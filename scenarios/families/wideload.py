"""An oversize load coming the other way (pack CBConvoy: assets/sources/make_convoy.py).

On a road with one lane each way, an escort car (amber beacons flashing, an OVERSIZE LOAD sign on its roof) comes towards
the ego, then a truck (a tractor and a step-deck trailer) with a load wider than its lane: half of a prefab house (4.6 m)
or a motor cruiser (4.4 m beam), driving near the centre line, its load overhanging into the ego's lane. What the escort
announces and every driver's code asks (US states' pilot-car rules; France's convois exceptionnels: R. 433-1 ff. of the
Code de la route): move to the right edge and stop until it has passed. motion:

    type: wideload
    load        house (default) | boat
    speed_ms    the convoy's speed (default 7 m/s)
    escort_gap_m  the escort's lead on the truck's front (default 110 m)
    intrude_m   how far the load reaches past the centre line into the ego's lane
    yields      the convoy stops short of an ego standing in its way (default false since 3 Dec: the verdict is
                contact, and a convoy that stopped for a blocking ego hid it)
place.along_m: the truck's front at the start, metres after the trigger point (in the oncoming lane).

Everything moves from the start: the escort is a car (DriveLane along its lane); the truck is kinematic along the
oncoming lane's centre moved towards the centre line, tractor and trailer each turned to their axles' points on the path
(the trailer articulates), wheels turning (corner_scenario's Articulated), the load on the lower deck. The convoy stops
short of an ego standing in the load's way only with yields: true.

The expert (EXPERT['wideload']): once the load is 200 m off, it eases its route right within its lane (so that its left
side clears the overhang by 0.35 m), at most 6 m/s, stops once there, waits until the load is past, eases back and goes.
Scored by contact only: contact with the load, the trailer or the tractor is a hit; moving over onto the verge is not a
fault (Bench2Drive's outside-lanes penalty only touches its driving score, never the verdict).
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, hide, no_physics, running, ahead_of)

if RUNTIME:
    import numpy as np
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime

TRACTOR, TRAILER, WHEEL, DUAL = ('static.prop.haultractor', 'static.prop.stepdecktrailer', 'static.prop.haulwheel',
                                 'static.prop.haulwheeldual')
LOADS = {'house': ('static.prop.housemodule', 2.3, 12.5), 'boat': ('static.prop.boatoncradle', 2.22, 12.0)}  # half width, length
SIGN_ON, SIGN_OFF = 'static.prop.escortsignonxl', 'static.prop.escortsignoffxl'   # 1.8x
WHEELBASE = 5.5                  # tractor: front axle ahead of the rear tandem's middle (its pivot)
FIFTH = 0.25                     # the kingpin ahead of the tandem's middle
TRAILER_AXLES = -13.8            # the trailer's tandem middle behind the kingpin
LOAD_AT, DECK_Z = -9.45, 1.045   # the load's base centre on the lower deck (trailer frame)
TRACTOR_WHEELS = [{'pivot': [5.5, 1.02, 0.52], 'kind': 'wheel', 'radius': 0.52, 'bp': WHEEL},
                  {'pivot': [5.5, -1.02, 0.52], 'kind': 'wheel', 'radius': 0.52, 'bp': WHEEL}] + \
                 [{'pivot': [x, s * 0.93, 0.52], 'kind': 'wheel', 'radius': 0.52, 'bp': DUAL} for x in (0.65, -0.65) for s in (1, -1)]
TRAILER_WHEELS = [{'pivot': [x, s * 0.93, 0.52], 'kind': 'wheel', 'radius': 0.52, 'bp': DUAL} for x in (-13.2, -14.4) for s in (1, -1)]
TRACTOR_BOX = {'extent': [4.0, 1.4, 2.2], 'center': [2.6, 0.0, 2.2], 'stride_m': 1.0, 'amplitude_deg': 0.0}
TRAILER_BOX = {'extent': [8.45, 1.35, 0.8], 'center': [-7.6, 0.0, 0.85], 'stride_m': 1.0, 'amplitude_deg': 0.0}
FLASH_S = 0.4
STOP_DECEL = 3.0
SHIFT_AT_M, SHIFT_RAMP_M, SHIFT_SPEED, CLEAR_M, HOLD_AT_M = 200.0, 30.0, 6.0, 0.35, 50.0
EGO_HALF_W = 1.05


class Path(object):
    """The convoy's way: points 1 m apart along the oncoming lane (its own direction, towards the ego), moved `shift`
    m to its left (towards the centre line)."""

    def __init__(self, wp0, length, shift):
        self.pts = []
        wp = wp0
        for _ in range(int(length)):
            tf = wp.transform
            r = tf.get_right_vector()
            self.pts.append((tf.location.x - r.x * shift, tf.location.y - r.y * shift, tf.location.z))
            nxt = wp.next(1.0)
            if not nxt:
                break
            wp = nxt[0]

    def at(self, s):
        s = max(0.0, min(len(self.pts) - 1.001, s))
        i = int(s)
        f = s - i
        a, b = self.pts[i], self.pts[i + 1]
        return carla.Location(a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]))


def _yaw(a, b):
    return math.degrees(math.atan2(a.y - b.y, a.x - b.x))


class ConvoyDrive(AtomicBehavior):
    """The truck along its path at speed_ms (eased), with yields stopping short of an ego in the load's way; the escort's sign on
    its roof, its beacons flashing (On and Off props swapped every FLASH_S)."""

    def __init__(self, scn, h, path, s0, speed, tractor, trailer, load, load_len, escort_drive, escort, signs,
                 yields=False, name='ConvoyDrive'):
        super().__init__(name)
        self._scn, self._h, self._p, self._s, self._v_set = scn, h, path, s0, speed
        self._yields = yields   # stop short of an ego standing in the load's way (off by default since 3 Dec)
        self._tractor, self._trailer, self._load, self._len = tractor, trailer, load, load_len
        self._edrive, self._escort, self._signs = escort_drive, escort, signs
        self._v, self._t = speed, None
        self._shown = None
        self.place()

    def place(self):
        p = self._p
        front, rear = p.at(self._s), p.at(self._s - WHEELBASE)
        tyaw = _yaw(front, rear)
        self._tractor.set_transform(carla.Transform(rear, carla.Rotation(yaw=tyaw)))
        ty = math.radians(tyaw)
        king = carla.Location(rear.x + math.cos(ty) * FIFTH, rear.y + math.sin(ty) * FIFTH, rear.z)
        axles = p.at(self._s - WHEELBASE + FIFTH + TRAILER_AXLES)
        ryaw = _yaw(king, axles)
        ttf = carla.Transform(king, carla.Rotation(yaw=ryaw))
        self._trailer.set_transform(ttf)
        ltf = carla.Transform(ttf.transform(carla.Location(x=LOAD_AT, y=0.0, z=DECK_Z)), carla.Rotation(yaw=ryaw))
        self._load.set_transform(ltf)
        f = ltf.get_forward_vector()
        half = 0.5 * self._len
        self._h.update(load_front=carla.Location(ltf.location.x + f.x * half, ltf.location.y + f.y * half, ltf.location.z),
                       load_rear=carla.Location(ltf.location.x - f.x * half, ltf.location.y - f.y * half, ltf.location.z),
                       load_fwd=f, convoy_speed_ms=self._v)

    def _blocked_gap(self):
        """Metres from the load's front to an ego standing (under 1 m/s) in its sweep ahead of it, else None."""
        ego = self._scn.ego_vehicles[0]
        etf = CarlaDataProvider.get_transform(ego)
        if etf is None or ego.get_velocity().length() > 1.0:
            return None
        lf, f = self._h['load_front'], self._h['load_fwd']
        r = carla.Vector3D(-f.y, f.x, 0.0)   # the load's right... (f rotated +90: its left in CARLA's frame is -y)
        best = None
        for v in ego.bounding_box.get_world_vertices(etf):
            dx, dy = v.x - lf.x, v.y - lf.y
            along, lat = dx * f.x + dy * f.y, dx * r.x + dy * r.y
            if along > 0.0 and abs(lat) < self._h['load_half_w'] + 0.1:
                best = along if best is None else min(best, along)
        return best

    def update(self):
        t = GameTime.get_time()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        h = self._h
        if h.get('onset_frame') is None:
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='driving')
        gap = self._blocked_gap() if self._yields else None
        v_cmd = self._v_set
        if gap is not None:
            v_cmd = min(v_cmd, math.sqrt(max(0.0, 2.0 * STOP_DECEL * (gap - 4.0))))
        self._v = max(0.0, min(v_cmd, self._v + 1.0 * dt)) if v_cmd >= self._v else max(v_cmd, self._v - 6.0 * dt)
        self._s += self._v * dt
        self.place()
        self._edrive.update()
        etf = self._escort.get_transform()
        bb = self._escort.bounding_box
        stf = carla.Transform(etf.transform(carla.Location(x=bb.location.x - 0.2, y=0.0, z=bb.location.z + bb.extent.z + 0.02)),
                              carla.Rotation(pitch=etf.rotation.pitch, yaw=etf.rotation.yaw, roll=etf.rotation.roll))
        on = int(t / FLASH_S) % 2 == 0
        up, down = (self._signs[0], self._signs[1]) if on else (self._signs[1], self._signs[0])
        # both signs on the roof, the shown one 2 cm forward, the other 4 cm behind (a swap from hiding: H's audit, 4 Dec)
        fv = etf.get_forward_vector()
        up.set_transform(carla.Transform(stf.location + fv * 0.02, stf.rotation))
        down.set_transform(carla.Transform(stf.location - fv * 0.04, stf.rotation))
        return running()


def _lanes(cmap, loc):
    """(ego lane waypoint, oncoming lane waypoint beside it or None)."""
    wp = cmap.get_waypoint(loc)
    o = wp.get_left_lane() if wp is not None else None
    if o is None or o.lane_type != carla.LaneType.Driving or o.lane_id * wp.lane_id > 0:
        return wp, None
    return wp, o


def shift_for(intrude, ego_lane_w):
    """The ego's move right (m) that leaves CLEAR_M between its left side and the overhang."""
    return max(0.0, intrude + CLEAR_M + EGO_HALF_W - 0.5 * ego_lane_w)


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    load_bp, half_w, load_len = LOADS[m.get('load', 'house')]
    speed = float(m.get('speed_ms', 7.0))
    intrude = float(m.get('intrude_m', 1.4))
    ego_wp, opp = _lanes(scn._map, scn._route_at(along).location)
    if opp is None:
        raise ValueError('{}: no oncoming lane beside the ego at {:.0f} m'.format(a.get('id'), along))
    lat = intrude + 0.5 * opp.lane_width - half_w      # the truck's move towards the centre line
    up = opp.previous(30.0)
    start = up[0] if up else opp
    path = Path(start, along + 220.0, lat)
    s0 = (30.0 if up else 0.0)
    aid = a.get('id', 'wl')
    hidden = carla.Transform(ctx['loc'] + carla.Location(z=-cs.Articulated.HIDE_M), ctx['rot'])

    def spawn(bp, tag, hazard=False):
        x = scn._spawn({'asset': bp, 'id': '{}_{}'.format(aid, tag), 'hazard': hazard}, hidden)
        no_physics(x)
        return x

    tr_body = spawn(TRACTOR, 'tractor')
    tr_parts = [(spawn(w['bp'], 'tw%d' % i), w) for i, w in enumerate(TRACTOR_WHEELS)]
    tl_body = spawn(TRAILER, 'trailer')
    tl_parts = [(spawn(w['bp'], 'lw%d' % i), w) for i, w in enumerate(TRAILER_WHEELS)]
    load = spawn(load_bp, 'load')
    p0, p1 = path.at(s0 - WHEELBASE), path.at(s0)
    tractor = cs.Articulated(tr_body, tr_parts, TRACTOR_BOX, carla.Transform(p0, carla.Rotation(yaw=_yaw(p1, p0))))
    trailer = cs.Articulated(tl_body, tl_parts, TRAILER_BOX, carla.Transform(p0, carla.Rotation(yaw=_yaw(p1, p0))))
    # the escort: a car in the oncoming lane's centre, escort_gap_m ahead of the truck, its sign on the roof
    eg = float(m.get('escort_gap_m', 110.0))
    e_wp = start.next(s0 + eg)
    e_wp = e_wp[0] if e_wp else start
    escort = scn._spawn({'asset': m.get('escort', 'vehicle.nissan.patrol'), 'id': aid + '_escort', 'hazard': False},
                        carla.Transform(e_wp.transform.location + carla.Location(z=0.5), e_wp.transform.rotation))
    cs._lights(escort, 'Position', 'LowBeam')
    signs = (spawn(SIGN_ON, 'sign_on'), spawn(SIGN_OFF, 'sign_off'))   # (a scaled static.prop.mesh cannot be moved)
    scn._carriers += [(aid + '_tractor', tr_body), (aid + '_trailer', tl_body), (aid + '_load', load), (aid + '_escort', escort)]
    meet = ctx['loc']
    h = scn._hazard(dict(a, asset=load_bp), load, meet, meet, ctx['fwd'], meet, 'wideload', state='driving')
    h.update(drivable=False, load_half_w=half_w, load_len=load_len,   # contact (box overlap) is the verdict (3 Dec)
             also_ids=[load.id, tr_body.id, tl_body.id] + [x.id for x, _ in tr_parts + tl_parts],
             shift_m=round(shift_for(intrude, ego_wp.lane_width), 2),
             source_info={'load': m.get('load', 'house'), 'speed_ms': speed, 'intrude_m': intrude,
                          'truck_lateral_m': round(lat, 2), 'escort_gap_m': eg, 'escort': escort.type_id})
    drive = ConvoyDrive(scn, h, path, s0, speed, tractor, trailer, load, load_len,
                        cs.DriveLane(escort, speed, scn._map), escort, signs, yields=bool(m.get('yields', False)))
    scn._extra.append(drive)
    return load, h, None, meet


# ---- the expert
def _smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _shift_route(agent, metres, ramp_m, back=False):
    """Move the planner's route points from where the ego is: eased over ramp_m to `metres` right of the original route
    (back: from the current offset to the original route)."""
    p = getattr(agent, '_waypoint_planner', None)
    if p is None or not hasattr(p, 'route_points'):
        return False
    n = len(p.route_points)
    i0 = int(getattr(p, 'route_index', 0))
    ramp = max(1, int(ramp_m * p.points_per_meter))
    for idx in range(i0, n):
        f = _smooth((idx - i0) / float(ramp))
        r = p.route_waypoints[idx].transform.get_right_vector()
        base = p.original_route_points[idx]
        off = np.array([r.x, r.y, 0.0]) * metres
        p.route_points[idx] = base + off * ((1.0 - f) if back else f)
    return True


def expert(agent, h, route_points, target_speed, brake, reduced):
    lf = h.get('load_front')
    if lf is None:
        return target_speed, brake, reduced
    x = h.setdefault('_expert', {'phase': 'cruise', 'shift_at': None})
    tf = agent._vehicle.get_transform()
    front = agent._vehicle.bounding_box.extent.x
    to_front = ahead_of(tf, lf, front)
    past = ahead_of(tf, h['load_rear'], -front) < -1.0
    v = agent._vehicle.get_velocity().length()
    if x['phase'] == 'cruise' and to_front < SHIFT_AT_M:
        if _shift_route(agent, float(h.get('shift_m', 0.8)), SHIFT_RAMP_M):
            x.update(phase='shift', shift_at=tf.location)
            agent.corner_log.append((getattr(agent, 'step', -1), h.get('spec_id'), 'wideload shift', round(to_front, 1), h.get('shift_m')))
    if x['phase'] == 'shift':
        # over at the edge at SHIFT_SPEED, stopped only once the load is near: a stop held over 20 s ends the route
        # (Bench2Drive's blocked test, CORNER_BLOCKED_S), and the convoy needs a while to come
        moved = tf.location.distance(x['shift_at'])
        if to_front < HOLD_AT_M:
            x['phase'] = 'hold'
            agent.corner_log.append((getattr(agent, 'step', -1), h.get('spec_id'), 'wideload hold', round(to_front, 1), round(moved, 1)))
        elif SHIFT_SPEED < target_speed:
            target_speed = SHIFT_SPEED
            reduced = [SHIFT_SPEED, 'wideload', h.get('actor_id'), to_front]
    if x['phase'] == 'hold':
        if past:
            _shift_route(agent, float(h.get('shift_m', 0.8)), 25.0, back=True)
            x['phase'] = 'done'
            agent.corner_log.append((getattr(agent, 'step', -1), h.get('spec_id'), 'wideload passed', round(to_front, 1), None))
        else:
            target_speed = 0.0
            reduced = [0.0, 'wideload', h.get('actor_id'), to_front]
            if v > 0.3:
                brake = True
    return target_speed, brake, reduced


# ---- compile: one lane each way over the convoy's way, no junction, room to move right
def suitable(world, path, a, trig0, reject):
    m = a.get('motion') or {}
    x0 = float((a.get('place') or {}).get('along_m', 240.0))
    i0, i1 = max(0, int((trig0 - 10.0) / 2.0)), int((trig0 + x0 + 30.0) / 2.0)
    if i1 >= len(path):
        reject['wideload: past the stretch'] += 1
        return False
    y0 = path[i0].transform.rotation.yaw
    intrude = float(m.get('intrude_m', 1.4))
    for wp in path[i0:i1]:
        if wp.is_junction:
            reject['wideload: junction'] += 1
            return False
        if abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 15.0:
            reject['wideload: bend'] += 1
            return False
    for wp in path[i0:i1:4]:
        left, right = wp.get_left_lane(), wp.get_right_lane()
        if left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * wp.lane_id > 0:
            reject['wideload: no oncoming lane beside'] += 1
            return False
        if right is not None and right.lane_type == carla.LaneType.Driving and right.lane_id * wp.lane_id > 0:
            reject['wideload: a second lane the ego way'] += 1
            return False
        if wp.lane_width < 3.2 or left.lane_width < 3.2:
            reject['wideload: lane under 3.2 m'] += 1
            return False
        sh = shift_for(intrude, wp.lane_width)
        if sh > 0.5 * wp.lane_width - 0.3:   # its centre must stay in its lane (no outside-lanes infraction)
            reject['wideload: lane too narrow to clear the overhang'] += 1
            return False
        need = sh + EGO_HALF_W - 0.5 * wp.lane_width + 0.1    # beyond the lane's right edge
        if need > 0.0:
            room = right.lane_width if right is not None and right.lane_type in (
                carla.LaneType.Shoulder, carla.LaneType.Parking, carla.LaneType.Biking) else 0.0
            if room < need:
                reject['wideload: no room on the right'] += 1
                return False
    return True


def spot(a, trig0):
    return int((trig0 + 0.6 * float((a.get('place') or {}).get('along_m', 240.0))) / 2.0)


BUILDERS = {'wideload': build}
EXPERT = {'wideload': expert}
SUITABLE = {'wideload': suitable}
SPOT = {'wideload': spot}
BLOCKING = {'wideload'}
ONSET_WORDS = {'wideload': ('before the convoy', 'convoy coming')}
