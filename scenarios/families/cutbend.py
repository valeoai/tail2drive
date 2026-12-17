"""An oncoming truck cuts a blind bend (other road users' mistakes). On a two-lane road with one lane each way, the ego
takes a right-hand bend; a truck comes the other way and, turning left, cuts the inside of its bend: around the apex
its near side runs well over the centre line, into the ego's lane, then it swings back. The bend hides it until late.

The right response is a blind bend's: slow into it, and on seeing the truck in the lane stop short of the apex until it
is through. Contact with the truck is a hit. The expert stops short of where the truck leaves its lane from when it
comes round (within LOOK_M of the apex: state 'coming') until it is back in its lane past the ego's stop ('driving':
traffic again; 'armed' before, both of which the generic expert leaves to PDM-Lite). PDM-Lite alone (the blind run)
does not see it (BLIND_VEHICLE_HAZARDS), as a policy that keeps its lane in a bend.

The truck drives from the first frame, from far up its lane; until it is APPROACH_M from the apex it paces itself
(VMIN..VMAX) to reach the apex lead_s before an ego that keeps its speed, then drives on at the speed it has (physics
on, its velocity along a pure-pursuit path).

    type: cutbend
    truck      the truck's blueprint (default vehicle.carlacola.actors)
    intrude_m  how far its near side comes into the ego's lane at the apex (default 1.4)
    speed_ms   its speed when the ego waits (default 10)
    lead_s     its front reaches the apex this long before an ego that keeps its speed (default 0.3)
place: location kind bend (turn_side right, one_lane_each_way); along_m: the apex (patch_offset_m past the bend's start).
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, running, stop_short

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

UP_M, DOWN_M = 170.0, 70.0     # its path: from this far up its lane before the apex to this far past it
RAMP_M, HOLD_M = 14.0, 7.0     # the swing: over RAMP_M into the ego's lane, HOLD_M either side of the apex, back
APPROACH_M = 35.0              # paced until this far from the apex
VMIN, VMAX = 6.0, 20.0
ACCEL = 3.5                    # (2 m/s2 from a standstill left BLUE, crawling then fast, ahead of it: cutbend-0001 v2)
WAIT_M = 15.0                  # a waiting truck stands this far beyond where it comes round, out of sight
LOOK_M = 75.0                  # the expert reacts once the truck is this far (along its path) from the apex
STOP_BEFORE_M = RAMP_M + HOLD_M + 4.0
COMFORT_DECEL = 4.0


def _smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


class Truck(AtomicBehavior):
    """From the first frame: the truck drives its path (pace, then constant), publishing its state."""

    def __init__(self, scn, h, st, name='CutBendTruck'):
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

    def update(self):
        st, h = self.st, self._h
        t = GameTime.get_time()
        dt = 0.0 if st['t'] is None else max(0.0, t - st['t'])
        st['t'] = t
        ego = self._scn.ego_vehicles[0]
        etf = CarlaDataProvider.get_transform(ego)
        ea = self._ego_along(etf) if etf is not None else None
        rem = st['s_apex'] - st['s']                       # the truck's front to the apex, along its path
        if ea is not None and rem > APPROACH_M:
            v_e = ego.get_velocity().length()
            gap = st['apex_along'] - ea - ego.bounding_box.extent.x
            # still out of sight (beyond LOOK_M + 10 m): it may slow down or stand to wait for an ego that dawdles (SimLingo
            # and BLUE crawled to the bend and the truck, held at VMIN, was through before they came, cutbend-0001's
            # baselines, 16 Dec); once it is coming it keeps at least VMIN, so a waiting expert is never stalemated
            hidden = rem > LOOK_M + 5.0
            if v_e > 1.0 and gap > 0.0:
                want = rem / max(0.5, gap / v_e - st['lead'])
            else:
                want = 0.0 if hidden else st['v0']
            st['vset'] = max(0.0 if hidden else VMIN, min(VMAX, want))
            if hidden and st['vset'] < 4.0:   # an ego that dawdles: creep up to the waiting point, then stand there
                st['vset'] = 4.0 if rem > LOOK_M + WAIT_M else 0.0
            h['source_info']['pace'] = [round(gap / v_e, 1) if v_e > 1.0 else None, round(rem / max(st['v'], 0.1), 1)]
        a = ACCEL if st['vset'] > st['v'] else -3.0
        st['v'] = st['vset'] if abs(st['vset'] - st['v']) < abs(a) * dt else st['v'] + a * dt
        st['s'] += st['v'] * dt
        rem = st['s_apex'] - st['s']
        if h['state'] == 'armed' and rem <= LOOK_M:
            h.update(state='coming', onset_frame=GameTime.get_frame(), onset_time=t)
            h['source_info'].update(truck_speed_at_onset_ms=round(st['v'], 2),
                                    ego_gap_at_onset_m=round(st['apex_along'] - ea, 1) if ea is not None else None)
            write_hazard_log(h)
        if h['state'] == 'coming' and rem < -(STOP_BEFORE_M + st['length'] + 2.0):
            h.update(state='driving', landing_frame=GameTime.get_frame())   # its rear past the ego's stop: traffic again
            write_hazard_log(h)
        self._drive()
        return running()

    def _drive(self):
        st = self.st
        car = st['car']
        p = st['path']
        if st['s'] + st['ahead'] >= len(p) - 1:   # its path's end, behind the ego: it pulls up there
            car.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            car.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            car.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
            st['v'] = st['vset'] = 0.0
            return
        i = max(0, min(len(p) - 1, int(st['s'] + st['ahead'])))   # a point ahead of its centre (its front + 2 m)
        tgt = p[i]
        cur = car.get_transform()
        f = cur.get_forward_vector()
        ex, ey = tgt[0].x - cur.location.x, tgt[0].y - cur.location.y
        d = math.hypot(ex, ey) or 1.0
        hx, hy = ex / d, ey / d
        car.apply_control(carla.VehicleControl(hand_brake=False, brake=0.0, throttle=0.0))
        car.set_target_velocity(carla.Vector3D(hx * st['v'], hy * st['v'], car.get_velocity().z))
        want = math.degrees(math.atan2(hy, hx))
        err = (want - cur.rotation.yaw + 180.0) % 360.0 - 180.0
        car.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-45.0, min(45.0, 3.0 * err))))
        h = self._h
        h['source_info']['max_intrusion_m'] = max(h['source_info'].get('max_intrusion_m', -9.0), round(self._intrusion(cur), 2))

    def _intrusion(self, tf):
        """How far the truck's near side is into the ego's lane (m; negative: short of the centre line)."""
        st = self.st
        k = min(range(len(st['centre'])), key=lambda j: st['centre'][j][0].distance(tf.location))
        c, r = st['centre'][k]
        off = -((tf.location.x - c.x) * r.x + (tf.location.y - c.y) * r.y)   # towards its left (the ego's lane)
        return off + st['half_w'] - st['lane_half']


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    opp = wp.get_left_lane()
    if opp is None or opp.lane_type != carla.LaneType.Driving or opp.lane_id * wp.lane_id > 0:
        raise ValueError('cutbend: no oncoming lane beside the ego at the apex')
    # its lane's centre, from UP_M before the apex (in its direction: ahead of the ego) to DOWN_M past it, 1 m steps
    up, cur = [], opp
    for _ in range(int(UP_M)):
        nxt = cur.previous(1.0)
        if not nxt:
            break
        cur = nxt[0]
        up.append(cur)
    lane = list(reversed(up)) + [opp]
    cur = opp
    for _ in range(int(DOWN_M)):
        nxt = cur.next(1.0)
        if not nxt:
            break
        cur = nxt[0]
        lane.append(cur)
    i_apex = len(up)
    bp = m.get('truck', 'vehicle.carlacola.actors')
    lane_half = 0.5 * opp.lane_width
    intr = float(m.get('intrude_m', 1.4))
    centre = [(w.transform.location, w.transform.get_right_vector()) for w in lane]
    w0 = lane[0].transform
    stf = carla.Transform(w0.location + carla.Location(z=0.4), carla.Rotation(yaw=w0.rotation.yaw))
    aid = a.get('id', 'cutbend')
    truck = scn._spawn({'asset': bp, 'id': aid + '_truck', 'hazard': False}, stf)
    scn._carriers.append((aid + '_truck', truck))
    ext = truck.bounding_box.extent
    half_w = ext.y
    shift_max = intr + lane_half - half_w
    # the shift towards its left (the ego's lane), so its near side is intrude_m over the centre line at the apex
    path = []
    for j, w in enumerate(lane):
        s = j - i_apex
        u = _smooth((s + HOLD_M + RAMP_M) / RAMP_M) * (1.0 - _smooth((s - HOLD_M) / RAMP_M))
        loc, r = w.transform.location, w.transform.get_right_vector()
        sh = shift_max * u
        path.append((carla.Location(loc.x - r.x * sh, loc.y - r.y * sh, loc.z), w.transform.rotation.yaw))
    apex = tf.location
    stop_at = scn._route_at(along - STOP_BEFORE_M).location
    h = scn._hazard(dict(a, asset=bp), truck, apex, stf.location, tf.get_forward_vector(), apex, 'cutbend', state='armed')
    h.update(stop_at=stop_at, apex_along=along,
             source_info={'truck': bp, 'intrude_m': intr, 'shift_m': round(shift_max, 2), 'truck_half_width_m': round(half_w, 2),
                          'lane_width_m': round(opp.lane_width, 2), 'path_m': len(path), 'apex_on_path_m': i_apex,
                          # the film's hazard camera: over the road ahead of the apex, looking back down the ego's lane (beside the road it stood in a fir)
                          'camera': {'at': [16.0, 0.6, 6.5], 'aim': [-6.0, -0.3, 1.0]}})
    st = {'t': None, 'car': truck, 'path': path, 'centre': centre, 's': 0.0, 's_apex': float(i_apex) - ext.x,
          'v': float(m.get('speed_ms', 10.0)), 'vset': float(m.get('speed_ms', 10.0)), 'v0': float(m.get('speed_ms', 10.0)),
          'lead': float(m.get('lead_s', 0.3)), 'apex_along': along, 'length': 2.0 * ext.x, 'ahead': ext.x + 2.0,
          'half_w': half_w, 'lane_half': lane_half}
    # (s: the truck's centre along its path; s_apex: where its front reaches the apex)
    pre, run = Truck(scn, h, st, name='CutBendTruckEarly'), Truck(scn, h, st)
    scn._pre_trigger.append(pre)
    scn._extra.append(run)
    return truck, h, None, apex


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From when it comes round until it is through: stop short of where it leaves its lane."""
    if h.get('state') != 'coming':
        return None
    return stop_short(agent, route_points, h['stop_at'], 2.0, target_speed, brake, reduced, 'truck cutting the bend', h,
                      decel=COMFORT_DECEL)


BUILDERS = {'cutbend': build}
EXPERT = {'cutbend': expert}
ONSET_WORDS = {'cutbend': ('', 'truck cutting the bend')}
