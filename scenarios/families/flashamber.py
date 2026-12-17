"""Traffic lights out of service, every head flashing amber (signals, closures and damaged roads): at night or after a
fault, a signalised junction's lights all blink amber, which means "no signal: the signs rule". On the ego's approach,
at the stop line, the give-way sign B1 (pack CBGiveWay: assets/sources/make_giveway.py) that the lights normally
override: the crossing road has priority. A car comes along the crossing road and, having priority, drives straight
across without slowing; it reaches the ego's path when an ego that does not give way would.

The right response is to give way: slow, let it cross, then go. Contact with it is a hit (a vehicle). The expert holds
short of the junction from the car's start until it is across; it reads the flashing heads as no light (corner_expert:
the lights of a 'flashamber' hazard), as PDM-Lite would otherwise stop at every amber phase. PDM-Lite alone (the blind
run) does not see the car (BLIND_VEHICLE_HAZARDS), as a policy that reads amber as "go on" and the crossing road as
waiting at its own red.

    type: flashamber
    car        the crossing car's blueprint (default vehicle.tesla.model3)
    from       the side it comes from: left (default) or right
    speed_ms   its speed at the start (default 12), paced on the way (7..20 m/s)
    lead_s     its arrival at the ego's path before an ego that drives on (default 0.4)
    blink_s    the amber's half period (default 0.5: on 0.5 s, off 0.5 s)
place: {at: junction} (location kind junction, signalized: true, cross_straight).
"""
from families._common import RUNTIME, AtomicBehavior, carla, carriageway, clear_parked, ground_z, offset, running, stop_short

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

SIGN = 'static.prop.givewaysign'
APPROACH_M = 55.0
STOP_MARGIN_M = 3.0
COMFORT_DECEL = 4.0
ACCEL = 4.0
REPACE_M = 14.0
HIDDEN_M = 35.0
EGO_FAST = 15.0
VMIN, VMAX = 7.0, 20.0


class Blink(AtomicBehavior):
    """From the first frame: every head of the junction amber, then dark, blink_s each (by the clock, so the early and
    the late copies agree). Each phase made very long first, so the group's own cycle never moves a head on."""

    def __init__(self, lights, st, name='FlashAmber'):
        super().__init__(name)
        self._lights, self.st = lights, st

    def update(self):
        if not self.st.get('timed'):
            for tl in self._lights:
                try:
                    tl.set_green_time(9999.0)
                    tl.set_red_time(9999.0)
                    tl.set_yellow_time(9999.0)
                except RuntimeError:
                    pass
            self.st['timed'] = True
        on = int(GameTime.get_time() / self.st['blink']) % 2 == 0
        want = carla.TrafficLightState.Yellow if on else carla.TrafficLightState.Off
        for tl in self._lights:
            if tl.state != want:
                tl.set_state(want)
        return running()


class CrossCar(AtomicBehavior):
    """From the first frame: the car waits up its road, out of sight (standing); released by the pace, it accelerates
    to speed_ms along its path across the junction and on (physics on, its velocity along its path)."""

    def __init__(self, scn, h, st, name='FlashAmberCar'):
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
        if not st['go']:
            ego = self._scn.ego_vehicles[0]
            etf = CarlaDataProvider.get_transform(ego)
            ea = self._ego_along(etf) if etf is not None else None
            if ea is not None:
                v = ego.get_velocity().length()
                gap = h['conflict_along'] - ea - ego.bounding_box.extent.x
                # (an ego still speeding up: assume it reaches EGO_FAST, the car slows down on the way if it does not)
                eta = gap / max(v, EGO_FAST) if v > 1.0 else 1e9
                d = st['s_conf'] - st['s']
                t_acc = st['v'] / ACCEL
                d_acc = 0.5 * ACCEL * t_acc * t_acc
                t_car = (d - d_acc) / st['v'] + t_acc if d > d_acc else (2.0 * d / ACCEL) ** 0.5
                h['source_info']['pace'] = [round(min(eta, 99.0), 1), round(t_car - st['lead'], 1)]
                if eta <= t_car - st['lead'] or (0.0 < gap < 12.0 and v < 1.0):
                    st['go'] = True
                    h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='crossing')
                    h['source_info'].update(ego_speed_ms=round(v, 2), ego_gap_m=round(gap, 1))
                    write_hazard_log(h)
            st['car'].apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
            return running()
        # paced on the way too (an ego still speeding up came sooner than its speed at the start said, and the car
        # came behind it: flashamber-0001's first blind run): until it is REPACE_M from the ego's path, its speed is
        # the one that brings it there lead_s before an ego that keeps its speed, within VMIN..VMAX
        rem = st['s_conf'] - st['s']
        if rem > REPACE_M:
            ego = self._scn.ego_vehicles[0]
            etf = CarlaDataProvider.get_transform(ego)
            ea = self._ego_along(etf) if etf is not None else None
            if ea is not None:
                v = ego.get_velocity().length()
                gap = h['conflict_along'] - ea - ego.bounding_box.extent.x
                if v > 1.0 and gap > 0.0:
                    # far up its road (out of sight) it may slow to a stop for an ego that dawdles; nearer, VMIN at least
                    vmin = 0.0 if rem > HIDDEN_M else VMIN
                    st['vset'] = max(vmin, min(VMAX, rem / max(0.5, gap / v - st['lead'])))
                    if vmin == 0.0 and st['vset'] < 3.0:
                        st['vset'] = 0.0
        a = ACCEL if st['vset'] > st['vcur'] else -4.0
        st['vcur'] = st['vset'] if abs(st['vset'] - st['vcur']) < abs(a) * dt else st['vcur'] + a * dt
        st['s'] += st['vcur'] * dt
        if st['s'] > st['s_conf'] + st['clear_m'] and h.get('state') == 'crossing':
            h['state'] = 'driving'   # across, its rear past the ego's path: traffic again
            write_hazard_log(h)
        self._drive()
        return running()

    def _drive(self):
        st = self.st
        car = st['car']
        if st['s'] >= len(st['path']) - 2:
            car.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            car.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
            return
        i = min(len(st['path']) - 1, int(st['s']))
        tf = st['path'][i].transform
        cur = car.get_transform()
        f = cur.get_forward_vector()
        ex, ey = tf.location.x - cur.location.x, tf.location.y - cur.location.y
        car.apply_control(carla.VehicleControl(hand_brake=False, brake=0.0, throttle=0.0))
        car.set_target_velocity(carla.Vector3D(f.x * st['vcur'] + 1.2 * ex, f.y * st['vcur'] + 1.2 * ey, car.get_velocity().z))
        err = (tf.rotation.yaw - cur.rotation.yaw + 180) % 360.0 - 180.0
        car.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-40.0, min(40.0, 2.5 * err))))


def _approach(scn, j, entry_along, side):
    """The straight connector across the junction from the ego's left (side 'left') or right: (entry, exit) or None."""
    ego_yaw = scn._route_at(entry_along).rotation.yaw
    want = 90.0 if side == 'left' else -90.0   # its heading relative to the ego's: to the ego's right = from the left
    best = None
    for en, ex in j.get_waypoints(carla.LaneType.Driving):
        rel = (en.transform.rotation.yaw - ego_yaw + 180) % 360 - 180
        turn = (ex.transform.rotation.yaw - en.transform.rotation.yaw + 180) % 360 - 180
        if abs(rel - want) <= 30.0 and abs(turn) <= 25.0:
            # the lane nearest the ego's approach first (from the left: its rightmost lane, crossing the ego's path first)
            if best is None or abs(turn) < best[0]:
                best = (abs(turn), en, ex)
    return (best[1], best[2]) if best else None


def build(scn, cs, a, m, ctx):
    j, entry, center, lights = scn._junction()
    if not lights:
        raise ValueError('flashamber: junction {} has no traffic lights'.format(j.id))
    side = m.get('from', 'left')
    pick = _approach(scn, j, entry, side) or _approach(scn, j, entry, 'right' if side == 'left' else 'left')
    if pick is None:
        raise ValueError('flashamber: no straight crossing approach at junction {}'.format(j.id))
    en, ex = pick
    back, cur = [], en
    for _ in range(int(APPROACH_M)):
        p = cur.previous(1.0)
        if not p or p[0].is_junction:
            break
        cur = p[0]
        back.append(cur)
    path = list(reversed(back)) + [en]
    cur = en
    while len(path) < len(back) + 200:
        n = cur.next(1.0)
        if not n:
            break
        cur = min(n, key=lambda w: abs((w.transform.rotation.yaw - cur.transform.rotation.yaw + 180) % 360 - 180))
        path.append(cur)
        if not cur.is_junction and cur.transform.location.distance(ex.transform.location) > 50.0:
            break
    tr = scn._route_track() or []
    best = None
    for i, w in enumerate(path):
        for d, rtf in tr:
            if abs(d - entry) > 30.0:
                continue
            dist = w.transform.location.distance(rtf.location)
            if best is None or dist < best[0]:
                best = (dist, i, d)
    _, i_conf, d_conf = best
    aid = a.get('id', 'flashamber')
    bp = m.get('car', 'vehicle.tesla.model3')
    stf = path[0].transform
    car = scn._spawn({'asset': bp, 'id': aid + '_car', 'hazard': False},
                     carla.Transform(stf.location + carla.Location(z=0.3), stf.rotation))
    scn._carriers.append((aid + '_car', car))
    ext = car.bounding_box.extent
    # the give-way sign: at the ego's stop line, on its right verge
    rtf = scn._route_at(max(1.0, entry - 2.5))
    wp = scn._map.get_waypoint(rtf.location)
    left, right = carriageway(wp)
    sp = offset(rtf, 0.0, right + 1.0)
    sz = ground_z(scn._world, carla.Location(sp.x, sp.y, wp.transform.location.z + 1.5), wp.transform.location.z + 0.15, probe=4.0)
    clear_parked(scn, [(sp, 3.0)])
    sign = scn._spawn({'asset': m.get('sign', SIGN), 'id': aid + '_sign', 'hazard': False},
                      carla.Transform(carla.Location(sp.x, sp.y, sz), rtf.rotation))
    sign.set_simulate_physics(False)
    scn._carriers.append((aid + '_sign', sign))
    conflict = path[i_conf].transform.location
    stop_at = scn._route_at(entry - 0.5).location
    h = scn._hazard(dict(a, asset=bp), car, conflict, stf.location, rtf.get_forward_vector(), conflict, 'flashamber', state='armed')
    h.update(conflict_along=d_conf, stop_at=stop_at, flashing_ids=[tl.id for tl in lights],
             source_info={'car': bp, 'from': side, 'junction': j.id, 'n_lights': len(lights), 'car_path_m': len(path),
                          'car_to_conflict_m': i_conf, 'sign_at_entry_m': 2.5,
                          'camera': {'at': [-14.0, -5.5, 6.0], 'aim': [6.0, 3.0, 1.0]}})
    st = {'t': None, 'car': car, 'path': path, 's': 0.0, 's_conf': float(i_conf) - ext.x, 'v': float(m.get('speed_ms', 12.0)),
          'vcur': 0.0, 'vset': float(m.get('speed_ms', 12.0)), 'lead': float(m.get('lead_s', 0.4)), 'go': False, 'clear_m': 2.0 * ext.x + 4.0}
    bst = {'blink': float(m.get('blink_s', 0.5))}
    scn._pre_trigger.append(Blink(lights, bst, name='FlashAmberEarly'))
    scn._extra.append(Blink(lights, bst))
    scn._pre_trigger.append(CrossCar(scn, h, st, name='FlashAmberCarEarly'))
    scn._extra.append(CrossCar(scn, h, st))
    return car, h, None, conflict


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Give way: from the car's start until it is across, hold short of the junction."""
    if h.get('state') != 'crossing':
        return None
    return stop_short(agent, route_points, h['stop_at'], STOP_MARGIN_M, target_speed, brake, reduced,
                      'lights flashing amber: give way', h, decel=COMFORT_DECEL)


def suitable(world, path, a, trig0, reject):
    """A traffic light on the ego's approach to the junction."""
    entry = next((w for w in path if w.is_junction), None)
    if entry is None:
        reject['flashamber: no junction'] += 1
        return False
    pts = [w.transform.location for w in path[:path.index(entry) + 1]]
    for tl in world.get_actors().filter('traffic.traffic_light'):
        for sw in tl.get_stop_waypoints():
            if min(p.distance(sw.transform.location) for p in pts) < 6.0:
                return True
    reject['flashamber: no light on the approach'] += 1
    return False


BUILDERS = {'flashamber': build}
EXPERT = {'flashamber': expert}
SUITABLE = {'flashamber': suitable}
ONSET_WORDS = {'flashamber': ('', 'lights flashing amber: the crossing car has priority')}
