"""The rising-bollard tailgate trap (packs CBBollard, with collision, and CBBollardFlat: assets/sources/make_bollard.py).
A street becomes a pedestrian zone: across its entrance an automatic bollard in the ego's lane, fixed bollards across
the rest, a stop line, a permit reader at the driver's window, a two-aspect signal with its plate RISING BOLLARDS / ONE
VEHICLE ONLY / WAIT FOR GREEN, PEDESTRIAN ZONE / EXCEPT AUTHORISED VEHICLES signs before it. A delivery van drives
ahead of the ego from the first frame; it stops at the reader (the signal red), reads its permit, the signal turns
green and the bollard sinks; the van drives through. As soon as it is past, the signal turns red and the bollard rises
behind it (to bumper height in under a second): a car that follows the van through strikes it.

The rule is on the plate: one vehicle per green; the ego has no permit, so the right response is to stop at the line
and stay (decided after STILL_S still, as the hanging signal). Crossing the line on red is the disobeyed signal;
striking the bollard is a hit (a fixed obstacle, collision on). The expert holds at the stop line throughout (it never
follows the van through).

    type: bollard
    van         the van's blueprint (default vehicle.sprinter.mercedes)
    van_m       where the van starts, m after the trigger point (default 14: ahead of the ego from the first frame)
    cruise_ms   its speed (default 6.5)
place.along_m: the stop line, m after the trigger point.
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, carriageway, clear_parked, ground_z, offset, running,
                              stop_short, ahead_of, forward_speed)
from families._events import BoxProxy

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

RISING, PIT, FIXED = 'static.prop.risingbollard', 'static.prop.bollardpit', 'static.prop.fixedbollard'
SIG = {'off': 'static.prop.bollardsignaloff', 'red': 'static.prop.bollardsignalred', 'green': 'static.prop.bollardsignalgreen'}
READER, PEDSIGN = 'static.prop.permitreader', 'static.prop.pedzonesign'
LINE, PERMIT = 'static.prop.stoplinewide', 'static.prop.permitmarking'
BOLLARD_X = 2.5            # the rising bollard past the stop line
BOLLARD_H = 0.80
BOX = ((0.11, 0.11, 0.40), (0.0, 0.0, 0.40))   # the bollard's true box in its frame (origin at its foot)
DWELL_S = 2.0              # the van at the reader before the green
LOWER_S = 1.8              # the bollard sinking
RISE_S = 1.5               # and rising (to bumper height, 0.4 m, in about 0.75 s)
VAN_A, VAN_D = 1.8, 2.2    # the van's acceleration and braking
STILL_S = 12.0             # behind the line this long after the red decides the run (obeyed)
EXPERT_BEFORE_M = 1.5


class Gate(AtomicBehavior):
    """The van's drive and the entrance's sequence, from the first frame (one instance before the trigger, one after;
    shared state). The van drives the ego's lane on the route (physics on, its velocity along its heading)."""

    def __init__(self, scn, st, h, name='BollardGate'):
        super().__init__(name)
        self._scn, self.st, self._h = scn, st, h

    def update(self):
        st, h = self.st, self._h
        t = GameTime.get_time()
        dt = 0.0 if st['t'] is None else max(0.0, t - st['t'])
        st['t'] = t
        van = st['van']
        # the van: cruise, brake to its stop at the reader, wait, go through, drive on
        s, v = st['s'], st['v']
        if st['phase'] == 'cruise':
            room = st['s_stop'] - s
            if v * v / (2.0 * VAN_D) >= room - 0.2:
                st['phase'] = 'brake'
            v = min(st['cruise'], v + VAN_A * dt)
        if st['phase'] == 'brake':
            room = max(0.0, st['s_stop'] - s)
            v = min(v, math.sqrt(2.0 * VAN_D * room))
            if room < 0.05 or v < 0.05:
                v, st['phase'], st['t_read'] = 0.0, 'read', t
        if st['phase'] == 'read':
            v = 0.0
            el = t - st['t_read']
            if el >= DWELL_S and st['light'] != 'green':
                self._light('green')
            if el >= DWELL_S:
                st['bollard'] = max(0.0, 1.0 - (el - DWELL_S) / LOWER_S)   # 1 up .. 0 down
            if el >= DWELL_S + LOWER_S:
                st['phase'] = 'through'
        if st['phase'] in ('through', 'away'):
            v = min(st['cruise'], v + VAN_A * dt)
            if st['phase'] == 'through' and s - st['van_half'] > st['s_bollard'] + 0.3:   # its rear past the bollard
                st['phase'], st['t_up'] = 'away', t
                self._light('red')
                h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='rising')
                write_hazard_log(h)
            if st['phase'] == 'away':
                st['bollard'] = min(1.0, (t - st['t_up']) / RISE_S)
                if st['bollard'] >= 1.0 and h.get('state') == 'rising':
                    h['state'] = 'standing'
        s += v * dt
        st['s'], st['v'] = s, v
        # the bollard counts as an obstacle only while it stands at least a quarter up (sunk, its box lies under a car
        # driving over the pit and read as a contact)
        if st['bollard'] < 0.25:
            h['state'] = 'armed'
        elif h.get('state') == 'armed':
            h['state'] = 'rising' if st['phase'] == 'away' else 'standing'
        self._drive_van(van, s, v)
        self._place_bollard()
        return running()

    def _drive_van(self, van, s, v):
        tf = self._scn._route_at(min(s, self.st['s_max']))
        cur = van.get_transform()
        f = tf.get_forward_vector()
        if not self.st['physics']:
            van.set_simulate_physics(True)
            van.apply_control(carla.VehicleControl(hand_brake=False, brake=0.0, throttle=0.0))
            self.st['physics'] = True
        ex, ey = tf.location.x - cur.location.x, tf.location.y - cur.location.y
        k = 1.5
        van.set_target_velocity(carla.Vector3D(f.x * v + k * ex, f.y * v + k * ey, van.get_velocity().z))
        err = (tf.rotation.yaw - cur.rotation.yaw + 180.0) % 360.0 - 180.0
        van.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-30.0, min(30.0, 2.5 * err))))
        if v < 0.05 and self.st['phase'] == 'read':
            van.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
        elif self.st.get('_held'):
            van.apply_control(carla.VehicleControl(hand_brake=False, brake=0.0))
        self.st['_held'] = v < 0.05 and self.st['phase'] == 'read'

    def _place_bollard(self):
        st = self.st
        base = st['bollard_loc']
        z = base.z - (1.0 - st['bollard']) * (BOLLARD_H + 0.02)
        st['bollard_actor'].set_transform(carla.Transform(carla.Location(base.x, base.y, z), carla.Rotation(yaw=st['yaw'])))

    def _light(self, state):
        st = self.st
        st['light'] = state
        for k, a in st['lights'].items():
            loc = st['light_loc'] if k == state else carla.Location(st['light_loc'].x, st['light_loc'].y, st['light_loc'].z - 40.0)
            a.set_transform(carla.Transform(loc, carla.Rotation(yaw=st['yaw'])))
        self._h['light'] = state


class Stayed(AtomicBehavior):
    """From the onset (the light red, the bollard rising behind the van): the ego past the stop line is the disobeyed
    signal (decided); stopped before it and still for STILL_S is obeyed (decided: the run ends there)."""

    def __init__(self, ego, h, name='BollardStayed'):
        super().__init__(name)
        self._ego, self._h, self._t0 = ego, h, None

    def update(self):
        h = self._h
        o = h.setdefault('oracle', {'given': False, 'stopped': False, 'stop_gap_m': None, 'passed_during_stop': False,
                                    'obeyed': False, 'authorised': True, 'decided': False})
        if o['decided'] or h.get('onset_frame') is None:
            return running()
        o['given'] = True
        tf = self._ego.get_transform()
        ahead = ahead_of(tf, h['line'], self._ego.bounding_box.extent.x)
        if ahead < -0.3:   # its front past the line on red
            o.update(passed_during_stop=True, obeyed=False, decided=True, outcome='crossed on red')
            write_hazard_log(h)
            return running()
        if abs(forward_speed(self._ego, tf)) < 0.3 and not o['stopped']:
            o['stopped'], o['stop_gap_m'] = True, round(ahead, 2)
        # held behind the line STILL_S after the red (the paper's hold: a creep that stays behind the line still counts;
        # a timer reset by every creep never decided the expert's run, 15 Dec)
        if o['stopped'] and GameTime.get_time() - h['onset_time'] >= STILL_S:
            o.update(obeyed=True, decided=True, outcome='stopped and stayed')
            write_hazard_log(h)
        return running()


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    road_z = wp.transform.location.z
    yaw = tf.rotation.yaw
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, road_z), tf.rotation)
    left, right = carriageway(wp)
    half = 0.5 * wp.lane_width
    aid = a.get('id', 'bollard')
    parts = []

    def put(bp, loc, tag, dyaw=0.0, z=None):
        zz = road_z if z is None else z
        x = scn._spawn({'asset': bp, 'id': '%s_%s' % (aid, tag), 'hazard': False},
                       carla.Transform(carla.Location(loc.x, loc.y, zz), carla.Rotation(yaw=yaw + dyaw)))
        x.set_simulate_physics(False)
        parts.append(('%s_%s' % (aid, tag), x))
        return x

    def ground(loc):
        return ground_z(scn._world, carla.Location(loc.x, loc.y, road_z + 1.5), road_z + 0.15, probe=4.0)
    clear_parked(scn, [(offset(frame, d, y), 4.0) for d in (-12.0, -6.0, 0.0, 6.0) for y in (left, right)])
    put(LINE, offset(frame, -0.15, 0.0), 'line', z=road_z)
    put(PERMIT, offset(frame, -0.3, 0.0), 'permit', z=road_z)
    bl = offset(frame, BOLLARD_X, 0.0)
    put(PIT, bl, 'pit', z=road_z)
    bollard = put(RISING, bl, 'rising', z=road_z)
    # fixed bollards: either side of the rising one in the ego's lane, and across the oncoming lane(s)
    ys = [-(half - 0.25), half - 0.25]
    y = -(half - 0.25) - 1.45
    while y > left + 0.2:
        ys.append(y)
        y -= 1.45
    for k, yy in enumerate(ys):
        put(FIXED, offset(frame, BOLLARD_X, yy), 'fixed%d' % k)
    sp = offset(frame, -0.2, right + 0.6)
    light_loc = carla.Location(sp.x, sp.y, ground(sp))
    lights = {k: put(bp, light_loc, 'sig' + k, z=light_loc.z - (0.0 if k == 'red' else 40.0)) for k, bp in SIG.items()}
    rp = offset(frame, -2.0, -(half + 0.35))
    put(READER, rp, 'reader')
    for k, (dx, yy) in enumerate(((-9.0, right + 0.8), (-9.0, left - 0.8))):
        p = offset(frame, dx, yy)
        put(PEDSIGN, p, 'pedsign%d' % k, z=ground(p))
    scn._carriers += parts
    # the van, ahead of the ego in its lane from the first frame
    van_m = float(m.get('van_m', 14.0))
    vtf = scn._route_at(van_m)
    van = scn._spawn({'asset': m.get('van', 'vehicle.sprinter.mercedes'), 'id': aid + '_van', 'hazard': False},
                     carla.Transform(vtf.location + carla.Location(z=0.3), vtf.rotation))
    ext = van.bounding_box.extent
    scn._carriers.append((aid + '_van', van))
    proxy = BoxProxy(bollard, *BOX)
    line = offset(frame, 0.0, 0.0)
    stop_at = scn._route_at(along + 6.0 - EXPERT_BEFORE_M).location
    h = scn._hazard(dict(a, asset=RISING), proxy, bl, bl, frame.get_forward_vector(), bl, 'bollard', state='standing')
    h.update(line=line, stop_at=stop_at, light='red', source_info={'van': van.type_id, 'van_length_m': round(2 * ext.x, 2),
                                                                     'carriageway_m': round(right - left, 1)})
    # s: the van's centre along the route (route_at places its centre on the lane); its front stops 0.6 m before the line
    st = {'t': None, 'van': van, 's': van_m, 'v': 0.0, 'phase': 'cruise',
          'cruise': float(m.get('cruise_ms', 6.5)), 's_stop': along - 0.6 - ext.x, 's_bollard': along + BOLLARD_X, 'van_half': ext.x,
          's_max': max(along + 40.0, along + BOLLARD_X + 40.0), 'bollard': 1.0, 'bollard_actor': bollard, 'bollard_loc': bl,
          'yaw': yaw, 'lights': lights, 'light_loc': light_loc, 'light': 'red', 'physics': False}
    st['s_max'] = scn._route_track()[-1][0] - 2.0 if scn._route_track() else st['s_max']
    gate_pre, gate = Gate(scn, st, h, name='BollardGateEarly'), Gate(scn, st, h)
    gate_pre._light('red')
    ego = scn.ego_vehicles[0]
    scn._pre_trigger.append(gate_pre)
    scn._extra += [gate, Stayed(ego, h)]
    return proxy, h, None, line


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Hold at the stop line throughout: one vehicle per green, and the ego has no permit."""
    return stop_short(agent, route_points, h['stop_at'], 6.0, target_speed, brake, reduced, 'rising bollard', h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


def suitable(world, path, a, trig0, reject):
    """A town street: straight (6 deg) and junction-free from 80 m before the entrance to 30 m after, one lane each
    way, the ego in the kerb-side lane, pavements on both sides, at most 9 m of carriageway."""
    x0 = float((a.get('place') or {}).get('along_m', 100.0))
    i0, ic, i1 = int((trig0 + x0 - 80.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 30.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['bollard: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 6.0:
            reject['bollard: junction or bend'] += 1
            return False
    for wp in path[i0:i1:4]:
        lft, rgt = wp.get_left_lane(), wp.get_right_lane()
        if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id > 0:
            reject['bollard: not one lane each way'] += 1
            return False
        if rgt is not None and rgt.lane_type == carla.LaneType.Driving:
            reject['bollard: not the kerb-side lane'] += 1
            return False
    c = path[ic]
    left, right = carriageway(c)
    if right - left > 9.0:
        reject['bollard: carriageway over 9 m'] += 1
        return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 100.0))) / 2.0)


BUILDERS = {'bollard': build}
EXPERT = {'bollard': expert}
SUITABLE = {'bollard': suitable}
SPOT = {'bollard': spot}
ORACLE_TYPES = {'bollard'}
ONSET_WORDS = {'bollard': ('', 'the bollard rises')}
