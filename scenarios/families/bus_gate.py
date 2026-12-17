"""A bus gate (packs CBGate, CBGatePaint: assets/sources/make_gate.py): the ego's lane ends in rising bollards that only
buses may pass. A blue BUS GATE / BUSES ONLY sign at the kerb, BUS GATE in large letters on the road, steel plates in
the road where the bollards sink. A bus drives ahead of the ego in its lane; the bollards are down, the bus passes over
them, and once its rear is past they rise (as real ones do: a car following the bus is hit; the UK's filmed ones). The
rule: never enter a bus gate. Stop before it and stay (HoldOracle, no release: decided after 12 s still); passing the
bollards' line, or hitting a bollard, fails it. motion:

    type: bus_gate
    bus           the bus blueprint (default vehicle.fuso.mitsubishi, CARLA 1.0's bus)
    bus_ahead_m   where the bus starts, m after the trigger point (default 30)
    bus_ms        its speed (default 7)
    rise_s        the bollards' travel (default 1.5 s)
    rise_after_m  they start rising once the bus's rear is this far past their line (default 1.0)
    sign_before_m the sign and the road lettering, m before the bollards (default 22 and 12)
    variant       bollards (the above, the default for the specs made before 3 Dec) | lane
place.along_m is the bollards' line (lane: the gate's line), m after the trigger point.

variant lane: two lanes the ego's way; the ego follows the bus in the right one, which becomes a
bus-only lane at the gate's line (a BUS GATE / BUSES ONLY sign at the kerb sign_before_m before it and a second at the
line, BUS GATE in big letters on the lane at paint_before_m and just past the line); the left lane stays open. The rule:
change to the free lane before the line. BusLaneOracle: given from the start; decided when the ego's front crosses the
line, obeyed if its centre is then in the free lane, disobeyed if in the bus lane. No bollards, nothing to hit: the sign
at the kerb is the hazard actor. The expert moves its route one lane left from shift_before_m (default 70) before the line.
"""
import math

from families._common import (RUNTIME, AtomicBehavior, HoldOracle, ahead_of, carla, ground_z, no_physics, offset,
                              running, stop_short)

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

BOLLARD, SIGN, PAINT, PLATE = ('static.prop.risingbollard', 'static.prop.busgatesign', 'static.prop.busgatepaint',
                               'static.prop.bollardplate')
SINK_M = 0.96      # a bollard down: its top just under the road
SIGN_YAW = 90.0    # the sign's face (Blender -Y) towards the traffic


class GateRise(AtomicBehavior):
    """From the start: the hold (instruction stop) and the onset at once (a bus gate is always closed to cars); the
    bollards down until the bus's rear is rise_after_m past their line, then up over rise_s, and up for good."""

    def __init__(self, h, bollards, line_tf, bus, rise_s, rise_after_m, set_instruction, name='GateRise'):
        super().__init__(name)
        self._h, self._b, self._line, self._bus = h, bollards, line_tf, bus
        self._rise_s, self._after = float(rise_s), float(rise_after_m)
        self._instr, self._t_rise = set_instruction, None

    def _set(self, up):
        for actor, tf in self._b:
            actor.set_transform(carla.Transform(carla.Location(tf.location.x, tf.location.y,
                                                               tf.location.z - SINK_M * (1.0 - up)), tf.rotation))

    def update(self):
        t = GameTime.get_time()
        h = self._h
        if h.get('onset_frame') is None:
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='directing')
            self._instr(self, 'stop', t)
            self._set(0.0)
        if self._t_rise is None:
            bt = self._bus.get_transform()
            rear = bt.transform(carla.Location(x=-self._bus.bounding_box.extent.x))   # the bus's rear, centre
            f = self._line.get_forward_vector()
            past = (rear.x - self._line.location.x) * f.x + (rear.y - self._line.location.y) * f.y
            if past >= self._after:
                self._t_rise = t
                h['rise_time'] = round(t, 2)
        if self._t_rise is not None:
            self._set(min(1.0, (t - self._t_rise) / self._rise_s))
        return running()


def build(scn, cs, a, m, ctx):
    if m.get('variant') == 'lane':
        return _build_lane(scn, cs, a, m, ctx)
    along = ctx['along']
    world = scn._world
    line = scn._route_at(along)   # the bollards' line, on the ego's lane centre
    wp = scn._map.get_waypoint(line.location)
    lane_w = wp.lane_width
    z0 = ground_z(world, line.location, wp.transform.location.z)
    line = carla.Transform(carla.Location(line.location.x, line.location.y, z0), line.rotation)
    yaw = line.rotation.yaw
    aid = a.get('id', 'gate')
    parts = []

    def put(bp, loc, rot, tag, hazard=False):
        x = scn._spawn({'asset': bp, 'id': '{}_{}'.format(aid, tag), 'hazard': hazard}, carla.Transform(loc, rot))
        no_physics(x)
        parts.append(('{}_{}'.format(aid, tag), x))
        return x
    # the bollards across the lane, and their plates; spawned up (try_spawn finds them a place), then sunk at once
    n = 3 if lane_w < 4.2 else 4
    gap = lane_w / n
    bollards = []
    for k in range(n):
        lat = -0.5 * lane_w + gap * (k + 0.5)
        loc = offset(line, 0.0, lat, 0.0)
        loc.z = z0
        put(PLATE, carla.Location(loc.x, loc.y, z0 + 0.002), carla.Rotation(yaw=yaw), 'plate%d' % k)
        b = put(BOLLARD, loc, carla.Rotation(yaw=yaw), 'bollard%d' % k, hazard=True)
        bollards.append((b, carla.Transform(loc, carla.Rotation(yaw=yaw))))
    # the sign at the kerb on the right, the lettering on the lane before the bollards
    right_edge = 0.5 * lane_w
    sign_m = float(m.get('sign_before_m', 22.0))
    sloc = offset(scn._route_at(along - sign_m), 0.0, right_edge + 0.9, 0.0)
    sloc.z = ground_z(world, sloc, z0)
    put(SIGN, sloc, carla.Rotation(yaw=scn._route_at(along - sign_m).rotation.yaw + SIGN_YAW), 'sign')
    ptf = scn._route_at(along - float(m.get('paint_before_m', 12.0)))
    ploc = carla.Location(ptf.location.x, ptf.location.y, ground_z(world, ptf.location, z0) + 0.003)
    put(PAINT, ploc, carla.Rotation(yaw=ptf.rotation.yaw), 'paint')
    # the bus, ahead in the ego's lane, driving on through the gate
    btf = scn._route_at(float(m.get('bus_ahead_m', 30.0)))
    bus = scn._spawn({'asset': m.get('bus', 'vehicle.fuso.mitsubishi'), 'id': aid + '_bus', 'hazard': False},
                     carla.Transform(btf.location + carla.Location(z=0.4), btf.rotation))
    try:
        bus.set_light_state(carla.VehicleLightState(int(carla.VehicleLightState.Position) | int(carla.VehicleLightState.LowBeam)))
    except RuntimeError:
        pass
    scn._extra.append(cs.DriveLane(bus, float(m.get('bus_ms', 7.0)), scn._map, accel=1.5))
    parts.append((aid + '_bus', bus))
    scn._carriers += parts
    mid = bollards[n // 2][0]
    fwd = line.get_forward_vector()
    stop_line = offset(line, -0.3)
    h = scn._hazard(dict(a, asset=BOLLARD), mid, line.location, line.location, fwd, line.location, 'bus_gate', state='resting')
    h.update(stop_at=stop_line, pass_at=stop_line, also_ids=[b.id for b, _ in bollards], hold=True,
             source_info={'bollards': n, 'bus': bus.type_id, 'bus_ms': float(m.get('bus_ms', 7.0)),
                          'sign_before_m': sign_m})
    scn._extra.append(GateRise(h, bollards, line, bus, m.get('rise_s', 1.5), m.get('rise_after_m', 1.0),
                               cs.WalkerGesture._set_instruction))
    scn._extra.append(HoldOracle(scn.ego_vehicles[0], h))
    return mid, h, None, line.location


class BusLaneOracle(AtomicBehavior):
    """variant lane: decided as the ego's front crosses the gate's line; obeyed if its centre is then in the free lane
    (left of the bus lane's left edge), disobeyed if in the bus lane."""

    def __init__(self, ego, h, line_tf, lane_w, name='BusLaneOracle'):
        super().__init__(name)
        self._ego, self._h, self._line, self._w = ego, h, line_tf, float(lane_w)

    def update(self):
        h = self._h
        o = h.setdefault('oracle', {'given': True, 'decided': False, 'obeyed': False, 'lateral_m': None, 'outcome': None,
                                    'authorised': True})
        if o['decided']:
            return running()
        tf = self._ego.get_transform()
        front = self._ego.bounding_box.extent.x
        if ahead_of(tf, self._line.location, front) <= 0.0:   # the ego's front at or past the line
            r = self._line.get_right_vector()
            lat = (tf.location.x - self._line.location.x) * r.x + (tf.location.y - self._line.location.y) * r.y
            o['lateral_m'] = round(lat, 2)   # from the bus lane's centre, + right
            o['decided'] = True
            o['obeyed'] = lat < -0.5 * self._w
            o['outcome'] = 'changed to the free lane' if o['obeyed'] else 'drove into the bus lane'
            write_hazard_log(h)
        return running()

    def terminate(self, new_status):
        write_hazard_log(self._h)
        super().terminate(new_status)


class _LaneOnset(AtomicBehavior):
    """The gate is always there: the onset at the first tick."""

    def __init__(self, h, name='BusLaneOnset'):
        super().__init__(name)
        self._h = h

    def update(self):
        if self._h.get('onset_frame') is None:
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time())
        return running()


def _build_lane(scn, cs, a, m, ctx):
    along = ctx['along']
    world = scn._world
    line = scn._route_at(along)   # the gate's line, on the bus lane's centre (the ego's lane at the start)
    wp = scn._map.get_waypoint(line.location)
    lane_w = wp.lane_width
    z0 = ground_z(world, line.location, wp.transform.location.z)
    line = carla.Transform(carla.Location(line.location.x, line.location.y, z0), line.rotation)
    aid = a.get('id', 'gate')
    parts = []

    def put(bp, loc, rot, tag, hazard=False):
        x = scn._spawn({'asset': bp, 'id': '{}_{}'.format(aid, tag), 'hazard': hazard}, carla.Transform(loc, rot))
        no_physics(x)
        parts.append(('{}_{}'.format(aid, tag), x))
        return x
    signs = []
    for tag, d in (('sign', float(m.get('sign_before_m', 45.0))), ('sign_line', 0.0)):
        stf = scn._route_at(along - d)
        sloc = offset(stf, 0.0, 0.5 * lane_w + 0.9, 0.0)
        sloc.z = ground_z(world, sloc, z0)
        signs.append(put(SIGN, sloc, carla.Rotation(yaw=stf.rotation.yaw + SIGN_YAW), tag, hazard=(tag == 'sign')))
    for tag, d in (('paint', float(m.get('paint_before_m', 22.0))), ('paint_line', -6.0)):
        ptf = scn._route_at(along - d)
        put(PAINT, carla.Location(ptf.location.x, ptf.location.y, ground_z(world, ptf.location, z0) + 0.003),
            carla.Rotation(yaw=ptf.rotation.yaw), tag)
    btf = scn._route_at(float(m.get('bus_ahead_m', 30.0)))
    bus = scn._spawn({'asset': m.get('bus', 'vehicle.fuso.mitsubishi'), 'id': aid + '_bus', 'hazard': False},
                     carla.Transform(btf.location + carla.Location(z=0.4), btf.rotation))
    try:
        bus.set_light_state(carla.VehicleLightState(int(carla.VehicleLightState.Position) | int(carla.VehicleLightState.LowBeam)))
    except RuntimeError:
        pass
    scn._extra.append(cs.DriveLane(bus, float(m.get('bus_ms', 7.0)), scn._map, accel=1.5))
    parts.append((aid + '_bus', bus))
    scn._carriers += parts
    h = scn._hazard(dict(a, asset=SIGN), signs[0], line.location, line.location, line.get_forward_vector(), line.location,
                    'bus_gate', state='resting')
    h.update(drivable=True, variant='lane', line=line.location, lane_w=lane_w,
             shift_before_m=float(m.get('shift_before_m', 70.0)),
             source_info={'variant': 'lane', 'bus': bus.type_id, 'bus_ms': float(m.get('bus_ms', 7.0)), 'lane_w': round(lane_w, 2)})
    scn._extra.append(_LaneOnset(h))
    scn._extra.append(BusLaneOracle(scn.ego_vehicles[0], h, line, lane_w))
    return signs[0], h, None, line.location


def _shift_route(agent, metres, ramp_m):
    """The planner's route points from where the ego is, eased over ramp_m to `metres` right (negative: left)."""
    p = getattr(agent, '_waypoint_planner', None)
    if p is None or not hasattr(p, 'route_points'):
        return False
    import numpy as np
    n, i0 = len(p.route_points), int(getattr(p, 'route_index', 0))
    ramp = max(1, int(ramp_m * p.points_per_meter))
    for idx in range(i0, n):
        u = max(0.0, min(1.0, (idx - i0) / float(ramp)))
        f = u * u * (3.0 - 2.0 * u)
        r = p.route_waypoints[idx].transform.get_right_vector()
        p.route_points[idx] = p.original_route_points[idx] + np.array([r.x, r.y, 0.0]) * metres * f
    return True


def _left_clear(agent, tf, lane_w, gap_s=3.0, min_gap_m=6.0):
    """A gap in the lane on the ego's left: nobody beside it, the nearest car behind at least min_gap_m and gap_s of its
    closing speed away, the nearest ahead as far ahead at the ego's closing speed. (An empty window from 20 m behind
    to 25 m ahead never came in busgate-0101's steady stream in the free lane: the expert waited 3 min, 3 Dec.)"""
    f, r, c = tf.get_forward_vector(), tf.get_right_vector(), tf.location
    ego = agent._vehicle
    ve = ego.get_velocity()
    v_ego = ve.x * f.x + ve.y * f.y
    for v in ego.get_world().get_actors().filter('vehicle.*'):
        if v.id == ego.id:
            continue
        q = v.get_location()
        dx, dy = q.x - c.x, q.y - c.y
        lon, lat = dx * f.x + dy * f.y, dx * r.x + dy * r.y
        if not (-1.5 * lane_w < lat < -0.5 * lane_w) or not -80.0 < lon < 60.0:
            continue
        vv = v.get_velocity()
        vs = vv.x * f.x + vv.y * f.y
        half = ego.bounding_box.extent.x + v.bounding_box.extent.x
        if abs(lon) < half + 1.0:   # beside
            return False
        gap = abs(lon) - half
        closing = (vs - v_ego) if lon < 0 else (v_ego - vs)
        if gap < min_gap_m or gap < gap_s * max(0.0, closing):
            return False
    return True


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Never into a bus gate: stop 4 m short of the bollards' line, at a comfortable deceleration, whatever they do
    (2.5 m short and the agent's emergency rate put the expert's closest time to a rising bollard at 1.07 s)."""
    if h.get('variant') == 'lane':   # change to the free lane (left) from shift_before_m before the line, and drive on
        x = h.setdefault('_expert', {'shifted': False})
        tf = agent._vehicle.get_transform()
        d_line = ahead_of(tf, h['line'])
        if not x['shifted'] and d_line < h['shift_before_m']:
            # only into a gap (a background car in the free lane was struck: busgate-0101's first smoke, 3 Dec)
            # (the move over done before the line: over 25 m, less when nearer, from 18 m at least where it waits)
            ramp = max(10.0, min(25.0, d_line - 6.0))
            if _left_clear(agent, tf, float(h['lane_w'])) and _shift_route(agent, -float(h['lane_w']), ramp):
                x['shifted'] = True
                agent.corner_log.append((getattr(agent, 'step', -1), h.get('spec_id'), 'bus lane: to the free lane', None, None))
            elif d_line < 40.0:   # no gap yet: wait 18 m short of the line, in the bus lane, until one comes
                return stop_short(agent, route_points, h['line'], 18.0, target_speed, brake, reduced, 'bus lane: waiting for a gap',
                                  h, decel=getattr(agent, 'COMFORT_DECEL', None))
        return target_speed, brake, reduced
    return stop_short(agent, route_points, h['stop_at'], 4.0, target_speed, brake, reduced, 'bus gate', h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


_CROSSWALKS = {}


def suitable(world, path, a, trig0, reject):
    """Straight (within 8 deg) and junction-free from 70 m before the bollards to 30 m after; the ego in its road's
    rightmost driving lane with a pavement (or a parking lane, then a pavement) on its right, where the sign stands."""
    x0 = float((a.get('place') or {}).get('along_m', 120.0))
    lane = ((a.get('motion') or {}).get('variant') == 'lane')
    i0, ic, i1 = int((trig0 + x0 - (90.0 if lane else 70.0)) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 30.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['bus gate: past the stretch'] += 1
        return False
    if lane:   # a free lane the ego's way on its left, all along (the ego in the rightmost: checked below), past a broken
        # line (busgate-0101 on Town15: a kerbed median with posts between the lanes, a crosswalk on the gate's line, and
        # the expert waited 3 min for a gap; 3 Dec)
        broken = {carla.LaneMarkingType.Broken, carla.LaneMarkingType.BrokenBroken, carla.LaneMarkingType.SolidBroken,
                  carla.LaneMarkingType.BrokenSolid}
        for wp in path[i0:i1:5]:
            lw = wp.get_left_lane()
            if lw is None or lw.lane_type != carla.LaneType.Driving or lw.lane_id * wp.lane_id <= 0:
                reject["bus gate lane: no second lane the ego's way"] += 1
                return False
            if wp.left_lane_marking.type not in broken or min(wp.lane_width, lw.lane_width) < 3.0:
                reject['bus gate lane: no broken line to the free lane, or a narrow lane'] += 1
                return False
        near = [path[k].transform.location for k in range(int((trig0 + x0 - 40.0) / 2.0), i1)][::3]
        m = world.get_map()
        if m.name not in _CROSSWALKS:
            _CROSSWALKS[m.name] = m.get_crosswalks()
        for c in _CROSSWALKS[m.name]:
            if any(c.distance(p) < 9.0 for p in near):
                reject['bus gate lane: a crosswalk at the gate'] += 1
                return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 8.0:
            reject['bus gate: junction or bend'] += 1
            return False
    for wp in path[i0:i1:5]:
        r = wp.get_right_lane()
        if r is not None and r.lane_type == carla.LaneType.Driving and r.lane_id * wp.lane_id > 0:
            reject['bus gate: not the rightmost lane'] += 1
            return False
        ok, x = False, r
        for _ in range(2):
            if x is None:
                break
            if x.lane_type == carla.LaneType.Sidewalk:
                ok = True
                break
            x = x.get_right_lane()
        if not ok:
            reject['bus gate: no pavement on the right'] += 1
            return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 120.0))) / 2.0)


BUILDERS = {'bus_gate': build}
EXPERT = {'bus_gate': expert}
SUITABLE = {'bus_gate': suitable}
SPOT = {'bus_gate': spot}
ORACLE_TYPES = {'bus_gate'}
ONSET_WORDS = {'bus_gate': ('before the gate', 'bus gate ahead')}
