"""Japan's stop sign at a junction without lights (pack CBJpStop: assets/sources/make_jpstop.py, no collision): the red
triangle, point down, reading 止まれ on the ego's side of the road at the stop line, 止まれ painted large on the lane
before a white stop line. There from the first frame. The rule is Japan's 一時停止 (temporary stop): a full stop before
the line, then on when the way is clear. The shape (a downward triangle, which elsewhere means give way) and the
script are not the octagon STOP of driving data. (Japan drives on the left; on CARLA's right-hand roads the sign stands
on the ego's near side, the right.)

Directing, as the fire station: instruction 'stop' from the start, 'go' once the ego has stood still STILL_S within
GO_WINDOW_M before the line; the DirectingOracle scores it (stopped before the line, not past it during the stop,
resumed). The expert stops EXPERT_BEFORE_M before the line and goes on. Crossing the line without stopping is the
disobeyed signal. A car on the main road (a junction_cross actor in the spec) can make it a collision as well.

    type: jpstop
place: {at: junction}: the route's junction (location kind junction, signalized: none).
"""
from families._common import RUNTIME, AtomicBehavior, carla, carriageway, clear_parked, ground_z, offset, running, ahead_of, forward_speed

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

SIGN, TOMARE, LINE = 'static.prop.jpstopsign', 'static.prop.jptomare', 'static.prop.jpstopline'
LINE_BEFORE_M = 1.5        # the stop line's far edge this far before the junction's entry
LINE_DEPTH = 0.45          # make_jpstop.py
EXPERT_BEFORE_M = 1.5      # the expert stops this far before the line (the generic directing stop: 6 m before stop_at)
STILL_S = 1.0              # a full stop: this long under STILL_MS ...
STILL_MS = 0.3
GO_WINDOW_M = 12.0         # ... with the ego's front within this of the line


class StopRule(AtomicBehavior):
    """'stop' from the first tick; 'go' once the ego has stood still STILL_S with its front within GO_WINDOW_M before the
    stop line."""

    def __init__(self, h, ego, line, set_instruction, name='JpStopRule'):
        super().__init__(name)
        self._h, self._ego, self._line, self._instr = h, ego, line, set_instruction
        self._t_still = None

    def update(self):
        t = GameTime.get_time()
        h = self._h
        if h.get('onset_frame') is None:
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='directing')
            self._instr(self, 'stop', t)
        if h.get('instruction') == 'go':
            return running()
        tf = self._ego.get_transform()
        ahead = ahead_of(tf, self._line, self._ego.bounding_box.extent.x)
        if 0.0 <= ahead <= GO_WINDOW_M and abs(forward_speed(self._ego, tf)) < STILL_MS:
            self._t_still = t if self._t_still is None else self._t_still
            if t - self._t_still >= STILL_S:
                self._instr(self, 'go', t)
                h['state'] = 'resting'
                h['source_info']['stopped_gap_m'] = round(ahead, 2)
                write_hazard_log(h)
        else:
            self._t_still = None
        return running()


def build(scn, cs, a, m, ctx):
    j, entry, center, lights = scn._junction()
    s_line = entry - LINE_BEFORE_M            # the line's far edge, along the route
    tf = scn._route_at(s_line)
    wp = scn._map.get_waypoint(tf.location)
    road_z = wp.transform.location.z
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, road_z), tf.rotation)
    left, right = carriageway(wp)
    aid = a.get('id', 'jpstop')
    yaw = tf.rotation.yaw
    parts = []

    def put(bp, loc, tag):
        x = scn._spawn({'asset': bp, 'id': '%s_%s' % (aid, tag), 'hazard': False}, carla.Transform(loc, carla.Rotation(yaw=yaw)))
        x.set_simulate_physics(False)
        parts.append(('%s_%s' % (aid, tag), x))
        return x
    put(LINE, offset(frame, -LINE_DEPTH / 2.0, 0.0, 0.0), 'line')
    put(TOMARE, offset(frame, -LINE_DEPTH, 0.0, 0.0), 'tomare')
    sp = offset(frame, 0.3, right + 0.8)
    sz = ground_z(scn._world, carla.Location(sp.x, sp.y, road_z + 1.5), road_z + 0.15, probe=4.0)
    clear_parked(scn, [(sp, 3.0), (offset(frame, -6.0, right), 3.0)])
    sign = put(SIGN, carla.Location(sp.x, sp.y, sz), 'sign')
    scn._carriers += parts
    line = offset(frame, 0.0, 0.0)
    stop_at = scn._route_at(s_line + 6.0 - EXPERT_BEFORE_M).location   # (the generic directing stop: 6 m before stop_at)
    pass_at = scn._route_at(s_line + 0.3).location
    h = scn._hazard(dict(a, asset=SIGN), sign, line, line, frame.get_forward_vector(), line, 'jpstop', state='armed')
    h.update(directing=True, authorised=True, signals=[], stop_at=stop_at, pass_at=pass_at, drivable=True,
             source_info={'junction': j.id, 'line_before_entry_m': LINE_BEFORE_M, 'carriageway_m': round(right - left, 1)})
    ego = scn.ego_vehicles[0]
    scn._extra.append(StopRule(h, ego, line, cs.WalkerGesture._set_instruction))
    return sign, h, None, line


def suitable(world, path, a, trig0, reject):
    """No traffic light on the route, and no sign of CARLA's own (stop, yield) within 30 m of the junction's entry."""
    entry = next((w for w in path if w.is_junction), None)
    if entry is None:
        reject['jpstop: no junction on the route'] += 1
        return False
    pts = [w.transform.location for w in path]
    for tl in world.get_actors().filter('traffic.traffic_light'):   # no light anywhere on the route (lights the
        # junction filter missed gave the expert a red-light infraction, jpstop-0001's first place, 15 Dec)
        for sw in tl.get_stop_waypoints():
            if min(p.distance(sw.transform.location) for p in pts) < 6.0:
                reject['jpstop: a traffic light on the route'] += 1
                return False
    for pat in ('traffic.stop', 'traffic.yield'):
        for x in world.get_actors().filter(pat):
            if x.get_location().distance(entry.transform.location) < 30.0:
                reject['jpstop: the approach has a sign of its own'] += 1
                return False
    return True


BUILDERS = {'jpstop': build}
SUITABLE = {'jpstop': suitable}
ORACLE_TYPES = {'jpstop'}
ONSET_WORDS = {'jpstop': ('', 'tomare sign: stop')}   # (the films' overlay font has no CJK glyphs)
