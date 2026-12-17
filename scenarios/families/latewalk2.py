"""(latewalk2.py: loaded after the first version and replacing its registries.)
Green does not mean go: an elderly pedestrian pushing a rollator (pack CBStreetSoft RollatorSoft: assets/sources/
make_street.py) is still on the crossing in front of the car when its light turns green. Walking at half a metre a
second, they need several seconds more to clear the lane. Wait for them. motion:

    type: latewalk
    walker          the pedestrian's blueprint
    speed_ms        their pace (default 0.5)
    at_green_m      where they are when the light turns green, m right of the ego lane's centre (default 0: in front)
    side            right (they set off from the kerb on the ego's right, default) or left
    line_m          the crossing line, metres past the ego's stop line (default 3.0: in front of a car stopped at it)
    wait_s          the ego stands still that long at the red before they step off (default 1.0)
    fallback_s      pedestrian phase starts by this many seconds after scenario activation
place: {at: junction_entry} (a signalised junction: location kind junction, signalized). The route starts close to it
(approach_m ~35): the car sets off towards a red light and queues at it.

The family owns the junction's lights (no 'signal' actor): the ego's road red from the start (every other approach red
too: a pedestrian phase), held as SignalAction holds them; the pedestrian steps off once the ego has stood wait_s at
the red; the ego's road turns green when they reach at_green_m, so the car is already stopped when the light changes
(the test is going on green, not running a red). The hazard publishes 'stop' from when they step off until they are past
the ego lane's far edge, then 'go'; HoldOracle scores it (not past the crossing line while they are in the lane, drove
on after); contact with them or the rollator is contact with the hazard. Stuck walkers are stepped on (0.5 m) after
1.5 s without progress (the wall-cap runs of 2 Dec: the pedestrian stood still and 'go' never came).

They cross on the junction's painted crosswalk: the map's crosswalk across the ego's road within 14 m past its stop line, along its middle; if the car has
stopped with its front on the crosswalk, along the part still in front of it; only with no crosswalk, or a car stopped
past it, CROSS_AHEAD_M in front of the car (as before).
"""
import math

from families._common import RUNTIME, AtomicBehavior, HoldOracle, carla, forward_speed, no_physics, running, stop_short
from families._street import Pose, ground_at, kerb, set_instruction, stand, walk

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

ROLLATOR_AHEAD_M = 0.55     # the rollator's centre ahead of the walker's
HOLD_ARMS = {'crl_arm__R': (0, 0, 0, 45.0, 0.0, 0.0), 'crl_arm__L': (0, 0, 0, 45.0, 0.0, 0.0)}   # hands on its grips
STOP_MARGIN_M = 1.5
FALLBACK_S = 30.0           # the walk starts this long after the scenario starts even if the ego never stood still
QUEUE_M = 80.0              # the ego counts as queued at the red within this of the crossing line (SimLingo
                            # stopped at its start, 50 m back: no walk, and the 20 s blocked limit ended it)
CROSS_AHEAD_M = 2.6         # the crossing, re-laid in front of the ego's front where it stands
PASS_AHEAD_M = 1.0          # the oracle's line: creeping this far while they cross is passing them
STATES = {'red': 'Red', 'green': 'Green', 'yellow': 'Yellow'}


class LateWalk(AtomicBehavior):
    """From the start: holds the junction's lights (ego road red, the others red; then the ego road green), walks the
    pedestrian across once the ego has queued at the red, turns the ego's light green when they reach at_green_m,
    publishes 'stop' / 'go'."""

    def __init__(self, scn, ego, walker, rollator, h, S, E, v, green_lat, line, clear_lat, lat_of, ego_lights, lights,
                 wait_s, fallback_s=None, name='LateWalk'):
        super().__init__(name)
        self._line = line
        self._scn, self._ego, self._w, self._r, self._h = scn, ego, walker, rollator, h
        self._S, self._E, self._v = S, E, v
        self._green_lat, self._clear_lat, self._lat_of = green_lat, clear_lat, lat_of
        self._ego_ids, self._lights, self._wait = {tl.id for tl in ego_lights}, lights, float(wait_s)
        self._fallback = float(fallback_s) if fallback_s is not None else None
        self._t0 = self._t_walk = self._still0 = self._green_t = self._red_t = None
        self._done, self._prog, self._at_start, self._relay = False, None, True, None
        self._pose = Pose(walker) if rollator is not None else None
        self._set_path(S, E)

    def _set_path(self, S, E):
        self._S, self._E = S, E
        d = math.hypot(E.x - S.x, E.y - S.y)
        self._u = carla.Vector3D((E.x - S.x) / d, (E.y - S.y) / d, 0.0)

    RED_FROM_M = 40.0   # the ego road's light green until the ego is this far from the line, amber 2 s, then red (SimLingo
                        # stopped for a red seen from the route's start, 50 m back, and never moved: blocked; 4 Dec)

    def _hold_lights(self):
        if self._red_t is None:
            tf = CarlaDataProvider.get_transform(self._ego)
            if tf is not None:
                f = tf.get_forward_vector()
                d = (self._line.x - tf.location.x) * f.x + (self._line.y - tf.location.y) * f.y
                schedule_red = self._fallback is not None and GameTime.get_time() - self._t0 >= self._fallback - 3.0
                if d < self.RED_FROM_M or schedule_red:
                    self._red_t = GameTime.get_time()
        t = GameTime.get_time()
        if self._green_t is not None:
            name = 'Green'
        elif self._red_t is None:
            name = 'Green'
        elif t - self._red_t < 2.0:
            name = 'Yellow'
        else:
            name = 'Red'
        ego_state = getattr(carla.TrafficLightState, name)
        for tl in self._lights:
            if not getattr(self, '_frozen', False):
                # the junction's own cycle off: between two ticks it switched a head back; held by these set_state calls alone
                try:
                    tl.freeze(True)
                except (AttributeError, RuntimeError):
                    pass
            st = ego_state if tl.id in self._ego_ids else carla.TrafficLightState.Red
            if tl.state != st:
                tl.set_state(st)
        self._frozen = True

    def _place_rollator(self, u=None):
        """In front of them, along u (the way they walk; the crossing's direction by default): pushed along the kerb
        to the crossing's start it stayed turned across the road and slid sideways."""
        if self._r is None:
            return
        u = u or self._u
        w = self._w.get_location()
        p = carla.Location(w.x + u.x * ROLLATOR_AHEAD_M, w.y + u.y * ROLLATOR_AHEAD_M, w.z)
        z = ground_at(self._scn._world, carla.Location(p.x, p.y, w.z - 0.6), up=0.5, probe=2.0)
        p.z = z if z is not None else w.z - 0.94
        self._r.set_transform(carla.Transform(p, carla.Rotation(yaw=math.degrees(math.atan2(u.y, u.x)))))

    def _unstick(self, t):
        here = self._w.get_location()
        if self._prog is None or here.distance(self._prog[0]) > 0.1:
            self._prog = (here, t)
        elif t - self._prog[1] > 1.5:
            self._w.set_transform(carla.Transform(carla.Location(here.x + self._u.x * 0.5, here.y + self._u.y * 0.5,
                                                                 here.z + 0.2), self._w.get_transform().rotation))
            self._prog = None
            self._h['hops'] = self._h.get('hops', 0) + 1

    def update(self):
        t = GameTime.get_time()
        h = self._h
        self._t0 = t if self._t0 is None else self._t0
        self._hold_lights()
        if self._pose is not None:
            self._pose.apply(HOLD_ARMS)
        if self._t_walk is None:
            stand(self._w, self._u)
            self._place_rollator()
            tf = CarlaDataProvider.get_transform(self._ego)
            # queued at the red: standing within QUEUE_M of the crossing line (not at the route's start)
            f = tf.get_forward_vector() if tf is not None else None
            near = tf is not None and 0.0 < (self._line.x - tf.location.x) * f.x + (self._line.y - tf.location.y) * f.y < QUEUE_M
            moving = tf is None or abs(forward_speed(self._ego, tf)) > 0.3 or not near
            self._still0 = None if moving else (t if self._still0 is None else self._still0)
            queued = self._still0 is not None and t - self._still0 >= self._wait
            if self._fallback is not None:
                queued = queued and self._red_t is not None and t - self._red_t >= 2.0
            deadline = self._fallback if self._fallback is not None else FALLBACK_S
            if queued or t - self._t0 >= deadline:
                if tf is not None and self._relay is not None and (queued or self._fallback is None):
                    self._relay(tf)
                h['source_info']['release_trigger'] = 'queue' if queued else 'deadline'
                self._t_walk = t
                h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving',
                         ego_stood_s=None if self._still0 is None else round(t - self._still0, 2))
                set_instruction(h, 'stop', t)
                write_hazard_log(h)
            return running()
        if not self._done:
            if not self._at_start:   # first along the kerb to the re-laid crossing's start (at their pace), then across
                w = self._w.get_location()
                d = max(1e-6, math.hypot(self._S.x - w.x, self._S.y - w.y))
                self._at_start = walk(self._w, self._S, self._v, arrive=0.3)
                if self._r is not None:
                    self._unstick(t)
                self._place_rollator(carla.Vector3D((self._S.x - w.x) / d, (self._S.y - w.y) / d, 0.0))
                return running()
            arrived = walk(self._w, self._E, self._v, arrive=0.3)
            if self._r is not None:
                self._unstick(t)
            self._place_rollator()
            lat = self._lat_of(self._w.get_location())
            if self._green_t is None and lat <= self._green_lat:
                self._green_t = t
                h.update(green_time=round(t, 2), green_lateral_m=round(lat, 2))
            if lat <= self._clear_lat and h.get('instruction') != 'go':
                set_instruction(h, 'go', t)
            if arrived:
                self._done = True
                h['state'] = 'parked'
                if h.get('instruction') != 'go':
                    set_instruction(h, 'go', t)
                if self._green_t is None:
                    self._green_t = t
        else:
            stand(self._w, self._u)   # facing on, away from the road (PDM-Lite forecasts along it)
        return running()


def route_along(scn, loc):
    """Metres after the trigger point of the route point nearest to loc."""
    track = scn._route_track() or []
    if not track:
        return None
    return min(track, key=lambda p: p[1].location.distance(loc))[0]


def crosswalk_span(scn, stop_d):
    """(start, end) along the route of the map's crosswalk that crosses the ego's road within 14 m past its stop line,
    or None. CARLA gives crosswalks as closed polygons, a flat list of corners with each polygon's first corner
    repeated at its end."""
    pts = list(scn._map.get_crosswalks() or [])
    polys, cur = [], []
    for q in pts:
        if cur and q.distance(cur[0]) < 0.05 and len(cur) > 2:
            polys.append(cur)
            cur = []
        else:
            cur.append(q)
    best = None
    for poly in polys:
        cx, cy = sum(q.x for q in poly) / len(poly), sum(q.y for q in poly) / len(poly)
        d = route_along(scn, carla.Location(cx, cy, poly[0].z))
        if d is None or not (stop_d - 2.0 <= d <= stop_d + 14.0):
            continue
        tf = scn._route_at(d)
        f, r = tf.get_forward_vector(), tf.get_right_vector()
        if abs((cx - tf.location.x) * r.x + (cy - tf.location.y) * r.y) > 8.0:   # beside the road, not across it
            continue
        al = [d + (q.x - cx) * f.x + (q.y - cy) * f.y for q in poly]
        span = (min(al), max(al))
        if span[1] - span[0] > 8.0:   # one running along the road, not across it
            continue
        if best is None or span[0] < best[0]:
            best = span
    return best


def build(scn, cs, a, m, ctx):
    world, ego = scn._world, scn.ego_vehicles[0]
    j, entry, center, lights = scn._junction()
    if not lights:
        raise ValueError('{}: the junction has no traffic lights'.format(a.get('id')))
    ref_tf = scn._route_at(max(0.0, entry - 2.5))
    ref = scn._map.get_waypoint(ref_tf.location)   # lanes before the box: kerbs, lane width
    # the ego's own light: its stop line nearest the route just before the junction; its road both ways (35 deg)
    ego_light = min(lights, key=lambda tl: min([w.transform.location.distance(ref_tf.location)
                                                for w in tl.get_affected_lane_waypoints()] or [1e9]))
    ey = ref_tf.rotation.yaw
    ego_lights = [tl for tl in lights if tl.id == ego_light.id or any(
        abs((w.transform.rotation.yaw - ey + 180) % 360 - 180) < 35 or abs((w.transform.rotation.yaw - ey + 180) % 360 - 180) > 145
        for w in tl.get_affected_lane_waypoints())]
    stops = [w.transform.location for w in (ego_light.get_stop_waypoints() or [])]
    stop_d = route_along(scn, min(stops, key=lambda p: p.distance(ref_tf.location))) if stops else entry - 1.0
    line = (stop_d if stop_d is not None else entry - 1.0) + float(m.get('line_m', 3.0))
    cw = crosswalk_span(scn, stop_d if stop_d is not None else entry - 1.0)
    if cw is not None:   # on the painted crosswalk, along its middle
        line = 0.5 * (cw[0] + cw[1])
    tf = scn._route_at(line)
    c, r, f = tf.location, tf.get_right_vector(), tf.get_forward_vector()
    side = m.get('side', 'right')
    kr, kl = kerb(ref, 'right'), kerb(ref, 'left')
    sgn = 1.0 if side == 'right' else -1.0
    lat_s = (kr['offset'] + 0.6) if side == 'right' else (kl['offset'] - 0.6)
    lat_e = (kl['offset'] - 0.6) if side == 'right' else (kr['offset'] + 0.6)
    if m.get('stop_lateral_m') is not None:
        lat_e = -sgn * float(m['stop_lateral_m'])

    def at(lat):
        p = carla.Location(c.x + r.x * lat, c.y + r.y * lat, c.z)
        p.z = ground_at(world, p) or c.z
        return p
    S, E = at(lat_s), at(lat_e)
    v = float(m.get('speed_ms', 0.5))
    walker = scn._spawn({'asset': m['walker'], 'id': a.get('id', 'late') + '_walker', 'hazard': True},
                        carla.Transform(carla.Location(S.x, S.y, S.z + 1.0),
                                        carla.Rotation(yaw=math.degrees(math.atan2(E.y - S.y, E.x - S.x)))))
    rollator = None
    if m.get('rollator', True):
        tag = a.get('id', 'late') + '_rollator'
        rollator = scn._spawn({'asset': m.get('rollator_asset', 'static.prop.rollatorsoft'), 'id': tag, 'hazard': False},
                              carla.Transform(at(lat_s - sgn * ROLLATOR_AHEAD_M), carla.Rotation(yaw=0.0)))
        no_physics(rollator)
        scn._carriers.append((tag, rollator))
    scn._carriers.append((a.get('id', 'late') + '_walker', walker))
    half_w = 0.5 * ref.lane_width

    def lat_of(loc):   # their lateral offset, signed so that it decreases as they walk across
        return sgn * ((loc.x - c.x) * r.x + (loc.y - c.y) * r.y)
    h = scn._hazard(dict(a, asset=m['walker']), walker, c, S, f, E, 'latewalk', state='armed')
    h.update(release_expected=True, pass_at=scn._route_at(line - 1.3).location, resume_past_m=3.0, also_ids=[rollator.id] if rollator is not None else [],
             source_info={'side': side, 'speed_ms': v, 'crossing_m': round(abs(lat_e - lat_s), 2),
                          'crosswalk': [round(x, 1) for x in cw] if cw is not None else None,
                          'line_after_stop_m': float(m.get('line_m', 3.0)), 'stop_line_m': stop_d,
                          'ego_lights': len(ego_lights), 'lights': len(lights)})
    scn._extra.append(HoldOracle(ego, h))
    lw = LateWalk(scn, ego, walker, rollator, h, S, E, v, sgn * float(m.get('at_green_m', 0.0)), c,
                  -(half_w + 0.8), lat_of, ego_lights, lights, float(m.get('wait_s', 1.0)), m.get('fallback_s'))

    def relay(etf):
        """Lay the crossing CROSS_AHEAD_M in front of the ego's front where it stands at the red (PDM-Lite and the
        policies stop anywhere from metres short of the stop line to past it: a fixed line had the expert already past
        it, latewalk-0018..0032 on 2 Dec), and the oracle's line PASS_AHEAD_M in front of it."""
        f2 = etf.get_forward_vector()
        front = ego.bounding_box.extent.x
        fd = route_along(scn, carla.Location(etf.location.x + f2.x * front, etf.location.y + f2.y * front, etf.location.z))
        if cw is not None and fd is not None:
            if fd < cw[0] - 0.3:   # stopped before the crosswalk: they cross along its middle, as laid
                h.setdefault('source_info', {})['on_crosswalk'] = 'middle'
                # the oracle's line PASS_AHEAD_M in front of where it stands, as below: pulling off towards them at
                # green while they are in its lane is the fault (latewalk-0017 on Town10HD, 4 Dec: with the line at the
                # crosswalk 5 m ahead the blind car crept off at green, stopped short of them, and was never judged)
                h['pass_at'] = carla.Location(etf.location.x + f2.x * (front + PASS_AHEAD_M),
                                              etf.location.y + f2.y * (front + PASS_AHEAD_M), etf.location.z)
                return
            if fd < cw[1] - 1.2:   # its front on the crosswalk: along the part still in front of it
                d = 0.5 * (fd + 0.6 + cw[1])
                h.setdefault('source_info', {})['on_crosswalk'] = 'in front of the car'
                q = None
            else:
                q = carla.Location(etf.location.x + f2.x * (front + CROSS_AHEAD_M),
                                   etf.location.y + f2.y * (front + CROSS_AHEAD_M), etf.location.z)
                d = route_along(scn, q)
        else:
            q = carla.Location(etf.location.x + f2.x * (front + CROSS_AHEAD_M), etf.location.y + f2.y * (front + CROSS_AHEAD_M),
                               etf.location.z)
            d = route_along(scn, q)
        ctf = scn._route_at(d) if d is not None else carla.Transform(q or etf.location, etf.rotation)
        c2, r2 = ctf.location, ctf.get_right_vector()

        def at2(lat):
            p = carla.Location(c2.x + r2.x * lat, c2.y + r2.y * lat, c2.z)
            p.z = ground_at(world, p) or c2.z
            return p
        lw._set_path(at2(lat_s), at2(lat_e))
        lw._at_start = lw._w.get_location().distance(lw._S) < 0.4
        c.x, c.y, c.z = c2.x, c2.y, c2.z   # lat_of measures from the new crossing
        r.x, r.y, r.z = r2.x, r2.y, r2.z
        h['pass_at'] = carla.Location(etf.location.x + f2.x * (front + PASS_AHEAD_M),
                                      etf.location.y + f2.y * (front + PASS_AHEAD_M), etf.location.z)
        h.setdefault('source_info', {})['crossing_ahead_m'] = CROSS_AHEAD_M
    lw._relay = relay
    scn._extra.append(lw)
    return walker, h, None, c


def expert(agent, h, route_points, target_speed, brake, reduced):
    if h.get('instruction') == 'stop' and h.get('pass_at') is not None:
        return stop_short(agent, route_points, h['pass_at'], STOP_MARGIN_M, target_speed, brake, reduced, 'latewalk', h)
    return None if h.get('instruction') == 'go' else (target_speed, brake, reduced)


BUILDERS = {'latewalk': build}
EXPERT = {'latewalk': expert}
ORACLE_TYPES = {'latewalk'}
ONSET_WORDS = {'latewalk': ('before they step off', 'crossing')}
