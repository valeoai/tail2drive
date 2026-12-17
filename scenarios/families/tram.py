"""A tram turning across the ego's path at a signalised junction (packs CBTram, CBTramTrack: assets/sources/make_tram.py).

Street track is laid in the oncoming lanes up to the junction and through it on a left turn (the tram's left), out into
the road on the ego's right. A three-section articulated tram (31 m, headlamps and destination display lit) waits at
the approach, then sets off and turns across the ego's path while the ego's light is green (the spec's signal actor:
green on the ego's axis). Trams cannot swerve and stop long: across Europe they have priority at such junctions (the
Netherlands, Belgium, Germany's tram priority, Switzerland ...), and a driver with a green light still gives way to a
tram turning across. motion:

    type: tram_turn
    speed_ms: 6           the tram's speed through the junction
    lead_s: -2.0          its front reaches the ego's path this long after an ego at its TTC would (negative:
                          before; at most -2: an ego speeding up into the junction on its green got there 1 s early and
                          crossed ahead of a tram due 1 s before its TTC, tram-0003; the tram then fills the conflict for
                          5 s or more, so an ego that does not give way meets it)
place: {at: junction}. start: {ttc_s: ...}: it sets off when the ego is that far, in time, from the conflict point.

The hazard is the tram (contact with any section); the expert yields at the conflict until its last section has
crossed the ego's route.
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, no_physics, running, stop_short)
from families._events import BoxProxy
from lane_compliance import OpposingLaneRule

if RUNTIME:
    from falling_object import write_hazard_log
    from srunner.scenariomanager.timer import GameTime

FRONT, MIDDLE, REAR, TRACK = ('static.prop.tramcabfront', 'static.prop.trammiddle', 'static.prop.tramcabrear',
                              'static.prop.tramtrack2')
SECTIONS = [(FRONT, 10.1, 5.1), (MIDDLE, 9.6, 4.8), (REAR, 10.1, 5.1)]   # (blueprint, length, nose ahead of pivot)
GAP = 0.3
HALF_W = 1.33
APPROACH_M, EXIT_M = 70.0, 60.0
HIDE = 500.0


class TrackPath(object):
    """A polyline of carla.Locations with its arc length."""

    def __init__(self, pts):
        self.p = pts
        self.s = [0.0]
        for a, b in zip(pts, pts[1:]):
            self.s.append(self.s[-1] + math.hypot(b.x - a.x, b.y - a.y))
        self.L = self.s[-1]

    def at(self, s):
        """(location, heading deg) at arc length s (straight on past either end)."""
        if s <= 0.0:
            a, b, u = self.p[0], self.p[1], s / max(1e-6, self.s[1])
        elif s >= self.L:
            a, b = self.p[-2], self.p[-1]
            u = 1.0 + (s - self.L) / max(1e-6, self.s[-1] - self.s[-2])
        else:
            i = max(0, min(len(self.s) - 2, next(k for k in range(1, len(self.s)) if self.s[k] >= s) - 1))
            a, b = self.p[i], self.p[i + 1]
            u = (s - self.s[i]) / max(1e-6, self.s[i + 1] - self.s[i])
        loc = carla.Location(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, a.z + (b.z - a.z) * u)
        return loc, math.degrees(math.atan2(b.y - a.y, b.x - a.x))


def _tram_path(cmap, junction, ego_yaw, ego_pts):
    """The tram's track: the oncoming approach's lane nearest the centre line, its left-turn connector through the
    junction and the road it leads to; None if the junction has no such connector."""
    # every connector from another approach whose way through the junction crosses (or joins) the ego's route: the
    # oncoming approach's left turn first (nearest the centre line), else whatever crosses from a side road (T
    # junctions have no oncoming left turn: Town10HD's junction 23, Town01's 26)
    cands = []
    for w0, w1 in junction.get_waypoints(carla.LaneType.Driving):
        y0, y1 = w0.transform.rotation.yaw, w1.transform.rotation.yaw
        if abs((y0 - ego_yaw + 180.0) % 360.0 - 180.0) < 30.0:        # the ego's own approach
            continue
        w, dmin = w0, 1e9
        for _ in range(60):
            dmin = min(dmin, min(math.hypot(w.transform.location.x - q.x, w.transform.location.y - q.y) for q in ego_pts))
            nxt = w.next(1.0)
            if not nxt or not nxt[0].is_junction:
                break
            w = nxt[0]
        if dmin > 1.5:
            continue
        oncoming = abs((y0 - ego_yaw + 180.0) % 360.0 - 180.0) > 150.0
        left = -120.0 < (y1 - y0 + 180.0) % 360.0 - 180.0 < -60.0
        d = min(w0.transform.location.distance(q) for q in ego_pts)
        cands.append((0 if (oncoming and left) else 1, d, w0, w1))
    # only the oncoming left turn: a side road's track that joins the ego's lane ran on ahead of the ego along it, and
    # the expert, stopped short of where the two met, still met the tram (tram-0001, -0004, -0009 at T junctions)
    cands = [c for c in cands if c[0] == 0]
    if not cands:
        return None
    _, _, w0, w1 = min(cands, key=lambda c: (c[0], c[1]))
    pts = []
    for k in range(int(APPROACH_M / 2.0), 0, -1):                     # the approach, up to the junction
        prev = w0.previous(2.0 * k)
        if prev:
            pts.append(prev[0].transform.location)
    w = w0
    pts.append(w.transform.location)
    for _ in range(200):                                               # through it, on the connector
        nxt = w.next(2.0)
        if not nxt:
            break
        w = min(nxt, key=lambda x: abs((x.transform.rotation.yaw - w.transform.rotation.yaw + 180.0) % 360.0 - 180.0))
        pts.append(w.transform.location)
        if not w.is_junction and w.transform.location.distance(w1.transform.location) > 2.0 and len(pts) > APPROACH_M / 2.0 + 3:
            break
    for k in range(1, int(EXIT_M / 2.0)):                              # and out along the road it leads to
        nxt = w.next(2.0)
        if not nxt:
            break
        w = nxt[0]
        pts.append(w.transform.location)
    return TrackPath(pts)


class Tram(object):
    """The three sections laid along the track, the front's nose at arc length s."""

    def __init__(self, scn, aid, path, s0):
        self.path, self.parts = path, []
        for i, (bp, L, nose) in enumerate(SECTIONS):
            a = scn._spawn({'asset': bp, 'id': '{}_tram{}'.format(aid, i), 'hazard': False},
                           carla.Transform(carla.Location(path.p[0].x + HIDE, path.p[0].y, path.p[0].z - 60.0)))
            no_physics(a)
            self.parts.append((a, L, nose, bp == REAR))
        self.place(s0)

    def place(self, s):
        front = s
        for a, L, nose, rear in self.parts:
            pf, _ = self.path.at(front)
            pr, _ = self.path.at(front - L)
            yaw = math.degrees(math.atan2(pf.y - pr.y, pf.x - pr.x))
            mid = carla.Location(0.5 * (pf.x + pr.x), 0.5 * (pf.y + pr.y), 0.5 * (pf.z + pr.z) + 0.02)
            a.set_transform(carla.Transform(mid, carla.Rotation(yaw=yaw + (180.0 if rear else 0.0))))
            front -= L + GAP

    @property
    def length(self):
        return sum(L for _, L, _, _ in self.parts) + GAP * (len(self.parts) - 1)


class TramRun(AtomicBehavior):
    """From its trigger: the tram drives its track at speed_ms (easing off from rest over 3 s); publishes 'moving',
    then 'cleared' once its last section is past the ego's route (conflict point + its half width + 2 m)."""

    def __init__(self, tram, s0, s_conf, v, h, name='TramRun'):
        super().__init__(name)
        self._tram, self._s, self._conf, self._v, self._h = tram, s0, s_conf, float(v), h
        self._t0 = self._tp = None

    def update(self):
        t = GameTime.get_time()
        h = self._h
        if self._t0 is None:
            self._t0 = self._tp = t
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving')
        dt, self._tp = t - self._tp, t
        v = self._v * min(1.0, 0.35 + 0.65 * (t - self._t0) / 3.0)
        self._s += v * dt
        self._tram.place(self._s)
        if h['state'] == 'moving' and self._s - self._tram.length > self._conf + HALF_W + 2.0:
            h['state'] = 'cleared'
        if self._s - self._tram.length > self._tram.path.L + 10.0:   # gone down the road: out of the way
            for a, _, _, _ in self._tram.parts:
                a.set_transform(carla.Transform(carla.Location(a.get_location().x + HIDE, a.get_location().y, -60.0)))
            h['state'] = 'gone'
        return running()


class TramLaneOracle(AtomicBehavior):
    """Latch opposing-lane travel even if the simulator omits a lane infraction."""

    def __init__(self, ego, cmap, route, hazard):
        super().__init__('TramLaneOracle')
        self._ego, self._map, self._hazard = ego, cmap, hazard
        self._rule = OpposingLaneRule([(tf.location.x, tf.location.y) for tf, _ in route])

    def update(self):
        if self._rule.violation_frame is not None:
            return running()
        pose = self._ego.get_transform()
        loc = pose.location
        waypoint = self._map.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Driving)
        heading = waypoint.transform.get_forward_vector() if waypoint else None
        ego_forward = pose.get_forward_vector()
        violation = self._rule.observe(
            GameTime.get_frame(), GameTime.get_time(), (loc.x, loc.y), (ego_forward.x, ego_forward.y),
            (heading.x, heading.y) if heading is not None else None,
        )
        if violation is not None:
            self._hazard['oracle'] = dict(given=True, obeyed=False, violation_frame=violation,
                                         outcome='drove against the opposing lane direction')
            write_hazard_log(self._hazard)
        return running()


def build(scn, cs, a, m, ctx):
    j, entry, centre, _ = scn._junction()
    ego_pts = [scn._route_at(entry + d).location for d in range(-4, int(2.0 * (centre - entry)) + 8, 2)]
    ego_yaw = scn._route_at(entry).rotation.yaw
    path = _tram_path(scn._map, j, ego_yaw, ego_pts)
    if path is None:
        raise ValueError('junction {} has no left turn for a tram from the oncoming approach'.format(j.id))
    # the conflict: where the track crosses the ego's route (their nearest points)
    best = None
    for i, p in enumerate(path.p):
        for q in ego_pts:
            d = math.hypot(p.x - q.x, p.y - q.y)
            if best is None or d < best[0]:
                best = (d, i, q)
    _, ic, q_conf = best
    s_conf = path.s[ic]
    aid = a.get('id', 'tram')
    # the track, 2 m pieces along the whole path (flush decals)
    for k in range(len(path.p) - 1):
        pa, pb = path.p[k], path.p[k + 1]
        mid = carla.Location(0.5 * (pa.x + pb.x), 0.5 * (pa.y + pb.y), 0.5 * (pa.z + pb.z) + 0.004)
        tr = scn._spawn({'asset': TRACK, 'id': '{}_track{}'.format(aid, k), 'hazard': False},
                        carla.Transform(mid, carla.Rotation(yaw=math.degrees(math.atan2(pb.y - pa.y, pb.x - pa.x)))))
        no_physics(tr)
    # the tram waits so that, setting off at the trigger (pulling away over 3 s: TramRun), its front reaches the
    # conflict lead_s after an ego that keeps its speed would (it covers v * (T - 0.975) m in T >= 3 s)
    v = float(m.get('speed_ms', 6.0))
    ttc = float((a.get('start') or {}).get('ttc_s', 6.0))
    T = max(3.0, ttc + min(-2.0, float(m.get('lead_s', -2.0))))
    s0 = max(path.s[1] + 31.0, s_conf - v * (T - 0.975))
    tram = Tram(scn, aid, path, s0)
    front = tram.parts[0][0]
    front_px = BoxProxy(front, (5.05, HALF_W, 1.67), (0.05, 0.0, 1.97))
    h = scn._hazard(dict(a, asset=FRONT), front_px, q_conf, path.at(s0)[0], scn._route_at(entry).get_forward_vector(),
                    q_conf, 'tram_turn', state='armed')
    h.update(also_ids=[p.id for p, _, _, _ in tram.parts[1:]], conflict=q_conf, drivable=True,
             source_info={'junction': j.id, 'track_m': round(path.L, 1), 'conflict_along_track_m': round(s_conf, 1),
                          'start_along_track_m': round(s0, 1), 'speed_ms': v})
    scn._extra.append(TramLaneOracle(scn.ego_vehicles[0], scn._map, scn._route, h))
    for i, (p, _, _, _) in enumerate(tram.parts):
        scn._carriers.append(('{}_tram{}'.format(aid, i), p))
    # (its yield point on the ego's route: the conflict less the tram's half width and 2.5 m)
    return front_px, h, TramRun(tram, s0, s_conf, v, h), q_conf


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Give way: from the moment it moves until its last section has crossed, stop 6 m short of its swept path (at
    2.5 m the tram's front crossed 3.3 m ahead of the still-rolling expert, TTC 0.9 s: tram-0002)."""
    if h.get('state') != 'moving':
        return None
    return stop_short(agent, route_points, h['conflict'], HALF_W + 6.0, target_speed, brake, reduced, 'tram', h)


BUILDERS = {'tram_turn': build}
EXPERT = {'tram_turn': expert}
BLOCKING = {'tram_turn'}
ONSET_WORDS = {'tram_turn': ('before the tram', 'tram turning')}
