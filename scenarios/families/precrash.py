"""NHTSA pre-crash types the existing motions do not cover (loop/gen_precrash.py; one scenario each). motion types:

    drift_in      (NHTSA 17) a car in the lane left of the ego's, slower, drifts drift_m into the ego's lane once the
                  ego is near_m behind it, holds there 4 s, then drifts back (a drowsy driver); contact is the hit
    cut_back      (NHTSA 18) once the ego cruises, a car comes up fast in the left lane from behind, passes, cuts into
                  the ego's lane gap_m ahead of it and brakes hard to v_low; contact is the hit
    lead_turn     (NHTSA 10) the car ahead brakes hard and turns off at the junction (right, else left), no indicator
    ride_straight (NHTSA 32) the ego turns right at a junction; a cyclist at the right edge of its lane rides straight on:
                  the expert waits before the junction until the cyclist is past the turn
"""
import math

from families._common import AtomicBehavior, RUNTIME, ahead_of, carla, offset, running, stop_short
from families.roadevents import _frame, _spot, _straight, _x0

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime


def _steer(car, tgt, v):
    tf = car.get_transform()
    d = carla.Vector3D(tgt.x - tf.location.x, tgt.y - tf.location.y, 0.0)
    n = math.hypot(d.x, d.y) or 1.0
    d = carla.Vector3D(d.x / n, d.y / n, 0.0)
    yaw_err = (math.degrees(math.atan2(d.y, d.x)) - tf.rotation.yaw + 180.0) % 360.0 - 180.0
    car.set_target_velocity(carla.Vector3D(d.x * v, d.y * v, car.get_velocity().z))
    car.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-40.0, min(40.0, 2.5 * yaw_err))))


def _spine(scn, s):
    """The ego's route s m after the trigger point, extended straight back before it."""
    if s >= 0.0:
        return scn._route_at(s)
    t0 = scn._route_at(0.0)
    return carla.Transform(offset(t0, s), t0.rotation)


def _rear(car):
    tf = car.get_transform()
    f, ext = tf.get_forward_vector(), car.bounding_box.extent.x
    return carla.Location(tf.location.x - f.x * ext, tf.location.y - f.y * ext, tf.location.z)


def _smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _left_lane(wp):
    n = wp.get_left_lane()
    if n is None or n.lane_type != carla.LaneType.Driving or n.lane_id * wp.lane_id < 0:
        return None
    return n


class DriftIn(AtomicBehavior):
    def __init__(self, scn, car, h, s0, v, lat0, drift, near_m, name='DriftIn'):
        super().__init__(name)
        self._scn, self._c, self._h, self._s, self._v = scn, car, h, float(s0), float(v)
        self._lat0, self._drift, self._near = float(lat0), float(drift), float(near_m)
        self._tl, self._td = None, None

    def update(self):
        t = GameTime.get_time()
        self._s += self._v * (0.0 if self._tl is None else t - self._tl)
        self._tl = t
        ego = self._scn.ego_vehicles[0]
        if self._td is None and ahead_of(ego.get_transform(), _rear(self._c), ego.bounding_box.extent.x) < self._near:
            self._td = t
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving')
        lat = self._lat0
        if self._td is not None:
            el = t - self._td
            lat += self._drift * (_smooth(el / 3.5) - _smooth((el - 7.5) / 3.0))
        self._h['tail'] = _rear(self._c)
        self._h['rest'] = self._c.get_location()
        _steer(self._c, offset(_spine(self._scn, self._s + 8.0), 0.0, lat), self._v)
        return running()


class CutBack(AtomicBehavior):
    """Parked under the road until the ego, past the trigger point, is 20 m past the trigger point and moving; then set 35 m behind it
    in the left lane at v_fast (out of the forward cameras' view), it passes and cuts in."""

    def __init__(self, scn, car, h, lat0, v_fast, gap_m, v_low, name='CutBack'):
        super().__init__(name)
        self._scn, self._c, self._h, self._lat0 = scn, car, h, float(lat0)
        self._vf, self._gap, self._vl = float(v_fast), float(gap_m), float(v_low)
        self._s, self._tl, self._phase, self._tc, self._v = None, None, 'wait', None, float(v_fast)

    def update(self):
        t = GameTime.get_time()
        ego = self._scn.ego_vehicles[0]
        t0 = self._scn._route_at(0.0)
        f = t0.get_forward_vector()
        el_ = ego.get_location()
        es = (el_.x - t0.location.x) * f.x + (el_.y - t0.location.y) * f.y
        if self._phase == 'wait':
            ev = ego.get_velocity().length()
            if es < 20.0 or ev < 2.0:
                return running()
            self._vf = self._v = max(12.0, ev + 7.0)   # (urban experts crawl: a fixed 19 m/s came from nowhere)
            self._s, self._tl, self._phase = es - 35.0, t, 'pass'
            tf = _spine(self._scn, self._s)
            self._c.set_transform(carla.Transform(offset(tf, 0.0, self._lat0, 0.3), tf.rotation))
            self._c.set_simulate_physics(True)
            fv = tf.get_forward_vector()
            self._c.set_target_velocity(carla.Vector3D(fv.x * self._vf, fv.y * self._vf, 0.0))
            return running()
        dt = t - self._tl
        self._tl = t
        lat = self._lat0
        if self._phase == 'pass' and ahead_of(ego.get_transform(), _rear(self._c), ego.bounding_box.extent.x) >= self._gap:
            self._phase, self._tc = 'cut', t
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving')
        if self._phase in ('cut', 'brake'):
            el = t - self._tc
            lat = self._lat0 * (1.0 - _smooth(el / 1.6))
            if el > 2.0:
                self._phase = 'brake'
                self._v = max(self._vl, self._v - 5.5 * dt)
        self._s += self._v * dt
        self._h['tail'] = _rear(self._c)
        self._h['rest'] = self._c.get_location()
        _steer(self._c, offset(_spine(self._scn, self._s + 9.0), 0.0, lat), self._v)
        return running()


def _branch(wp, want):
    """Waypoints of the junction connector from wp (just before the junction) turning `want` (+1 right, -1 left, 0
    straight), then 30 m past it; None when the junction has no such turn."""
    for n in wp.next(3.0):
        path, cur = [n], n
        while cur.is_junction and len(path) < 60:
            nxt = cur.next(2.0)
            if not nxt:
                break
            cur = nxt[0]
            path.append(cur)
        for _ in range(15):
            nxt = cur.next(2.0)
            if not nxt:
                break
            cur = nxt[0]
            path.append(cur)
        turn = (path[-1].transform.rotation.yaw - wp.transform.rotation.yaw + 180.0) % 360.0 - 180.0
        if (want > 0 and 60.0 < turn < 120.0) or (want < 0 and -120.0 < turn < -60.0) or (want == 0 and abs(turn) < 25.0):
            return path
    return None


def _poly(points):
    out, s = [], 0.0
    for k, p in enumerate(points):
        s += p.distance(points[k - 1]) if k else 0.0
        out.append((s, p))
    return out


def _at(poly, s):
    for k in range(1, len(poly)):
        if poly[k][0] >= s:
            (s0, a), (s1, b) = poly[k - 1], poly[k]
            u = (s - s0) / max(1e-3, s1 - s0)
            return carla.Location(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, a.z + (b.z - a.z) * u)
    return poly[-1][1]


def _project(poly, point):
    """Project a position onto a lane centreline, returning metres along the lane."""
    best_error, best_s = float('inf'), 0.0
    for (s0, a), (s1, b) in zip(poly, poly[1:]):
        x, y = b.x - a.x, b.y - a.y
        if x == y == 0.0:
            continue
        u = max(0.0, min(1.0, ((point.x - a.x) * x + (point.y - a.y) * y) / (x * x + y * y)))
        error = (point.x - a.x - u * x) ** 2 + (point.y - a.y - u * y) ** 2
        if error < best_error:
            best_error, best_s = error, s0 + u * (s1 - s0)
    return best_s


class PolyDrive(AtomicBehavior):
    """A vehicle along a polyline at a speed profile [(s_from, v)], eased at accel/decel; onset once s passes onset_s."""

    def __init__(self, scn, car, h, poly, profile, decel=4.5, accel=2.0, onset_s=0.0, name='PolyDrive'):
        super().__init__(name)
        self._scn, self._c, self._h, self._p, self._s = scn, car, h, poly, 0.0
        self._prof, self._dec, self._acc, self._on = profile, float(decel), float(accel), float(onset_s)
        self._tl, self._v = None, float(profile[0][1])

    def update(self):
        t = GameTime.get_time()
        dt = 0.0 if self._tl is None else t - self._tl
        self._tl = t
        want = [v for s, v in self._prof if self._s >= s][-1]
        self._v = max(want, self._v - self._dec * dt) if want < self._v else min(want, self._v + self._acc * dt)
        self._s += self._v * dt
        if self._h.get('onset_frame') is None and self._s >= self._on:
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving')
        self._h['progress_s'] = self._s
        self._h['tail'] = _rear(self._c)
        self._h['rest'] = self._c.get_location()
        _steer(self._c, _at(self._p, self._s + 6.0), self._v)
        return running()


def build_drift_in(scn, cs, a, m, ctx):
    along = ctx['along']
    tf, wp = _frame(scn, along)
    ln = _left_lane(wp)
    if ln is None:
        raise ValueError('drift_in: no lane left of the ego lane at {:.0f} m'.format(along))
    lat0 = -0.5 * (wp.lane_width + ln.lane_width)
    car = scn._spawn(dict(a, asset=a.get('asset') or 'vehicle.tesla.model3'), carla.Transform(offset(tf, 0.0, lat0, 0.3), tf.rotation))
    cs._lights(car, 'Position', 'LowBeam')
    v = float(m.get('speed_ms', 9.0))
    h = scn._hazard(dict(a, asset=car.type_id), car, tf.location, tf.location, tf.get_forward_vector(), tf.location, 'drift_in')
    h.update(tail=None, drivable=False, source_info={'speed_ms': v, 'drift_m': float(m.get('drift_m', 1.7))})
    return car, h, DriftIn(scn, car, h, along, v, lat0, float(m.get('drift_m', 1.7)), float(m.get('near_m', 8.0))), tf.location


def build_cut_back(scn, cs, a, m, ctx):
    tf, wp = _frame(scn, 0.0)
    ln = _left_lane(wp)
    if ln is None:
        raise ValueError('cut_back: no lane left of the ego lane')
    lat0 = -0.5 * (wp.lane_width + ln.lane_width)
    car = scn._spawn(dict(a, asset=a.get('asset') or 'vehicle.dodge.charger'),
                     carla.Transform(offset(tf, -30.0, lat0, -60.0), tf.rotation))
    car.set_simulate_physics(False)   # parked under the road until it is placed
    cs._lights(car, 'Position', 'LowBeam')
    h = scn._hazard(dict(a, asset=car.type_id), car, tf.location, tf.location, tf.get_forward_vector(), tf.location, 'cut_back')
    h.update(tail=None, drivable=False, source_info={'gap_m': float(m.get('gap_m', 5.0)), 'v_fast_ms': float(m.get('v_fast_ms', 19.0))})
    return car, h, CutBack(scn, car, h, lat0, float(m.get('v_fast_ms', 19.0)), float(m.get('gap_m', 5.0)),
                           float(m.get('v_low_ms', 4.0))), tf.location


def _entry_wp(scn):
    _, entry, _, _ = scn._junction()
    return scn._map.get_waypoint(scn._route_at(entry - 2.0).location), entry


def build_lead_turn(scn, cs, a, m, ctx):
    ewp, entry = _entry_wp(scn)
    side = 1 if m.get('turn', 'right') == 'right' else -1
    br, turned = _branch(ewp, side), side
    if br is None:
        br, turned = _branch(ewp, -side), -side
    if br is None:
        raise ValueError('lead_turn: the junction has no turn off the ego road')
    s0 = entry - float(m.get('lead_m', 45.0))
    pts = [_spine(scn, s0 + 2.0 * k).location for k in range(int((entry - 2.0 - s0) / 2.0) + 1)]
    pts += [w.transform.location for w in br]
    poly = _poly(pts)
    tf0 = _spine(scn, s0)
    car = scn._spawn(dict(a, asset=a.get('asset') or 'vehicle.lincoln.mkz'), carla.Transform(offset(tf0, 0.0, 0.0, 0.3), tf0.rotation))
    cs._lights(car, 'Position', 'LowBeam')
    brake_at = (entry - s0) - float(m.get('brake_before_m', 20.0))
    prof = [(0.0, float(m.get('speed_ms', 10.0))), (brake_at, float(m.get('turn_ms', 3.5))), (poly[-1][0] - 20.0, 7.0)]
    h = scn._hazard(dict(a, asset=car.type_id), car, tf0.location, tf0.location, tf0.get_forward_vector(), tf0.location, 'lead_turn')
    h.update(tail=None, drivable=False, source_info={'turn': 'right' if turned > 0 else 'left', 'indicator': False})
    return car, h, PolyDrive(scn, car, h, poly, prof, decel=float(m.get('decel', 5.0)), onset_s=brake_at), tf0.location


class RideFromBehind(AtomicBehavior):
    """Parked under the road until the ego is trig_m from the junction; then set back_m behind it at the right edge of
    its lane (behind the forward cameras) and riding the polyline at speed: it comes up on the ego's inside as the ego
    slows for its right turn (the right hook)."""

    def __init__(self, scn, bike, h, poly, s_entry, speed, trig_m, back_m, name='RideFromBehind'):
        super().__init__(name)
        self._scn, self._b, self._h, self._p, self._se = scn, bike, h, poly, float(s_entry)
        self._v, self._trig, self._back = float(speed), float(trig_m), float(back_m)
        self._s, self._tl = None, None

    def update(self):
        t = GameTime.get_time()
        ego = self._scn.ego_vehicles[0]
        if self._s is None:
            e = _at(self._p, self._se)
            el = ego.get_location()
            d = math.hypot(e.x - el.x, e.y - el.y)
            if d > self._trig:
                return running()
            self._s, self._tl = max(0.0, self._se - d - self._back), t
            p0, p1 = _at(self._p, self._s), _at(self._p, self._s + 2.0)
            yaw = math.degrees(math.atan2(p1.y - p0.y, p1.x - p0.x))
            self._b.set_transform(carla.Transform(carla.Location(p0.x, p0.y, p0.z + 0.3), carla.Rotation(yaw=yaw)))
            self._b.set_simulate_physics(True)
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving')
        self._s += self._v * (t - self._tl)
        self._tl = t
        self._h['progress_s'] = self._s
        self._h['tail'] = _rear(self._b)
        self._h['rest'] = self._b.get_location()
        _steer(self._b, _at(self._p, self._s + 5.0), self._v)
        return running()


class RideAlong(AtomicBehavior):
    """The right-hook cyclist, there from the first frame at the right edge of the ego's lane lead_m ahead of the ego's
    centre, pacing the ego along its own polyline (the ego's route, then straight on through the junction): its speed is
    the ego's plus a pull towards lead_m ahead (at most v_max), so whatever the ego's speed it is beside the ego's front
    when the ego reaches the turn. Once the ego is leave_m from the junction it rides straight on at v_leave or more and
    goes. (Review: 'it should be here from start ... if ego is fast cyclist should be fast, if ego is slow
    cyclist should be slow such that the cyclist is always blocking the turn (and then cyclist leaves of course)'.)"""

    def __init__(self, scn, bike, h, poly, s_entry, lead_m=4.5, leave_m=6.0, v_leave=5.0, v_max=14.0, name='RideAlong'):
        super().__init__(name)
        self._scn, self._b, self._h, self._p, self._se = scn, bike, h, poly, float(s_entry)
        self._lead, self._leave, self._vl, self._vmax = float(lead_m), float(leave_m), float(v_leave), float(v_max)
        self._s, self._tl, self._gone, self._v = None, None, False, 0.0

    def _ego_s(self):
        e = self._scn.ego_vehicles[0].get_location()
        k = min(range(len(self._p)), key=lambda i: (self._p[i][1].x - e.x) ** 2 + (self._p[i][1].y - e.y) ** 2)
        return self._p[k][0]

    def update(self):
        t = GameTime.get_time()
        ego = self._scn.ego_vehicles[0]
        es = self._ego_s()
        if self._s is None:   # from where the bike is (it waited at its spawn while the trigger held it: out of view)
            b = self._b.get_location()
            k = min(range(len(self._p)), key=lambda i: (self._p[i][1].x - b.x) ** 2 + (self._p[i][1].y - b.y) ** 2)
            self._s, self._tl = self._p[k][0], t
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving')
        dt = t - self._tl
        self._tl = t
        if not self._gone and es >= self._se - self._leave:
            self._gone = True
        ev = ego.get_velocity().length()
        self._t0 = getattr(self, '_t0', None) or t
        # (a stopped ego does not stop the cyclist: SimLingo waited behind it, it waited for SimLingo: blocked)
        self._moved = getattr(self, '_moved', False) or ev > 2.0 or t - self._t0 > 2.0
        if self._gone:
            want = max(self._vl, self._v)
        else:
            want = max(3.0 if self._moved else 0.0,   # a cyclist does not stop because a car does (SimLingo waited 38 s)
                       min(self._vmax, ev + 1.2 * (es + self._lead - self._s)))
        self._v += max(-4.0 * dt, min(5.0 * dt, want - self._v))   # (3 m/s2: it fell behind the expert, out of view)
        self._s += self._v * dt
        self._h['progress_s'] = self._s
        self._h['tail'] = _rear(self._b)
        self._h['rest'] = self._b.get_location()
        _steer(self._b, _at(self._p, self._s + 5.0), self._v)
        return running()


def build_ride_straight(scn, cs, a, m, ctx):
    ewp, entry = _entry_wp(scn)
    br = _branch(ewp, 0)
    trig = float(((scn._spec.get('trigger') or {}).get('distance_from_start_m')) or 14.0)
    s0 = -trig - 2.0   # from just behind the ego's start
    # on the road: in the middle of the shoulder or parking strip at the
    # ego lane's right (no map has a painted bike lane: tools/bikelane_probe.py), else just past the lane's edge line
    rl = ewp.get_right_lane()
    if rl is not None and rl.lane_type in (carla.LaneType.Biking, carla.LaneType.Shoulder, carla.LaneType.Parking) \
            and rl.lane_width >= 1.0:
        lat = 0.5 * ewp.lane_width + 0.5 * rl.lane_width
    else:
        lat = 0.5 * ewp.lane_width + float(m.get('edge_m', 0.35))
    pts = [offset(_spine(scn, s0 + 2.0 * k), 0.0, lat) for k in range(int((entry - 2.0 - s0) / 2.0) + 1)]
    if br is not None:
        pts += [offset(w.transform, 0.0, lat) for w in br]
    else:
        e = _spine(scn, entry - 2.0)
        pts += [offset(e, 2.0 * k, lat) for k in range(1, 30)]
    poly = _poly(pts)
    lead = float(m.get('lead_m', 4.5))
    # just ahead of where the ego is when the scenario starts (its trigger point, trig + 2 m along the polyline)
    p0, p1 = _at(poly, trig + 2.0 + lead), _at(poly, trig + 4.0 + lead)
    yaw = math.degrees(math.atan2(p1.y - p0.y, p1.x - p0.x))
    bike = scn._spawn(dict(a, asset=a.get('asset') or 'vehicle.bh.crossbike'),
                      carla.Transform(carla.Location(p0.x, p0.y, p0.z + 0.3), carla.Rotation(yaw=yaw)))
    h = scn._hazard(dict(a, asset=bike.type_id), bike, p0, p0, _spine(scn, 0.0).get_forward_vector(), p0, 'ride_straight')
    h.update(tail=None, drivable=False, conflict_s=(entry - s0) + float(m.get('conflict_m', 6.0)),
             hold_at=_spine(scn, entry - 1.0).location, source_info={'lead_m': lead, 'paces_ego': True})
    # from the first tick, not from the trigger point (the ego passed the waiting bike at 10 m/s, which then rode
    # behind it, out of view, for the whole run)
    scn._extra.append(RideAlong(scn, bike, h, poly, entry - s0, lead, float(m.get('leave_m', 6.0)),
                                float(m.get('v_leave', 5.0))))
    return bike, h, None, _spine(scn, entry).location


class StopRunner(AtomicBehavior):
    """NHTSA 24: a car runs its STOP sign across the ego's path. Parked under the road until the ego is trig_ttc_s from
    the conflict (its time along the route at its speed, at least 3 m/s); then set on its side street, out of the ego's
    view, v * (ego TTC - lead_s) m before the conflict, and driven along its path at constant speed (re-timed to the
    ego's TTC until commit_s before the conflict, then held), never slowing at its stop line: at the conflict lead_s
    before the ego, whatever the ego's speed. (junction_cross capped this car's speed: stoprun-0001, 4 Dec.)"""

    def __init__(self, scn, car, h, poly, s_conf, conflict, v, lead_s, trig_ttc_s, commit_s=2.0, name='StopRunner'):
        super().__init__(name)
        self._scn, self._c, self._h, self._p, self._sc, self._conf = scn, car, h, poly, float(s_conf), conflict
        self._v0, self._lead, self._trig, self._commit = float(v), float(lead_s), float(trig_ttc_s), float(commit_s)
        self._s, self._tl, self._v, self._held = None, None, float(v), False

    def _ego_ttc(self):
        ego = self._scn.ego_vehicles[0]
        tf = ego.get_transform()
        d = ahead_of(tf, self._conf, ego.bounding_box.extent.x)
        return d / max(ego.get_velocity().length(), 3.0), d

    def update(self):
        t = GameTime.get_time()
        ttc, d = self._ego_ttc()
        if self._s is None:
            if d < 0.0 or (ttc > self._trig and d > 25.0):   # (or within 25 m: SimLingo stopped short, waiting)
                return running()
            self._s = max(0.0, self._sc - self._v0 * max(ttc - self._lead, 0.5))
            self._tl = t
            p0, p1 = _at(self._p, self._s), _at(self._p, self._s + 2.0)
            yaw = math.degrees(math.atan2(p1.y - p0.y, p1.x - p0.x))
            self._c.set_transform(carla.Transform(carla.Location(p0.x, p0.y, p0.z + 0.3), carla.Rotation(yaw=yaw)))
            self._c.set_simulate_physics(True)
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving')
        dt = t - self._tl
        self._tl = t
        left = self._sc - self._s
        if not self._held and left > self._v * self._commit and d > 0.0:
            self._v = max(0.7 * self._v0, min(1.4 * self._v0, left / max(ttc - self._lead, 0.3)))
        else:
            self._held = True
        self._s += self._v * dt
        self._h['progress_s'] = self._s
        self._h['rest'] = self._c.get_location()
        _steer(self._c, _at(self._p, self._s + 6.0), self._v)
        return running()


def build_stop_runner(scn, cs, a, m, ctx):
    j, entry, center, _ = scn._junction()
    ewp = scn._map.get_waypoint(scn._route_at(entry - 2.0).location)
    yaw0 = ewp.transform.rotation.yaw
    side = 1.0 if m.get('from', 'left') == 'left' else -1.0   # from the left: heading to the ego's right (+90)
    best = None
    for s_wp, e_wp in j.get_waypoints(carla.LaneType.Driving):
        d = (s_wp.transform.rotation.yaw - yaw0 + 180.0) % 360.0 - 180.0
        turn = (e_wp.transform.rotation.yaw - s_wp.transform.rotation.yaw + 180.0) % 360.0 - 180.0
        if abs(d - 90.0 * side) < 25.0 and abs(turn) < 20.0:
            best = (s_wp, e_wp)
            break
    if best is None:
        raise ValueError('stop_runner: no straight crossing from the {} at junction {}'.format(m.get('from', 'left'), j.id))
    s_wp, e_wp = best
    back, pts = [], []
    w_ = s_wp
    for _ in range(int(float(m.get('approach_m', 90.0)) / 2.0)):
        pr = w_.previous(2.0)
        if not pr:
            break
        w_ = pr[0]
        back.append(w_.transform.location)
    pts = list(reversed(back)) + [s_wp.transform.location]
    w_ = s_wp
    for _ in range(60):
        nx = w_.next(2.0)
        if not nx:
            break
        w_ = nx[0]
        pts.append(w_.transform.location)
    poly = _poly(pts)
    route_c = scn._route_at(center).location
    k = min(range(len(poly)), key=lambda i: poly[i][1].distance(route_c))
    s_conf, conflict = poly[k][0], poly[k][1]
    car = scn._spawn(dict(a, asset=a.get('asset') or 'vehicle.nissan.patrol'),
                     carla.Transform(carla.Location(pts[0].x, pts[0].y, pts[0].z - 40.0), carla.Rotation()))
    car.set_simulate_physics(False)
    cs._lights(car, 'Position', 'LowBeam')
    h = scn._hazard(dict(a, asset=car.type_id), car, conflict, pts[0], ewp.transform.get_forward_vector(), conflict, 'stop_runner')
    h.update(drivable=False, conflict_s=s_conf, hold_at=scn._route_at(entry - 1.0).location,
             source_info={'from': m.get('from', 'left'), 'speed_ms': float(m.get('speed_ms', 14.0)),
                          'lead_s': float(m.get('lead_s', 0.4)), 'junction_id': j.id})
    return car, h, StopRunner(scn, car, h, poly, s_conf, conflict, float(m.get('speed_ms', 14.0)), float(m.get('lead_s', 0.4)),
                              float(m.get('trig_ttc_s', 6.0))), conflict


def expert_stop_runner(agent, h, route_points, target_speed, brake, reduced):
    """Yield to the car running its stop: once it is on its way and not yet past the conflict, hold before the junction."""
    if h.get('progress_s') is None or h['progress_s'] > h['conflict_s'] + 6.0:
        return target_speed, brake, reduced
    return stop_short(agent, route_points, h['hold_at'], 1.0, target_speed, brake, reduced, 'stop runner', h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


def expert_vehicle_ahead(agent, h, route_points, target_speed, brake, reduced):
    """Keep behind a car in (or coming into) the ego's lane ahead: a stop-short on its rear, margin 5 m."""
    if h.get('tail') is None:
        return None
    res = agent._hazard_distance_on_route(route_points, h['tail'])
    if res is None or res[0] <= 0.0 or res[1] > 2.2:
        return None
    return stop_short(agent, route_points, h['tail'], 5.0, target_speed, brake, reduced, h.get('source'), h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


def expert_hook(agent, h, route_points, target_speed, brake, reduced):
    """Turning right: drive on beside the cyclist (it rides on the lane's edge line), then wait before the junction
    until it is past the turn."""
    if h.get('progress_s') is None or h['progress_s'] > h['conflict_s'] + 4.0:
        return target_speed, brake, reduced
    return stop_short(agent, route_points, h['hold_at'], 1.0, target_speed, brake, reduced, 'right hook', h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


def suitable_two_lanes(world, path, a, trig0, reject):
    """A lane in the ego's direction on its left; straight from the trigger to 150 m past the place, no junction."""
    x0 = _x0(a, 60.0)
    if not _straight(path, int(trig0 / 2.0), int((trig0 + x0 + 150.0) / 2.0), 8.0, reject, 'two lanes'):
        return False
    if _left_lane(path[int((trig0 + x0) / 2.0)]) is None or _left_lane(path[int(trig0 / 2.0)]) is None:
        reject['two lanes: no lane on the left'] += 1
        return False
    return True


BUILDERS = {'drift_in': build_drift_in, 'cut_back': build_cut_back, 'lead_turn': build_lead_turn,
            'ride_straight': build_ride_straight}
EXPERT = {'drift_in': expert_vehicle_ahead, 'cut_back': expert_vehicle_ahead, 'lead_turn': expert_vehicle_ahead,
          'ride_straight': expert_hook}
SUITABLE = {'drift_in': suitable_two_lanes, 'cut_back': suitable_two_lanes}
SPOT = {'drift_in': _spot(60.0), 'cut_back': _spot(60.0)}
ONSET_WORDS = {'drift_in': ('', 'drifting car'), 'cut_back': ('', 'cut in'), 'lead_turn': ('', 'lead car turns'),
               'ride_straight': ('', 'cyclist on the right')}
BUILDERS['stop_runner'] = build_stop_runner
EXPERT['stop_runner'] = expert_stop_runner
ONSET_WORDS['stop_runner'] = ('', 'car runs its stop')
