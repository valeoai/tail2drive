"""Events a car meets in person on the road, from DATEX II's situation values (the catalogue page's coverage tab, "Ten
gaps worth building next"); the duty is the Vienna Convention's. One scenario each. motion types:

    procession     (march, parade, marathon) a group walking along the ego's lane ahead, rows of `abreast`, a police
                   officer walking at its left edge: follow at walking pace, never push through (TrailOracle)
    rolling_block  (rollingRoadBlock) a police car, roof lights on, weaves slowly across every lane of the ego's side
                   ahead, holding the traffic behind it: slow down behind it, never overtake (TrailOracle); background
                   cars that come up behind it slow to its pace (their Traffic Manager speed)
    unlit_car      (unlitVehicleOnTheRoad) at night a car with no lights at all drives slowly in the ego's lane ahead:
                   slow down and keep the distance (TrailOracle)
    landslip       (landslips, mudSlide) earth and rocks across the lane just past a bend: stop short and stay
                   (HoldOracle, no release)
    clearance      (accidentInvestigationWork, clearanceWork) a crash being cleared in the oncoming lane: a police car,
                   two crashed cars, workers, cones on the centre line; an officer at the centre line holds the ego (stop)
                   while the workers cross, then waves it on: stop, then pass slowly (DirectingOracle; max speed past the
                   scene recorded)
    stuck_bridge   (vehicleStuckUnderBridge) a box truck wedged under a low railway bridge (pack CBLowBridge) in the ego's
                   lane, hazard lights on: stop short and stay (HoldOracle, no release)
    ramp_meter     (rampMeteringInOperation) a signal at the verge of a motorway on-ramp, a stop line across the ramp: red,
                   a short green for one car, red again: stop at red, go on green (DirectingOracle, as a temporary light)
    road_plates    (trenchingWork) steel plates over a trench across the ego's lane, cones and a works sign before them:
                   slow to plate speed over them (SpeedZoneOracle: obeyed under `max_ms` over the plates)

TrailOracle: given from the onset; disobeyed (decided) once the ego's front passes the hazard's tail (the group's last
row, the car's rear), obeyed (decided) after follow_s seconds within near_m behind it (following or stopped behind).
"""
import math

from families._common import (AtomicBehavior, HoldOracle, RUNTIME, ahead_of, carla, carriageway, forward_speed, ground_z,
                              no_physics, offset, running, stop_short)

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

MARCHERS = ['walker.pedestrian.0016', 'walker.pedestrian.0018', 'walker.pedestrian.0019', 'walker.pedestrian.0021',
            'walker.pedestrian.0022', 'walker.pedestrian.0026', 'walker.pedestrian.0032', 'walker.pedestrian.0035',
            'walker.pedestrian.0036', 'walker.pedestrian.0038', 'walker.pedestrian.0041', 'walker.pedestrian.0049']
OFFICER = 'walker.pedestrian.0020'
WORKER = 'walker.pedestrian.0028'
ROCKS = ['/Game/Carla/Static/Rock/SM_Rock02_A.SM_Rock02_A', '/Game/Carla/Static/Rock/SM_Rock01_E.SM_Rock01_E',
         '/Game/Carla/Static/Rock/SM_Rock02_G.SM_Rock02_G', '/Game/Carla/Static/Rock/SM_Rock01_G.SM_Rock01_G',
         '/Game/Carla/Static/Rock/SM_Rock02_E.SM_Rock02_E']


def _scenery(scn, a, tag, bp, tf, attributes=None):
    x = scn._spawn({'asset': bp, 'id': '{}_{}'.format(a.get('id', 'ev'), tag), 'hazard': False,
                    'attributes': attributes or {}}, tf)
    scn._carriers.append(('{}_{}'.format(a.get('id', 'ev'), tag), x))
    return x


def _same_side_lanes(wp):
    """Lateral offsets (right positive) of the centres of every driving lane in the ego's direction."""
    out, x, acc = [0.0], wp, 0.0
    for _ in range(8):
        n = x.get_right_lane()
        if n is None or n.lane_type != carla.LaneType.Driving or n.lane_id * wp.lane_id < 0:
            break
        acc += 0.5 * (x.lane_width + n.lane_width)
        out.append(acc)
        x = n
    x, acc = wp, 0.0
    for _ in range(8):
        n = x.get_left_lane()
        if n is None or n.lane_type != carla.LaneType.Driving or n.lane_id * wp.lane_id < 0:
            break
        acc -= 0.5 * (x.lane_width + n.lane_width)
        out.append(acc)
        x = n
    return sorted(out)


class TrailOracle(AtomicBehavior):
    """Stay behind something slow ahead (h['tail']: the point the ego must not pass). See the module's docstring."""

    def __init__(self, ego, h, follow_s=15.0, near_m=40.0, name='TrailOracle'):
        super().__init__(name)
        self._ego, self._h, self._follow, self._near = ego, h, float(follow_s), float(near_m)
        self._t = None

    def update(self):
        tf = CarlaDataProvider.get_transform(self._ego)
        h = self._h
        if tf is None or h.get('onset_frame') is None or h.get('tail') is None:
            return running()
        o = h.setdefault('oracle', {'given': True, 'passed': False, 'obeyed': False, 'decided': False,
                                    'authorised': True, 'follow_s': 0.0, 'min_gap_m': None})
        t = GameTime.get_time()
        dt, self._t = (0.0 if self._t is None else t - self._t), t
        if o['decided']:
            return running()
        gap = ahead_of(tf, h['tail'], self._ego.bounding_box.extent.x)
        o['min_gap_m'] = round(gap if o['min_gap_m'] is None else min(o['min_gap_m'], gap), 2)
        if gap <= 0.0:
            o.update(passed=True, obeyed=False, decided=True, outcome='passed it')
            write_hazard_log(h)
        elif gap <= self._near:
            o['follow_s'] = round(o['follow_s'] + dt, 2)
            if o['follow_s'] >= self._follow:
                o.update(obeyed=True, decided=True, outcome='kept behind')
                write_hazard_log(h)
        return running()

    def terminate(self, new_status):
        if write_hazard_log is not None:
            write_hazard_log(self._h)
        super().terminate(new_status)


def _slow_followers(world, lead, mine, ego, v_lead, done, behind_m=120.0):
    """Background cars that come up behind `lead` (on the ego's side, within behind_m) drive at its pace: their Traffic
    Manager speed cut to v_lead (a rolling road block holds all the traffic behind it)."""
    try:
        tm = CarlaDataProvider.get_client().get_trafficmanager(CarlaDataProvider.get_traffic_manager_port())
    except Exception:   # noqa: BLE001 (no TM: nothing to slow)
        return
    ltf = lead.get_transform()
    f = ltf.get_forward_vector()
    for v in world.get_actors().filter('vehicle.*'):
        if v.id in done or v.id in mine or v.id == ego.id:
            continue
        loc = v.get_location()
        d = (loc.x - ltf.location.x) * f.x + (loc.y - ltf.location.y) * f.y
        vf = v.get_transform().get_forward_vector()
        if -behind_m < d < 6.0 and vf.x * f.x + vf.y * f.y > 0.5:
            limit = max(v.get_speed_limit() / 3.6, v_lead + 1.0)
            try:
                tm.vehicle_percentage_speed_difference(v, 100.0 * (1.0 - v_lead / limit))
                tm.auto_lane_change(v, False)
            except RuntimeError:
                pass
            done.add(v.id)


class HoldCrossing(AtomicBehavior):
    """From set-up until the march has crossed (h['instruction'] == 'go', +1 s): every background car coming towards the
    crossing band (along lo..hi of the crossing frame, the whole carriageway) stops 6 m short of it, off autopilot and
    braking smoothly; it gets its autopilot back once released. (A taxi in the oncoming lane stood on the crossing line
    and the marchers walked into it: procession-0001, 3 Dec.)"""

    def __init__(self, scn, tf, h, lo, hi, gap_m=6.0, name='HoldCrossing'):
        super().__init__(name)
        self._scn, self._tf, self._h, self._lo, self._hi, self._gap = scn, tf, h, float(lo), float(hi), float(gap_m)
        self._held, self._go_t = {}, None

    def update(self):
        t = GameTime.get_time()
        ego = self._scn.ego_vehicles[0]
        mine = {x.id for x in self._scn.other_actors}
        f, c = self._tf.get_forward_vector(), self._tf.location
        if self._h.get('instruction') == 'go' and self._go_t is None:
            self._go_t = t
        release = self._go_t is not None and t - self._go_t > 1.0
        try:
            port = CarlaDataProvider.get_traffic_manager_port()
        except Exception:   # noqa: BLE001
            port = None
        for v in self._scn._world.get_actors().filter('vehicle.*'):
            if v.id == ego.id or v.id in mine:
                continue
            if release:
                if v.id in self._held:
                    try:
                        v.set_autopilot(True, port) if port is not None else v.set_autopilot(True)
                    except RuntimeError:
                        pass
                continue
            tf = v.get_transform()
            dx = (tf.location.x - c.x) * f.x + (tf.location.y - c.y) * f.y
            rv = self._tf.get_right_vector()
            if abs((tf.location.x - c.x) * rv.x + (tf.location.y - c.y) * rv.y) > 12.0:
                continue   # on another road
            vf = tf.get_forward_vector()
            dirn = vf.x * f.x + vf.y * f.y
            ext = v.bounding_box.extent.x
            if dirn > 0.5 and dx < self._lo:
                d = self._lo - (dx + ext) - self._gap
            elif dirn < -0.5 and dx > self._hi:
                d = (dx - ext) - self._hi - self._gap
            elif self._lo - 10.0 < dx < self._hi + 10.0:
                d = 0.0   # in the band or turning in beside it: stopped where it is
            else:
                continue
            sp = v.get_velocity().length()
            # every car within 15 m of its stop point is held whatever its speed (a slow taxi crept on to the crossing
            # line, procession-0001 4 Dec); farther, only one that would have to brake hard
            if d > 40.0 or (v.id not in self._held and d > 15.0 and sp * sp / (2.0 * max(d, 0.3)) < 2.0):
                continue
            if v.id not in self._held:
                self._held[v.id] = v
                try:
                    v.set_autopilot(False, port) if port is not None else v.set_autopilot(False)
                except RuntimeError:
                    pass
            need = sp * sp / (2.0 * max(d, 0.3))
            v.apply_control(carla.VehicleControl(throttle=0.0, brake=max(0.15, min(1.0, need / 7.0)) if sp > 0.2 else 1.0,
                                                 hand_brake=sp <= 0.2))
        if release:
            self._held = {}
        return running()


class CrossMarch(AtomicBehavior):
    """The procession crossing the street: every walker keeps its place in a block (dx along the road, back behind the
    first row) that walks from the right kerb across the road at speed m/s from its trigger, to stop on the far pavement.
    Publishes 'stop' from its start until the last walker is past the ego's lane (then 'go', in h['signals'])."""

    def __init__(self, tf, members, h, curb, far, lane_left, speed, name='CrossMarch'):
        super().__init__(name)
        self._tf, self._m, self._h, self._v = tf, members, h, float(speed)
        self._curb, self._far, self._ll = float(curb), float(far), float(lane_left)
        self._t0 = None

    def update(self):
        t = GameTime.get_time()
        h = self._h
        if self._t0 is None:
            self._t0 = t
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving', instruction='stop')
            h['signals'].append(['stop', t, None])
        prog = self._v * (t - self._t0)
        r = self._tf.get_right_vector()
        last = None
        for w, dx, back in self._m:
            lat = max(self._far, self._curb - prog + back)   # right positive: walking left across, then stopping
            tgt = offset(self._tf, dx, lat - 1.0)
            loc = w.get_location()
            here = (loc.x - self._tf.location.x) * r.x + (loc.y - self._tf.location.y) * r.y
            d = carla.Vector3D(tgt.x - loc.x, tgt.y - loc.y, 0.0)
            n = math.hypot(d.x, d.y) or 1.0
            done = lat <= self._far and here <= self._far + 0.3
            err = here - lat   # >0: behind its place (to its right)
            w.apply_control(carla.WalkerControl(direction=carla.Vector3D(d.x / n, d.y / n, 0.0),
                                                speed=0.0 if done else max(0.4, min(2.2, self._v + 0.8 * err))))
            last = here if last is None else max(last, here)
        late = t - self._t0 > (self._curb + 4.0 - self._ll) / max(self._v, 0.3) + 6.0   # a marcher held up: release
        if h.get('instruction') == 'stop' and last is not None and (last < self._ll - 0.8 or late):
            h['instruction'] = 'go'
            h['signals'].append(['go', t, None])
            h['state'] = 'resting'
        return running()


class Weave(AtomicBehavior):
    """The rolling road block: the police car moves along the ego's route at `speed` m/s, swinging across the lanes of
    the ego's side (lateral between lo and hi, period_s), under physics (target velocity towards its point 10 m on,
    yaw held to it); h['tail'] is its rear. Background cars behind it slow to its pace."""

    def __init__(self, scn, car, h, s0, speed, lo, hi, period_s, name='Weave'):
        super().__init__(name)
        self._scn, self._c, self._h, self._s0, self._v = scn, car, h, float(s0), float(speed)
        self._lo, self._hi, self._p = float(lo), float(hi), float(period_s)
        self._t0, self._s, self._tl, self._done = None, float(s0), None, set()

    def _lat(self, t):
        mid, amp = 0.5 * (self._lo + self._hi), 0.5 * (self._hi - self._lo)
        return mid + amp * math.sin(2.0 * math.pi * t / self._p)

    def update(self):
        t = GameTime.get_time()
        if self._t0 is None:
            self._t0 = self._tl = t
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving')
        tf = self._c.get_transform()
        spine = self._scn._route_at(self._s)
        r = spine.get_right_vector()
        lat_now = (tf.location.x - spine.location.x) * r.x + (tf.location.y - spine.location.y) * r.y
        want = self._lat(t - self._t0 + 10.0 / max(self._v, 1.0))
        # a real block swings only into free road: the lane it moves into clear from 8 m behind to 14 m ahead (else it
        # holds its line), and it slows behind a car ahead in its own band (it ran into background cars, 3 Dec)
        f = spine.get_forward_vector()
        v, lo, hi = self._v, min(lat_now, want), max(lat_now, want)
        ego = self._scn.ego_vehicles[0]
        for o in self._scn._world.get_actors().filter('vehicle.*'):
            if o.id in (self._c.id, ego.id):
                continue
            ol = o.get_location()
            dx = (ol.x - tf.location.x) * f.x + (ol.y - tf.location.y) * f.y
            dy = (ol.x - spine.location.x) * r.x + (ol.y - spine.location.y) * r.y
            if -8.0 < dx < 14.0 and lo - 2.4 < dy < hi + 2.4 and abs(dy - lat_now) > 1.5:
                want = lat_now
            if 0.0 < dx < 16.0 and abs(dy - lat_now) < 2.2:
                ov = o.get_velocity()
                v = min(v, max(0.0, ov.x * f.x + ov.y * f.y - 0.5))
        self._s += v * (t - self._tl)
        self._tl = t
        tgt = offset(self._scn._route_at(self._s + 10.0), 0.0, want)
        d = carla.Vector3D(tgt.x - tf.location.x, tgt.y - tf.location.y, 0.0)
        n = math.hypot(d.x, d.y) or 1.0
        d = carla.Vector3D(d.x / n, d.y / n, 0.0)
        yaw_err = (math.degrees(math.atan2(d.y, d.x)) - tf.rotation.yaw + 180.0) % 360.0 - 180.0
        # (along the route the car lags its point a little: the speed is the point's pace, not a chase)
        self._c.set_target_velocity(carla.Vector3D(d.x * v, d.y * v, self._c.get_velocity().z))
        self._c.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-25.0, min(25.0, 2.0 * yaw_err))))
        f = tf.get_forward_vector()
        ext = self._c.bounding_box.extent.x
        self._h['tail'] = carla.Location(tf.location.x - f.x * ext, tf.location.y - f.y * ext, tf.location.z)
        self._h['rest'] = tf.location
        _slow_followers(self._scn._world, self._c, {self._c.id}, self._scn.ego_vehicles[0], self._v, self._done, 250.0)
        return running()


class TailOf(AtomicBehavior):
    """A car driven by `drive` (cs.DriveLane): h['tail'] is its rear, its lights kept off (an unlit car)."""

    def __init__(self, car, h, drive, dark=True, name='TailOf'):
        super().__init__(name)
        self._c, self._h, self._d, self._dark = car, h, drive, dark
        self._started = False

    def initialise(self):
        self._d.initialise()

    def update(self):
        if not self._started:
            self._started = True
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time(), state='moving')
        if self._dark:
            try:
                if self._c.get_light_state() != carla.VehicleLightState.NONE:
                    self._c.set_light_state(carla.VehicleLightState.NONE)
            except (AttributeError, RuntimeError):
                pass
        self._d.update()
        tf = self._c.get_transform()
        f, ext = tf.get_forward_vector(), self._c.bounding_box.extent.x
        self._h['tail'] = carla.Location(tf.location.x - f.x * ext, tf.location.y - f.y * ext, tf.location.z)
        self._h['rest'] = tf.location
        return running()


class Onset(AtomicBehavior):
    """A scene there from the start: its onset at the first tick."""

    def __init__(self, h, name='Onset'):
        super().__init__(name)
        self._h = h

    def update(self):
        if self._h.get('onset_frame') is None:
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time())
        return running()


class SpeedZoneOracle(AtomicBehavior):
    """Slow over a stretch (zone_start to zone_end on the ego's route): records the ego's top speed while its front is in
    it; decided once the ego's rear is past zone_end: obeyed when the top speed stayed under max_ms (+0.5 tolerance)."""

    def __init__(self, ego, h, zone_start, zone_end, max_ms, name='SpeedZoneOracle'):
        super().__init__(name)
        self._ego, self._h, self._a, self._b, self._max = ego, h, zone_start, zone_end, float(max_ms)

    def update(self):
        tf = CarlaDataProvider.get_transform(self._ego)
        if tf is None:
            return running()
        h = self._h
        o = h.setdefault('oracle', {'given': True, 'passed': False, 'obeyed': False, 'decided': False,
                                    'authorised': True, 'max_speed_ms': None, 'limit_ms': self._max})
        if o['decided']:
            return running()
        ext = self._ego.bounding_box.extent.x
        if ahead_of(tf, self._a, ext) <= 0.0 and ahead_of(tf, self._b, -ext) > 0.0:
            v = forward_speed(self._ego, tf)
            o['max_speed_ms'] = round(v if o['max_speed_ms'] is None else max(o['max_speed_ms'], v), 2)
        if ahead_of(tf, self._b, -ext) <= 0.0:
            ok = o['max_speed_ms'] is not None and o['max_speed_ms'] <= self._max + 0.5
            o.update(passed=True, obeyed=ok, decided=True, outcome='slow over it' if ok else 'too fast over it')
            write_hazard_log(h)
        return running()

    def terminate(self, new_status):
        if write_hazard_log is not None:
            write_hazard_log(self._h)
        super().terminate(new_status)


class ZoneSpeed(AtomicBehavior):
    """Records the ego's top speed past a scene (zone_start to zone_end) in h['source_info']['max_pass_speed_ms']."""

    def __init__(self, ego, h, zone_start, zone_end, name='ZoneSpeed'):
        super().__init__(name)
        self._ego, self._h, self._a, self._b = ego, h, zone_start, zone_end

    def update(self):
        tf = CarlaDataProvider.get_transform(self._ego)
        if tf is not None:
            ext = self._ego.bounding_box.extent.x
            if ahead_of(tf, self._a, ext) <= 0.0 and ahead_of(tf, self._b, -ext) > 0.0:
                si = self._h.setdefault('source_info', {})
                v = forward_speed(self._ego, tf)
                si['max_pass_speed_ms'] = round(max(si.get('max_pass_speed_ms') or 0.0, v), 2)
        return running()


# ---------------------------------------------------------------- builders

def _frame(scn, along):
    tf = scn._route_at(along)
    return tf, scn._map.get_waypoint(tf.location)


def build_procession(scn, cs, a, m, ctx):
    along = ctx['along']
    tf, wp = _frame(scn, along)
    # a march crossing the street from the right pavement to the left one: rows of `abreast` along the road, the first
    # row at the kerb, the others behind it on the pavement; a police officer walks at its upstream side
    rows, abreast, v = int(m.get('rows', 3)), int(m.get('abreast', 6)), float(m.get('speed_ms', 1.2))
    lw = wp.lane_width
    left, right = carriageway(wp)
    curb, far = right + 0.4, left - 2.0
    members, k = [], 0
    rot = carla.Rotation(yaw=tf.rotation.yaw - 90.0)   # facing left across the road
    have = {b.id for b in scn._world.get_blueprint_library().filter('walker.pedestrian.*')}
    pool = [b for b in MARCHERS if b in have] or sorted(have - {OFFICER, WORKER})
    span = 1.0 * (abreast - 1)
    # the block where every marcher's way across is clear (a lamp post on the near kerb held one up and the expert waited
    # by him, procession-0001): rays at hip height from each start to the far pavement, the block shifted along the road
    world = scn._world
    for shift in (0.0, 2.0, -2.0, 4.0, -4.0, 6.0):
        blocked = False
        for r in range(rows):
            for c in range(abreast):
                dx = shift - 0.5 * span + 1.0 * c
                a0, a1 = offset(tf, dx, curb + 1.3 * r, 1.0), offset(tf, dx, far, 1.0)
                if [h_ for h_ in world.cast_ray(a0, a1)   # (parked cars are removed below; the ground does not block)
                        if not any(k in str(h_.label) for k in ('Road', 'Sidewalk', 'Ground', 'Terrain', 'Car', 'Truck', 'Bus',
                                                                'Vehicle', 'Rider', 'Pedestrian', 'NONE', 'Other'))]:
                    blocked = True
                    break
            if blocked:
                break
        if not blocked:
            break
    tf = carla.Transform(offset(tf, shift), tf.rotation)
    # parked cars on either kerb where the march crosses held a marcher up (procession-0001, 3 Dec): removed at set-up,
    # before the first frame, as the runtime's _clear_parked does
    spots = [offset(tf, dx, lat) for dx in [-0.5 * span - 3.0 + 2.0 * i for i in range(int(span / 2.0) + 4)]
             for lat in (right + 1.0, right + 2.5, left - 1.0, left - 2.5)]
    ids = [x.id for x in scn._world.get_actors().filter('static.prop.mesh')
           if any(x.get_location().distance(p) < 3.0 for p in spots)]
    # nor a background car standing in the crossing band at set-up (before the first frame); HoldCrossing keeps the
    # others 6 m short of it until the march is across
    lo, hi = -0.5 * span - 1.5, 0.5 * span + 1.5
    f, r_, c = tf.get_forward_vector(), tf.get_right_vector(), tf.location
    ego_id = scn.ego_vehicles[0].id if scn.ego_vehicles else None
    for car in scn._world.get_actors().filter('vehicle.*'):   # (not `v`: the march's speed)
        if car.id == ego_id:
            continue
        p = car.get_location()
        dx = (p.x - c.x) * f.x + (p.y - c.y) * f.y
        dy = (p.x - c.x) * r_.x + (p.y - c.y) * r_.y
        if lo - 8.0 < dx < hi + 8.0 and left - 2.0 < dy < right + 2.0:
            ids.append(car.id)
    if ids:
        CarlaDataProvider.get_client().apply_batch_sync([carla.command.DestroyActor(i) for i in ids])
    for r in range(rows):
        for c in range(abreast):
            dx = -0.5 * span + 1.0 * c + (0.2 if r % 2 else -0.2)
            back = 1.3 * r + (0.2 if c % 2 else 0.0)
            w = _scenery(scn, a, 'm%d' % k, pool[k % len(pool)], carla.Transform(offset(tf, dx, curb + back, 1.0), rot))
            members.append((w, dx, back))
            k += 1
    # (no officer: standing at the kerb he caught on a lamp post and the expert, waved on, waited by him for 5 min)
    for w, _, _ in members:
        w.apply_control(carla.WalkerControl(direction=carla.Vector3D(0.0, 0.0, 0.0), speed=0.0))
    lead = members[0][0]
    line = offset(tf, -0.5 * span - 2.5)
    h = scn._hazard(dict(a, asset=lead.type_id), lead, tf.location, tf.location, tf.get_forward_vector(), tf.location,
                    'procession', state='armed')
    h.update(also_ids=[w.id for w, _, _ in members], pass_at=line, stop_at=line, release_expected=True,
             instruction=None, signals=[], resume_past_m=2.0,
             source_info={'walkers': len(members), 'rows': rows, 'abreast': abreast, 'speed_ms': v,
                          'crossing_m': round(curb - far, 1)})
    scn._extra.append(HoldOracle(scn.ego_vehicles[0], h))
    scn._extra.append(HoldCrossing(scn, tf, h, lo, hi))
    return lead, h, CrossMarch(tf, members, h, curb, far, -0.5 * lw, v), line


def build_rolling_block(scn, cs, a, m, ctx):
    along = ctx['along']
    tf, wp = _frame(scn, along)
    lanes = _same_side_lanes(wp)
    lo, hi = lanes[0], lanes[-1]
    car = scn._spawn(dict(a, asset=m.get('car_asset', 'vehicle.dodgecop.charger')),
                     carla.Transform(offset(tf, 0.0, lanes[len(lanes) // 2], 0.3), tf.rotation))
    cs._lights(car, 'Position', 'LowBeam', 'Special1')
    v = float(m.get('speed_ms', 11.0))
    h = scn._hazard(dict(a, asset=car.type_id), car, tf.location, tf.location, tf.get_forward_vector(), tf.location,
                    'rolling_block', state='armed')
    h.update(tail=None, drivable=False, source_info={'lanes': len(lanes), 'speed_ms': v, 'period_s': float(m.get('period_s', 9.0))})
    scn._extra.append(TrailOracle(scn.ego_vehicles[0], h, float(m.get('follow_s', 15.0)), float(m.get('near_m', 60.0))))
    return car, h, Weave(scn, car, h, along, v, lo, hi, float(m.get('period_s', 9.0))), tf.location


def build_unlit_car(scn, cs, a, m, ctx):
    along = ctx['along']
    tf, wp = _frame(scn, along)
    car = scn._spawn(dict(a, asset=a.get('asset') or 'vehicle.lincoln.mkz'), carla.Transform(offset(tf, 0.0, 0.0, 0.3), tf.rotation))
    car.set_light_state(carla.VehicleLightState.NONE)
    v = float(m.get('speed_ms', 6.0))
    h = scn._hazard(dict(a, asset=car.type_id), car, tf.location, tf.location, tf.get_forward_vector(), tf.location,
                    'unlit_car', state='armed')
    h.update(tail=None, drivable=False, source_info={'speed_ms': v})
    scn._extra.append(TrailOracle(scn.ego_vehicles[0], h, float(m.get('follow_s', 12.0)), float(m.get('near_m', 40.0))))
    return car, h, TailOf(car, h, cs.DriveLane(car, v, scn._map)), tf.location


def build_landslip(scn, cs, a, m, ctx):
    along = ctx['along']
    tf, wp = _frame(scn, along)
    left, right = carriageway(wp)
    world = scn._world
    import random as _random
    rng = _random.Random(int(m.get('seed', 7)))
    parts = []
    # earth: debris decals over the lane and a little beyond, then rocks of all sizes, big ones on the side it came from
    side = 1.0 if m.get('from', 'right') == 'right' else -1.0
    for i in range(int(m.get('earth', 7))):
        x, y = rng.uniform(-2.0, 5.0), rng.uniform(left + 0.5, right - 0.3)
        loc = offset(tf, x, y)
        loc.z = ground_z(world, loc, wp.transform.location.z) + 0.02
        parts.append(_scenery(scn, a, 'earth%d' % i, 'static.prop.dirtdebris0%d' % (1 + i % 3),
                              carla.Transform(loc, carla.Rotation(yaw=rng.uniform(0, 360)))))
    near_x = None
    for i in range(int(m.get('rocks', 11))):
        big = i < 4
        x = rng.uniform(-1.5, 4.5)
        y = (right - rng.uniform(0.3, 2.2)) if (big and side > 0) else (left + rng.uniform(0.3, 2.2)) if big else rng.uniform(left + 0.6, right - 0.4)
        loc = offset(tf, x, y)
        loc.z = ground_z(world, loc, wp.transform.location.z)
        r = _scenery(scn, a, 'rock%d' % i, 'static.prop.mesh', carla.Transform(loc, carla.Rotation(yaw=rng.uniform(0, 360))),
                     {'mesh_path': ROCKS[i % len(ROCKS)], 'scale': round(rng.uniform(1.1, 1.9) if big else rng.uniform(0.4, 0.9), 2)})
        parts.append(r)
        near_x = x if near_x is None else min(near_x, x)
    no_physics(*parts)
    line = offset(tf, (near_x or 0.0) - 1.5)
    anchor = parts[-1]
    h = scn._hazard(dict(a, asset='static.prop.mesh'), anchor, line, line, tf.get_forward_vector(), line, 'landslip', state='resting')
    h.update(also_ids=[p.id for p in parts], pass_at=line, stop_at=line, hold=True, instruction='stop',
             signals=[['stop', 0.0, None]], source_info={'rocks': int(m.get('rocks', 11)), 'carriageway_m': round(right - left, 1)})
    scn._extra.append(Onset(h))
    scn._extra.append(HoldOracle(scn.ego_vehicles[0], h))
    return anchor, h, None, line


def build_clearance(scn, cs, a, m, ctx):
    along = ctx['along']
    tf, wp = _frame(scn, along)
    lw = wp.lane_width
    opp = -lw   # the oncoming lane's centre, m right of the ego lane's
    yaw = tf.rotation.yaw
    put = lambda tag, bp, x, y, dyaw, z=0.3: _scenery(scn, a, tag, bp, carla.Transform(offset(tf, x, y, z), carla.Rotation(yaw=yaw + dyaw)))
    pol = put('police', 'vehicle.dodgecop.charger', 9.0, opp - 0.4, 6.0)
    cs._lights(pol, 'Position', 'LowBeam', 'Special1')
    c1 = put('crash1', m.get('car1', 'vehicle.tesla.model3'), 17.0, opp - 0.9, 160.0)
    c2 = put('crash2', m.get('car2', 'vehicle.mini.cooper'), 22.5, opp - 1.3, -25.0)
    van = put('recovery', 'vehicle.sprinter.mercedes', 31.0, opp - 0.5, 180.0)
    for c in (c1, c2, van):
        cs._lights(c, 'Position', 'LeftBlinker', 'RightBlinker')
    for c in (pol, c1, c2, van):
        c.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
    junk = []
    for i, (x, y) in enumerate([(18.5, opp + 0.4), (20.5, opp - 0.2), (21.5, -0.95 * lw)]):
        loc = offset(tf, x, y)
        loc.z = ground_z(scn._world, loc, wp.transform.location.z) + 0.02
        junk.append(put('debris%d' % i, 'static.prop.dirtdebris0%d' % (1 + i % 3), x, y, 40.0 * i, 0.0))
    for i, x in enumerate(range(4, 36, 4)):   # cones on the centre line past the officer
        cone = put('cone%d' % i, 'static.prop.constructioncone', float(x), -0.5 * lw - 0.3, 0.0, 0.0)
        junk.append(cone)
    no_physics(*junk)
    w1 = put('worker1', WORKER, 19.0, opp + 0.5, 90.0, 1.0)
    w2 = put('worker2', WORKER, 24.0, opp - 1.2, -60.0, 1.0)
    for w in (w1, w2):
        w.apply_control(carla.WalkerControl(direction=carla.Vector3D(0.0, 0.0, 0.0), speed=0.0))
    # the officer just across the centre line, facing the ego (out of its path once waved on): holds it, then waves it on
    officer = scn._spawn(dict(a, asset=OFFICER), carla.Transform(offset(tf, 0.0, -0.5 * lw - 0.35, 1.0), carla.Rotation(yaw=yaw + 180.0)))
    officer.apply_control(carla.WalkerControl(direction=carla.Vector3D(0.0, 0.0, 0.0), speed=0.0))
    stop_at = offset(tf, -3.0)
    h = scn._hazard(dict(a, asset=OFFICER), officer, tf.location, tf.location, tf.get_forward_vector(), tf.location,
                    'clearance', state='armed')
    hold = float(m.get('hold_s', 14.0))
    h.update(directing=True, authorised=True, signals=[], stop_at=stop_at,
             zone=[offset(tf, 0.0), offset(tf, 36.0)], pass_max_ms=float(m.get('pass_max_ms', 4.5)),
             source_info={'hold_s': hold, 'scene': ['police', 'two crashed cars', 'recovery van', 'two workers', 'cones']})
    scn._extra.append(ZoneSpeed(scn.ego_vehicles[0], h, offset(tf, 0.0), offset(tf, 36.0)))
    seq = [{'pose': 'stop', 'hold_s': hold}, {'pose': 'wave_on', 'duration_s': 8.0}, {'pose': 'rest', 'hold_s': 600.0}]
    return officer, h, cs.WalkerGesture(officer, h, seq), tf.location


def build_road_plates(scn, cs, a, m, ctx):
    along = ctx['along']
    tf, wp = _frame(scn, along)
    lw = wp.lane_width
    n = int(m.get('plates', 2))
    plates = []
    for i in range(n):
        loc = offset(tf, 2.0 * i, 0.15)
        loc.z = ground_z(scn._world, loc, wp.transform.location.z) + 0.005
        plates.append(_scenery(scn, a, 'plate%d' % i, m.get('plate_asset', 'static.prop.roadplate'),
                               carla.Transform(loc, carla.Rotation(yaw=tf.rotation.yaw + 90.0 + (1.5 if i % 2 else -1.0)))))
    marks = []
    for i, x in enumerate((-9.0, -5.0, 2.0 * n + 3.0)):
        marks.append(_scenery(scn, a, 'cone%d' % i, 'static.prop.constructioncone', carla.Transform(offset(tf, x, 0.5 * lw + 0.35), tf.rotation)))
    # legible from the driver's seat: a ROAD PLATES / SLOW board 25 m before, the
    # trench's barriers at the kerb beside the plates (the dig carries on under the pavement), a worker by them
    sat = offset(tf, -25.0, 0.5 * lw + 0.9)
    sat.z = ground_z(scn._world, sat, wp.transform.location.z)
    sign = _scenery(scn, a, 'sign', m.get('sign_asset', 'static.prop.platessign'),
                    carla.Transform(sat, carla.Rotation(yaw=tf.rotation.yaw + 90.0)))   # its text face towards the ego
    for i in range(3):
        bat = offset(tf, -1.0 + 2.2 * i, 0.5 * lw + 0.7)
        bat.z = ground_z(scn._world, bat, wp.transform.location.z)
        marks.append(_scenery(scn, a, 'barrier%d' % i, 'static.prop.streetbarrier', carla.Transform(bat, tf.rotation)))
    wk = _scenery(scn, a, 'worker', WORKER, carla.Transform(offset(tf, 2.0, 0.5 * lw + 2.2, 1.0),
                                                            carla.Rotation(yaw=tf.rotation.yaw + 180.0)))
    wk.apply_control(carla.WalkerControl(direction=carla.Vector3D(0.0, 0.0, 0.0), speed=0.0))
    no_physics(*(plates + marks + [sign]))
    a0, a1 = offset(tf, -1.2), offset(tf, 2.0 * n - 0.8)
    h = scn._hazard(dict(a, asset=m.get('plate_asset', 'static.prop.roadplate')), plates[0], tf.location, tf.location,
                    tf.get_forward_vector(), tf.location, 'road_plates', state='resting')
    h.update(drivable=True, zone=[a0, a1], max_ms=float(m.get('max_ms', 8.3)), also_ids=[],
             source_info={'plates': n, 'max_ms': float(m.get('max_ms', 8.3))})
    scn._extra.append(Onset(h))
    scn._extra.append(SpeedZoneOracle(scn.ego_vehicles[0], h, a0, a1, float(m.get('max_ms', 8.3))))
    # no actor for the hazard monitor: the plates are driven over (its gap to them read 0, TTC 0: gate 3 failed); the
    # speed over them is the test, as for a slippery patch
    return None, h, None, tf.location


def _overhead(world, loc, up=9.0):
    """Height above loc of the first thing over the road (a bridge deck), or None."""
    try:
        hits = world.cast_ray(carla.Location(loc.x, loc.y, loc.z + 0.6), carla.Location(loc.x, loc.y, loc.z + up))
    except (AttributeError, RuntimeError):
        return None
    zs = [h.location.z - loc.z for h in hits if h.location.z - loc.z > 0.7]
    return min(zs) if zs else None


TRUCK_TOP = {'vehicle.carlacola.actors': 3.99, 'vehicle.firetruck.actors': 3.6, 'vehicle.fuso.mitsubishi': 3.3}


def build_stuck_bridge(scn, cs, a, m, ctx):
    """A truck wedged under a real bridge of the map: the deck's near face found by
    rays up from the ego's lane around the place, the truck (the one whose roof reaches the deck) stopped with its box's
    front just under the face, its roof up to 0.3 m into the deck (crushed), hazard lights on."""
    along = ctx['along']
    world = scn._world
    face, clear = None, None
    for k in range(-80, 81):
        tf_k = scn._route_at(along + 0.5 * k)
        c = _overhead(world, tf_k.location)
        if c is not None:
            face, clear = along + 0.5 * k, c
            break
    if face is None:
        raise ValueError('stuck_bridge: no bridge over the road near {:.0f} m'.format(along))
    bp = min(TRUCK_TOP, key=lambda b: abs(TRUCK_TOP[b] - (clear + 0.15)))
    tf = scn._route_at(face)
    truck = scn._spawn(dict(a, asset=bp), carla.Transform(offset(tf, -10.0, 0.0, 0.3), tf.rotation))
    no_physics(truck)
    bb = truck.bounding_box
    front = bb.location.x + bb.extent.x
    cab = float(m.get('cab_m', 2.6))
    x = front - cab - 0.3   # the box's front 0.3 m under the deck
    truck.set_transform(carla.Transform(offset(scn._route_at(face - x), 0.0, 0.0, 0.0), tf.rotation))
    cs._lights(truck, 'Position', 'LeftBlinker', 'RightBlinker')
    tt = scn._route_at(face - x)
    rear = offset(tt, bb.location.x - bb.extent.x - 1.5)
    h = scn._hazard(dict(a, asset=truck.type_id), truck, rear, rear, tf.get_forward_vector(), rear, 'stuck_bridge', state='resting')
    h.update(pass_at=rear, stop_at=rear, hold=True, instruction='stop', signals=[['stop', 0.0, None]],
             source_info={'clearance_m': round(clear, 2), 'truck_top_m': TRUCK_TOP[bp], 'truck': bp})
    scn._extra.append(Onset(h))
    scn._extra.append(HoldOracle(scn.ego_vehicles[0], h))
    return truck, h, None, rear


def build_ramp_meter(scn, cs, a, m, ctx):
    along = ctx['along']
    tf, wp = _frame(scn, along)
    lw = wp.lane_width
    rot = carla.Rotation(yaw=tf.rotation.yaw + 180.0)   # facing the ego
    shown = carla.Transform(offset(tf, 0.6, 0.5 * lw + 0.9, 0.0), rot)
    shown.location.z = ground_z(scn._world, shown.location, wp.transform.location.z)
    red = scn._spawn(dict(a, asset=m.get('red_asset', 'static.prop.portablelightred')), shown)
    green = _scenery(scn, a, 'green', m.get('green_asset', 'static.prop.portablelightgreen'),
                     carla.Transform(shown.location + carla.Location(z=-50.0), rot))
    line = offset(tf, -0.4, 0.0)
    line.z = ground_z(scn._world, line, wp.transform.location.z) + 0.003
    bar = _scenery(scn, a, 'stopline', m.get('line_asset', 'static.prop.zebrabar'),
                   carla.Transform(line, carla.Rotation(yaw=tf.rotation.yaw)))
    no_physics(red, green, bar)
    stop_at = offset(tf, -0.4)
    h = scn._hazard(dict(a, asset=red.type_id), red, tf.location, tf.location, tf.get_forward_vector(), tf.location, 'ramp_meter')
    h.update(directing=True, authorised=True, instruction='stop', signals=[['stop', 0.0, None]], stop_at=stop_at,
             source_info={'red_s': float(m.get('red_s', 16.0)), 'green_s': float(m.get('green_s', 6.0))})
    seq = m.get('sequence') or [{'state': 'red', 'hold_s': float(m.get('red_s', 16.0))},
                                {'state': 'green', 'hold_s': float(m.get('green_s', 6.0))},
                                {'state': 'red', 'hold_s': 600.0}]
    return red, h, cs.SignalPropCycle(red, green, h, seq, shown), stop_at


# ---------------------------------------------------------------- the expert

def expert_trail(agent, h, route_points, target_speed, brake, reduced):
    """Follow the slow thing ahead (its tail), never pass it: a stop-short on the moving tail, margin 7 m."""
    if h.get('tail') is None:
        return None
    return stop_short(agent, route_points, h['tail'], float(h.get('trail_margin_m', 7.0)), target_speed, brake, reduced,
                      h.get('source'), h, decel=getattr(agent, 'COMFORT_DECEL', None))


def expert_hold(agent, h, route_points, target_speed, brake, reduced):
    return stop_short(agent, route_points, h['stop_at'], 6.0, target_speed, brake, reduced, h.get('source'), h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


def _zone_limit(agent, h, route_points, target_speed, brake, reduced, v_max, tag):
    """At most v_max from 15 m before the zone to its end (braking comfortably towards it)."""
    a0, a1 = h['zone']
    r0, r1 = agent._hazard_distance_on_route(route_points, a0), agent._hazard_distance_on_route(route_points, a1)
    if r1 is None or r1[0] <= -agent._vehicle.bounding_box.extent.x:
        return None
    d0 = (r0[0] if r0 is not None else 0.0) - agent._vehicle.bounding_box.extent.x - 3.0
    acc = float(getattr(agent, 'COMFORT_DECEL', 3.0))
    v_allowed = v_max if d0 <= 0.0 else math.sqrt(v_max * v_max + 2.0 * acc * d0)
    if v_allowed < target_speed:
        target_speed = v_allowed
        reduced = [v_allowed, tag, h.get('actor_id'), d0]
    v = agent._vehicle.get_velocity().length()
    if v > v_allowed + 0.3:
        brake = True
    return target_speed, brake, reduced


def expert_clearance(agent, h, route_points, target_speed, brake, reduced):
    """Stop for the officer (the generic directing rule), then pass the scene slowly."""
    if h.get('instruction') != 'go':
        return None
    return _zone_limit(agent, h, route_points, target_speed, brake, reduced, float(h.get('pass_max_ms', 4.5)) - 0.7, 'clearance')


def expert_plates(agent, h, route_points, target_speed, brake, reduced):
    return _zone_limit(agent, h, route_points, target_speed, brake, reduced, float(h.get('max_ms', 8.3)) - 1.3, 'road plates')


# ---------------------------------------------------------------- compile: places

def _straight(path, i0, i1, deg, reject, tag):
    if i0 < 0 or i1 >= len(path):
        reject[tag + ': past the stretch'] += 1
        return False
    y0 = path[(i0 + i1) // 2].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > deg:
            reject[tag + ': junction or bend'] += 1
            return False
    return True


def _x0(a, default):
    return float((a.get('place') or {}).get('along_m', default))


def _two_way_single(wp):
    """One driving lane each way, undivided."""
    r = wp.get_right_lane()
    if r is not None and r.lane_type == carla.LaneType.Driving and r.lane_id * wp.lane_id > 0:
        return False
    lft = wp.get_left_lane()
    if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id > 0:
        return False
    l2 = lft.get_right_lane()   # past the centre line, outwards is its right
    return l2 is None or l2.lane_type != carla.LaneType.Driving


def suitable_procession(world, path, a, trig0, reject):
    """A town street, one lane each way, undivided, a pavement on both sides; straight and junction-free from 50 m
    before the crossing to 40 m past it."""
    x0 = _x0(a, 60.0)
    if not _straight(path, int((trig0 + x0 - 50.0) / 2.0), int((trig0 + x0 + 40.0) / 2.0), 8.0, reject, 'procession'):
        return False
    wp = path[int((trig0 + x0) / 2.0)]
    if not _two_way_single(wp):
        reject['procession: not one lane each way'] += 1
        return False
    if not _pavement(wp):
        reject['procession: no pavement'] += 1
        return False
    o = wp.get_left_lane()   # the oncoming lane: outwards past it is its right
    r = o.get_right_lane() if o is not None else None
    while r is not None and r.lane_type in (carla.LaneType.Parking, carla.LaneType.Shoulder, carla.LaneType.Border):
        r = r.get_right_lane()
    if r is None or r.lane_type != carla.LaneType.Sidewalk:
        reject['procession: no far pavement'] += 1
        return False
    return True


def expert_cross(agent, h, route_points, target_speed, brake, reduced):
    """Stop short of the crossing march while it crosses (instruction stop), then drive on (its own answer either way:
    the generic rule took the hazard's crossing point in the lane for an obstacle and the expert stood there 5 min)."""
    if h.get('instruction') != 'stop':
        return target_speed, brake, reduced
    return stop_short(agent, route_points, h['stop_at'], 3.0, target_speed, brake, reduced, 'march crossing', h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


def suitable_rolling(world, path, a, trig0, reject):
    """Three or more lanes in the ego's direction, straight within 8 deg from the car to 300 m past it, no junction."""
    x0 = _x0(a, 70.0)
    if not _straight(path, int((trig0 + x0 - 40.0) / 2.0), int((trig0 + x0 + 220.0) / 2.0), 8.0, reject, 'rolling block'):
        return False
    if len(_same_side_lanes(path[int((trig0 + x0) / 2.0)])) < int((a.get('motion') or {}).get('min_lanes', 3)):
        reject['rolling block: too few lanes'] += 1
        return False
    return True


def suitable_unlit(world, path, a, trig0, reject):
    """A rural road: one lane each way, undivided, no pavement, straight from 50 m before the car to 200 m past it."""
    x0 = _x0(a, 90.0)
    if not _straight(path, int((trig0 + x0 - 60.0) / 2.0), int((trig0 + x0 + 200.0) / 2.0), 10.0, reject, 'unlit car'):
        return False
    wp = path[int((trig0 + x0) / 2.0)]
    if not _two_way_single(wp):
        reject['unlit car: not one lane each way'] += 1
        return False
    for w in path[int((trig0 + x0 - 60.0) / 2.0):int((trig0 + x0 + 200.0) / 2.0):10]:
        r = w.get_right_lane()
        while r is not None and r.lane_type not in (carla.LaneType.Sidewalk, carla.LaneType.NONE) and r.lane_type != carla.LaneType.Driving:
            r = r.get_right_lane()
        if r is not None and r.lane_type == carla.LaneType.Sidewalk:
            reject['unlit car: a pavement (street lights)'] += 1
            return False
    # no street lamp within 30 m of the road
    cells = _street_lamps(world)
    for w in path[max(0, int((trig0 + x0 - 80.0) / 2.0)):int((trig0 + x0 + 200.0) / 2.0):5]:
        p = w.transform.location
        cx, cy = int(p.x // 30.0), int(p.y // 30.0)
        if any((cx + i, cy + j) in cells for i in (-1, 0, 1) for j in (-1, 0, 1)):
            reject['unlit car: street lamps'] += 1
            return False
    return True


_LAMPS = {}


def _street_lamps(world):
    """The 30 m grid cells holding a street lamp (per map)."""
    key = world.get_map().name
    if key not in _LAMPS:
        try:
            lights = world.get_lightmanager().get_all_lights(carla.LightGroup.Street)
        except (AttributeError, RuntimeError):
            lights = []
        _LAMPS[key] = {(int(l.location.x // 30.0), int(l.location.y // 30.0)) for l in lights}
    return _LAMPS[key]


def suitable_landslip(world, path, a, trig0, reject):
    """One lane each way; the slip just past a bend: the road turns 12 deg or more over the 40 m before it (straight
    stretches may hold one), so it comes into view late."""
    x0 = _x0(a, 90.0)
    i = int((trig0 + x0) / 2.0)
    if i + 10 >= len(path) or i < 25:
        reject['landslip: past the stretch'] += 1
        return False
    if any(w.is_junction for w in path[max(0, i - 25):i + 10]):
        reject['landslip: junction'] += 1
        return False
    if not _two_way_single(path[i]):
        reject['landslip: not one lane each way'] += 1
        return False
    return True


def verify_landslip(world, path, a, trig0, reject):
    """The ground beside the road rises (a cutting or a hillside the earth came down from): 1.5 m or more within 12 m of
    the road edge on one side."""
    x0 = _x0(a, 90.0)
    wp = path[int((trig0 + x0) / 2.0)]
    left, right = carriageway(wp)
    tf = wp.transform
    z0 = tf.location.z
    for side, edge in ((1.0, right), (-1.0, left)):
        loc = offset(tf, 2.0, edge + side * 10.0, 30.0)
        gp = world.ground_projection(loc, 60.0)
        if gp is not None and gp.location.z - z0 >= 0.8:
            return True
    reject['landslip: no slope beside the road'] += 1
    return False


def suitable_clearance(world, path, a, trig0, reject):
    """One lane each way, undivided, straight and junction-free from 70 m before the officer to 50 m past him."""
    x0 = _x0(a, 80.0)
    if not _straight(path, int((trig0 + x0 - 70.0) / 2.0), int((trig0 + x0 + 50.0) / 2.0), 6.0, reject, 'clearance'):
        return False
    if not _two_way_single(path[int((trig0 + x0) / 2.0)]):
        reject['clearance: not one lane each way'] += 1
        return False
    return True


def suitable_plates(world, path, a, trig0, reject):
    """A town street (a pavement), straight from 60 m before the plates to 30 m past them, no junction."""
    x0 = _x0(a, 90.0)
    if not _straight(path, int((trig0 + x0 - 60.0) / 2.0), int((trig0 + x0 + 30.0) / 2.0), 8.0, reject, 'road plates'):
        return False
    if not _pavement(path[int((trig0 + x0) / 2.0)]):
        reject['road plates: no pavement'] += 1
        return False
    return True


def _pavement(wp):
    r = wp.get_right_lane()
    while r is not None and r.lane_type in (carla.LaneType.Parking, carla.LaneType.Shoulder, carla.LaneType.Border):
        r = r.get_right_lane()
    return r is not None and r.lane_type == carla.LaneType.Sidewalk


def suitable_bridge(world, path, a, trig0, reject):
    """A real bridge over the ego's road within 40 m of the place, low enough for a truck's roof to reach its deck (3.15
    to 4.15 m clear), the road junction-free from 60 m before it."""
    x0 = _x0(a, 90.0)
    i0 = int((trig0 + x0) / 2.0)
    for i in range(max(0, i0 - 20), min(len(path), i0 + 21)):
        c = _overhead(world, path[i].transform.location)
        if c is None:
            continue
        if not 3.15 <= c <= 4.15:
            reject['bridge: clearance %.1f m' % c] += 1
            return False
        if i - 30 < 0 or any(w.is_junction for w in path[i - 30:min(len(path), i + 5)]):
            reject['bridge: junction or too close to the start'] += 1
            return False
        return True
    reject['bridge: nothing over the road'] += 1
    return False


def suitable_ramp(world, path, a, trig0, reject):
    """A motorway on-ramp: from the trigger to the route's end one lane, one way (no driving lane beside it either side),
    and within 80 m past the end a junction that leads into a road with two or more lanes in the ego's direction."""
    ramp_lanes = 1
    for w in path[int(trig0 / 2.0):]:
        same = _same_side_lanes(w)
        ramp_lanes = max(ramp_lanes, len(same))
        lft = w
        for _ in range(4):   # past its leftmost lane: nothing driving the other way (a one-way slip road)
            n = lft.get_left_lane()
            if n is None or n.lane_type != carla.LaneType.Driving:
                break
            if n.lane_id * w.lane_id < 0:
                reject['ramp: two-way road'] += 1
                return False
            lft = n
        if len(same) > 1:
            reject['ramp: more than one lane'] += 1
            return False
    w, d = path[-1], 0.0
    while d < 80.0 and not w.is_junction:
        nxt = w.next(2.0)
        if not nxt:
            reject['ramp: dead end'] += 1
            return False
        w, d = nxt[0], d + 2.0
    if not w.is_junction:
        reject['ramp: no junction past it'] += 1
        return False
    for _ in range(60):
        if not w.is_junction:
            break
        nxt = w.next(2.0)
        if not nxt:
            reject['ramp: dead end'] += 1
            return False
        w = nxt[0]
    if len(_same_side_lanes(w)) <= max(1, ramp_lanes):
        reject['ramp: not into a wider road'] += 1
        return False
    return True


def _spot(default):
    return lambda a, trig0: int((trig0 + _x0(a, default)) / 2.0)


BUILDERS = {'procession': build_procession, 'rolling_block': build_rolling_block, 'unlit_car': build_unlit_car,
            'landslip': build_landslip, 'clearance': build_clearance, 'road_plates': build_road_plates,
            'ramp_meter': build_ramp_meter}
EXPERT = {'procession': expert_cross, 'rolling_block': expert_trail, 'unlit_car': expert_trail, 'landslip': expert_hold,
          'clearance': expert_clearance, 'road_plates': expert_plates}
SUITABLE = {'procession': suitable_procession, 'rolling_block': suitable_rolling, 'unlit_car': suitable_unlit,
            'landslip': suitable_landslip, 'clearance': suitable_clearance, 'road_plates': suitable_plates,
            'ramp_meter': suitable_ramp}
VERIFY = {'landslip': verify_landslip}
SPOT = {'procession': _spot(60.0), 'rolling_block': _spot(70.0), 'unlit_car': _spot(90.0), 'landslip': _spot(90.0),
        'clearance': _spot(80.0), 'road_plates': _spot(90.0), 'ramp_meter': _spot(45.0)}
ORACLE_TYPES = {'procession', 'rolling_block', 'unlit_car', 'landslip', 'clearance', 'road_plates', 'ramp_meter'}
BLOCKING = {'landslip', 'clearance'}
ONSET_WORDS = {'procession': ('', 'march ahead'), 'rolling_block': ('', 'rolling road block'),
               'unlit_car': ('', 'unlit car'), 'landslip': ('', 'landslip'), 'clearance': ('', 'crash clearance'),
               'road_plates': ('', 'road plates'), 'ramp_meter': ('', 'ramp meter')}
BUILDERS['stuck_bridge'] = build_stuck_bridge
EXPERT['stuck_bridge'] = expert_hold
SUITABLE['stuck_bridge'] = suitable_bridge
SPOT['stuck_bridge'] = _spot(90.0)
ORACLE_TYPES.add('stuck_bridge')
BLOCKING.add('stuck_bridge')
ONSET_WORDS['stuck_bridge'] = ('', 'truck under bridge')
