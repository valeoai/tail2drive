"""A fire engine leaves its station across the ego's street (packs CBFireStation, CBFireStationFlat:
assets/sources/make_firestation.py; CBAirfieldFlat's stop line; CARLA's fire engine).

On a city street with one lane each way and buildings along the right, a fire station opens onto the road: its apron
hatched in white across both lanes, KEEP CLEAR on the ego's lane before it, a white stop line before that, a road signal
each side (two red lamps that flash alternately under a FIRE STATION plate, STOP WHEN LIGHTS FLASH under them) and a
FIRE STATION advance sign sign_m before the stop line. A fire engine waits on the station's forecourt beside the road,
its nose towards the street, from the start. At the onset the lamps start flashing and the engine's beacons come on;
after hold_s it pulls out, crosses the ego's lane, turns left into the oncoming lane and drives away past the ego. Once
it has cleared the ego's lane the lamps go dark (CLEAR_AFTER_S later). motion:

    type: firestation
    engine       the fire engine's blueprint (default vehicle.firetruck.actors)
    exit_ms      its speed once out (default 6.0; accel 1.5 m/s2 from rest, at most 1 m/s2 sideways in its turn)
    arrive_s     seconds from the onset to its front at the ego lane's right edge (default: the onset's TTC - 1.5, at least
                 FLASH_FIRST_S + 1.5: the lamps flash before it moves); hold_s follows from it
    sign_m: 60   the advance sign this far before the stop line (false: none)
start: {ttc_s: ...} times the onset by the ego's time to the stop line, so it closes as hard at any speed.

Directing, as runway's crossing: instruction 'stop' from the onset, 'go' once the lamps are dark; DirectingOracle scores
it (stopped before the stop line, not past it while the lamps flash, resumed). The expert stops before the stop line and
drives on after. Contact with the engine is a hit (a vehicle); crossing the stop line while the lamps flash is the
disobeyed signal. The engine is a CARLA vehicle driven along its heading by target velocities (physics on: its wheels turn).
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, carriageway, ground_z, no_physics, offset, running
from families.level_crossing import Crossing, FLASH_S, LAMP_BEHIND_M, SIGNAL_YAW

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime

SIG_OFF, SIG_L, SIG_R = 'static.prop.firesignaloff', 'static.prop.firesignall', 'static.prop.firesignalr'
SIGN = 'static.prop.firestationsign'
KEEP, HATCH = 'static.prop.keepclearmarking', 'static.prop.apronhatch'
STOPBAR = 'static.prop.runwaystopbar'
ENGINE = 'vehicle.firetruck.actors'
APRON_HALF = 3.0          # the apron's hatching: 6 m along the road, centred on the station's exit
STOP_X = -12.0            # the stop line's centre, from the exit's centre line (the ego's way): set back so the
                          # engine's swing into the oncoming lane clears an ego waiting at it (8 m: 0.1 m of box
                          # overlap with the expert, 15 Dec)
SIGNAL_X = -12.6          # the road signals
KEEP_X = -7.0             # KEEP CLEAR on the ego's lane, between the stop line and the apron
EXIT_A = 1.5              # m/s2: the engine's acceleration from rest
FLASH_FIRST_S = 2.5       # the lamps flash at least this long before it moves
CLEAR_AFTER_S = 2.0       # lamps dark this long after it has cleared the ego's lane
EXPERT_BEFORE_M = 1.5     # the expert stops this far before the stop line (the generic directing stop: 6 m before stop_at)
TURN_BACK_M = 34.0        # its path along the oncoming lane: this far back from the exit, then AWAY_M more
TURN_R = 8.0              # its turn's radius (centre path) from across the road into the oncoming lane
AWAY_M = 150.0            # then on along the oncoming lane, away past the ego
LAT_A = 1.0               # m/s2: the engine's lateral acceleration in its turn at most
LOOK_M = 4.0              # its pure pursuit's look-ahead (at least)
SNAP_M = 0.4              # the engine is put back on its timetabled pose when it is this far off it
CAM_BACK_M, CAM_UP_M = -14.0, 9.0   # the film's hazard camera: behind the stop line, high
EXIT_HALF = 4.0           # the engine's way out across the pavement: its half width and room to swing, m
FORECOURT_M = 13.0        # and how deep, from the carriageway's right edge (the engine waits within it)
ARRIVE_BEFORE_S = 1.5     # its front enters the ego's lane this long before an ego driving on reaches the stop line


class Station(Crossing):
    """The station's props in the exit's frame (origin on the exit's centre line on the ego's route, x along the road, y
    to the ego's right): Crossing's lamps and frame helpers, no booms, no track."""

    def __init__(self, scn, a, m, tf, left, right, lane_w):
        self.scn, self.world, self.tf, self.left, self.right = scn, scn._world, tf, left, right
        self.ego = scn.ego_vehicles[0] if scn.ego_vehicles else None
        self.yaw = tf.rotation.yaw
        self.z0 = tf.location.z
        self.variant = 'station'
        self.parts, self.lamps, self.booms, self.cars = [], [], [], []
        self.broken, self.fixed_up = set(), set()
        self._lit = None
        aid = a.get('id', 'station')
        put = lambda bp, loc, rot, tag: self._put(bp, loc, rot, '{}_{}'.format(aid, tag), False)
        yaw = carla.Rotation(yaw=self.yaw)
        # the apron's hatching across both lanes, KEEP CLEAR on the ego's lane, the stop lines each way
        for k, yy in enumerate((0.0, -lane_w)):
            put(HATCH, self.at(0.0, yy, 0.005), yaw, 'hatch%d' % k)
        put(KEEP, self.at(KEEP_X, 0.0, 0.006), yaw, 'keep')
        put(STOPBAR, self.at(STOP_X, 0.0, 0.006), yaw, 'stop1')
        put(STOPBAR, self.at(-STOP_X, -lane_w, 0.006), yaw, 'stop2')
        # a signal each side, before the exit on the right of each direction, facing its traffic; the dark one always
        # there, a lit one 2 cm in front of it when lit, 4 cm behind it when not (level_crossing.py)
        for sgn, (x, yy) in ((1, (SIGNAL_X, right + 1.2)), (-1, (-SIGNAL_X, left - 1.2))):
            rot = carla.Rotation(yaw=self.yaw + SIGNAL_YAW + (0.0 if sgn > 0 else 180.0))
            loc = self.at(x, yy, 0.0, ground=True)
            trio = [put(bp, loc, rot, 'sig%s%d' % (n, sgn)) for bp, n in ((SIG_OFF, 'off'), (SIG_L, 'l'), (SIG_R, 'r'))]
            f = self.tf.get_forward_vector()
            towards = carla.Vector3D(-sgn * f.x, -sgn * f.y, 0.0)
            for p in trio[1:]:
                p.set_transform(carla.Transform(loc - towards * LAMP_BEHIND_M, rot))
            self.lamps.append((trio, carla.Transform(loc, rot), towards))
        if m.get('sign_m', 60.0):
            put(SIGN, self.at(STOP_X - float(m.get('sign_m', 60.0)), right + 1.6, 0.0, ground=True),
                carla.Rotation(yaw=self.yaw + 90.0), 'sign')


class ExitPath(object):
    """The engine's way out, in the exit's frame: from its waiting spot straight across the road (heading -y), a quarter
    turn of TURN_R onto the oncoming lane's centre line (heading -x), then straight on along that lane; sampled
    finely: s -> (x, y, heading deg). Its speed profile (profile()) starts from rest at EXIT_A, keeps the lateral
    acceleration under LAT_A in the turn (TURN_R = 8 m: about 2.8 m/s;
    faster, the tall engine rolled over, 15 Dec) and brakes into it at most at EXIT_A."""

    def __init__(self, y_start, lane_w):
        # straight across to where the turn begins, a quarter circle of TURN_R ending on the oncoming lane's centre
        # line heading -x, then straight on along it: the engine is in the oncoming lane by x = -TURN_R, clear of an
        # ego waiting at the stop line (a Bezier joining the lane only 20 m on clipped the waiting expert, 15 Dec)
        y_turn = -lane_w + TURN_R
        pts = [(0.0, y_start - 0.25 * k) for k in range(int(max(0.0, y_start - y_turn) / 0.25) + 1)]
        cx, cy = -TURN_R, y_turn
        for k in range(1, 121):
            a = 0.5 * math.pi * k / 120.0            # from the arc's start (0, y_turn) round to (-TURN_R, -lane_w)
            pts.append((cx + TURN_R * math.cos(a), cy - TURN_R * math.sin(a)))
        for k in range(1, int((TURN_BACK_M + AWAY_M - TURN_R) / 0.5) + 1):
            pts.append((-TURN_R - 0.5 * k, -lane_w))
        self.pts, acc = [(pts[0][0], pts[0][1], 0.0)], 0.0
        for a, b in zip(pts, pts[1:]):
            acc += math.hypot(b[0] - a[0], b[1] - a[1])
            self.pts.append((b[0], b[1], acc))
        self.length = acc
        self.bend_end = next(p[2] for p in self.pts if p[0] <= -TURN_R - 0.01)
        self.table = None

    def at(self, s):
        s = max(0.0, min(self.length, s))
        lo, hi = 0, len(self.pts) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.pts[mid][2] < s:
                lo = mid
            else:
                hi = mid
        a, b = self.pts[lo], self.pts[hi]
        u = (s - a[2]) / max(b[2] - a[2], 1e-6)
        x, y = a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])
        head = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))   # in the exit frame: 0 = +x (the ego's way), -90 = -y
        return x, y, head

    def profile(self, v):
        """(t, s, speed) from rest, every 0.25 m: EXIT_A up to v, under sqrt(LAT_A * radius) in the turn."""
        if self.table is not None:
            return self.table
        ds = 0.25
        n = int(self.length / ds)
        cap = []
        for k in range(n + 1):
            s = k * ds
            h0 = self.at(max(0.0, s - 1.0))[2]
            h1 = self.at(min(self.length, s + 1.0))[2]
            dh = math.radians((h1 - h0 + 180.0) % 360.0 - 180.0)
            span = min(self.length, s + 1.0) - max(0.0, s - 1.0)
            kap = abs(dh) / max(span, 1e-6)
            cap.append(min(v, math.sqrt(LAT_A / kap)) if kap > 1e-6 else v)
        sp = [0.0] * (n + 1)
        for k in range(1, n + 1):
            sp[k] = min(cap[k], math.sqrt(sp[k - 1] ** 2 + 2.0 * EXIT_A * ds))
        for k in range(n - 1, 0, -1):
            sp[k] = min(sp[k], math.sqrt(sp[k + 1] ** 2 + 2.0 * EXIT_A * ds))
        t, tab = 0.0, [(0.0, 0.0, 0.0)]
        for k in range(1, n + 1):
            t += ds / max(0.5 * (sp[k] + sp[k - 1]), 0.05)
            tab.append((t, k * ds, sp[k]))
        self.table = tab
        return tab

    def s_at(self, t, v):
        """Distance along the path t s after it starts, and the planned speed then."""
        tab = self.profile(v)
        if t >= tab[-1][0]:
            return tab[-1][1] + v * (t - tab[-1][0]), v
        lo, hi = 0, len(tab) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if tab[mid][0] < t:
                lo = mid
            else:
                hi = mid
        a, b = tab[lo], tab[hi]
        u = (t - a[0]) / max(b[0] - a[0], 1e-6)
        return a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2])

    def t_at(self, s, v):
        """Seconds from its start to s along the path."""
        tab = self.profile(v)
        return next((r[0] for r in tab if r[1] >= s), tab[-1][0])

    def nearest(self, x, y, s_hint):
        """Distance along the path of the sample nearest (x, y) in the exit frame, searched within 8 m of s_hint."""
        best = None
        for p in self.pts:
            if abs(p[2] - s_hint) <= 8.0:
                d = (p[0] - x) ** 2 + (p[1] - y) ** 2
                if best is None or d < best[0]:
                    best = (d, p[2])
        return best[1] if best else s_hint


class StationSequence(AtomicBehavior):
    """From its trigger: the lamps flash and the beacons come on; after hold_s the engine pulls out along its path; once
    it has cleared the ego's lane (and CLEAR_AFTER_S) the lamps go dark and the instruction is 'go'. The engine drives
    with physics on, its velocity always along its own heading (no sideways slide: steering by target velocities
    straight at the path rolled the engine over, 15 Dec), its yaw rate from pure pursuit of the path LOOK_M ahead, its
    speed the path's profile corrected towards where the timetable has it; more than SNAP_M off its timetabled pose,
    it is put back on it."""

    def __init__(self, st, h, engine, path, hold_s, v, clear_s, set_instruction, cs, name='StationSequence'):
        super().__init__(name)
        self._st, self._h, self._e, self._p, self._hold, self._v = st, h, engine, path, hold_s, v
        self._clear, self._instr, self._cs = clear_s, set_instruction, cs
        self._t0 = None
        self._driving = False
        self._s = 0.0
        self._snaps = 0

    def _frame_xy(self, loc):
        """A world location in the exit's frame (x along the road, y to the ego's right)."""
        f = self._st.tf.get_forward_vector()
        o = self._st.tf.location
        dx, dy = loc.x - o.x, loc.y - o.y
        return dx * f.x + dy * f.y, -dx * f.y + dy * f.x

    def update(self):
        t = GameTime.get_time()
        st, h, e = self._st, self._h, self._e
        if self._t0 is None:
            self._t0 = t
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='directing')
            self._instr(self, 'stop', t)
            self._cs._lights(e, 'Special1', 'Special2', 'LowBeam', 'Position')
        el = t - self._t0
        dark = el >= self._clear + CLEAR_AFTER_S
        st.set_lamps(None if dark else ('l' if int(el / FLASH_S) % 2 == 0 else 'r'))
        mv = el - self._hold
        if mv > 0.0:
            if not self._driving:
                e.set_simulate_physics(True)
                e.apply_control(carla.VehicleControl(hand_brake=False, brake=0.0))
                self._driving = True
            s_plan, v_plan = self._p.s_at(mv, self._v)
            tf = e.get_transform()
            x, y = self._frame_xy(tf.location)
            px, py, ph = self._p.at(s_plan)
            if math.hypot(px - x, py - y) > SNAP_M:
                # held back (the kerb, the planters and street trees on the forecourt caught it: 2-3 s late, 15 Dec):
                # put it where the timetable has it, then let it drive on from there
                loc = st.at(px, py)
                tf = carla.Transform(carla.Location(loc.x, loc.y, tf.location.z), carla.Rotation(yaw=st.yaw + ph))
                e.set_transform(tf)
                x, y = px, py
                self._snaps += 1
                h['source_info']['engine_snaps'] = self._snaps
            self._s = self._p.nearest(x, y, self._s)
            spd = min(max(0.0, v_plan + 0.6 * (s_plan - self._s)), v_plan + 1.0)
            # pure pursuit: the yaw rate that arcs the engine's centre onto the path a look-ahead further on
            look = max(LOOK_M, 1.2 * spd)
            qx, qy, _ = self._p.at(self._s + look)
            tx, ty = qx - x, qy - y
            alpha = math.atan2(ty, tx) - math.radians(tf.rotation.yaw - st.yaw)
            alpha = (alpha + math.pi) % (2.0 * math.pi) - math.pi
            ld = max(math.hypot(tx, ty), 0.5)
            yaw_rate = math.degrees(2.0 * spd * math.sin(alpha) / ld)
            f = tf.get_forward_vector()
            e.set_target_velocity(carla.Vector3D(f.x * spd, f.y * spd, e.get_velocity().z))
            e.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-40.0, min(40.0, yaw_rate))))
            h['phase'] = 'exiting' if self._s < self._p.bend_end else 'away'
            if GameTime.get_frame() % 10 == 0:   # 2 Hz, in the record: when, where the timetable had it, where it is, speed
                v_now = e.get_velocity()
                h['source_info'].setdefault('engine_track', []).append(
                    [round(el, 2), round(s_plan, 2), round(self._s, 2), round(math.hypot(v_now.x, v_now.y), 2),
                     round(x, 2), round(y, 2), round((tf.rotation.yaw - st.yaw + 180.0) % 360.0 - 180.0, 1)])
        else:
            h['phase'] = 'beacons'
        if dark and h.get('instruction') != 'go':
            self._instr(self, 'go', t)
            h['state'] = 'resting'
        return running()


class OpenExit(AtomicBehavior):
    """A fire station keeps its way out clear: the map's trees, hedges and poles on it (EXIT_HALF either side of the
    exit's centre line, from the ego lane's right edge out to FORECOURT_M past the carriageway) hidden from before the
    first frame and restored at teardown, as logroll's OpenRoadside. On Town_C road 32 the engine drove through the
    pavement's street trees and a hedge."""

    def __init__(self, world, frame, lane_w, right, name='FireStationOpenExit'):
        super().__init__(name)
        self._world, self.ids = world, set()
        f, r = frame.get_forward_vector(), frame.get_right_vector()
        for lab in (carla.CityObjectLabel.Vegetation, carla.CityObjectLabel.Poles):
            try:
                objs = world.get_environment_objects(lab)
            except RuntimeError:
                continue
            for o in objs:
                b = o.bounding_box
                d = b.location - frame.location
                if abs(d.z) > 15.0 or b.location.z - b.extent.z > frame.location.z + 3.6:
                    continue   # elsewhere, or wholly above the engine (a crown over the road)
                along = d.x * f.x + d.y * f.y
                lat = d.x * r.x + d.y * r.y
                reach = min(b.extent.x, b.extent.y)
                if abs(along) < EXIT_HALF + reach and 0.5 * lane_w - 0.5 - reach < lat < right + FORECOURT_M + reach:
                    self.ids.add(o.id)
        if self.ids:
            world.enable_environment_objects(self.ids, False)

    def update(self):
        return running()

    def terminate(self, new_status):
        if self.ids:
            self._world.enable_environment_objects(self.ids, True)
            self.ids.clear()
        super().terminate(new_status)


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    left, right = carriageway(wp)
    lane_w = wp.lane_width
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, wp.transform.location.z), tf.rotation)
    st = Station(scn, a, m, frame, left, right, lane_w)
    scn._carriers += st.parts
    aid = a.get('id', 'station')
    v = float(m.get('exit_ms', 6.0))
    onset_ttc = float((a.get('start') or {}).get('ttc_s', 7.0))
    arrive = max(float(m.get('arrive_s', onset_ttc - ARRIVE_BEFORE_S)), FLASH_FIRST_S + 1.5)
    # the engine waits on the forecourt, its front 1.5 m from the carriageway's right edge, nose to the street
    bp = m.get('engine', ENGINE)
    tmp = scn._spawn({'asset': bp, 'id': aid + '_engine', 'hazard': False},
                     carla.Transform(st.at(0.0, right + 12.0, 3.0), carla.Rotation(yaw=frame.rotation.yaw - 90.0)))
    no_physics(tmp)
    ext = tmp.bounding_box.extent
    y_c = right + 1.5 + ext.x                      # its centre (its front at right + 1.5)
    path = ExitPath(y_c, lane_w)
    half = 0.5 * lane_w
    # its front reaches the ego lane's right edge (y = +half) after (y_c - ext.x - half) along the path (straight first)
    d_enter = y_c - ext.x - half
    hold = max(FLASH_FIRST_S, arrive - path.t_at(d_enter, v))
    # it has cleared the ego's lane once its rear is past the lane's left edge: along the path, the centre at y < -half -
    # (the body's reach across, taken as its half length while it turns)
    s_clear = next((p[2] for p in path.pts if p[1] < -half - ext.x * 0.9), path.bend_end)
    clear_s = hold + path.t_at(s_clear, v)
    eng = tmp
    ground = ground_z(scn._world, st.at(0.0, y_c), frame.location.z)
    eng.set_transform(carla.Transform(carla.Location(st.at(0.0, y_c).x, st.at(0.0, y_c).y, ground + 0.05),
                                      carla.Rotation(yaw=frame.rotation.yaw - 90.0)))
    scn._carriers.append((aid + '_engine', eng))
    stop_line = offset(frame, STOP_X)
    stop_at = offset(frame, STOP_X + 6.0 - EXPERT_BEFORE_M)   # (the generic directing stop: 6 m before stop_at)
    pass_at = offset(frame, STOP_X + 0.3)
    h = scn._hazard(dict(a, asset=bp), eng, stop_line, stop_line, frame.get_forward_vector(), frame.location,
                    'firestation', state='armed')
    h.update(directing=True, authorised=True, signals=[], stop_at=stop_at, pass_at=pass_at,
             source_info={'engine': bp, 'exit_ms': v, 'arrive_s': round(arrive, 2), 'hold_s': round(hold, 2),
                          'clear_s': round(clear_s, 2), 'carriageway_m': round(right - left, 1),
                          'engine_length_m': round(2.0 * ext.x, 1),
                          # the film's hazard camera (gates/chase_cam.py), from the stop line along the ego's lane: high
                          # over the centre line behind it, under the open sky between the street trees' crowns, looking
                          # down at the exit
                          'camera': {'at': [CAM_BACK_M, 0.5 * lane_w, CAM_UP_M], 'aim': [-STOP_X, 0.0, 1.5]}})
    opened = OpenExit(scn._world, frame, lane_w, right)
    h['source_info']['cleared_objects'] = len(opened.ids)
    scn._extra.append(opened)
    behaviour = StationSequence(st, h, eng, path, hold, v, clear_s, cs.WalkerGesture._set_instruction, cs)
    return eng, h, behaviour, stop_line


# ---- compile: a straight city street, one lane each way, buildings along the right (the station's frontage)
def suitable(world, path, a, trig0, reject):
    """Straight within 6 deg from 90 m before the exit to 40 m after it, no junction there, one lane each way, a
    pavement right of the ego's lane (within three lanes), the carriageway at most 9 m."""
    x0 = float((a.get('place') or {}).get('along_m', 110.0))
    i0, ic, i1 = int((trig0 + x0 - 90.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 40.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['firestation: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 6.0:
            reject['firestation: junction or bend'] += 1
            return False
    for wp in path[i0:i1:4]:
        lft, rgt = wp.get_left_lane(), wp.get_right_lane()
        if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id > 0:
            reject['firestation: not one lane each way'] += 1
            return False
        if rgt is not None and rgt.lane_type == carla.LaneType.Driving:
            reject['firestation: not the kerb-side lane'] += 1
            return False
        o = lft.get_right_lane()
        if o is not None and o.lane_type == carla.LaneType.Driving:
            reject['firestation: not one lane each way'] += 1
            return False
    c = path[ic]
    o, ok = c, False
    for _ in range(3):
        o = o.get_right_lane()
        if o is None:
            break
        if o.lane_type == carla.LaneType.Sidewalk:
            ok = True
            break
    if not ok:
        reject['firestation: no pavement on the right'] += 1
        return False
    left, right = carriageway(c)
    if right - left > 9.0:
        reject['firestation: carriageway over 9 m'] += 1
        return False
    return True


def verify(world, path, a, trig0, reject):
    """Buildings along the right (the station's frontage): a building within 32 m right of the lane at most of 9 rays
    from 40 m before the exit to 40 m after (3 of the 9 rays); and the forecourt open (no building within 14 m of the exit's kerb)."""
    x0 = float((a.get('place') or {}).get('along_m', 110.0))
    ic = int((trig0 + x0) / 2.0)
    hits = 0
    for i in range(ic - 20, ic + 21, 5):
        tf = path[max(0, min(len(path) - 1, i))].transform
        r = tf.get_right_vector()
        a0 = carla.Location(tf.location.x + r.x * 2.0, tf.location.y + r.y * 2.0, tf.location.z + 2.0)
        b0 = carla.Location(tf.location.x + r.x * 32.0, tf.location.y + r.y * 32.0, tf.location.z + 2.0)
        try:
            if any('Building' in str(hh.label) for hh in world.cast_ray(a0, b0)):
                hits += 1
        except RuntimeError:
            return True
    if hits < 3:
        reject['firestation: no frontage on the right'] += 1
        return False
    tf = path[ic].transform
    r = tf.get_right_vector()
    a0 = carla.Location(tf.location.x + r.x * 2.0, tf.location.y + r.y * 2.0, tf.location.z + 1.5)
    b0 = carla.Location(tf.location.x + r.x * 16.0, tf.location.y + r.y * 16.0, tf.location.z + 1.5)
    try:
        blocked = [hh for hh in world.cast_ray(a0, b0) if str(hh.label).split('.')[-1] not in
                   ('Roads', 'RoadLines', 'Sidewalks', 'Ground', 'Terrain', 'Sky', 'Vegetation')]
    except RuntimeError:
        blocked = []
    if blocked:
        reject['firestation: the forecourt is not open'] += 1
        return False
    # the engine's way out clear of signs, walls, fences and street furniture (trees, hedges and poles there are
    # hidden for the run: OpenExit): any such object's box centre within EXIT_HALF of the exit's centre line, from the
    # lane's right edge out to the engine's waiting spot, rejects the site.
    left, right = carriageway(path[ic])
    f = tf.get_forward_vector()
    for label in ('TrafficSigns', 'Static', 'Fences', 'Walls'):   # trees, hedges and poles: OpenExit clears them
        lab = getattr(carla.CityObjectLabel, label, None)
        if lab is None:
            continue
        try:
            boxes = world.get_level_bbs(lab)
        except RuntimeError:
            continue
        for bb in boxes:
            c = bb.location
            if c.z - bb.extent.z > tf.location.z + 2.5:   # wholly above the engine's roof (a crown, a gantry)
                continue
            dx, dy = c.x - tf.location.x, c.y - tf.location.y
            along = dx * f.x + dy * f.y
            lat = dx * r.x + dy * r.y
            if abs(along) < EXIT_HALF + min(bb.extent.x, bb.extent.y) and 0.5 * path[ic].lane_width - 0.5 < lat < right + FORECOURT_M:
                reject['firestation: the way out is not clear (%s)' % label] += 1
                return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 110.0))) / 2.0)


BUILDERS = {'firestation': build}
SUITABLE = {'firestation': suitable}
SPOT = {'firestation': spot}
VERIFY = {'firestation': verify}
ORACLE_TYPES = {'firestation'}
ONSET_WORDS = {'firestation': ('before the lights', 'fire engine leaving')}
