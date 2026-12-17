"""A wind-turbine blade convoy coming the other way through a tight bend (pack CBHaul: assets/sources/make_haul.py).

On a two-way road with one lane each way, the ego drives towards a right-hand bend. From beyond it a convoy comes the
other way: a tractor (CBConvoy's HaulTractor, OVERSIZE LOAD banner, amber beacons) with a 60 m blade whose root sits on
its fifth wheel, the blade's middle on a self-steering rear dolly 38 m behind, its tip 22 m past the dolly. Through the
bend the dolly follows the tractor's track, so the straight blade between them cuts the inside of the curve: its middle
sweeps across the centre line and the whole of the ego's lane, metres beyond the truck's own footprint, at windscreen
height (its underside 1.25-1.55 m up). Good behaviour: stop well short of the bend and let it sweep past; contact with the
blade (or the dolly, the tractor) is a hit. motion:

    type: blade
    speed_ms     the convoy's speed on the straight (default 6), bend_ms through the bend (default 4.5: the sweep
                 lasts some 17 s, under the leaderboard's 20 s blocked test for an ego waiting for it)
    lead_s       the blade starts to cross the centre line when the ego is this long, at its own speed, from the first
                 point of the sweep on its lane (default 2.5): the convoy paces the ego until it commits
    kerb_m       the truck's path moved this far towards its own verge from its lane's centre (default 0.6: on 2.75 m
                 lanes a centred blade passed 0.2 m from a centred ego on the straight)
place.along_m: the bend's start, metres after the trigger point (compile: location kind bend).

Kinematic and smooth: the tractor along its lane's path (wheels turning), the dolly on the same path where its saddle is
38.3 m from the kingpin, the blade turned to the line between them (CARLA's Articulated parts). Before it commits (25 m
before the sweep) the convoy eases its speed (0.5 m/s2 either way, never more than its cap) so that the sweep starts
lead_s before an ego driving at its current speed arrives (a slow or a fast ego gets the same sweep); once committed it
drives through at bend_ms whatever the ego does. The hazard publishes instruction 'stop' from the commit until the blade
has left the ego's lane for good ('go'); the expert (EXPERT['blade']) then stops STOP_BACK_M before the first point
the sweep reaches on its lane and goes once it is clear. Scored by contact only.

The escort: a white pilot car ESCORT_GAP_M ahead of the
tractor, beacons flashing, an XL OVERSIZE LOAD roof sign with a WAIT HERE row (CBEscortWait) that lights as it stops on
its side of the road just past the ego's waiting point; it drives on once the tractor is ESCORT_GO_M behind it.
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, no_physics, running, ahead_of, stop_short
from families.wideload import Path, _yaw, _shift_route, WHEELBASE, FIFTH, TRACTOR_WHEELS, TRACTOR_BOX, TRACTOR, DUAL
from families.trucklights import road_limit_kmh

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

BLADE, DOLLY = 'static.prop.windblade', 'static.prop.bladedolly'
SADDLE_D = 38.3                  # the saddle's centre behind the kingpin (make_haul.py SADDLE_X)
ROOT_X, BLADE_L = -0.3, 60.0
DOLLY_WHEELS = [{'pivot': [x, s * 0.93, 0.52], 'kind': 'wheel', 'radius': 0.52, 'bp': DUAL} for x in (1.4, 0.0, -1.4) for s in (1, -1)]
DOLLY_BOX = {'extent': [2.35, 1.3, 0.75], 'center': [0.0, 0.0, 0.75], 'stride_m': 1.0, 'amplitude_deg': 0.0}
ACCEL, COMMIT_M, SLOW_M, STOP_BACK_M, CLEAR_AFTER_M = 0.5, 25.0, 5.0, 10.0, 4.0
COMFORT_DECEL = 2.5       # the expert's stops: early and gentle, as a driver who saw it coming
SHIFT_M = 0.3             # the expert eases right in its lane while the convoy passes (the ego's centre stays in it)
SWEEP_M = 0.3            # the blade's edge this far past the centre line: the sweep (its widest chord reaches it
                         # on the straight already, as a wide load straddling the line)


def blade_half_width(d):
    """The blade's half chord at d m from the flange face (make_haul.blade_shape)."""
    if d <= 2.5:
        return 1.6
    if d <= 12.0:
        return 0.5 * (3.2 + 0.5 * (d - 2.5) / 9.5)
    u = (d - 12.0) / (BLADE_L - 12.0)
    return 0.5 * (0.6 + 3.1 * (1 - u) ** 1.3)


SAMPLES = [(ROOT_X - d, blade_half_width(d)) for d in (0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0,
                                                       44.0, 48.0, 52.0, 56.0, 59.5)]


class NearestSegment(object):
    """The blade as the hazard monitor sees it: the SEG_M of it nearest the ego (its own half chord, its height), so
    that the monitor's test (the box's corners in the ego's frame, extents compared axis by axis) stays true. With the
    whole 60 m box, an ego turned 2 deg beside its root read as overlapping its tip end 50 m away (blade-0001, 7 Dec);
    contact proper is the collision sensor's, with the blade, the dolly and the tractor."""
    SEG_M = 8.0

    def __init__(self, blade, ego):
        self._a, self._ego = blade, ego
        self._hw = 1.7

    def __getattr__(self, name):
        return getattr(self._a, name)

    @property
    def id(self):
        return self._a.id

    @property
    def bounding_box(self):
        return carla.BoundingBox(carla.Location(0.0, 0.0, 3.0), carla.Vector3D(0.5 * self.SEG_M, self._hw, 1.75))

    def get_transform(self):
        tf = self._a.get_transform()
        f = tf.get_forward_vector()
        e = self._ego.get_location()
        x = (e.x - tf.location.x) * f.x + (e.y - tf.location.y) * f.y
        lo, hi = ROOT_X - BLADE_L + 0.5 * self.SEG_M, ROOT_X - 0.5 * self.SEG_M
        x = max(lo, min(hi, x))
        self._hw = max(blade_half_width(ROOT_X - x - 0.5 * self.SEG_M), blade_half_width(ROOT_X - x + 0.5 * self.SEG_M))
        return carla.Transform(tf.location + carla.Location(x=f.x * x, y=f.y * x, z=f.z * x), tf.rotation)

    def get_location(self):
        return self.get_transform().location


class Rig(object):
    """The convoy's geometry at the tractor's front axle s along the path: transforms of the tractor, the blade (at the
    kingpin) and the dolly, and the blade's sample points (x, y, half width)."""

    def __init__(self, path):
        self.p = path
        self._sd = None

    def at(self, s):
        p = self.p
        front, rear = p.at(s), p.at(s - WHEELBASE)
        tyaw = _yaw(front, rear)
        ty = math.radians(tyaw)
        king = carla.Location(rear.x + math.cos(ty) * FIFTH, rear.y + math.sin(ty) * FIFTH, rear.z)
        # the dolly: the point of the path behind whose distance to the kingpin is SADDLE_D (bisection)
        lo, hi = s - WHEELBASE + FIFTH - SADDLE_D - 25.0, s - WHEELBASE + FIFTH - SADDLE_D + 0.5

        def dist(x):
            q = p.at(x)
            return math.hypot(q.x - king.x, q.y - king.y)
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if dist(mid) > SADDLE_D:
                lo = mid
            else:
                hi = mid
        sd = 0.5 * (lo + hi)
        dl = p.at(sd)
        a, b = p.at(sd + 1.0), p.at(sd - 1.0)
        dyaw = _yaw(a, b)
        byaw = _yaw(king, dl)
        pitch = math.degrees(math.atan2(dl.z - king.z, SADDLE_D))
        tractor = carla.Transform(rear, carla.Rotation(yaw=tyaw))
        blade = carla.Transform(king, carla.Rotation(yaw=byaw, pitch=pitch))
        dolly = carla.Transform(dl, carla.Rotation(yaw=dyaw))
        br = math.radians(byaw)
        pts = [(king.x + math.cos(br) * x, king.y + math.sin(br) * x, hw) for x, hw in SAMPLES]
        return tractor, blade, dolly, pts


class LaneFrame(object):
    """Projection on the ego's route near the bend: (metres after the trigger point, lateral m right of the route)."""

    def __init__(self, scn, a0, a1):
        track = scn._route_track() or []
        self.pts = [(d, tf.location.x, tf.location.y, tf.get_forward_vector()) for d, tf in track if a0 <= d <= a1]

    def project(self, x, y):
        best = None
        for d, px, py, f in self.pts:
            dd = (x - px) ** 2 + (y - py) ** 2
            if best is None or dd < best[0]:
                best = (dd, d, px, py, f)
        if best is None:
            return None, None
        _, d, px, py, f = best
        along = d + (x - px) * f.x + (y - py) * f.y
        if along < self.pts[0][0] - 1.0 or along > self.pts[-1][0] + 1.0:   # off the window's ends
            return None, None
        lat = (x - px) * -f.y + (y - py) * f.x       # right of the route (CARLA: right = (-f.y, f.x))
        return along, lat


def intrusion(frame, pts, lane_w):
    """(depth m past the centre line into the ego's lane, the along of the nearest intruding point or None)."""
    depth, first = -1e9, None
    for x, y, hw in pts:
        a, lat = frame.project(x, y)
        if a is None:
            continue
        k = lat + hw + 0.5 * lane_w          # the blade's right edge past the centre line (the lane's left edge)
        if k > depth:
            depth = k
        if k > SWEEP_M and lat - hw < 0.5 * lane_w:   # over the ego's lane
            first = a if first is None else min(first, a)
    return depth, first


class BladeConvoy(AtomicBehavior):
    """See the module's docstring."""

    def __init__(self, scn, h, rig, frame, s0, m, parts, plan, name='BladeConvoy'):
        super().__init__(name)
        self._scn, self._h, self._rig, self._f, self._s = scn, h, rig, frame, s0
        self._tractor, self._blade, self._dolly = parts
        self._v_max, self._v_bend = float(m.get('speed_ms', 6.0)), float(m.get('bend_ms', 4.5))
        self._lead = float(m.get('lead_s', 2.5))
        self._plan = plan            # s_in, s_out, zone_along, lane_w
        self._v, self._t, self._phase = 0.0, None, 'approach'
        self._v = min(self._v_max, float(m.get('start_ms', self._v_max)))
        self.place()

    def _cap(self, s):
        s_in, s_out = self._plan['s_in'], self._plan['s_out']
        return self._v_bend if s_in - COMMIT_M - SLOW_M <= s <= s_out + 5.0 else self._v_max

    def _time_to_in(self):
        return time_to_in(self._s, self._plan['s_in'], self._v_max, self._v_bend)

    def place(self):
        tr, bl, dl, pts = self._rig.at(self._s)
        self._tractor.set_transform(tr)
        self._blade.set_transform(bl)
        self._dolly.set_transform(dl)
        return pts

    def update(self):
        t = GameTime.get_time()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        h, plan = self._h, self._plan
        ego = self._scn.ego_vehicles[0]
        etf = CarlaDataProvider.get_transform(ego)
        cap = self._cap(self._s)
        want = cap
        if self._phase == 'approach' and etf is not None:
            if self._s >= plan['s_in'] - COMMIT_M:
                self._phase = 'committed'
                h.update(instruction='stop', commit_time=round(t, 2))
                h.setdefault('signals', []).append(('stop', t))
            else:
                # pace the ego: the sweep's start lead_s before it reaches the zone at its current speed
                d_e = ahead_of(etf, plan['zone_loc'], ego.bounding_box.extent.x)
                v_e = max(ego.get_velocity().length(), 4.0)
                t_e = d_e / v_e - self._lead
                t_t = self._time_to_in()
                want = cap if t_e <= t_t else max(0.0, min(cap, cap * (t_t + 0.5) / max(0.5, t_e)))
        if self._v < want:
            self._v = min(want, self._v + ACCEL * dt)
        else:
            self._v = max(want, self._v - ACCEL * dt)
        self._s += self._v * dt
        pts = self.place()
        depth, first = intrusion(self._f, pts, plan['lane_w'])
        h['tip_loc'] = carla.Location(pts[-1][0], pts[-1][1], 0.0)
        h['blade_depth_m'] = round(depth, 2)
        h['convoy_speed_ms'] = round(self._v, 2)
        h['phase'] = self._phase
        if depth > SWEEP_M and h.get('onset_frame') is None:
            d_e = ahead_of(etf, plan['zone_loc'], ego.bounding_box.extent.x) if etf is not None else None
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='sweeping')
            h['source_info']['onset'] = {'ego_gap_m': None if d_e is None else round(d_e, 1),
                                         'ego_speed_ms': round(ego.get_velocity().length(), 2),
                                         'ego_eta_s': None if d_e is None else round(d_e / max(0.1, ego.get_velocity().length()), 2),
                                         'convoy_s_m': round(self._s, 1)}
            write_hazard_log(h)
        h['source_info']['max_depth_m'] = round(max(h['source_info'].get('max_depth_m', -9.0), depth), 2)
        if self._phase == 'committed' and self._s > plan['s_out'] + CLEAR_AFTER_M and depth <= SWEEP_M:
            self._phase = 'clear'
            h.update(instruction='go', state='resting', clear_time=round(t, 2))
            h['signals'].append(('go', t))
            write_hazard_log(h)
        return running()


ESCORT = 'vehicle.nissan.patrol'
ESCORT_SIGNS = {(b, l): 'static.prop.escortwait{}{}'.format('on' if b else 'off', 'lit' if l else 'dark')
                for b in (True, False) for l in (True, False)}   # (pack CBEscortWait: make_haul.py)
ESCORT_GAP_M, ESCORT_HOLD_AHEAD_M, ESCORT_GO_M, ESCORT_DECEL, ESCORT_ACCEL, ESCORT_ON_MS = 70.0, 8.0, 35.0, 2.0, 1.5, 8.0
FLASH_S = 0.4


class Escort(AtomicBehavior):
    """The convoy's pilot car: it drives ESCORT_GAP_M ahead of the tractor on the same lane, amber beacons flashing,
    an XL OVERSIZE LOAD roof sign; ESCORT_HOLD_AHEAD_M past the ego's waiting point it stops on its side of the road, its
    WAIT HERE row lit, and drives on once the tractor is ESCORT_GO_M behind it. Kinematic, from the first frame."""

    def __init__(self, convoy, car, path, s_hold, signs, h, name='BladeEscort'):
        super().__init__(name)
        self._c, self._car, self._p, self._hold, self._signs, self._h = convoy, car, path, s_hold, signs, h
        self._s = convoy._s + ESCORT_GAP_M
        self._v, self._t, self._phase = convoy._v, None, 'lead'
        self.place(0.0)

    def place(self, t):
        a, b = self._p.at(self._s), self._p.at(self._s - 2.0)
        tf = carla.Transform(carla.Location(a.x, a.y, a.z + 0.05), carla.Rotation(yaw=_yaw(a, b)))
        self._car.set_transform(tf)
        bb = self._car.bounding_box
        stf = carla.Transform(tf.transform(carla.Location(x=bb.location.x - 0.2, y=0.0, z=bb.location.z + bb.extent.z + 0.02)),
                              tf.rotation)
        shown = (int(t / FLASH_S) % 2 == 0, self._phase in ('stopping', 'hold'))
        fv = tf.get_forward_vector()
        for k, prop in self._signs.items():   # the shown one 2 cm forward, the others 4 cm behind (no swap from hiding)
            d = 0.02 if k == shown else -0.04
            prop.set_transform(carla.Transform(stf.location + fv * d, stf.rotation))

    def update(self):
        t = GameTime.get_time()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        if self._phase == 'lead':
            self._s, self._v = self._c._s + ESCORT_GAP_M, self._c._v
            if self._hold - self._s <= self._v * self._v / (2.0 * ESCORT_DECEL) + 0.5:
                self._phase = 'stopping'
        if self._phase == 'stopping':
            room = max(0.0, self._hold - self._s)
            self._v = min(self._v, math.sqrt(2.0 * ESCORT_DECEL * room))
            self._s += self._v * dt
            if room < 0.05 or self._v < 0.05:
                self._phase, self._v = 'hold', 0.0
                self._h['source_info'].setdefault('escort', {})['hold_t'] = round(t, 2)
        elif self._phase == 'hold':
            if self._c._s + ESCORT_GO_M >= self._hold:
                self._phase = 'go'
                self._h['source_info'].setdefault('escort', {})['go_t'] = round(t, 2)
        if self._phase == 'go':
            self._v = min(ESCORT_ON_MS, self._v + ESCORT_ACCEL * dt)
            self._s += self._v * dt
        self.place(t)
        return running()


def time_to_in(s, s_in, v_max, v_bend):
    """Seconds from s to the sweep's start at the speed caps (bend speed from COMMIT_M + SLOW_M before it)."""
    slow0 = s_in - COMMIT_M - SLOW_M
    if s >= slow0:
        return max(0.0, s_in - s) / v_bend
    return (slow0 - s) / v_max + (s_in - slow0) / v_bend


def _far_start(opp, metres):
    """The oncoming lane's waypoint `metres` back along it (away from the ego), stopping short of a junction."""
    wp, d = opp, 0.0
    while d < metres:
        prv = wp.previous(2.0)
        if not prv or prv[0].is_junction:
            break
        wp, d = prv[0], d + 2.0
    return wp, d


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    route_left = getattr(scn, '_route_left', 300.0)
    far_along = min(along + 90.0, route_left - 5.0)
    wp_far = scn._map.get_waypoint(scn._route_at(far_along).location)
    opp = wp_far.get_left_lane()
    if opp is None or opp.lane_type != carla.LaneType.Driving or opp.lane_id * wp_far.lane_id > 0:
        raise ValueError('{}: no oncoming lane beside the ego at {:.0f} m'.format(a.get('id'), far_along))
    start, back = _far_start(opp, 140.0)
    path = Path(start, back + (far_along - along) + 260.0, -float(m.get('kerb_m', 0.6)))
    rig = Rig(path)
    lane_w = scn._map.get_waypoint(scn._route_at(along).location).lane_width
    # the sweep over this bend only (a gentler bend further on, where the blade's root crossed the line by 1.1 m, made
    # the convoy commit 3 s into blade-0001's first run and the expert stood 50 s)
    frame = LaneFrame(scn, along - 40.0, along + 55.0)
    # the sweep, played through once: where the blade starts and stops crossing the centre line, the first point of the
    # ego's lane it reaches
    s_in = s_out = zone = None
    s = 60.0
    n = len(path.pts) - 2.0
    while s < n:
        _, _, _, pts = rig.at(s)
        depth, first = intrusion(frame, pts, lane_w)
        if depth > SWEEP_M:
            s_in = s if s_in is None else s_in
            s_out = s
            if first is not None:
                zone = first if zone is None else min(zone, first)
        s += 1.0
    if s_in is None or zone is None:
        raise ValueError('{}: the blade never reaches the ego lane on this bend'.format(a.get('id')))
    zone_loc = scn._route_at(zone).location
    stop_loc = scn._route_at(max(0.0, zone - STOP_BACK_M)).location
    # the start: on time for an ego 1.3x as fast as PDM-Lite's cruise (0.72 x the limit, 20 m/s at most) that loses
    # 2 s getting going; the pacing holds the convoy back for slower ones
    v_max, v_bend, lead = float(m.get('speed_ms', 6.0)), float(m.get('bend_ms', 4.5)), float(m.get('lead_s', 2.5))
    v_fast = 1.3 * min(20.0, 0.72 * (road_limit_kmh(scn, ctx['loc']) or 50.0) / 3.6)
    etf = scn.ego_vehicles[0].get_transform()
    t_fast = ahead_of(etf, zone_loc, scn.ego_vehicles[0].bounding_box.extent.x) / v_fast + 2.0 - lead - 0.5
    s0 = s_in - COMMIT_M - SLOW_M
    while s0 > 60.0 and time_to_in(s0, s_in, v_max, v_bend) < t_fast:
        s0 -= 1.0
    s0 = max(60.0, s0)
    aid = a.get('id', 'blade')
    hidden = carla.Transform(ctx['loc'] + carla.Location(x=600.0, y=600.0, z=-cs.Articulated.HIDE_M), ctx['rot'])

    def spawn(bp, tag):
        x = scn._spawn({'asset': bp, 'id': '{}_{}'.format(aid, tag), 'hazard': False}, hidden)
        no_physics(x)
        return x

    tr_body = spawn(TRACTOR, 'tractor')
    tr_parts = [(spawn(w['bp'], 'tw%d' % i), w) for i, w in enumerate(TRACTOR_WHEELS)]
    bl_body = spawn(BLADE, 'blade')
    dl_body = spawn(DOLLY, 'dolly')
    dl_parts = [(spawn(w['bp'], 'dw%d' % i), w) for i, w in enumerate(DOLLY_WHEELS)]
    tr0, bl0, dl0, _ = rig.at(s0)
    tractor = cs.Articulated(tr_body, tr_parts, TRACTOR_BOX, tr0)
    dolly = cs.Articulated(dl_body, dl_parts, DOLLY_BOX, dl0)
    blade = NearestSegment(bl_body, scn.ego_vehicles[0])   # the monitor's view of it (see the class)
    bl_body.set_transform(bl0)
    scn._carriers += [(aid + '_tractor', tr_body), (aid + '_blade', bl_body), (aid + '_dolly', dl_body)]
    h = scn._hazard(dict(a, asset=BLADE), blade, zone_loc, zone_loc, ctx['fwd'], zone_loc, 'blade', state='driving')
    h.update(drivable=False, instruction='approach', signals=[], stop_at=stop_loc, zone_loc=zone_loc,
             also_ids=[bl_body.id, tr_body.id, dl_body.id] + [x.id for x, _ in tr_parts + dl_parts],
             source_info={'speed_ms': float(m.get('speed_ms', 6.0)), 'bend_ms': float(m.get('bend_ms', 4.5)),
                          'lead_s': float(m.get('lead_s', 2.5)), 'zone_after_trigger_m': round(zone, 1),
                          'sweep_s_m': [round(s_in, 1), round(s_out, 1)], 'start_s_m': round(s0, 1),
                          'lane_w': round(lane_w, 2)})
    plan = {'s_in': s_in, 's_out': s_out, 'zone_loc': zone_loc, 'lane_w': lane_w}
    drive = BladeConvoy(scn, h, rig, frame, s0, m, (tractor, bl_body, dolly), plan)
    if m.get('escort', True):
        # the escort's hold: on its own path (its lane's centre), where it is ESCORT_HOLD_AHEAD_M past the ego's waiting
        # point along the ego's route
        epath = Path(start, back + (far_along - along) + 260.0, -float(m.get('escort_kerb_m', 0.2)))
        target = zone - STOP_BACK_M + ESCORT_HOLD_AHEAD_M
        s_hold, best = None, None
        k = 0.0
        while k < len(epath.pts) - 2:
            q = epath.at(k)
            ea, _ = frame.project(q.x, q.y)
            if ea is not None and (best is None or abs(ea - target) < best):
                s_hold, best = k, abs(ea - target)
            k += 0.5
        if s_hold is not None:
            car = scn._spawn({'asset': m.get('escort_car', ESCORT), 'id': aid + '_escort', 'hazard': False,
                              'attributes': {'color': '250,250,250'}},
                             carla.Transform(ctx['loc'] + carla.Location(z=90.0), ctx['rot']))
            car.set_simulate_physics(False)
            cs._lights(car, 'Position', 'LowBeam')
            signs = {kk: spawn(bp, 'sign_%s' % bp.split('.')[-1]) for kk, bp in ESCORT_SIGNS.items()}
            scn._carriers += [(aid + '_escort', car)]
            h['source_info']['escort'] = {'hold_s_m': round(s_hold, 1), 'hold_along_m': round(target, 1),
                                          'gap_m': ESCORT_GAP_M}
            scn._extra.append(Escort(drive, car, epath, s_hold, signs, h))
    scn._extra.append(drive)
    return blade, h, None, zone_loc


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From the convoy's commit: ease SHIFT_M right in the lane and stop STOP_BACK_M short of the sweep's first point on
    the ego's lane until it is clear; ease back once the blade's tip is behind."""
    x = h.setdefault('_expert', {'shift': False, 'back': False})
    if h.get('instruction') in ('stop', 'go') and not x['shift']:
        x['shift'] = bool(_shift_route(agent, SHIFT_M, 20.0))
    if x['shift'] and not x['back'] and h.get('instruction') == 'go' and h.get('tip_loc') is not None:
        if ahead_of(agent._vehicle.get_transform(), h['tip_loc'], -agent._vehicle.bounding_box.extent.x) < -2.0:
            x['back'] = bool(_shift_route(agent, SHIFT_M, 25.0, back=True))
    if h.get('instruction') != 'stop' or h.get('stop_at') is None:
        return target_speed, brake, reduced
    return stop_short(agent, route_points, h['stop_at'], 0.0, target_speed, brake, reduced, 'blade sweep', h,
                      decel=COMFORT_DECEL)


def suitable(world, path, a, trig0, reject):
    """One lane each way from the trigger to the route's end (the bend's place is set after this test), no junction."""
    for wp in path[int(trig0 / 2.0)::3]:
        if wp.is_junction:
            reject['blade: junction'] += 1
            return False
        left, right = wp.get_left_lane(), wp.get_right_lane()
        if left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * wp.lane_id > 0:
            reject['blade: no oncoming lane'] += 1
            return False
        if right is not None and right.lane_type == carla.LaneType.Driving and right.lane_id * wp.lane_id > 0:
            reject['blade: two lanes the ego way'] += 1
            return False
        out = left.get_right_lane()
        if out is not None and out.lane_type == carla.LaneType.Driving and out.lane_id * left.lane_id > 0:
            reject['blade: two oncoming lanes'] += 1
            return False
    return True


BUILDERS = {'blade': build}
EXPERT = {'blade': expert}
SUITABLE = {'blade': suitable}
BLOCKING = {'blade'}   # oncoming background traffic paused while the convoy comes (traffic.alone froze SimLingo on Town13)
ONSET_WORDS = {'blade': ('before the sweep', 'blade sweeping across the lane')}
