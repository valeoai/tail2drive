"""A paraglider lands in the ego's lane, then takes the canopy off the carriageway.

The pilot and canopy are props from CBRunaway and CBRunawaySoft. The pilot flies a holding pattern,
banks through the approach, flares and runs out the landing. The canopy collapses through 31 baked
poses before the pilot pulls it to the verge. The expert stops short and waits for both to clear.
The hazard proxy bounds the pilot and the low part of the canopy throughout the manoeuvre.
A policy can wait for them to clear or bypass them without contact and finish the route.

The approach is timed on the ego, whatever its speed. After the trigger the pilot keeps to the holding
pattern until the ego's predicted time to the stop line leaves room for the 13 s approach at the
nominal pace. The prediction uses the ego's speed and its measured acceleration. The approach then runs on its own clock. Each frame, the clock's rate is set so
that touchdown comes when the ego is TOUCHDOWN_TTC_S from the stop line. The rate is smoothed and
bounded to RATE_MIN..RATE_MAX, so a fast ego meets a quicker, steeper approach and a slow one a
gentler approach. A creeping or stopped ego still sees the landing: the hold lasts MAX_HOLD_S at
most, and the slowest rate ends the approach within APP_S / RATE_MIN.
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, carriageway, ground_z, offset, running, stop_short
import families._pg_shape as S

if RUNTIME:
    import py_trees
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

BODY_BP, LEGS_BP, WING_BP = 'static.prop.pgpilotbody', 'static.prop.pgpilotlegs', 'static.prop.pgwing%03d'
HIP_Z = -0.40                    # the hip joint under the hang point
APP_S = 13.0                     # the approach at the nominal pace, from its start to touchdown
TOUCHDOWN_TTC_S = 3.2            # the ego's predicted time to the stop line at touchdown
RATE_MIN, RATE_MAX = 0.6, 2.5    # bounds on the approach clock's rate (1: the nominal 13 s approach; 2.5: a 5.2 s dive)
RATE_GAIN = 0.12                 # the rate's smoothing per frame (about 0.4 s at 20 Hz)
SPEED_FLOOR_MS = 3.0             # a creeping or stopped ego counts as this fast
ACCEL_MAX, ACCEL_GAIN = 4.0, 0.08  # the ego's acceleration kept in its predicted arrival, and its smoothing per frame
V_CAP_MS = 30.0                  # the predicted speed stops growing here
MAX_HOLD_S = 20.0                # the longest hold after the trigger before the approach starts
T_W1, T_W2 = 4.5, 9.0
RUN_S, RUN_M = 0.9, 1.4          # the running steps after touchdown
COLLAPSE_AT = 0.25               # the wing starts to fall this long after touchdown
LOW_M = 1.8
STOP_MARGIN_M = 6.0
COMFORT_DECEL = 3.0
EXIT_START_S = COLLAPSE_AT + (S.NF - 1) * S.DT + 0.8
EXIT_WALK_MS = 1.05
VERGE_M = 1.7
G = 9.81


def _smooth(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def _time_to(d, v, a):
    """Time to cover d m from speed v with acceleration a, the speed held once it reaches V_CAP_MS."""
    v = min(v, V_CAP_MS)
    if a <= 1e-3:
        return d / v
    t_cap = (V_CAP_MS - v) / a
    d_cap = v * t_cap + 0.5 * a * t_cap * t_cap
    if d >= d_cap:
        return t_cap + (d - d_cap) / V_CAP_MS
    return (math.sqrt(v * v + 2.0 * a * d) - v) / a


def _herm(p0, v0, p1, v1, T, u):
    h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
    return tuple(h00 * p0[k] + h10 * T * v0[k] + h01 * p1[k] + h11 * T * v1[k] for k in range(3))


class Plan(object):
    """The course in the road frame (x along the road from the landing point, l right, z above the road): the beat
    before the trigger, the approach after it (from where the beat had got to), the landing run."""

    def __init__(self, m, td_l):
        self.hx, self.hl, self.hz = (float(m.get('hold_x_m', 105.0)), float(m.get('hold_l_m', -2.0)),
                                     float(m.get('hold_z_m', 28.0)))
        self.hold_swing = float(m.get('hold_swing_m', 2.5))
        self.w1 = tuple(float(v) for v in m.get('w1', [66.0, 6.0, 15.0]))
        self.w2 = tuple(float(v) for v in m.get('w2', [40.0, -6.0, 8.0]))
        self.td = (0.0, float(td_l), -S.GROUND_Z)  # the hang point at touchdown (the pilot standing)
        self.t0, self.t_trig, self.start = None, None, None
        self.a, self.rate, self.t_last, self.t_td = 0.0, None, None, None   # the approach clock

    def advance(self, t, want):
        """Move the approach clock to time t at a rate eased towards want (bounded). Returns the rate used."""
        want = max(RATE_MIN, min(RATE_MAX, want))
        self.rate = want if self.rate is None else self.rate + (want - self.rate) * RATE_GAIN
        if self.t_last is not None and self.a < APP_S:
            self.a = min(APP_S, self.a + (t - self.t_last) * self.rate)
            if self.a >= APP_S:
                self.t_td = t
        self.t_last = t
        return self.rate

    def beat(self, t):
        """A figure of eight along the road (period 28 s)."""
        w = 2.0 * math.pi / 28.0
        return (self.hx + 24.0 * math.sin(w * t), self.hl + self.hold_swing * math.sin(2.0 * w * t),
                self.hz + 1.5 * math.sin(w * t + 1.0))

    def beat_v(self, t):
        w = 2.0 * math.pi / 28.0
        return (24.0 * w * math.cos(w * t), 2.0 * self.hold_swing * w * math.cos(2.0 * w * t),
                1.5 * w * math.cos(w * t + 1.0))

    def at(self, t):
        """(position, phase, k: s since touchdown or None)."""
        if self.t0 is None:
            self.t0 = t
        if self.t_trig is None:
            return self.beat(t - self.t0), 'beat', None
        if self.start is None:
            # The beat's velocity in the approach clock's units, so the path keeps its real speed at the start.
            tb, r = self.t_trig - self.t0, self.rate or 1.0
            self.start = (self.beat(tb), tuple(v / r for v in self.beat_v(tb)))
        a = self.a
        p0, v0 = self.start
        w1, w2, td = self.w1, self.w2, self.td
        v1 = tuple((w2[k] - p0[k]) / T_W2 for k in range(3))
        v2 = tuple((td[k] - w1[k]) / (APP_S - T_W1) for k in range(3))
        vtd = (-3.0, 0.0, -0.4)
        if a < T_W1:
            return _herm(p0, v0, w1, v1, T_W1, a / T_W1), 'approach', None
        if a < T_W2:
            return _herm(w1, v1, w2, v2, T_W2 - T_W1, (a - T_W1) / (T_W2 - T_W1)), 'approach', None
        if a < APP_S:
            return _herm(w2, v2, td, vtd, APP_S - T_W2, (a - T_W2) / (APP_S - T_W2)), 'final', None
        k = t - self.t_td if self.t_td is not None else 0.0   # real seconds since touchdown
        run = RUN_M * _smooth(0.0, RUN_S, k) if k < RUN_S else RUN_M
        return (td[0] - run, td[1], td[2]), 'landed', k


class Glider(object):
    """The pilot and the wing, placed every tick (tick() runs once a frame whatever calls it)."""

    def __init__(self, world, frame, plan, body, legs, wing, h, road_edge, ego=None, stop_x=None):
        self.w, self.f, self.p = world, frame, plan
        self.ego, self.stop_x = ego, stop_x
        self.rates = []
        self._v_prev, self._acc = None, 0.0
        self.body, self.legs, self.wing, self.k = body, legs, wing, 0
        self.h = h
        self.frame = None
        self.prev, self.yaw, self.bank, self.pitch = None, None, 0.0, 0.0
        self.bps = {}
        self.box = carla.BoundingBox(carla.Location(0, 0, -500.0), carla.Vector3D(0.1, 0.1, 0.1))
        self.canopy_at = None
        self.exit_l = road_edge + VERGE_M
        exit_x = -RUN_M
        road_z = frame.location.z
        self.exit_ground = [
            ground_z(world, offset(frame, exit_x, plan.td[1] + (self.exit_l - plan.td[1]) * i / 8), road_z) - road_z
            for i in range(9)
        ]
        # The fabric ends farther onto the verge than the pilot's boots. Level it
        # with that surface so the flat part of the wing can clear the kerb.
        fabric_z = [ground_z(world, offset(frame, x, self.exit_l + 4.0), road_z)
                    for x in (-3.5, 0.0, 3.5)]
        self.verge_fabric_rise = max(0.0, max(fabric_z) - road_z)

    def eta(self):
        """(gap m from the ego's front to the stop line along the road, the ego's speed along it, the predicted time
        to it); None without an ego. The prediction keeps the ego's measured acceleration (smoothed, 0..ACCEL_MAX) up
        to V_CAP_MS, so an ego still speeding up is met in time; the speed counts as SPEED_FLOOR_MS at least."""
        if self.ego is None or self.stop_x is None:
            return None
        tf = self.ego.get_transform()
        fw = self.f.get_forward_vector()
        o = self.f.location
        x = (tf.location.x - o.x) * fw.x + (tf.location.y - o.y) * fw.y + self.ego.bounding_box.extent.x
        v = self.ego.get_velocity()
        speed = v.x * fw.x + v.y * fw.y
        gap = self.stop_x - x
        t = GameTime.get_time()
        if self._v_prev is not None and t > self._v_prev[0]:
            acc = (speed - self._v_prev[1]) / (t - self._v_prev[0])
            self._acc += (acc - self._acc) * ACCEL_GAIN
        if self._v_prev is None or t > self._v_prev[0]:
            self._v_prev = (t, speed)
        return gap, speed, _time_to(max(gap, 0.0), max(speed, SPEED_FLOOR_MS), max(0.0, min(ACCEL_MAX, self._acc)))

    def pace(self, t):
        """Move the approach clock: the rate that brings touchdown when the ego is TOUCHDOWN_TTC_S from the stop line."""
        p = self.p
        if p.t_trig is None or p.a >= APP_S:
            if p.t_trig is not None and p.t_td is not None and self.h.get('touchdown_frame') is None:
                self.touchdown(t)
            return
        e = self.eta()
        if e is None:
            want = 1.0
        else:
            left = e[2] - TOUCHDOWN_TTC_S
            want = RATE_MAX if left <= 0.05 else (APP_S - p.a) / left
        self.rates.append(p.advance(t, want))
        if p.t_td is not None:
            self.touchdown(t)

    def touchdown(self, t):
        e = self.eta()
        h = self.h
        h.update(touchdown_frame=GameTime.get_frame(), touchdown_time=round(t, 2),
                 approach_real_s=round(t - self.p.t_trig, 2),
                 approach_rate_range=[round(min(self.rates), 2), round(max(self.rates), 2)] if self.rates else None)
        if e is not None:
            gap, speed, _ = e
            h.update(touchdown_gap_m=round(gap, 2), touchdown_ego_speed_ms=round(speed, 2),
                     touchdown_ttc_s=round(gap / speed, 2) if speed > 0.5 and gap > 0 else None)
        print('[paraglider] touchdown: approach {} s, rate {}, ego gap {} m at {} m/s, TTC {} s'.format(
            h.get('approach_real_s'), h.get('approach_rate_range'), h.get('touchdown_gap_m'),
            h.get('touchdown_ego_speed_ms'), h.get('touchdown_ttc_s')), flush=True)
        write_hazard_log(h)

    def verge_elevation(self, progress):
        sample = progress * (len(self.exit_ground) - 1)
        lo = min(int(sample), len(self.exit_ground) - 2)
        return self.exit_ground[lo] + (self.exit_ground[lo + 1] - self.exit_ground[lo]) * (sample - lo)

    def to_world(self, x, l, z):
        tf = self.f
        fw, rv = tf.get_forward_vector(), tf.get_right_vector()
        return carla.Location(tf.location.x + fw.x * x + rv.x * l, tf.location.y + fw.y * x + rv.y * l, tf.location.z + z)

    def bp(self, k):
        if k not in self.bps:
            self.bps[k] = self.w.get_blueprint_library().find(WING_BP % k)
        return self.bps[k]

    def tick(self):
        fr = GameTime.get_frame()
        if fr == self.frame:
            return
        self.frame = fr
        t = GameTime.get_time()
        self.pace(t)
        pos, ph, k = self.p.at(t)
        dt = 0.05
        exit_time = 0.0 if k is None else max(0.0, k - EXIT_START_S)
        exit_duration = (self.exit_l - self.p.td[1]) / EXIT_WALK_MS
        progress = _smooth(0.0, exit_duration, exit_time)
        if progress:
            pos = (pos[0], pos[1] + (self.exit_l - pos[1]) * progress, pos[2] + self.verge_elevation(progress))
        if self.prev is not None and ph != 'landed':
            vx, vl = (pos[0] - self.prev[0]) / dt, (pos[1] - self.prev[1]) / dt
            sp = math.hypot(vx, vl)
            if sp > 0.3:
                yaw = math.degrees(math.atan2(vl, vx))
                if self.yaw is not None:
                    dy = (yaw - self.yaw + 180.0) % 360.0 - 180.0
                    want = math.degrees(math.atan(sp * math.radians(dy / dt) / G))
                    want = max(-40.0, min(40.0, want))
                    self.bank += (want - self.bank) * 0.12
                    self.yaw = self.yaw + dy
                else:
                    self.yaw = yaw
        elif self.yaw is None:
            self.yaw = 180.0
        if ph == 'landed':
            self.bank *= 0.85
        self.prev = pos
        # the approach clock; after touchdown, APP_S plus the real time since touchdown
        a = -1.0 if self.p.t_trig is None else APP_S + (t - self.p.t_td) if self.p.t_td is not None else self.p.a
        # the flare: the wing pitched back over the last 2.5 s, eased back to level by touchdown + 0.2
        flare = _smooth(APP_S - 2.6, APP_S - 1.2, a) * (1.0 - _smooth(APP_S - 0.4, APP_S + 0.2, a))
        self.pitch = 22.0 * flare
        hyaw = self.f.rotation.yaw + self.yaw
        canopy_yaw = hyaw
        if exit_time:
            # Turn towards the verge, then turn the canopy so its span lies along the roadside.
            hyaw -= 90.0 * _smooth(0.0, 0.7, exit_time)
            canopy_yaw -= 90.0 * progress
        hang = self.to_world(*pos)
        # the legs: seated (75 deg forward) in flight; down over 2.5-0.8 s before touchdown; a running stride after it
        legs = 75.0 * (1.0 - _smooth(APP_S - 2.5, APP_S - 0.8, a))
        if k is not None and k < RUN_S + 0.3:
            legs = 28.0 * math.sin(2.0 * math.pi * 2.4 * k) * (1.0 - _smooth(RUN_S - 0.2, RUN_S + 0.3, k))
        if 0.0 < progress < 1.0:
            stride = _smooth(0.0, 0.5, exit_time) * (1.0 - _smooth(exit_duration - 0.5, exit_duration, exit_time))
            legs = 15.0 * math.sin(2.0 * math.pi * 1.8 * exit_time) * stride
        self.body.set_transform(carla.Transform(hang, carla.Rotation(yaw=hyaw, roll=0.3 * self.bank)))
        hr = math.radians(hyaw)
        hip = carla.Location(hang.x, hang.y, hang.z + HIP_Z)
        self.legs.set_transform(carla.Transform(hip, carla.Rotation(pitch=legs, yaw=hyaw, roll=0.3 * self.bank)))
        # the wing: flying (frame 0) about the hang point; then its collapse, in place where the pilot stops
        tau = None if k is None else k - COLLAPSE_AT
        wtf = carla.Transform(hang, carla.Rotation(pitch=self.pitch, yaw=hyaw, roll=self.bank))
        kf = 0
        if tau is not None and tau > 0.0:
            kf = S.frame_of(tau)
            if self.canopy_at is None:
                self.canopy_at = hang
            lateral_move = (self.exit_l - self.p.td[1]) * progress
            right = self.f.get_right_vector()
            canopy_base = self.canopy_at + carla.Location(
                x=right.x * lateral_move, y=right.y * lateral_move,
                z=self.verge_fabric_rise * _smooth(0.1, 0.75, progress),
            )
            wtf = carla.Transform(canopy_base, carla.Rotation(yaw=canopy_yaw))
        if kf != self.k:
            try:
                new = self.w.spawn_actor(self.bp(kf), wtf)
                new.set_simulate_physics(False)
                new.set_collisions(False)
                old, self.wing, self.k = self.wing, new, kf
                old.destroy()
            except RuntimeError as e:
                print('[paraglider] frame {} not spawned: {}'.format(kf, e), flush=True)
                self.wing.set_transform(wtf)
        else:
            self.wing.set_transform(wtf)
        h = self.h
        h['phase'] = ph
        if self.k == S.NF - 1 and h.get('state') == 'falling':
            h.update(state='resting', landing_frame=fr)
            write_hazard_log(h)
        self.box = self.contact_box(hang, hyaw, self.pitch, self.bank, self.k, ph, wtf)
        leftmost = self.box.location.y - self.box.extent.y
        if progress >= 1.0 and leftmost > self.exit_l - VERGE_M and h.get('instruction') == 'stop':
            h['signals'][-1][2] = t
            h['signals'].append(['go', t, None])
            h.update(instruction='go', state='clear')
            write_hazard_log(h)

    def contact_box(self, hang, hyaw, pitch, bank, kf, ph, wing_tf):
        """In the frame's axes: the pilot (feet to helmet) and the wing's points below LOW_M over the road."""
        g = self.f.location.z
        r = math.radians(hyaw)
        c, s = math.cos(r), math.sin(r)
        feet = hang.z + (S.GROUND_Z if ph in ('final', 'landed') else -0.95)
        pts = [carla.Location(hang.x + dx * c - dy * s, hang.y + dx * s + dy * c, z)
               for dx in (-0.35, 0.45) for dy in (-0.35, 0.35) for z in (feet, hang.z + 0.5)]
        tau = kf * S.DT
        base = wing_tf.location
        wing_yaw = math.radians(wing_tf.rotation.yaw)
        c, s = math.cos(wing_yaw), math.sin(wing_yaw)
        for (x, y, z) in S.samples(tau, every=1):
            if kf == 0:
                cp, sp_ = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
                x, z = x * cp - z * sp_, x * sp_ + z * cp
                cb, sb = math.cos(math.radians(bank)), math.sin(math.radians(bank))
                y, z = y * cb - z * sb, y * sb + z * cb
            wz = base.z + z
            if wz - g < LOW_M:
                pts.append(carla.Location(base.x + x * c - y * s, base.y + x * s + y * c, wz))
        fw, rv = self.f.get_forward_vector(), self.f.get_right_vector()
        o = self.f.location
        xs = [(p.x - o.x) * fw.x + (p.y - o.y) * fw.y for p in pts]
        ls = [(p.x - o.x) * rv.x + (p.y - o.y) * rv.y for p in pts]
        zs = [p.z for p in pts]
        return carla.BoundingBox(carla.Location(0.5 * (min(xs) + max(xs)), 0.5 * (min(ls) + max(ls)), 0.5 * (min(zs) + max(zs))),
                                 carla.Vector3D(0.5 * (max(xs) - min(xs)) + 0.05, 0.5 * (max(ls) - min(ls)) + 0.05,
                                                0.5 * (max(zs) - min(zs)) + 0.05))

    def destroy(self):
        try:
            if self.k != 0 and self.wing.is_alive:
                self.wing.destroy()
        except RuntimeError:
            pass


class GliderProxy(object):
    """The hazard actor: the pilot's id, the box round the pilot and the wing's low parts in the frame's axes."""

    def __init__(self, gl):
        self._g = gl

    def __getattr__(self, name):
        return getattr(self._g.body, name)

    @property
    def bounding_box(self):
        return self._g.box

    def get_transform(self):
        return carla.Transform(carla.Location(self._g.f.location.x, self._g.f.location.y, self._g.f.location.z),
                               carla.Rotation(yaw=self._g.f.rotation.yaw))

    def get_location(self):
        return self.get_transform().location

    def get_velocity(self):
        return carla.Vector3D(0.0, 0.0, 0.0)


class Tick(AtomicBehavior):
    def __init__(self, gl, final=False, name='GliderTick'):
        super().__init__(name)
        self._g, self._final = gl, final

    def update(self):
        self._g.tick()
        return running()

    def terminate(self, new_status):
        if self._final and new_status == py_trees.common.Status.INVALID:
            self._g.destroy()
        super().terminate(new_status)


class Approach(AtomicBehavior):
    """From the trigger, hold until the ego's arrival leaves room for the approach at the nominal pace (or for
    MAX_HOLD_S), then start the descent and publish the stop cue used by the expert."""

    def __init__(self, gl, h, name='GliderApproach'):
        super().__init__(name)
        self._g, self._h = gl, h
        self._t_armed = None

    def update(self):
        if self._g.p.t_trig is None:
            t = GameTime.get_time()
            self._t_armed = t if self._t_armed is None else self._t_armed
            e = self._g.eta()
            if e is not None and e[2] - TOUCHDOWN_TTC_S > APP_S and t - self._t_armed < MAX_HOLD_S:
                self._g.tick()
                return running()
            self._g.p.t_trig = t
            self._h.update(hold_s=round(t - self._t_armed, 2),
                           onset_gap_m=round(e[0], 2) if e else None, onset_ego_speed_ms=round(e[1], 2) if e else None)
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='falling')
            self._h.update(instruction='stop', signals=[['stop', t, None]])
            write_hazard_log(self._h)
        self._g.tick()
        return running()


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    left, right = carriageway(wp)
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, wp.transform.location.z), tf.rotation)
    td_l = float(m.get('td_l', -0.5))
    plan = Plan(m, td_l)
    aid = a.get('id', 'paraglider')
    p0 = plan.beat(0.0)
    fw, rv = frame.get_forward_vector(), frame.get_right_vector()
    hang0 = carla.Location(frame.location.x + fw.x * p0[0] + rv.x * p0[1], frame.location.y + fw.y * p0[0] + rv.y * p0[1],
                           frame.location.z + p0[2])
    rot0 = carla.Rotation(yaw=frame.rotation.yaw + 180.0)
    body = scn._spawn(dict(a, asset=BODY_BP), carla.Transform(hang0, rot0))
    legs = scn._spawn({'asset': LEGS_BP, 'id': aid + '_legs', 'hazard': False},
                      carla.Transform(hang0 + carla.Location(z=HIP_Z), rot0))
    wing = scn._spawn({'asset': WING_BP % 0, 'id': aid + '_wing', 'hazard': False}, carla.Transform(hang0, rot0))
    for x in (body, legs, wing):
        x.set_simulate_physics(False)
        # Contact is scored by GliderProxy. A kinematic prop's rigid body can
        # launch the car when the canopy sweeps into it.
        x.set_collisions(False)
    td = carla.Location(frame.location.x + rv.x * plan.td[1], frame.location.y + rv.y * plan.td[1], frame.location.z)
    h = scn._hazard(dict(a, asset=BODY_BP), body, td, hang0, fw, td, 'paraglider', state='armed')
    # the wing's nearest reach towards the ego once it lies (it falls forward, the way he flew: towards the ego)
    reach = max(p[0] for p in S.samples((S.NF - 1) * S.DT, every=1)) + RUN_M
    stop_x = -(reach + 0.5)
    gl = Glider(scn._world, frame, plan, body, legs, wing, h, right, ego=scn.ego_vehicles[0], stop_x=stop_x)
    proxy = GliderProxy(gl)
    h['actor'] = proxy
    stop_line = carla.Location(frame.location.x + fw.x * stop_x, frame.location.y + fw.y * stop_x, frame.location.z)
    h.update(stop_line=stop_line, pass_at=stop_line, travel_s=APP_S,
             also_ids=[legs.id],
             source_info={'carriageway': [round(left, 2), round(right, 2)], 'reach_m': round(reach, 1),
                          'hold': [plan.hx, plan.hl, plan.hz], 'w1': list(plan.w1), 'w2': list(plan.w2),
                          'td_l': plan.td[1], 'touchdown_ttc_s': TOUCHDOWN_TTC_S,
                          'rate_bounds': [RATE_MIN, RATE_MAX], 'max_hold_s': MAX_HOLD_S})
    scn._carriers += [(aid + '_legs', legs)]
    scn._pre_trigger.append(Tick(gl, name='GliderBeat'))
    scn._extra.append(Tick(gl, final=True))
    return proxy, h, Approach(gl, h), td


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Stop short of the wing and release the brake once the road is clear."""
    if h.get('instruction') != 'stop':
        return target_speed, brake, reduced
    res = agent._hazard_distance_on_route(route_points, h['stop_line'])
    v = agent._vehicle.get_velocity().length()
    decel = None
    if res is not None:
        gap = res[0] - agent._vehicle.bounding_box.extent.x - STOP_MARGIN_M
        if gap > 0.0 and v * v / (2.0 * gap) <= COMFORT_DECEL:
            decel = COMFORT_DECEL
    return stop_short(agent, route_points, h['stop_line'], STOP_MARGIN_M, target_speed, brake, reduced, 'paraglider', h,
                      decel=decel)


def suitable(world, path, a, trig0, reject):
    landing = spot(a, trig0)
    if landing < 65 or len(path) - landing < 15:
        reject['paraglider: landing too near a route end'] += 1
        return False
    yaw = path[landing].transform.rotation.yaw
    if any(wp.is_junction or abs((wp.transform.rotation.yaw - yaw + 180) % 360 - 180) > 7
           for wp in path[landing - 65:landing + 15]):
        reject['paraglider: bend or junction near landing'] += 1
        return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 200.0))) / 2.0)


def verify(world, path, a, trig0, reject):
    """Check that the pilot can reach a level, unobstructed verge beside the touchdown."""
    from families.balloon import _streamed

    wp = path[spot(a, trig0)]
    frame = wp.transform
    _, right = carriageway(wp)
    _streamed(world, frame.location, ticks=8)
    td_l = float((a.get('motion') or {}).get('td_l', -0.5))
    obstacles = {carla.CityObjectLabel.GuardRail, carla.CityObjectLabel.Fences, carla.CityObjectLabel.Walls,
                 carla.CityObjectLabel.Buildings, carla.CityObjectLabel.Poles, carla.CityObjectLabel.Vegetation}
    for x in (-7.0, -4.0, -1.5, 1.0, 4.0):
        for l in (td_l, right, right + VERGE_M, right + VERGE_M + 5.5):
            p = offset(frame, x, l)
            height = ground_z(world, p, math.inf)
            if abs(height - frame.location.z) > 0.4:
                reject['paraglider: landing or verge is not level'] += 1
                return False
        for height in (0.25, 0.85):
            hits = world.cast_ray(offset(frame, x, td_l, height),
                                  offset(frame, x, right + VERGE_M + 5.5, height))
            if any(hit.label in obstacles for hit in hits):
                reject['paraglider: obstructed verge'] += 1
                return False
    # Check the sightline and approach as well as the touchdown. A verge can be level
    # and still sit under a continuous canopy of trees.
    for x in range(-130, 101, 10):
        for l in (-4.0, -1.0, 2.0, 5.0, 8.0):
            low, high = offset(frame, x, l, 2.0), offset(frame, x, l, 30.0)
            if any(hit.label in obstacles for hit in world.cast_ray(high, low)):
                reject['paraglider: overhead obstruction'] += 1
                return False
    return True


BUILDERS = {'paraglider': build}
EXPERT = {'paraglider': expert}
SUITABLE = {'paraglider': suitable}
SPOT = {'paraglider': spot}
VERIFY = {'paraglider': verify}
BLOCKING = {'paraglider'}
ONSET_WORDS = {'paraglider': ('', 'he comes in to land')}
