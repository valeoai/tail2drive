"""The traffic officer's hand signals, on CARLA 1.0's walker skeleton (crl_* bones).

A key pose is {bone: (dpitch, dyaw, droll)}, degrees added to the bone's rest rotation (relative to its parent), as
carla.WalkerBoneControlIn takes them. The keys are measured, not guessed: gates/gesture_lab.py reads back every bone's
world position and solves the offsets for target directions of the upper arm, the forearm, the fingers and the palm, in
the walker's frame (x forward, y right, z up); its TARGETS say what each key is. Earlier poses were Euler offsets set
by eye and read badly from the driver's seat.

Signaller plays a spec's sequence [{pose, hold_s|duration_s}] on a walker: each pose eased in (quaternion blend of every
bone, so an arm swings the short way round, never through the body), GO played side-on with a sweeping arm and the head
on the driver, and a held paddle carried by the hand.
"""
import math

import carla

# key poses, solved by gates/gesture_lab.py solve (walker.pedestrian.0020's skeleton; the crl_* rig is shared)
KEYS = {
    'rest': {},
    # STOP (the Vienna Convention's art. 6.3(a), and review: the arm upright, palm to the driver):
    # the right arm raised upright, the flat hand, palm forward; 'stop_up' the same
    'stop': {'crl_arm__R': (180.0, -26.2, 150.0), 'crl_foreArm__R': (22.5, 11.2, 0.0), 'crl_hand__R': (-78.8, 67.5, 60.0)},
    # 'stop_out', facing the driver: the right arm out towards him at shoulder height, 45 degrees out to the side (straight at
    # him it was foreshortened to a hand by the face: a salute, from the driver's seat; raised above the shoulder, it
    # looked like one from the side), elbow nearly straight, the hand bent up, the open palm to him, fingers up; 'stop_l'
    # the same with the left arm (a guard's free hand)
    'stop_out': {'crl_arm__R': (-45.0, 84.4, 180.0), 'crl_foreArm__R': (16.9, -5.6, 0.0), 'crl_hand__R': (140.6, 56.2, 11.2)},
    'stop_l': {'crl_arm__L': (64.7, -106.9, 225.0), 'crl_foreArm__L': (11.2, 0.0, 45.0), 'crl_hand__L': (-5.6, 174.4, 98.4)},
    # HOLD (art. 6.3(b)): both arms outstretched sideways, palms forward
    'hold': {'crl_arm__R': (-2.8, 73.1, 112.5), 'crl_foreArm__R': (22.5, 2.8, 0.0), 'crl_hand__R': (-118.1, 253.1, -118.1),
             'crl_arm__L': (22.5, -84.4, -213.8), 'crl_foreArm__L': (22.5, 0.0, 67.5), 'crl_hand__L': (-5.6, 191.2, 180.0)},
    # GO facing the driver, a beckoning wave: the arm out towards him at shoulder height, palm up ('beckon_a'), the
    # forearm swung up and back towards the head, palm to himself ('beckon_b'), and back; '_l': the left arm
    'beckon_a': {'crl_arm__R': (-45.0, 84.4, 180.0), 'crl_foreArm__R': (19.7, -2.8, 0.0), 'crl_hand__R': (-22.5, 64.7, 56.2)},
    'beckon_b': {'crl_arm__R': (-45.0, 84.4, 180.0), 'crl_foreArm__R': (-25.3, -61.9, 0.0), 'crl_hand__R': (-28.1, 56.2, 56.2)},
    'beckon_a_l': {'crl_arm__L': (64.7, -106.9, 225.0), 'crl_foreArm__L': (16.9, 0.0, 135.0),
                   'crl_hand__L': (137.8, 39.4, 11.2)},
    'beckon_b_l': {'crl_arm__L': (64.7, -106.9, 225.0), 'crl_foreArm__L': (-42.2, 50.6, 45.0),
                   'crl_hand__L': (-129.4, -129.4, 191.2)},
    # a paddle's pole held upright in the right hand in front of him, the sign above his head
    'paddle': {'crl_arm__R': (-33.8, 0.0, -11.2), 'crl_foreArm__R': (-42.2, 104.1, 0.0),
               'crl_hand__R': (126.6, 222.2, -101.2)},
    # the head on the driver while side-on (neck and head turned about 70 degrees, no tilt)
    'look_l': {'crl_neck__C': (39.4, 0.0, 0.0), 'crl_Head__C': (-33.8, -11.2, 2.8)},
    'look_r': {'crl_neck__C': (-64.7, 0.0, 0.0), 'crl_Head__C': (-5.6, 0.0, -2.8)},
    # GO, side-on (the driver on his left): the left arm points at the driver, palm up ('go_a'), and sweeps forward round
    # to his right, the way to go ('go_b')
    'go_a': {'crl_arm__L': (30.0, -90.0, 60.0), 'crl_foreArm__L': (22.5, 7.5, 90.0), 'crl_hand__L': (0.0, 0.0, -15.0)},
    'go_b': {'crl_arm__L': (52.5, 131.2, 240.0), 'crl_foreArm__L': (15.0, 15.0, 45.0), 'crl_hand__L': (90.0, 56.2, 30.0)},
    # the free (left) hand pointing at the driver while the right is up
    'point_l': {'crl_arm__L': (78.8, 194.1, 236.2), 'crl_foreArm__L': (22.5, 2.8, 112.5), 'crl_hand__L': (120.9, 210.9, 208.1)},
    # the rolling GO ('roll', facing the driver): the right arm turned round like a wheel, out at him palm up
    # ('roll_a'), up over the top ('roll_b'), back past his side, the way to go ('roll_c'), and round again
    'roll_a': {'crl_arm__R': (-47.8, 90.0, 67.5), 'crl_foreArm__R': (30.9, 2.8, 0.0), 'crl_hand__R': (-56.2, -101.2, -135.0)},
    'roll_b': {'crl_arm__R': (-19.7, 135.0, 241.9), 'crl_foreArm__R': (19.7, 11.2, 0.0), 'crl_hand__R': (174.4, 230.6, -106.9)},
    'roll_c': {'crl_arm__R': (30.9, 56.2, 56.2), 'crl_foreArm__R': (19.7, 0.0, 0.0), 'crl_hand__R': (8.4, 11.2, 0.0)},
    # the top of the side-on rolling GO ('roll_side'): go_a -> go_b -> go_up -> go_a
    'go_up': {'crl_arm__L': (157.5, 16.9, 202.5), 'crl_foreArm__L': (19.7, 0.0, -157.5), 'crl_hand__L': (185.6, 61.9, 0.0)},
    # mirrored, the driver on his right (he stands left of the driver's lane)
    'go_a_r': {'crl_arm__R': (-19.7, 87.2, 225.0), 'crl_foreArm__R': (22.5, 0.0, 0.0), 'crl_hand__R': (-67.5, 61.9, 50.6)},
    'go_b_r': {'crl_arm__R': (-67.5, -143.4, 157.5), 'crl_foreArm__R': (8.4, -2.8, 0.0), 'crl_hand__R': (-129.4, 36.6, 90.0)},
    # flagging the traffic down (a warning, not a signal): both arms overhead, then out and up (gates/pose_test.py)
    'flag_a': {'crl_arm__R': (0.0, 165.0, 0.0), 'crl_arm__L': (0.0, -165.0, 0.0)},
    'flag_b': {'crl_arm__R': (0.0, 110.0, 0.0), 'crl_arm__L': (0.0, -110.0, 0.0)},
}

KEYS['stop_up'] = KEYS['stop']

# what each pose tells the ego
INSTRUCTION = {'stop': 'stop', 'stop_up': 'stop', 'stop_out': 'stop', 'stop_point': 'stop', 'hold': 'stop', 'wave_on': 'go',
               'go': 'go', 'go_side': 'go', 'roll': 'go', 'roll_side': 'go'}

RAISE_S = 0.7    # into a held pose (an arm raised to STOP)
TURN_S = 1.0     # turning side-on for GO while the arm comes up to point at the driver
SWEEP_S = 1.1    # one sweep of GO side-on, from the driver to the way to go (and as long back)
GO_SHOW_S = 1.8  # GO is told (the instruction) once the arm has turned side-on and swung once, not as it starts to
                 # move: the driver moved off at once and the clip ended before any GO was seen (police-0001, 4 Dec)
ROLL_S = 2.4    # one turn of the rolling GO (driver -> way to go -> over the top -> driver)
BECKON_S = 0.8   # one swing of the beckoning wave, the forearm up (and as long back down): 0.6 Hz
FLAG_HZ = 1.1    # flagging the traffic down: swings per second
FLIP_S = 0.5     # a paddle turned from STOP to SLOW
GRIP_M = 1.15    # where the hand holds the paddle's pole, from its foot (the pole is 1.7 m, the sign on top)
PADDLE_GRIP = (0.38, 0.21, 0.49)   # the right hand's grip in the paddle pose, in the walker's frame (fwd, right, up; m), measured


def quat(p, y, r):
    """UE's FRotator::Quaternion (degrees) -> (x, y, z, w)."""
    sp, cp = math.sin(math.radians(p) / 2.0), math.cos(math.radians(p) / 2.0)
    sy, cy = math.sin(math.radians(y) / 2.0), math.cos(math.radians(y) / 2.0)
    sr, cr = math.sin(math.radians(r) / 2.0), math.cos(math.radians(r) / 2.0)
    return (cr * sp * sy - sr * cp * cy, -cr * sp * cy - sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy)


def rotator(q):
    """UE's FQuat::Rotator -> (pitch, yaw, roll) degrees."""
    x, y, z, w = q
    sing = z * x - w * y
    yaw = math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    if sing < -0.4999995:
        return -90.0, yaw, _norm(-yaw - 2.0 * math.degrees(math.atan2(x, w)))
    if sing > 0.4999995:
        return 90.0, yaw, _norm(yaw - 2.0 * math.degrees(math.atan2(x, w)))
    return (math.degrees(math.asin(2.0 * sing)), yaw,
            math.degrees(math.atan2(-2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))))


def _same(a, b):
    return abs(sum(x * y for x, y in zip(a, b))) > 0.9999


def _norm(a):
    return (a + 180.0) % 360.0 - 180.0


def slerp(a, b, u):
    d = sum(x * y for x, y in zip(a, b))
    if d < 0.0:   # the short way round
        b, d = tuple(-x for x in b), -d
    if d > 0.9995:
        q = tuple(x + (y - x) * u for x, y in zip(a, b))
    else:
        th = math.acos(d)
        sa, sb = math.sin((1.0 - u) * th) / math.sin(th), math.sin(u * th) / math.sin(th)
        q = tuple(sa * x + sb * y for x, y in zip(a, b))
    n = math.sqrt(sum(x * x for x in q)) or 1.0
    return tuple(x / n for x in q)


def ease(u):
    """0 -> 1 with zero speed at both ends (no snapping into or out of a pose)."""
    u = min(1.0, max(0.0, u))
    return 0.5 - 0.5 * math.cos(math.pi * u)


def control(rel, offsets):
    """[(bone, Transform)] for WalkerBoneControlIn: each bone's rest relative transform with the offsets added."""
    out = []
    for b, (dp, dy, dr) in offsets.items():
        if b not in rel:
            continue
        r = rel[b]
        out.append((b, carla.Transform(r.location, carla.Rotation(pitch=r.rotation.pitch + dp, yaw=r.rotation.yaw + dy,
                                                                    roll=r.rotation.roll + dr))))
    return out


def bones_used():
    return sorted({b for k in KEYS.values() for b in k})


def mix(*names):
    """One key from several (later ones win per bone): an arm's sweep with the head turned, a paddle in the other hand."""
    out = {}
    for n in names:
        out.update(KEYS.get(n) or {})
    return out


class Signaller:
    """Plays a hand-signal sequence [{pose, hold_s|duration_s}] on a walker; update(elapsed s) each tick.

    poses: stop / stop_up (the right arm upright, palm to the driver), stop_out (the arm out at him, palm to him), hold
    (both arms out to the sides), wave_on / go (a beckoning wave facing him), go_side (turned side-on, the arm nearer the
    driver sweeping from him to the way to go, head on him), flag (both arms swinging overhead), rest. Every change is
    eased from wherever the body is.

    side: +1 when the walker stands right of the driver's lane (he turns right for GO, the driver on his left, the left
    arm sweeps), -1 mirrored. paddle: {'prop': actor, 'yaw_stop': deg, 'yaw_go': deg} (world yaws showing STOP, or
    SLOW, to the driver): the pole held upright in the right hand, which keeps holding it, the left arm signalling."""

    def __init__(self, walker, sequence, side=1, paddle=None, rel=None, go_yaw=None):
        self.w, self.seq, self.side, self.paddle = walker, list(sequence or []), (1 if side >= 0 else -1), paddle
        self.rel0, self.rel, self.loc0, self.yaw0, self.go_yaw = rel, None, None, None, go_yaw
        self.cur, self.yaw = None, None
        self._step, self._snap, self._released = -1, None, False
        self._pyaw = None

    # -- poses --------------------------------------------------------------------------------------------------------
    def _full(self, offsets):
        out = {}
        for b in self.bones:
            r = self.rel[b].rotation
            o = offsets.get(b, (0.0, 0.0, 0.0))
            out[b] = quat(r.pitch + o[0], r.yaw + o[1], r.roll + o[2])
        return out

    def _key(self, name):
        """The full target pose(s) for a step: (pose, yaw) or, for a sweep, ((a, b), yaw, period)."""
        hold = ('paddle',) if self.paddle else ()
        if name in ('go', 'wave_on'):   # a beckoning wave, facing the driver (the left arm when the right holds a paddle)
            sfx = '_l' if self.paddle else ''
            a, b = self._full(mix('beckon_a' + sfx, *hold)), self._full(mix('beckon_b' + sfx, *hold))
            return (a, b), self.yaw0, 2.0 * BECKON_S
        if name == 'go_side':   # side-on, the arm nearer the driver sweeping from him to the way to go, head on him
            if self.paddle and self.side < 0:   # the right hand holds the paddle: no sweep, SLOW shown facing him
                return self._full(mix('paddle')), self.yaw0
            sfx = '' if self.side > 0 else '_r'
            look = 'look_l' if self.side > 0 else 'look_r'
            a, b = self._full(mix('go_a' + sfx, look, *hold)), self._full(mix('go_b' + sfx, look, *hold))
            return (a, b), self.go_yaw, 2.0 * SWEEP_S
        if name == 'roll':   # facing the driver, the right arm turned round like a wheel
            hold_l = ('paddle',) if self.paddle else ()
            return tuple(self._full(mix(k, *hold_l)) for k in ('roll_a', 'roll_b', 'roll_c')), self.yaw0, ROLL_S
        if name == 'roll_side' and not (self.paddle and self.side < 0):   # side-on, the arm turned round and round
            sfx = '' if self.side > 0 else '_r'
            look = 'look_l' if self.side > 0 else 'look_r'
            keys = ('go_a', 'go_b', 'go_up') if self.side > 0 else ('go_a_r', 'go_b_r')
            return tuple(self._full(mix(k, look, *hold)) for k in keys), self.go_yaw, ROLL_S
        if name == 'stop_point':   # the right arm up, the left hand pointing at the driver
            return self._full(mix('stop', 'point_l')), self.yaw0
        if name == 'flag':
            return (self._full(mix('flag_a')), self._full(mix('flag_b'))), self.yaw0, 1.0 / FLAG_HZ
        if name in ('stop', 'stop_up', 'stop_out') and self.paddle:   # the paddle up in the right hand, the left
            return self._full(mix('stop_l', 'paddle')), self.yaw0      # hand's palm to the driver
        if name in KEYS and name != 'rest':
            return self._full(mix(name, *hold)), self.yaw0
        return self._full(mix(*hold)), self.yaw0

    def _apply(self, pose, yaw):
        ctrl = [(b, carla.Transform(self.rel[b].location, _rot(rotator(q)))) for b, q in pose.items()]
        self.w.set_bones(carla.WalkerBoneControlIn(ctrl))
        self.w.blend_pose(1.0)
        self.w.show_pose()
        if self.yaw is None or abs(yaw - self.yaw) > 0.05:
            self.w.set_transform(carla.Transform(self.loc0, carla.Rotation(yaw=yaw)))
        self.cur, self.yaw = pose, yaw

    # -- playing ------------------------------------------------------------------------------------------------------
    def start(self):
        # the rest pose, read before any override (once overridden, the bones report the override, not the animation)
        self.rel = self.rel0 or {b.name: b.relative for b in self.w.get_bones().bone_transforms}
        self.bones = [b for b in bones_used() if b in self.rel]
        tf = self.w.get_transform()
        self.loc0, self.yaw0 = tf.location, tf.rotation.yaw
        if self.go_yaw is None:   # side-on to wave the driver on: turned right if he stands right of the driver's lane
            self.go_yaw = self.yaw0 + 90.0 * self.side
        self.rest = self._full({})
        self.cur, self.yaw = self.rest, self.yaw0

    def hold(self):
        """Before the sequence: at rest, a paddle held up in the right hand."""
        if self.rel is None:
            self.start()
        if self.paddle and self._step < 0:
            self._apply(self._full(mix('paddle')), self.yaw0)

    def step_at(self, el):
        """(index, pose name, time into it) of the sequence at el s; index len(seq) once over."""
        acc = 0.0
        for i, s in enumerate(self.seq):
            dur = float(s.get('hold_s', s.get('duration_s', 3.0)))
            if el < acc + dur:
                return i, s.get('pose', 'rest'), el - acc
            acc += dur
        return len(self.seq), 'rest', el - acc

    def update(self, el):
        """Pose the walker for el s into the sequence; returns the pose name, None once over (released)."""
        if self.rel is None:
            self.start()
        i, name, pt = self.step_at(el)
        if i != self._step:
            self._step, self._snap = i, (self.cur, self.yaw)
        if i >= len(self.seq) and pt > (TURN_S if abs(_norm(self._snap[1] - self.yaw0)) > 5.0 else RAISE_S) + 0.1:
            if not self._released:
                if self.paddle:   # still holding it
                    self._apply(self._full(mix('paddle')), self.yaw0)
                else:
                    self.w.blend_pose(0.0)
                self._released = True
            return None
        tgt = self._key(name)
        (p0, y0) = self._snap
        if isinstance(tgt[0], tuple):   # a sweep: eased in to its first key, then swung between the two
            keys, yaw, period = tgt
            a = keys[0]
            t_in = TURN_S if name in ('go', 'wave_on', 'go_side', 'roll', 'roll_side') else 0.5
            if pt < t_in:
                pose = self._blend(p0, a, pt, t_in)
                y = y0 + _norm(yaw - y0) * ease(pt / t_in)
            elif len(keys) == 2:   # swung between the two
                u = 0.5 - 0.5 * math.cos(2.0 * math.pi * (pt - t_in) / period)
                pose, y = {n: slerp(a[n], keys[1][n], u) for n in a}, yaw
            else:   # round the keys in turn, each leg eased
                ph = ((pt - t_in) / period) % 1.0 * len(keys)
                k = int(ph)
                q0, q1, u = keys[k], keys[(k + 1) % len(keys)], ease(ph - k)
                pose, y = {n: slerp(q0[n], q1[n], u) for n in a}, yaw
        else:
            q, yaw = tgt
            t_in = TURN_S if abs(_norm(yaw - y0)) > 5.0 else RAISE_S
            pose = self._blend(p0, q, pt, t_in)
            y = y0 + _norm(yaw - y0) * ease(pt / t_in)
        self._apply(pose, y)
        return name

    def _blend(self, p0, q, pt, t_in):
        """From pose p0 to q over t_in s; an arm going back to rest leads (done in 60 % of the time) and one rising to a
        signal follows a quarter later, so that the two arms do not pass through a pose of their own (both out)."""
        lowering = [n for n in q if _same(q[n], self.rest[n]) and not _same(p0[n], self.rest[n])]
        lag = 0.25 * t_in if lowering else 0.0
        u_lead, u_lag = ease(pt / (0.6 * t_in)), ease((pt - lag) / (t_in - lag))
        return {n: slerp(p0[n], q[n], u_lead if n in lowering else u_lag) for n in q}

    # -- a held paddle --------------------------------------------------------------------------------------------------
    def carry(self, instruction, t):
        """The paddle's pole upright in the right hand's grip (where the hand was last drawn), STOP to the driver, turned
        to SLOW over FLIP_S once the instruction is go; t: the time in s."""
        if not self.paddle:
            return
        want = self.paddle['yaw_go'] if instruction == 'go' else self.paddle['yaw_stop']
        if self._pyaw is None:
            self._pyaw = [want, want, t]
        if want != self._pyaw[1]:
            self._pyaw = [self._pyaw_now(t), want, t]
        g, wt = grip(self.w, 'R'), self.w.get_transform()
        w = wt.location
        if g is None or not 0.25 < math.hypot(g.x - w.x, g.y - w.y) < 1.2 or abs(g.z - w.z - 0.45) > 0.6:
            # no skeleton to read (a server that does not render: every bone at the walker's origin): where the paddle
            # pose holds it, in his frame. Placed at his origin, the pole went through him and pushed him about (the
            # gate's oracle saw the ego pass him during STOP, guard-0013 on a GPU-less server, 4 Dec)
            f, r = wt.get_forward_vector(), wt.get_right_vector()
            gx, gy, gz = PADDLE_GRIP
            g = carla.Location(w.x + f.x * gx + r.x * gy, w.y + f.y * gx + r.y * gy, w.z + gz)
        self.paddle['prop'].set_transform(carla.Transform(carla.Location(g.x, g.y, g.z - GRIP_M),
                                                          carla.Rotation(yaw=self._pyaw_now(t))))

    def _pyaw_now(self, t):
        a, b, t0 = self._pyaw
        return a + _norm(b - a) * ease((t - t0) / FLIP_S)


def _rot(pyr):
    return carla.Rotation(pitch=pyr[0], yaw=pyr[1], roll=pyr[2])


def grip(walker, side='R'):
    """Where a pole held in the hand passes: between the wrist and the knuckles, a little out from the palm."""
    bt = {b.name: b.world.location for b in walker.get_bones().bone_transforms}
    s = '__' + side
    h, m, i, p = (bt.get(n + s) for n in ('crl_hand', 'crl_handMiddle01', 'crl_handIndex01', 'crl_handPinky01'))
    if h is None or m is None:
        return None
    c = carla.Location(h.x + 0.6 * (m.x - h.x), h.y + 0.6 * (m.y - h.y), h.z + 0.6 * (m.z - h.z))
    if i is not None and p is not None:   # out from the palm (the right palm's normal is -(index - pinky) x fingers)
        a, f = (i.x - p.x, i.y - p.y, i.z - p.z), (m.x - h.x, m.y - h.y, m.z - h.z)
        n = (a[1] * f[2] - a[2] * f[1], a[2] * f[0] - a[0] * f[2], a[0] * f[1] - a[1] * f[0])
        k = math.sqrt(sum(x * x for x in n)) or 1.0
        sg = -1.0 if side == 'R' else 1.0
        c = carla.Location(c.x + sg * 0.035 * n[0] / k, c.y + sg * 0.035 * n[1] / k, c.z + sg * 0.035 * n[2] / k)
    return c
