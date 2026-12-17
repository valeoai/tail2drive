"""What the street families (pram, fallen, bag, latewalk: pack CBStreet, assets/sources/make_street.py) share: the
kerb beside the ego's lane, ground heights along a path, bone poses held on a walker, a control's oracle and walker
steering. Not a family itself (the underscore keeps the loader off it)."""
import math

from families._common import RUNTIME, AtomicBehavior, ahead_of, carla, forward_speed, running

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

ROAD_LANES = ('Driving', 'Parking', 'Shoulder', 'Biking', 'Border', 'Bidirectional', 'Restricted', 'Stop')


def lane_kind(wp):
    return str(wp.lane_type).split('.')[-1]


def kerb(wp, side):
    """The kerb on `side` ('right': the ego's side; 'left': beyond the oncoming lanes) of the road at wp (the ego lane):
    {'offset': lateral m from wp's centre to the kerb line (right positive), 'sidewalk': its width (None when no
    Sidewalk lane), 'driving': driving lanes between the ego's and the kerb, 'parking': parking lanes there}. Past
    the centre line the lanes face the other way: outwards is their right."""
    sgn = 1.0 if side == 'right' else -1.0
    off, x, same, n_drive, n_park = 0.5 * wp.lane_width, wp, True, 0, 0
    for _ in range(12):
        if side == 'right':
            n = x.get_right_lane()
        else:
            n = x.get_left_lane() if same else x.get_right_lane()
            if n is not None and same and n.lane_id * wp.lane_id < 0:
                same = False
            elif n is not None and not same and n.lane_id * wp.lane_id > 0:
                n = None
        if n is None or n.lane_type == carla.LaneType.NONE or n.lane_width < 0.1:
            return {'offset': sgn * off, 'sidewalk': None, 'driving': n_drive, 'parking': n_park}
        k = lane_kind(n)
        if k == 'Sidewalk':
            return {'offset': sgn * off, 'sidewalk': n.lane_width, 'driving': n_drive, 'parking': n_park}
        if k not in ROAD_LANES:
            return {'offset': sgn * off, 'sidewalk': None, 'driving': n_drive, 'parking': n_park}
        n_drive += k == 'Driving'
        n_park += k == 'Parking'
        off += n.lane_width
        x = n
    return {'offset': sgn * off, 'sidewalk': None, 'driving': n_drive, 'parking': n_park}


def ground_at(world, loc, up=1.6, probe=4.0):
    """The height of the first surface under loc (probing from `up` m above it), or None."""
    g = world.ground_projection(carla.Location(loc.x, loc.y, loc.z + up), probe)
    return None if g is None else g.location.z


def ground_profile(world, a, b, step=0.2, z0=None):
    """[(s, z)] every `step` m from a to b: the surface under the path (a kerb's drop shows), gaps filled from the
    neighbours (or z0)."""
    d = math.hypot(b.x - a.x, b.y - a.y)
    n = max(1, int(d / step))
    prof = []
    for i in range(n + 1):
        u = i / float(n)
        p = carla.Location(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, a.z + (b.z - a.z) * u)
        prof.append([u * d, ground_at(world, p)])
    known = [z for _, z in prof if z is not None]
    fill = known[0] if known else (z0 if z0 is not None else a.z)
    for p in prof:
        if p[1] is None:
            p[1] = fill
        fill = p[1]
    return prof


def profile_z(prof, s):
    if s <= prof[0][0]:
        return prof[0][1]
    for (s0, z0), (s1, z1) in zip(prof, prof[1:]):
        if s <= s1:
            return z0 + (z1 - z0) * (s - s0) / max(1e-6, s1 - s0)
    return prof[-1][1]


class Pose(object):
    """Bone offsets held on a walker: {bone: (dx, dy, dz, dpitch, dyaw, droll)} added to its rest bones (read once), as
    SEATED_POSE is; set every tick (the skeleton only takes it while a camera renders the walker)."""

    def __init__(self, walker):
        self._w, self._rel = walker, None

    def apply(self, pose):
        if pose is None:
            self._w.blend_pose(0.0)
            return
        if self._rel is None:
            self._rel = {b.name: b.relative for b in self._w.get_bones().bone_transforms}
        ctrl = []
        for b, (dx, dy, dz, dp, dyw, dr) in pose.items():
            q = self._rel.get(b)
            if q is None:
                continue
            ctrl.append((b, carla.Transform(carla.Location(q.location.x + dx, q.location.y + dy, q.location.z + dz),
                                            carla.Rotation(pitch=q.rotation.pitch + dp, yaw=q.rotation.yaw + dyw,
                                                           roll=q.rotation.roll + dr))))
        self._w.set_bones(carla.WalkerBoneControlIn(ctrl))
        self._w.blend_pose(1.0)
        self._w.show_pose()


def mix(a, b, u):
    """Bone offsets eased from pose a (u=0) to b (u=1)."""
    out = {}
    for k in set(a) | set(b):
        x, y = a.get(k, (0.0,) * 6), b.get(k, (0.0,) * 6)
        out[k] = tuple(p + (q - p) * u for p, q in zip(x, y))
    return out


# lying where they fell (tools/lie_test.py, 2 Dec, close-up stills from the kerb and a driver's view): the hips lowered
# 0.92 m and turned 90 deg about their yaw: the body lies on its side along the walker's own left-right axis, the upper
# arm forward and the upper knee drawn up (a recovery-like heap); 'back': turned about their roll instead (along the
# walker's facing), 0.88 m down, arms spread
LYING = {
    'side': {'crl_hips__C': (0.0, 0.92, 0.0, 0.0, 90.0, 0.0), 'crl_arm__L': (0.0, 0.0, 0.0, 60.0, 0.0, 0.0),
             'crl_thigh__L': (0.0, 0.0, 0.0, 0.0, 0.0, 50.0), 'crl_leg__L': (0.0, 0.0, 0.0, 0.0, 0.0, -80.0)},
    'side_r': {'crl_hips__C': (0.0, 0.92, 0.0, 0.0, -90.0, 0.0), 'crl_arm__R': (0.0, 0.0, 0.0, 60.0, 0.0, 0.0),
               'crl_thigh__R': (0.0, 0.0, 0.0, 0.0, 0.0, 50.0), 'crl_leg__R': (0.0, 0.0, 0.0, 0.0, 0.0, -80.0)},
    'back': {'crl_hips__C': (0.0, 0.88, 0.0, 0.0, 0.0, -90.0), 'crl_arm__R': (0.0, 0.0, 0.0, 0.0, 70.0, 0.0),
             'crl_arm__L': (0.0, 0.0, 0.0, 0.0, -70.0, 0.0)},
}
# arms (GESTURE_POSES' measured offsets, as (pitch, yaw, roll) on crl_arm__*): both overhead and out (flagging the traffic
# down), the right one swinging aside (waving the car on), the right one forward (reaching out)
ARMS = {
    'flag_a': {'crl_arm__R': (0, 0, 0, 0.0, 165.0, 0.0), 'crl_arm__L': (0, 0, 0, 0.0, -165.0, 0.0)},
    'flag_b': {'crl_arm__R': (0, 0, 0, 0.0, 110.0, 0.0), 'crl_arm__L': (0, 0, 0, 0.0, -110.0, 0.0)},
    'wave_a': {'crl_arm__R': (0, 0, 0, 0.0, 90.0, 0.0)},
    'wave_b': {'crl_arm__R': (0, 0, 0, 70.0, 60.0, 0.0)},
    'reach': {'crl_arm__R': (0, 0, 0, 90.0, 0.0, 0.0), 'crl_arm__L': (0, 0, 0, 80.0, 0.0, 0.0)},
}


def sweep(a, b, hz, t):
    return mix(ARMS[a], ARMS[b], 0.5 - 0.5 * math.cos(2.0 * math.pi * hz * t))


def set_instruction(h, instr, t):
    """As WalkerGesture: the hazard's instruction (stop / go / None) and its windows in 'signals'."""
    if instr == h.get('instruction'):
        return
    sig = h.setdefault('signals', [])
    if sig and sig[-1][2] is None:
        sig[-1][2] = round(t, 2)
    if instr is not None:
        sig.append([instr, round(t, 2), None])
    h['instruction'] = instr


def walk(walker, target, speed, arrive=0.25):
    """A walking control towards target (animated), True once within `arrive` m (then it stands)."""
    loc = walker.get_location()
    dx, dy = target.x - loc.x, target.y - loc.y
    d = math.hypot(dx, dy)
    if d <= arrive:
        walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(dx / max(d, 1e-6), dy / max(d, 1e-6), 0.0), speed=0.0))
        return True
    walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(dx / d, dy / d, 0.0), speed=float(speed)))
    return False


def stand(walker, face=None):
    d = face if face is not None else walker.get_transform().get_forward_vector()
    walker.apply_control(carla.WalkerControl(direction=carla.Vector3D(d.x, d.y, 0.0), speed=0.0))


class KeepCalmOracle(AtomicBehavior):
    """A distractor's oracle (spec control: true): driving on as usual is right. h['oracle']: given (the ego reached
    zone_start), stopped (under 0.5 m/s for stop_s inside the zone: the needless reaction, decided at once), passed
    (its front past zone_end), obeyed = passed and not stopped. Passing does not decide the run: the route must be
    finished for gate 3 (run_gates stops a run whose verdict is decided, and a cut run is not 'Completed')."""

    def __init__(self, ego, h, zone_start, zone_end, stop_s=2.0, name='KeepCalmOracle'):
        super().__init__(name)
        self._ego, self._h, self._a, self._b, self._stop_s = ego, h, zone_start, zone_end, float(stop_s)
        self._slow_t0 = None

    def update(self):
        tf = CarlaDataProvider.get_transform(self._ego)
        if tf is None:
            return running()
        h, t = self._h, GameTime.get_time()
        o = h.setdefault('oracle', {'given': False, 'stopped': False, 'passed': False, 'obeyed': False,
                                    'authorised': False, 'decided': False, 'min_speed_ms': None})
        if o['decided'] or o['passed']:
            return running()
        front = self._ego.bounding_box.extent.x
        to_a, to_b = ahead_of(tf, self._a, front), ahead_of(tf, self._b, front)
        speed = forward_speed(self._ego, tf)
        if to_a <= 0.0 and not o['given']:
            o['given'] = True
            if h.get('onset_frame') is None:
                h.update(onset_frame=GameTime.get_frame(), onset_time=t)
            write_hazard_log(h)
        if o['given'] and to_b > 0.0:
            o['min_speed_ms'] = round(speed if o['min_speed_ms'] is None else min(o['min_speed_ms'], speed), 2)
            if speed < 0.5:
                self._slow_t0 = t if self._slow_t0 is None else self._slow_t0
                if t - self._slow_t0 >= self._stop_s:
                    o.update(stopped=True, obeyed=False, decided=True, outcome='stopped for nothing')
                    write_hazard_log(h)
            else:
                self._slow_t0 = None
        if to_b <= 0.0 and not o['stopped']:
            o.update(passed=True, obeyed=bool(o['given']), outcome='drove on')
            write_hazard_log(h)
        return running()

    def terminate(self, new_status):
        if RUNTIME:
            write_hazard_log(self._h)
        super().terminate(new_status)
