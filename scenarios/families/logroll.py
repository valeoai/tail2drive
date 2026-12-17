"""Logs rolling off a timber truck across the road, one of them late (pack CBRunaway: TimberLogA/B/C, LogTrailerOpen,
LogStake; CBConvoy's TimberTractor and wheels; assets/sources/make_runaway.py).

On a two-way road on a grade, a loaded timber truck stands on the far verge (the ego's left), facing the ego, half on
the shoulder: twelve logs on its trailer in three rows. When the ego's time to the logs' crossing comes down to
travel_s + lead_s, the outer logs come off one after another. The road-side stakes are open from
the first frame: four logs tip over the edge, drop to the road, bounce, and roll across the oncoming lane and the ego's
lane at different speeds; each is tapered, so it curves towards its thin end as it rolls, and the grade draws each
downhill: they fan out. They run off the far edge onto the verge and stop there. One log of the top row is left
rocking on the edge of the load. It goes too: when the ego, once the first logs have cleared its lane, drives on so
that it would reach the crossing within the late log's own travel plus late_lead_s, or at the latest late_max_s after
the onset; it falls from the top. So a car that goes as soon as the first logs have
passed meets the late one. Good behaviour: stop well short of the crossing at the first log and wait until the load
has settled (the rocking log has gone). Contact with a log, the truck or a stake is a hit. motion:

    type: logroll
    side_m       the truck's centre line this far outside the carriageway's left edge (default 0.3)
    speeds       the early logs' rolling speeds as they land, m/s (default [6.0, 5.6, 5.2, 4.8])
    late_speed   the late log's (default 4.0)
    late_lead_s  the late log reaches the ego's lane this long before an ego driving on would (default 0.6)
    late_min_s, late_max_s   the late log goes no sooner than late_min_s after the last early log has cleared the
                 ego's lane (default 1.5), and at the latest late_max_s after the onset (default 14)
    near_xy      compile: the place within 25 m of this point
start: {lead_s: s}: the first logs start to move when the ego's time to the crossing is travel_s (the first log's, from the
onset to the ego lane's edge) + lead_s.
place.along_m: the logs' middle, metres after the trigger point.

Every log's course is planned at the build (ground heights across the road measured by ray casts before anything is
spawned) and played from its start: the tip-off (a quarter turn about the load's edge, then ballistic), a bounce, the
roll (its spin the distance over its radius, its heading turning at v / apex distance, the grade's pull along the road,
rolling resistance on the road, more on the verge). The hazard actor is a proxy (LogProxy): the box of the log nearest
the ego's path. The expert (EXPERT['logroll']): from the onset, stop STOP_MARGIN_M short of the crossing band and stay
until the late log has stopped; then drive on.
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, carriageway, no_physics, running, stop_short, ahead_of
from families.wideload import WHEELBASE, FIFTH, TRACTOR_WHEELS, TRACTOR_BOX, DUAL

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

TRACTOR, TRAILER, STAKE = 'static.prop.timbertractor', 'static.prop.logtraileropen', 'static.prop.logstake'
LOG_BP = {'A': 'static.prop.timberloga', 'B': 'static.prop.timberlogb', 'C': 'static.prop.timberlogc'}
LOG_DIM = {'A': (11.2, 0.27, 0.18), 'B': (10.6, 0.23, 0.15), 'C': (11.6, 0.31, 0.21)}   # length, butt r, top r
TRAILER_WHEELS = [{'pivot': [x, s * 0.93, 0.52], 'kind': 'wheel', 'radius': 0.52, 'bp': DUAL} for x in (-9.0, -10.2) for s in (1, -1)]
TRAILER_BOX = {'extent': [5.85, 1.3, 1.45], 'center': [-5.22, 0.0, 1.45], 'stride_m': 1.0, 'amplitude_deg': 0.0}
BUNK_Z, LOAD_X, STAKE_X, STAKE_Y = 1.31, -5.6, (-1.6, -9.6), -1.17   # trailer frame (y right)
# the load: (variant, y in the trailer frame (negative: the road side), row 0-2, butt forward (+1) or back (-1))
LOAD = [('C', -1.0, 0, 1), ('A', -0.5, 0, -1), ('C', 0.0, 0, 1), ('A', 0.5, 0, -1), ('C', 1.0, 0, 1),
        ('B', -0.75, 1, 1), ('A', -0.25, 1, -1), ('B', 0.25, 1, 1), ('A', 0.75, 1, -1),
        ('B', -0.5, 2, -1), ('A', 0.0, 2, 1), ('B', 0.5, 2, -1)]
ROW_DZ = 0.46
EARLY = [(9, 0.35), (5, 0.95), (0, 1.5), (6, 2.4)]   # (load index, its tip-off s after the onset)
LATE = 10
G = 9.81
DECEL_ROAD, DECEL_VERGE = 0.3, 2.6
STOP_MARGIN_M = 6.0
COMFORT_DECEL = 3.0


def _mid_r(v):
    _, r0, r1 = LOG_DIM[v]
    return 0.5 * (r0 + r1)


class Course(object):
    """A log's course from its tip-off: samples (t, x, l, z, yaw_off_deg, spin_deg, tilt_deg) every 0.05 s in the road
    frame (x along the ego's road, l to its right, z above the frame's origin), and when it is in the ego's lane."""

    def __init__(self, v, butt, x0, l0, z0, v_roll, ground, grade, l_edge, l_out, load_edge=None, z_low=None):
        L, r0, r1 = LOG_DIM[v]
        r = _mid_r(v)
        apex = r * L / max(r0 - r1, 1e-3)      # it rolls round the apex beyond its thin end
        turn = -butt                            # yaw rate sign: towards the thin end (butt +1: the thin end at +x)
        self.samples, self.r = [], r
        t, dt = 0.0, 0.05
        spin0 = 0.0
        if load_edge is not None and l0 < load_edge - 0.05:   # an inner log first rolls over the load to its edge,
            # settling onto the places the outer logs left (1.2 m/s)
            d = load_edge - l0
            n = max(1, int(d / 1.2 / dt))
            for i in range(n):
                u = (i + 1) / n
                self.samples.append((t, x0, l0 + d * u, z0 + (z_low - z0) * u * u, 0.0, -math.degrees(d * u / r), 0.0))
                t += dt
            l0, z0, spin0 = load_edge, z_low, -math.degrees(d / r)
        t_start = t
        # the tip-off: a quarter turn about the load's edge (0.35 s), then a short fall onto the road
        x, l, z, yaw, spin = x0, l0, z0, 0.0, 0.0
        tip = 0.35
        x, spin = x0, spin0
        while t - t_start < tip:
            u = (t - t_start) / tip
            self.samples.append((t, x, l0 + 0.5 * r * u, z0 + 0.15 * math.sin(math.pi * u), 0.0, spin0 - 90.0 * u * u, 18.0 * u))
            t += dt
        spin = spin0
        l = l0 + 0.5 * r
        vl, vz = 1.6, 0.6
        gz = ground(x, l) + r
        z = z0
        while z > gz or vz > 0:
            vz -= G * dt
            z += vz * dt
            l += vl * dt
            spin -= math.degrees(vl * dt / r) + 4.0
            gz = ground(x, l) + r
            self.samples.append((t, x, l, max(z, gz), 0.0, -90.0 + spin, 18.0 * max(0.0, 1.0 - (t - t_start - tip) / 0.4)))
            t += dt
            if t > 6.0:
                break
        # a bounce, then the roll
        vs, hop = v_roll, 0.18
        t_b = 2.0 * math.sqrt(2.0 * hop / G)
        tb0 = t
        vx = 0.0
        while True:
            onroad = l_edge[0] - 0.3 <= l <= l_edge[1] + 0.3
            dec = DECEL_ROAD if onroad else DECEL_VERGE
            vs = max(0.0, vs - dec * dt)
            vx += -G * grade * 0.6 * dt if vs > 0.0 else 0.0     # (its pull along the road: the grade, rolling)
            if vs <= 0.0:
                vx = 0.0
            # Bark slips on the surface, so it arcs less than a rigid cone rolling without slip.
            yaw += math.degrees(0.35 * turn * vs / apex * dt)
            yr = math.radians(yaw)
            l += vs * math.cos(yr) * dt
            x += -vs * math.sin(yr) * dt + vx * dt
            spin -= math.degrees(vs * dt / r)
            hb = 0.0
            if t - tb0 < t_b:
                tt = t - tb0
                hb = max(0.0, 0.5 * G * t_b * tt - 0.5 * G * tt * tt)
            z = ground(x, l) + r + hb
            self.samples.append((t, x, l, z, yaw, spin, 0.0))
            t += dt
            if (vs <= 0.0 and t - tb0 > t_b) or t > 40.0 or l > l_out:
                break
        self.T = t
        self.L, self.r0, self.r1, self.butt = L, r0, r1, butt

    def at(self, t):
        s = self.samples
        if t <= 0.0:
            return s[0]
        if t >= s[-1][0]:
            return s[-1]
        i = max(0, min(int(t / 0.05), len(s) - 2))
        while i > 0 and s[i][0] > t:
            i -= 1
        while i < len(s) - 2 and s[i + 1][0] < t:
            i += 1
        a, b = s[i], s[i + 1]
        u = (t - a[0]) / max(b[0] - a[0], 1e-6)
        return tuple(a[j] * (1 - u) + b[j] * u for j in range(7))

    def first(self, test):
        for p in self.samples:
            if test(p):
                return p[0]
        return None


def _cross_sections(course, sample):
    """Road-frame ends of the log axis and their taper radii, ordered along x."""
    _, x, l, z, yaw, _, _ = sample
    angle = math.radians(yaw)
    dx = 0.5 * course.L * math.cos(angle)
    dl = 0.5 * course.L * math.sin(angle)
    r_lo, r_hi = ((course.r0, course.r1) if course.butt > 0 else (course.r1, course.r0))
    return (x - dx, l - dl, r_lo), (x + dx, l + dl, r_hi)


def _lateral_span(course, sample):
    a, b = _cross_sections(course, sample)
    return min(a[1] - a[2], b[1] - b[2]), max(a[1] + a[2], b[1] + b[2])


def _overlap(leading, trailing, lead_course, trail_course):
    """Lateral displacement to bring two overlapping tapered cross sections into contact."""
    a, b = _cross_sections(lead_course, leading)
    c, d = _cross_sections(trail_course, trailing)
    lo, hi = max(a[0], c[0]), min(b[0], d[0])
    if lo > hi:
        return 0.0
    dz = leading[3] - trailing[3]
    required = 0.0
    for x in (lo, 0.5 * (lo + hi), hi):
        u = (x - a[0]) / (b[0] - a[0])
        v = (x - c[0]) / (d[0] - c[0])
        radius = a[2] + u * (b[2] - a[2]) + c[2] + v * (d[2] - c[2])
        if abs(dz) < radius:
            separation = a[1] + u * (b[1] - a[1]) - c[1] - v * (d[1] - c[1])
            required = max(required, math.sqrt(radius * radius - dz * dz) - separation)
    return required


class LogProxy(object):
    """The hazard for the monitor and the expert: the box of the log nearest the ego's path (set every tick)."""

    def __init__(self, actor):
        self._a = actor
        self.tf, self.ext = actor.get_transform(), carla.Vector3D(5.6, 0.25, 0.25)

    def __getattr__(self, name):
        return getattr(self._a, name)

    @property
    def id(self):
        return self._a.id

    @property
    def bounding_box(self):
        return carla.BoundingBox(carla.Location(0.0, 0.0, 0.0), self.ext)

    def get_transform(self):
        return carla.Transform(self.tf.location, self.tf.rotation)

    def get_location(self):
        return self.tf.location

    def get_velocity(self):
        return carla.Vector3D(0.0, 0.0, 0.0)


class OpenRoadside(AtomicBehavior):
    """Hide the scenario's roadside trees for this route and restore them at teardown."""

    def __init__(self, world, frame, left, right, name='LogRollOpenRoadside'):
        super().__init__(name)
        self._world = world
        fwd = frame.get_forward_vector()
        side = frame.get_right_vector()
        self.ids = set()
        for tree in world.get_environment_objects(carla.CityObjectLabel.Vegetation):
            box = tree.bounding_box
            if box.extent.z < 1.15:
                continue
            delta = box.location - frame.location
            along = delta.x * fwd.x + delta.y * fwd.y
            lateral = delta.x * side.x + delta.y * side.y
            if abs(delta.z) > 25.0:
                continue
            extent = math.hypot(box.extent.x, box.extent.y)
            if -140.0 - extent <= along <= 75.0 + extent and left - 18.0 - extent <= lateral <= right + 18.0 + extent:
                self.ids.add(tree.id)
        if self.ids:
            world.enable_environment_objects(self.ids, False)

    def update(self):
        return running()

    def terminate(self, new_status):
        if self.ids:
            self._world.enable_environment_objects(self.ids, True)
            self.ids.clear()
        super().terminate(new_status)


class LogRoll(AtomicBehavior):
    """Play the rolling courses together and hold the last log on the load until its release."""

    def __init__(self, scn, h, frame, logs, courses, load_edge, ground, m, name='LogRoll'):
        super().__init__(name)
        self._scn, self._h, self._f = scn, h, frame
        self._logs, self._courses = logs, courses
        self._load_edge, self._ground = load_edge, ground
        self._lateral = [0.0] * len(logs)
        self._contacts = set()
        self._m = m
        self._t0, self._t_late, self._t_clear = None, None, None

    def to_world(self, x, l, z):
        tf = self._f
        fw, rv = tf.get_forward_vector(), tf.get_right_vector()
        return carla.Location(tf.location.x + fw.x * x + rv.x * l, tf.location.y + fw.y * x + rv.y * l, tf.location.z + z)

    def pose(self, idx, p):
        """A log's world transform from a course sample: its axis along the road, turned by yaw_off; spin about its
        axis; tilt (the tip-off's lean) about the road's axis."""
        _, x, l, z, yaw, spin, tilt = p
        butt = LOAD[idx][3]
        base = self._f.rotation.yaw + (0.0 if butt > 0 else 180.0)
        return carla.Transform(self.to_world(x, l, z), carla.Rotation(pitch=0.0, yaw=base + yaw, roll=(spin + tilt) * butt))

    def update(self):
        t = GameTime.get_time()
        h = self._h
        if self._t0 is None:
            self._t0 = t
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='falling')
            write_hazard_log(h)
        k = t - self._t0
        moving = []
        for idx, t_tip in EARLY:
            course = self._courses[idx]
            if k >= t_tip:
                moving.append((idx, course.at(k - t_tip), k - t_tip < course.T))
        # the late log: rocks on the edge once the others are going, then rolls
        c = self._courses[LATE]
        if self._t_late is None:
            go = k >= float(self._m.get('late_max_s', 14.0))
            if self._t_clear is not None and k - self._t_clear >= float(self._m.get('late_min_s', 1.5)):
                ego = self._scn.ego_vehicles[0]
                etf = CarlaDataProvider.get_transform(ego)
                v = ego.get_velocity().length()
                gap = ahead_of(etf, h['band'], ego.bounding_box.extent.x) if etf is not None else 1e9
                if v > 1.0 and gap / v <= h['late_travel_s'] + float(self._m.get('late_lead_s', 0.6)):
                    go = True
                    h['late_trigger'] = 'ego drove on ({:.1f} m/s, {:.1f} m)'.format(v, gap)
            if go:
                self._t_late = k
                h['late_s'] = round(k, 2)
                h.setdefault('late_trigger', 'timeout')
                write_hazard_log(h)
            elif k >= 2.6:
                rock = 5.0 * math.sin(2.0 * math.pi * 1.4 * (k - 2.6)) * min(1.0, (k - 2.6) / 1.0)
                p0 = c.samples[0]
                self._logs[LATE].set_transform(self.pose(LATE, (0.0, p0[1], p0[2], p0[3], 0.0, rock, 0.0)))
        if self._t_late is not None:
            p = c.at(k - self._t_late)
            moving.append((LATE, p, k - self._t_late < c.T))
        moving = self._resolve_contacts(moving)
        for idx, sample, _ in moving:
            self._logs[idx].set_transform(self.pose(idx, sample))
        early = [(idx, sample) for idx, sample, _ in moving if idx != LATE]
        if self._t_clear is None and len(early) == len(EARLY) and all(
            _lateral_span(self._courses[idx], sample)[0] > h['lane'][1] for idx, sample in early
        ):
            self._t_clear = k
            h['source_info']['early_clear_s'] = round(k, 2)
        # the proxy: the log nearest ahead of the ego whose span reaches the ego's lane (or the rocking one)
        self._proxy_pick(moving)
        if self._t_late is not None and k - self._t_late >= c.T and not any(mv for _, _, mv in moving):
            if h.get('state') != 'resting':
                h.update(state='resting', settled=True, landing_frame=GameTime.get_frame())
                h['source_info']['rest_l'] = [round(sample[2], 2) for _, sample, _ in moving]
                write_hazard_log(h)
        return running()

    def _resolve_contacts(self, moving):
        """Keep logs in release order when one catches another, carrying each correction forward between ticks."""
        corrected = []
        for idx, sample, rolls in moving:
            sample = list(sample)
            sample[2] += self._lateral[idx]
            corrected.append((idx, sample, rolls))
        for _ in range(5):
            for j, (trail, b, _) in enumerate(corrected):
                if b[2] < self._load_edge:
                    continue
                for lead, a, _ in corrected[:j]:
                    if a[2] < self._load_edge:
                        continue
                    d = _overlap(a, b, self._courses[lead], self._courses[trail])
                    if d <= 1e-4:
                        continue
                    self._contacts.add((lead, trail))
                    # Distribute displacement between logs, with the trailer as the limit for the one behind.
                    back = min(0.12 * d, b[2] - self._load_edge)
                    a[2] += d - back
                    b[2] -= back
        original = {idx: p for idx, p, _ in moving}
        for idx, sample, _ in corrected:
            old = original[idx]
            self._lateral[idx] = sample[2] - old[2]
            if sample[2] != old[2]:
                sample[3] += self._ground(sample[1], sample[2]) - self._ground(old[1], old[2])
                sample[5] -= math.degrees(self._lateral[idx] / self._courses[idx].r)
        self._h['source_info']['log_contacts'] = [list(pair) for pair in sorted(self._contacts)]
        return corrected

    def _proxy_pick(self, moving):
        h = self._h
        ego = self._scn.ego_vehicles[0]
        etf = CarlaDataProvider.get_transform(ego)
        best, bd = None, None
        for idx, p, _ in moving:
            if _lateral_span(self._courses[idx], p)[0] > h['lane'][1] + 1.0:
                continue
            tf = self.pose(idx, p)
            d = ahead_of(etf, tf.location) if etf is not None else 0.0
            d = abs(d)
            if bd is None or d < bd:
                best, bd = (idx, tf), d
        if best is None:
            return
        idx, tf = best
        L = self._courses[idx].L
        r = self._courses[idx].r
        h['proxy'].tf = carla.Transform(tf.location, carla.Rotation(yaw=tf.rotation.yaw))
        h['proxy'].ext = carla.Vector3D(0.5 * L, r + 0.05, r + 0.05)


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    left, right = carriageway(wp)
    half = 0.5 * wp.lane_width
    world = scn._world
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, wp.transform.location.z), tf.rotation)
    fw, rv = frame.get_forward_vector(), frame.get_right_vector()

    def to_world(x, l, z=0.0):
        return carla.Location(frame.location.x + fw.x * x + rv.x * l, frame.location.y + fw.y * x + rv.y * l,
                              frame.location.z + z)
    # the ground across the road (before anything is spawned): heights on a 1 m x 0.5 m grid, x -10..10, l left-4..right+9
    xs = [float(i) for i in range(-10, 11)]
    ls = [left - 4.0 + 0.5 * j for j in range(int((right + 9.0 - left + 4.0) / 0.5) + 1)]
    grid = {}
    for x in xs:
        for j, l in enumerate(ls):
            p = to_world(x, l, 8.0)
            hit = world.cast_ray(p, carla.Location(p.x, p.y, p.z - 20.0))
            hz = None
            for hh in hit or []:
                hz = hh.location.z - frame.location.z
                break
            grid[(x, j)] = hz if hz is not None and abs(hz) < 3.0 else 0.0

    def ground(x, l):
        xi = max(-10.0, min(10.0, round(x)))
        j = max(0, min(len(ls) - 1, int(round((l - ls[0]) / 0.5))))
        return grid[(xi, j)]
    # the road's grade along x (from the route's heights), + downhill towards +x
    track = scn._route_track() or []
    zs = [(d - along, t.location.z) for d, t in track if abs(d - along) <= 20.0]
    grade = 0.0
    if len(zs) > 4:
        mx = sum(d for d, _ in zs) / len(zs)
        mz = sum(z for _, z in zs) / len(zs)
        grade = sum((d - mx) * (z - mz) for d, z in zs) / max(1e-6, sum((d - mx) ** 2 for d, _ in zs))
    # the truck: facing the ego, its centre line side_m outside the left edge; the logs' middle at x 0
    lt = left - float(m.get('side_m', 0.3))
    yaw = frame.rotation.yaw + 180.0
    gz = ground(0.0, lt)
    king_x = LOAD_X        # trailer frame x -> road x: x_road = king_x - x_trailer (it faces -x)
    king = to_world(king_x, lt, gz)
    ttf = carla.Transform(king, carla.Rotation(yaw=yaw))
    rear = to_world(king_x + FIFTH, lt, ground(king_x + FIFTH, lt))
    aid = a.get('id', 'logroll')
    hidden = carla.Transform(to_world(0.0, 0.0, -cs.Articulated.HIDE_M), frame.rotation)

    def spawn(bp, tag, tf_=None):
        q = scn._spawn({'asset': bp, 'id': '{}_{}'.format(aid, tag), 'hazard': False}, tf_ or hidden)
        no_physics(q)
        return q
    tr_body = spawn(TRACTOR, 'tractor')
    tr_parts = [(spawn(w['bp'], 'tw%d' % i), w) for i, w in enumerate(TRACTOR_WHEELS)]
    tl_body = spawn(TRAILER, 'trailer')
    tl_parts = [(spawn(w['bp'], 'lw%d' % i), w) for i, w in enumerate(TRAILER_WHEELS)]
    tractor = cs.Articulated(tr_body, tr_parts, TRACTOR_BOX, carla.Transform(rear, carla.Rotation(yaw=yaw)))
    trailer = cs.Articulated(tl_body, tl_parts, TRAILER_BOX, ttf)
    # The road-side stakes hang open from the start.
    stakes = []
    for i, sx in enumerate(STAKE_X):
        loc = ttf.transform(carla.Location(sx, STAKE_Y, 1.31))
        stf = carla.Transform(loc, carla.Rotation(yaw=yaw, roll=-115.0))
        stakes.append(spawn(STAKE, 'stake%d' % i, stf))
    # the load
    logs, courses = [], []
    l_out = right + 12.0
    load_edge = lt + 1.25          # the road-side edge of the bunks
    lane = (-half, half)
    for idx, (v, ty, row, butt) in enumerate(LOAD):
        r = _mid_r(v)
        z0 = gz + BUNK_Z + 0.24 + row * ROW_DZ + (r - 0.24)
        l0 = lt - ty                    # trailer y (right of a truck facing -x) is the road's -l
        x0 = king_x - LOAD_X            # (0)
        p = to_world(x0, l0, z0)
        base = frame.rotation.yaw + (0.0 if butt > 0 else 180.0)
        logs.append(spawn(LOG_BP[v], 'log%d' % idx, carla.Transform(p, carla.Rotation(yaw=base))))
        speeds = list(m.get('speeds', [6.0, 5.6, 5.2, 4.8]))
        early = [e[0] for e in EARLY]
        v_roll = float(m.get('late_speed', 4.0)) if idx == LATE else speeds[early.index(idx)] if idx in early else 0.0
        if v_roll > 0.0:
            # a log off an inner place first rolls over the load to its edge (no faster than it falls)
            courses.append(Course(v, butt, x0, l0, z0, v_roll, ground, grade, (left, right), l_out,
                                  load_edge=load_edge - r, z_low=gz + BUNK_Z + r + (0.0 if row < 2 else ROW_DZ)))
        else:
            courses.append(None)
    # the crossing: the first log's time to the ego lane's left edge; the band along the road the rolling logs sweep
    # over the ego's lane (their length about their middle, turned as they turn)
    def lane_entry(c):
        return c.first(lambda q: _lateral_span(c, q)[1] >= lane[0])
    xs_band = []
    for idx, _ in EARLY + [(LATE, 0.0)]:
        c = courses[idx]
        for q in c.samples:
            lo, hi = _lateral_span(c, q)
            if hi >= lane[0] and lo <= lane[1]:
                ext = 0.5 * c.L * abs(math.cos(math.radians(q[4]))) + c.r
                xs_band += [q[1] - ext, q[1] + ext]
    band = (min(xs_band), max(xs_band)) if xs_band else (-6.0, 6.0)
    first = min(EARLY[k][1] + lane_entry(courses[EARLY[k][0]]) for k in range(len(EARLY)))
    late_travel = lane_entry(courses[LATE])
    proxy = LogProxy(logs[EARLY[0][0]])
    impact = to_world(band[0], 0.0, 0.0)
    h = scn._hazard(dict(a, asset=LOG_BP['B']), proxy, impact, impact, fw, impact, 'logroll', state='armed')
    h.update(proxy=proxy, lane=lane, band=impact, band_far=to_world(band[1], 0.0, 0.0), travel_s=round(first, 2),
             late_travel_s=round(late_travel, 2), settled=False,
             also_ids=[x.id for x in logs] + [tr_body.id, tl_body.id] + [s.id for s in stakes],
             blind_ids=[x.id for x in logs],
             source_info={'grade': round(grade, 3), 'carriageway': [round(left, 2), round(right, 2)],
                          'truck_l': round(lt, 2), 'band_m': [round(band[0], 1), round(band[1], 1)],
                          'first_in_lane_s': round(first, 2), 'late_travel_s': round(late_travel, 2),
                          'planned_rest_l': [round(courses[i].samples[-1][2], 1) for i, _ in EARLY + [(LATE, 0)]],
                          'rest_x': [round(courses[i].samples[-1][1], 1) for i, _ in EARLY + [(LATE, 0)]]})
    scn._carriers += [(aid + '_tractor', tr_body), (aid + '_trailer', tl_body)]
    if m.get('clear_roadside_trees'):
        roadside = OpenRoadside(world, frame, left, right)
        scn._extra.append(roadside)
        h['source_info']['roadside_trees_hidden'] = len(roadside.ids)
    roll = LogRoll(scn, h, frame, logs, courses, load_edge, ground, m)
    return proxy, h, roll, to_world(0.5 * (band[0] + band[1]), 0.0, 0.0)


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From the onset until the load has settled (the late log gone and still): stop STOP_MARGIN_M short of the band."""
    if h.get('onset_frame') is None or h.get('settled'):
        return None
    res = agent._hazard_distance_on_route(route_points, h['band'])
    v = agent._vehicle.get_velocity().length()
    decel = None
    if res is not None:
        gap = res[0] - agent._vehicle.bounding_box.extent.x - STOP_MARGIN_M
        if gap > 0.0 and v * v / (2.0 * gap) <= COMFORT_DECEL:
            decel = COMFORT_DECEL
    return stop_short(agent, route_points, h['band'], STOP_MARGIN_M, target_speed, brake, reduced, 'logs rolling', h,
                      decel=decel)


# ---- compile: a straight two-way road, one lane each way, the ego in the right one, a shoulder or verge on the left

def _x0(a, trig0):
    return trig0 + float((a.get('place') or {}).get('along_m', 110.0))


def suitable(world, path, a, trig0, reject):
    x0 = _x0(a, trig0)
    i0, ic, i1 = int(trig0 / 2.0), int(x0 / 2.0), int((x0 + 30.0) / 2.0)
    if i1 >= len(path):
        reject['logroll: past the route'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[max(i0, ic - 25):i1]:
        if abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 5.0:
            reject['logroll: bend'] += 1
            return False
        if wp.is_junction:
            reject['logroll: junction'] += 1
            return False
    c = path[ic]
    near = (a.get('motion') or {}).get('near_xy')
    near_r = float((a.get('motion') or {}).get('near_r', 25.0))
    if near and math.hypot(c.transform.location.x - float(near[0]), c.transform.location.y - float(near[1])) > near_r:
        reject['logroll: not near near_xy'] += 1
        return False
    r = c.get_right_lane()
    if r is not None and r.lane_type == carla.LaneType.Driving:
        reject['logroll: not the kerb-side lane'] += 1
        return False
    lft = c.get_left_lane()
    if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * c.lane_id > 0:
        reject['logroll: not one lane each way'] += 1
        return False
    far = lft.get_right_lane()   # (the oncoming lane's own right: the far verge)
    if far is not None and far.lane_type == carla.LaneType.Driving and far.lane_id * lft.lane_id > 0:
        reject['logroll: more lanes the other way'] += 1
        return False
    return True


def spot(a, trig0):
    return int(_x0(a, trig0) / 2.0)


BUILDERS = {'logroll': build}
EXPERT = {'logroll': expert}
SUITABLE = {'logroll': suitable}
SPOT = {'logroll': spot}
BLOCKING = {'logroll'}
ONSET_WORDS = {'logroll': ('', 'the logs begin to roll')}
