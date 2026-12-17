"""Rural hazards off a hillside (pack CBRural: assets/sources/make_rural.py; CARLA's own rock meshes), on Town12's one
hill road (the large towns are flat but for it; Town13, Town15 and CARLA 1.0's Town_C have no hill road, Town_C no
terrain at all: tools/hill_scan.py, tools/hill_pick.py, config/hill_sites.json).

    type: haybale   A round hay bale (1.5 m across, 1.2 m wide) sits on the field that slopes down to the road beside
                    it, in view from the start. It rocks, breaks loose, rolls down the field gathering speed, bounces
                    over the verge and crosses the road in front of the ego, then rolls on into the far field. Good
                    behaviour: notice it rolling, brake and let it pass. Contact is a hit. The expert stops short of
                    the crossing once it rolls (expert_bale).
    type: rockfall  A falling-rocks warning sign (Vienna Convention A,10 design, the cliff on the bank's side) stands
                    sign_m before a rocky outcrop on the verge (motion.outcrop: CARLA's SM_Rock01 cliff rocks in two
                    rows, ~6.5 m; no natural steep bank borders a road on the new towns; motion.bank: CBRural's
                    rock cut, flat-coloured, kept but unused). Boulders (CARLA's SM_Rock02, 0.55-1.1 m) break loose on
                    it, tumble down and come to rest across the ego's lane. Good behaviour: slow down at the sign, then
                    stop or steer round the rocks through the oncoming lane (kept clear). Contact is a hit. The expert:
                    the warning (WARN_SPEED from the sign) and the generic logic (stop before where a rock will rest,
                    pass it once it rests).

Motion: one deterministic simulation per body, computed at build time on the ground's profile across the road at that
point (measured at compile time by VERIFY and carried in the route, motion.profile; else measured at the start; the
outcrop added as ellipsoids, refined by ray casts). The body is a disc of its rolling radius moving in the vertical
plane across the road: its centre follows the envelope of the disc on the ground (so it rides over a kerb or a ditch's
lip and drops into a dip as a wheel would), it accelerates as a rolling body (5/7 g sin a for a rock, 2/3 g sin a for a
bale) against a rolling resistance per surface, takes off where the ground falls away faster than a ballistic arc,
hops (an irregular body: every quarter or half turn), lands with restitution (keeping part of its speed along the new
slope), and turns by exactly the distance it rolls (angle = distance / radius: never sliding; in the air it keeps its
spin). A rock is then rolled out on the asphalt at the constant deceleration (1-7 m/s2) that stops it where the spec
puts it, its spin phased so that it ends at rotation zero, resting upright. A bale is slightly out of round: its
centre bobs 2 cm twice a turn.

Timing (hard at any ego speed): start: {time_s: 0} and motion.lead_s: the motion starts when the ego's time to the
conflict point, along its route at its current speed, equals the body's travel time (to the ego lane's edge for the
bale, to rest for a rock) plus lead_s. The bale's roll is then played 0.8-1.25 x as fast while it is still up the field
and the ego is not braking, so that its lane entry stays lead_s before the ego (an ego speeding up arrived early).

    loop/gen_rural_batch.py writes both specs (haybale-0001, rockfall-0001).
rest_w_m: where the rock stops, m from the ego lane's centre towards the bank. start_dz_m: how high above the road the
bale starts.
"""
import math
import time as _time

from families._common import carla, carriageway, ground_z, no_physics, stop_short
from families._events import BoxProxy

G = 9.81
BALE = 'static.prop.haybaleround'
BALE_R, BALE_HALF_W = 0.75, 0.6
# rolling radius, rest height of the centre at rotation zero (make_rural.py: 0.8 x 0.78 x r), box half extents
ROCKS = {'static.prop.bouldera': (0.50, 0.343, (0.55, 0.48, 0.43)),
         'static.prop.boulderb': (0.36, 0.250, (0.40, 0.35, 0.31)),
         'static.prop.boulderc': (0.25, 0.175, (0.28, 0.25, 0.22))}
SIGNS = {1: 'static.prop.fallingrockssignr', -1: 'static.prop.fallingrockssignl'}
# CARLA's own textured rocks (the CBRural boulders and rock cut, flat-coloured, read as toys and plaster in the films):
# boulders SM_Rock02_* at a scale: rolling radius, centre height at rotation zero (bottom on the ground), half extents
# (scaled), box centre offset (scaled), all measured on the server (runs/n2/rock_probe.py, 8 Dec)
MESH_ROCKS = {'SM_Rock02_A': (0.452, 0.338, (0.428, 0.59, 0.338), (-0.004, 0.018, -0.2)),   # (at scale 1.4)
              'SM_Rock02_C': (0.316, 0.262, (0.305, 0.381, 0.262), (0.0, 0.0, -0.199)),
              'SM_Rock02_G': (0.263, 0.27, (0.272, 0.247, 0.27), (0.0, 0.0, -0.171))}
# the outcrop: SM_Rock01_* cliff rocks along the verge, the hill's rock showing through, a front row and a taller back
# row behind it (a steep rock mass, ~6 m): (mesh, scale, metres along the road from the fall's spot, yaw from the
# road's, metres back from the front row). Boxes per unit scale (half extents, centre offset), measured on the server.
ROCK01 = {'SM_Rock01_A': ((1.853, 2.399, 2.155), (0.012, 0.214, -0.15)),
          'SM_Rock01_B': ((1.985, 2.058, 2.188), (0.154, -0.184, -0.516)),
          'SM_Rock01_C': ((1.694, 1.845, 1.796), (-0.2, 0.069, 0.076))}
OUTCROP = [('SM_Rock01_C', 1.7, -5.5, 30.0, 0.0), ('SM_Rock01_A', 1.6, 0.0, 0.0, 0.0),
           ('SM_Rock01_B', 1.6, 5.5, 200.0, 0.0), ('SM_Rock01_C', 1.7, 11.0, 290.0, 0.0),
           ('SM_Rock01_A', 2.2, -3.0, 120.0, 3.5), ('SM_Rock01_B', 2.2, 3.0, 60.0, 3.5),
           ('SM_Rock01_A', 2.2, 9.0, 250.0, 3.5)]


def _outcrop_rock(entry):
    name, sc, da, dyaw, back = entry
    (ex, ey, ez), (ox, oy, oz) = ROCK01[name]
    return name, sc, (ex * sc, ey * sc, ez * sc), (ox * sc, oy * sc, oz * sc), da, dyaw, back


def _mesh_name(a):
    return str((a.get('attributes') or {}).get('mesh_path', '')).split('/')[-1].split('.')[0]


def _rotated(rot, v):
    t = carla.Transform(carla.Location(), rot).transform(carla.Location(*v))
    return carla.Location(t.x, t.y, t.z)


class _UprightC(BoxProxy):
    """A mesh rock's box at its true centre (the pivot is off it), turning with the yaw only."""

    def __init__(self, actor, extent, centre):
        BoxProxy.__init__(self, actor, extent, (0.0, 0.0, 0.0))
        self._c = centre

    def get_transform(self):
        tf = self._actor.get_transform()
        return carla.Transform(tf.location + _rotated(tf.rotation, self._c), carla.Rotation(yaw=tf.rotation.yaw))


def _outcrop_models(ground_of, w_foot, base_along):
    """[(along, w, z, a, b, c)]: each outcrop rock as an ellipsoid in the road's frame (half lengths along, across, up,
    0.9 of its box's), its front on the foot line, its centre 0.45 of its half-height above the lowest ground under it
    (a quarter sunk floated: the meshes do not fill their boxes)."""
    out = []
    for name, sc, (ex, ey, ez), off, da, dyaw, back in map(_outcrop_rock, OUTCROP):
        t = math.radians(dyaw)
        a_ = 0.9 * (abs(ex * math.cos(t)) + abs(ey * math.sin(t)))
        b_ = 0.9 * (abs(ex * math.sin(t)) + abs(ey * math.cos(t)))
        w_c = w_foot + back + b_
        g = min(ground_of(da)(w_c + f * b_) for f in (-1.0, -0.5, 0.0, 0.5, 1.0))   # (the lowest under it)
        out.append((base_along + da, w_c, g + 0.45 * ez, a_, b_, 0.9 * ez))   # (sunk: a quarter floated, 8 Dec)
    return out


class OutcropGround(object):
    """The ground with the outcrop's rocks on it, at one place along the road (ellipsoids, refined by ray casts where
    a ray hits the rock within 1 m of its ellipsoid)."""

    def __init__(self, ground, models, along, rays=None):
        self.g, self.rows = ground, []
        for (s, w, z, a_, b_, c_) in models:
            ds = (along - s) / a_
            if abs(ds) < 1.0:
                self.rows.append((w, z, b_ * math.sqrt(1.0 - ds * ds), c_ * math.sqrt(1.0 - ds * ds)))
        self.rays = rays or {}

    def model(self, w):
        best = -1e9
        for wc, zc, bb, cc in self.rows:
            dw = (w - wc) / bb
            if abs(dw) < 1.0:
                best = max(best, zc + cc * math.sqrt(1.0 - dw * dw))
        return best

    def __call__(self, w):
        m_ = self.model(w)
        k = round(w * 4.0) / 4.0
        if k in self.rays and m_ > -1e8 and abs(self.rays[k] - m_) < 1.0:
            m_ = self.rays[k]
        return max(self.g(w), m_)
BANK = 'static.prop.rockcutbank'
# the rock cut's outline (d m from its face's foot into the bank, z m up): assets/sources/make_rural.py's BANK_SECTION
BANK_SECTION = [(-0.6, -0.8), (0.0, 0.0), (0.5, 1.2), (1.1, 2.4), (1.5, 2.6), (2.2, 3.9), (2.7, 4.8), (3.2, 5.5),
                (4.5, 5.9), (6.5, 6.0), (9.0, 5.4), (13.0, 3.6), (17.0, 1.6), (21.0, -0.6)]


def bank_z(d):
    if d <= BANK_SECTION[0][0] or d >= BANK_SECTION[-1][0]:
        return -10.0
    for (d0, z0), (d1, z1) in zip(BANK_SECTION, BANK_SECTION[1:]):
        if d0 <= d <= d1:
            return z0 + (z1 - z0) * (d - d0) / (d1 - d0)
    return -10.0


class WithBank(object):
    """The ground with the rock cut on it: its face's foot at w_foot (z_foot), the bank towards +w."""

    def __init__(self, ground, w_foot, z_foot):
        self.g, self.wf, self.zf = ground, w_foot, z_foot

    def __call__(self, w):
        return max(self.g(w), self.zf + bank_z(w - self.wf))
PROFILE_STEP = 0.5        # m between the profile's samples
PROFILE_NEAR = 70.0       # m sampled beyond the carriageway's edge on the hill's side
PROFILE_FAR = 45.0        # m sampled beyond the other edge
GROUND_LABELS = ('Terrain', 'Ground', 'Rock', 'Roads', 'RoadLine', 'Sidewalks', 'Static')
SIM_DT, OUT_DT = 0.005, 0.05


# ---- the ground's profile across the road ------------------------------------------------------------------------------

def _probe(world, loc):
    hits = world.cast_ray(carla.Location(loc.x, loc.y, loc.z + 80.0), carla.Location(loc.x, loc.y, loc.z - 40.0))
    if not hits:
        return None
    return hits[0].location.z, str(hits[0].label)


def measure_profile(world, wp, side, along_offsets=(0.0,)):
    """{'side', 'w0', 'step', 'rows': {along offset: [dz ...]}, 'labels': {...}}: the ground's height above the lane
    centre at w = w0 + k * step, w measured from the ego lane's centre towards the hill (side +1: the ego's right), from
    PROFILE_FAR beyond the far edge to PROFILE_NEAR beyond the near one. None where a ray finds nothing (a tile not
    streamed in)."""
    left, right = carriageway(wp)
    near = right if side > 0 else -left
    far = -left if side > 0 else right
    w0, w1 = -(far + PROFILE_FAR), near + PROFILE_NEAR
    n = int(round((w1 - w0) / PROFILE_STEP)) + 1
    out = {'side': side, 'w0': round(w0, 2), 'step': PROFILE_STEP, 'near_edge': round(near, 2), 'far_edge': round(-far, 2),
           'lane_width': round(wp.lane_width, 2), 'rows': {}, 'labels': {}}
    for da in along_offsets:
        base = wp.next(da)[0] if da > 0 else (wp.previous(-da)[0] if da < 0 else wp)
        l, r = base.transform.location, base.transform.get_right_vector()
        row, labels = [], {}
        for k in range(n):
            w = w0 + k * PROFILE_STEP
            q = carla.Location(l.x + r.x * side * w, l.y + r.y * side * w, l.z)
            g = _probe(world, q)
            row.append(None if g is None else round(g[0] - l.z, 3))
            if g is not None and not (-far - 0.5 <= w <= near + 0.5):   # (off the carriageway only)
                labels[g[1]] = labels.get(g[1], 0) + 1
        out['rows'][str(da)] = row
        out['labels'][str(da)] = labels
    return out


def _row(profile, da):
    keys = sorted(profile['rows'], key=lambda k: abs(float(k) - da))
    return profile['rows'][keys[0]]


class Ground(object):
    """The profile as a function of w (m towards the hill), linear between samples, gaps filled from their neighbours."""

    def __init__(self, profile, da=0.0):
        row = list(_row(profile, da))
        known = [i for i, z in enumerate(row) if z is not None]
        if not known:
            raise ValueError('rural: no ground measured across the road')
        for i, z in enumerate(row):
            if z is None:
                j = min(known, key=lambda k: abs(k - i))
                row[i] = row[j]
        self.w0, self.step, self.z = float(profile['w0']), float(profile['step']), row
        self.w1 = self.w0 + self.step * (len(row) - 1)

    def __call__(self, w):
        if w < self.w0 or w > self.w1:   # beyond the measured profile: its last 5 m's slope carried on
            k = max(1, int(5.0 / self.step))
            if w < self.w0:
                return self.z[0] + (self.z[0] - self.z[k]) / (k * self.step) * (self.w0 - w)
            return self.z[-1] + (self.z[-1] - self.z[-1 - k]) / (k * self.step) * (w - self.w1)
        x = (min(max(w, self.w0), self.w1) - self.w0) / self.step
        i = min(int(x), len(self.z) - 2)
        f = x - i
        return self.z[i] * (1.0 - f) + self.z[i + 1] * f


def envelope(ground, r, w_from, w_to, du=0.05):
    """The height of a disc's centre (radius r) resting on the ground, every du m from w_from to w_to (w decreasing:
    the direction the body moves): max over the disc's width of ground + sqrt(r^2 - d^2)."""
    n = int(abs(w_to - w_from) / du) + 1
    sgn = -1.0 if w_to < w_from else 1.0
    ks = [k * 0.05 for k in range(-int(r / 0.05), int(r / 0.05) + 1)]
    zs = []
    for i in range(n):
        w = w_from + sgn * i * du
        zs.append(max(ground(w + d) + math.sqrt(max(0.0, r * r - d * d)) for d in ks))
    return zs, du


def simulate(env, du, r, k_roll, crr, e=0.3, v0=0.0, t_max=40.0, hop=(0.0, 2.0, 1.57), keep=0.9):
    """The body's motion along u (m travelled across, from the start): [(t, u, z, phi, v)] every OUT_DT s until it stops.
    env: the centre's height on the ground every du m; crr(u): the rolling resistance there; e: restitution. hop: (k,
    v_min, every): an irregular body kicks itself off the ground every 'every' rad of turn (jittered +-25 %, the same
    every run) while faster than v_min, by k x its speed across the slope (a rock's corners, a bale's lumps)."""
    def zc(u):
        x = u / du
        i = max(0, min(int(x), len(env) - 2))
        f = min(max(x - i, 0.0), 1.0)
        return env[i] * (1.0 - f) + env[i + 1] * f

    def slope(u):
        return (zc(u + 0.05) - zc(u - 0.05)) / 0.1
    u_max = du * (len(env) - 1)
    t, u, v, z, vz, phi, omega, air = 0.0, 0.0, v0, zc(0.0), 0.0, 0.0, v0 / r, False
    out, next_out, still = [], 0.0, 0.0
    hop_k, hop_v, hop_every = hop
    next_hop, n_hop = hop_every, 0
    while t < t_max and u < u_max - 0.1:
        if t >= next_out - 1e-9:
            out.append((round(t, 3), u, z, phi, v))
            next_out += OUT_DT
        if not air:
            s = slope(u)
            c = 1.0 / math.sqrt(1.0 + s * s)
            sn = s * c   # (positive uphill)
            a = -k_roll * G * sn
            res = crr(u) * G * c
            if abs(v) < 0.02 and abs(a) <= res:
                v = 0.0
                still += SIM_DT
                if still > 0.5:
                    break
            else:
                still = 0.0
                v += (a - math.copysign(res, v if v else a)) * SIM_DT
            u_n = u + v * SIM_DT
            z_pred = z + s * v * SIM_DT - 0.5 * G * SIM_DT * SIM_DT
            if zc(u_n) < z_pred - 0.002 and v > 0.5:   # the ground falls away faster than a ballistic arc: airborne
                air, vz = True, s * v
                z = z_pred
            else:
                # keep only the part of the velocity along the new slope (a concave break eats the rest)
                s_n = slope(u_n)
                tx, tz = 1.0 / math.sqrt(1.0 + s_n * s_n), s_n / math.sqrt(1.0 + s_n * s_n)
                v = (v * tx + s * v * tz) * tx   # the velocity (v, s v) projected on the new tangent, its horizontal part
                z = zc(u_n)
            u = u_n
            omega = v / r
            if not air and hop_k > 0.0 and phi >= next_hop:
                n_hop += 1
                next_hop = phi + hop_every * (1.0 + 0.25 * math.sin(2.7 * n_hop + 0.5))
                if v > hop_v:
                    s = slope(u)
                    c = 1.0 / math.sqrt(1.0 + s * s)
                    air, vz, v = True, s * v + hop_k * v * c, v - hop_k * v * s * c
        else:
            vz -= G * SIM_DT
            u += v * SIM_DT
            z += vz * SIM_DT
            if z <= zc(u):   # lands: restitution across the slope, a little loss along it
                s = slope(u)
                c = 1.0 / math.sqrt(1.0 + s * s)
                tx, tz, nx, nz = c, s * c, -s * c, c
                vt, vn = v * tx + vz * tz, v * nx + vz * nz
                vt, vn = keep * vt, -e * vn   # (keep: the share of its speed along the slope a landing keeps)
                if vn < 0.6:
                    vn = 0.0
                v, vz = vt * tx + vn * nx, vt * tz + vn * nz
                z = zc(u)
                air = vn > 0.0
        phi += omega * SIM_DT
        t += SIM_DT
    out.append((round(t, 3), u, z, phi, 0.0))
    return out


# ---- the runtime -------------------------------------------------------------------------------------------------------

class _Upright(BoxProxy):
    """The body with a box that does not spin with it (the monitor's and the expert's gaps: a spinning box's corners
    stick out of a round bale by 0.3 m), the true box of a disc or a rock."""

    def get_transform(self):
        tf = self._actor.get_transform()
        return carla.Transform(tf.location, carla.Rotation(yaw=tf.rotation.yaw))


def _site(scn, a, m, along):
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    prof = m.get('profile')
    if not prof:   # another rock of the same fall: the first one's compiled profile (VERIFY runs on the spec's first actor)
        for b in (scn._spec.get('actors') or []):
            bm = b.get('motion') or {}
            if bm.get('type') == m.get('type') and bm.get('profile'):
                prof = bm['profile']
                m.setdefault('spot_along_m', bm.get('spot_along_m'))   # (its row: the one measured nearest its along)
                return tf, wp, prof
    if not prof:   # (no compiled profile: measured now; the ego's tiles are streamed in around it)
        side = 1 if m.get('side', 'right') == 'right' else -1
        for _ in range(30):
            prof = measure_profile(scn._world, wp, side)
            if all(z is not None for z in _row(prof, 0.0)[::10]):
                break
            _time.sleep(1.0)
    return tf, wp, prof


def _start_w(ground, w_lo, w_hi, dz):
    """The first w (from w_lo outwards) where the ground is dz above the road."""
    w = w_lo
    while w < w_hi:
        if ground(w) >= dz:
            return w
        w += 0.25
    return w_hi


def _plan(ground, r, w_start, w_end, k_roll, crr_of_w, e, hop=(0.0, 2.0, 1.57), keep=0.9):
    env, du = envelope(ground, r, w_start, w_end)
    traj = simulate(env, du, r, k_roll, lambda u: crr_of_w(w_start - u), e, hop=hop, keep=keep)
    return traj


def _pose(base, right, side, yaw, w, z, phi_deg, pitch=0.0, dyaw=0.0):
    p = carla.Location(base.x + right.x * side * w, base.y + right.y * side * w, base.z + z)
    return carla.Transform(p, carla.Rotation(pitch=pitch, yaw=yaw + dyaw, roll=phi_deg))


from families._common import AtomicBehavior, RUNTIME, running, success  # noqa: E402

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime


class _Roll(AtomicBehavior):
    """From the trigger: a short rocking (bale: wobble_s), then the planned roll, one set_transform per tick; the hazard's
    state 'rolling' (bale) or 'falling' (rock) during it, 'resting' once still."""

    def __init__(self, actor, h, frames, wobble_s=0.0, wait=None, name='RuralRoll'):
        super().__init__(name)
        self._a, self._h, self._f, self._wob = actor, h, frames, wobble_s
        self._t0, self._wait, self._k = None, wait, 0
        self._tp, self._last, self._rate, self._v_prev, self._synced = 0.0, None, 1.0, None, True
        self._smoothed_accel = 0.0

    def _route_ttc(self):
        """The ego's time to the conflict along its route (a hill road bends: the straight-line TTC of WaitForTTC was off
        by seconds on Town12's hairpins), at its current speed."""
        ego, track, at = self._wait['ego'], self._wait['track'], self._wait['along']
        l = ego.get_location()
        lo, hi = max(0, self._k - 30), min(len(track), self._k + 200)
        self._k = min(range(lo, hi), key=lambda i: track[i][1].location.distance(l))
        v = ego.get_velocity().length()
        gap = at - track[self._k][0] - ego.bounding_box.extent.x
        return gap / v if v > 0.5 else float('inf')

    def _sync(self, dt):
        """The bale's lane entry kept lead_s before the ego's predicted arrival while the bale is still up the field
        (over 2 s from the lane) and the ego is not braking: its roll played 0.8-1.25 x as fast (as if the field were a
        little smoother or rougher), the rate eased by 0.01 a tick. An ego still speeding up after the onset arrived 2 s
        early and the bale crossed behind it (haybale-0001's blind run, 8 Dec). Once the ego brakes, or the bale is near,
        it rolls on at the rate it has."""
        w = self._wait
        if not self._synced or w is None or self._h.get('enter_t') is None or dt <= 0.0:
            return
        ego = w['ego']
        v = ego.get_velocity().length()
        decel = (self._v_prev - v) / dt if self._v_prev is not None else 0.0
        self._v_prev = v
        sync_until = w.get('sync_until_s')
        if sync_until is None:
            braking = decel > 1.0
        else:
            # Keep tracking through brief speed changes on the hairpin, then commit before entering the lane.
            self._smoothed_accel += min(1.0, dt / 0.45) * (decel - self._smoothed_accel)
            braking = self._smoothed_accel > 2.0
        left = self._h['enter_t'] - self._tp
        if braking or left < (2.0 if sync_until is None else sync_until):
            self._synced = False
            self._h['sync_rate'] = round(self._rate, 3)
            return
        ttc = self._route_ttc()
        if ttc == float('inf'):
            return
        want = left / max(ttc - float(w['lead']), 0.5)
        lo, hi, step = (0.8, 1.25, 0.01) if sync_until is None else (0.75, 1.25, 0.02)
        want = min(hi, max(lo, want))
        self._rate += max(-step, min(step, want - self._rate))

    def update(self):
        h = self._h
        now = GameTime.get_time()
        if self._t0 is None and self._wait is not None and self._route_ttc() > self._wait['ttc']:
            return running()
        if self._t0 is None:
            self._t0 = now
            h.update(onset_frame=GameTime.get_frame(), onset_time=now, state=h.get('moving_state', 'falling'))
        dt = 0.0 if self._last is None else now - self._last
        self._last = now
        if now - self._t0 >= self._wob:
            self._tp += dt * self._rate
            self._sync(dt)
        t = self._tp if now - self._t0 >= self._wob else now - self._t0 - self._wob
        f = self._f
        if t < 0.0:   # rocking before it breaks loose: +-3 deg, twice, about its contact line
            k = (now - self._t0) / max(self._wob, 1e-3)
            self._a.set_transform(f['rock'](3.0 * math.sin(2.0 * math.pi * 2.0 * k) * k))
            return running()
        tr = f['traj']
        if t >= tr[-1][0]:
            self._a.set_transform(f['pose'](tr[-1], 1.0))
            h['state'] = 'resting'
            if h.get('landing_frame') is None:
                h['landing_frame'] = GameTime.get_frame()
            return success()
        i = min(int(t / OUT_DT), len(tr) - 2)
        x = min(max((t - tr[i][0]) / max(tr[i + 1][0] - tr[i][0], 1e-6), 0.0), 1.0)
        p = tuple(tr[i][j] * (1.0 - x) + tr[i + 1][j] * x for j in range(5))
        self._a.set_transform(f['pose'](p, t / tr[-1][0]))
        if h.get('landing_frame') is None and h.get('enter_t') is not None and t >= h['enter_t']:
            h['landing_frame'] = GameTime.get_frame()   # (the bale: entering the road)
        return running()


def _wait(scn, m, along, h):
    """motion.lead_s (with start: {time_s: 0}): the motion starts when the ego's time to the conflict along its route
    is travel_s + lead_s, so the body is in the ego's lane lead_s before the ego, at any ego speed."""
    if m.get('lead_s') is None or not scn._route_track():
        return None
    h['onset_ttc'] = round(float(h['travel_s']) + float(m['lead_s']), 2)
    return {'ego': scn.ego_vehicles[0], 'track': scn._route_track(), 'along': along, 'ttc': h['onset_ttc'],
            'lead': float(m['lead_s']), 'sync_until_s': m.get('sync_until_s')}


def build_bale(scn, cs, a, m, ctx):
    along = ctx['along']
    tf, wp, prof = _site(scn, a, m, along)
    side = int(prof['side'])
    ground = Ground(prof)
    near, far = float(prof['near_edge']), float(prof['far_edge'])
    r = BALE_R
    w_start = _start_w(ground, near + 4.0, near + PROFILE_NEAR - 5.0, float(m.get("start_dz_m", 6.0)))
    w_end = float(prof['w0']) - 60.0   # (beyond the profile: extrapolated; the far field's crop stops it first)
    crr_field, crr_road = float(m.get('crr_field', 0.04)), 0.03
    crr_crop = float(m.get('crr_far', 0.25))   # past far_field_m beyond the far edge: a crop / long grass

    def crr(w):
        if far - 0.5 <= w <= near + 0.5:
            return crr_road
        return crr_crop if w < far - float(m.get('far_field_m', 15.0)) else crr_field
    traj = _plan(ground, r, w_start, w_end, 2.0 / 3.0, crr, 0.25, hop=(float(m.get("hop_k", 0.08)), 3.5, math.pi), keep=0.97)
    yaw = tf.rotation.yaw + float(m.get('axis_yaw_deg', 0.0))
    base, right = tf.location, tf.get_right_vector()
    # rolling towards -side x right: a positive roll turns the top towards the actor's right (+y): the bale rolls to its
    # right when phi grows, so phi = -side * u / r
    spin = -side

    def pose(p, prog):
        tt, u, z, phi, v = p
        bob = 0.02 * math.cos(2.0 * phi)
        return _pose(base, right, side, yaw, w_start - u, z + bob, math.degrees(spin * phi))

    def rock(deg):   # rocking about its contact line: the centre moves with the turn (r x angle)
        u = r * math.radians(deg)
        return _pose(base, right, side, yaw, w_start - u, traj[0][2], spin * deg)
    actor = scn._spawn(a, pose(traj[0], 0.0))
    no_physics(actor)
    actor.set_transform(pose(traj[0], 0.0))
    proxy = _Upright(actor, (BALE_HALF_W, BALE_R, BALE_R), (0.0, 0.0, 0.0))
    lane_edge = 0.5 * float(prof['lane_width'])
    wob = float(m.get('wobble_s', 1.0))
    enter = next((p[0] for p in traj if w_start - p[1] - r <= lane_edge), traj[-1][0])
    leave = next((p[0] for p in traj if w_start - p[1] + r <= -lane_edge), traj[-1][0])
    v_road = max((p[4] for p in traj if far <= w_start - p[1] <= near), default=0.0)
    rest = _pose(base, right, side, yaw, w_start - traj[-1][1], traj[-1][2], 0.0).location
    h = scn._hazard(a, proxy, base, _pose(base, right, side, yaw, w_start, 0.0, 0.0).location, tf.get_forward_vector(),
                    rest, 'haybale')
    h.update(travel_s=round(wob + enter, 2), moving_state='rolling', enter_t=enter, leave_t=leave,
             cross_line={'base': base, 'right': right, 'side': side, 'w_start': w_start, 'lane_edge': lane_edge},
             source_info={'side': 'right' if side > 0 else 'left', 'start_w_m': round(w_start, 1),
                          'start_dz_m': round(ground(w_start), 2), 'speed_on_road_ms': round(v_road, 2),
                          'roll_s': round(traj[-1][0], 2), 'enter_lane_s': round(wob + enter, 2),
                          'rest_w_m': round(w_start - traj[-1][1], 1)})
    frames = {'traj': traj, 'pose': pose, 'rock': rock}
    return proxy, h, _Roll(actor, h, frames, wob, _wait(scn, m, along, h)), base


def _roll_out(tr, env, du, r, ws, near, w_rest, a_lo=1.0, a_hi=6.0):
    """(trajectory, deceleration): tr cut where the rock is first on the ground on the road (its centre past the edge,
    resting on the envelope), then rolled out at the constant deceleration that stops it at w_rest; None when it never
    reaches the road, is past w_rest already, or the deceleration falls outside [a_lo, a_hi]."""
    def zc(u):
        x = u / du
        i = max(0, min(int(x), len(env) - 2))
        f = min(max(x - i, 0.0), 1.0)
        return env[i] * (1.0 - f) + env[i + 1] * f
    k = next((i for i, p in enumerate(tr) if ws - p[1] <= near and p[2] - zc(p[1]) < 0.02 and p[4] > 0.3), None)
    if k is None:
        return None
    t_e, u_e, z_e, phi_e, v_e = tr[k]
    dist = (ws - u_e) - w_rest
    if dist < 0.5:
        return None
    acc = v_e * v_e / (2.0 * dist)
    if not a_lo <= acc <= a_hi:
        return None
    out, t = list(tr[:k + 1]), OUT_DT
    while True:
        v = v_e - acc * t
        if v <= 0.0:
            u = u_e + dist
            out.append((round(t_e + v_e / acc, 3), u, zc(u), phi_e + dist / r, 0.0))
            break
        u = u_e + v_e * t - 0.5 * acc * t * t
        out.append((round(t_e + t, 3), u, zc(u), phi_e + (u - u_e) / r, v))
        t += OUT_DT
    out.append((round(out[-1][0] + 0.5, 3),) + out[-1][1:])   # (at rest half a second: the end of the motion)
    return out, round(acc, 2)


def build_rock(scn, cs, a, m, ctx):
    along = ctx['along']
    mesh = _mesh_name(a)
    if mesh in MESH_ROCKS:
        r, rest_z, ext, centre = MESH_ROCKS[mesh]
    elif a['asset'] in ROCKS:
        (r, rest_z, ext), centre = ROCKS[a['asset']], (0.0, 0.0, 0.0)
    else:
        raise ValueError('rockfall: unknown rock {} {}'.format(a['asset'], mesh))
    tf0, wp0, prof = _site(scn, a, m, along)
    tf = tf0
    side = int(prof['side'])
    spot = float(m.get('spot_along_m', along))
    ground = Ground(prof, along - spot)
    near = float(prof['near_edge'])
    w_rest = float(m.get('rest_w_m', 0.0))
    dz = float(m.get('start_dz_m', 5.0))
    bank = m.get('bank') or next((bool((b.get('motion') or {}).get('bank')) for b in scn._spec.get('actors') or []
                                  if (b.get('motion') or {}).get('type') == 'rockfall'), False)
    outcrop0 = m.get('outcrop') or any((b.get('motion') or {}).get('outcrop') for b in scn._spec.get('actors') or [])
    w_foot = near + float(m.get('bank_verge_m', 2.0 if outcrop0 else 1.0))
    outcrop = m.get('outcrop') or next((bool((b.get('motion') or {}).get('outcrop')) for b in scn._spec.get('actors') or []
                                        if (b.get('motion') or {}).get('type') == 'rockfall'), False)
    if outcrop:   # CARLA's cliff rocks on the verge (spawned once, by the first rock built): the rocks start on top
        spot_tf = scn._route_at(spot)
        sbase, sright = spot_tf.location, spot_tf.get_right_vector()
        if getattr(scn, '_rural_outcrop', None) is None:
            models = _outcrop_models(lambda da: Ground(prof, da), w_foot, spot)
            for (name, sc, ext_o, off, da, dyaw, back), (s_, w_c, z_c, a_, b_, c_) in zip(
                    map(_outcrop_rock, OUTCROP), models):
                ctf = scn._route_at(s_)
                cl = ctf.location + ctf.get_right_vector() * (side * w_c)
                cl.z = ctf.location.z + z_c   # (z_c: above that point's lane centre, as its profile row)
                rot = carla.Rotation(yaw=ctf.rotation.yaw + dyaw)
                loc = cl - _rotated(rot, off)
                o = scn._spawn({'asset': 'static.prop.mesh', 'id': 'outcrop', 'hazard': False,
                                'attributes': {'mesh_path': '/Game/Carla/Static/Rock/{0}.{0}'.format(name), 'scale': sc,
                                               'mass': 5000}},   # (without a mass the mesh is static: set_transform
                                # left it where it spawned, 60 m up, 8 Dec)
                               carla.Transform(loc + carla.Location(z=60.0), rot))
                no_physics(o)
                o.set_transform(carla.Transform(loc, rot))
            scn._rural_outcrop = models
        models = scn._rural_outcrop
        rays = {}
        for k in range(int(14.0 / 0.25)):
            w = w_foot - 1.0 + 0.25 * k
            q = tf0.location + tf0.get_right_vector() * (side * w)
            g_ = _probe(scn._world, q)
            if g_ is not None:
                rays[round(w * 4.0) / 4.0] = g_[0] - tf0.location.z
        ground = OutcropGround(ground, models, along, rays)
        top = max((w_foot + 0.25 * k for k in range(int(10.0 / 0.25))), key=lambda w: ground(w))
        starts = []
        for frac in (1.0, 0.8, 0.65, 0.5, 0.4, 0.3):   # on top, or broken loose partway down the face
            zt = ground(w_foot) + frac * (ground(top) - ground(w_foot))
            # (the first point that low on the way down from the top towards the road, the whole face searched)
            starts.append(next((w for w in [top - 0.1 * k for k in range(int((top - w_foot) / 0.1) + 1)]
                                if ground(w) <= zt), w_foot + 0.5))
        # and the front row's crest, a little towards the road (the back row's summit is flat: a rock there stays)
        front = max((w_foot + 0.25 * k for k in range(int(5.0 / 0.25))), key=lambda w: ground(w))
        starts += [front - 0.3, front - 0.6, front]
    elif bank:   # a rock cut (no natural bank on the new towns' roads): the rocks start at its crest
        z_foot = ground(w_foot) - 0.1
        ground = WithBank(ground, w_foot, z_foot)
        starts = [w_foot + d for d in (3.4, 3.6, 3.3, 3.8, 4.1)]   # perched just behind the crest
    else:
        starts = [_start_w(ground, near + 1.0, near + 25.0, x) for x in (dz, dz - 1.0, dz - 2.0, dz + 1.0, dz - 3.0, dz + 2.0)
                  if x >= 1.5]
    traj, w_start, crr_road = None, None, None
    # down the bank: the simulation, until the rock is back on the ground at the road's edge; on the asphalt: a roll-out
    # at the constant deceleration that stops it at rest_w (1-6 m/s2: a tumbling rock thudding to a stop). Searched over
    # the start, the share of speed a landing keeps and the push it breaks loose with, first match taken (deterministic)
    # (and when the exact rest_w has no plan on this ground, the nearest of +-0.3, +-0.6 m that has one)
    sims = {}
    for dw in (0.0, 0.3, -0.3, 0.6, -0.6):
        for ws in starts:
            env, du = envelope(ground, r, ws, float(prof['w0']) + 1.0)
            for keep in (0.75, 0.65, 0.85, 0.55):
                for push in (float(m.get('push_ms', 1.2)), 0.8, 1.6):
                    key = (round(ws, 2), keep, push)
                    if key not in sims:
                        sims[key] = simulate(env, du, r, 5.0 / 7.0, lambda u: float(m.get('crr_bank', 0.25)), e=0.3,
                                             v0=push, hop=(float(m.get('hop_k', 0.3)), 2.0, 0.5 * math.pi), keep=keep)
                    plan = _roll_out(sims[key], env, du, r, ws, near, w_rest + dw, a_hi=7.0)
                    if plan is not None:
                        traj, w_start, crr_road = plan[0], ws, plan[1]
                        break
                if traj is not None:
                    break
            if traj is not None:
                break
        if traj is not None:
            break
    if traj is None:
        raise ValueError('rockfall: no start on the bank lets {} stop at {} m (profile side {})'.format(a.get('id'), w_rest, side))
    yaw = tf.rotation.yaw
    base, right = tf.location, tf.get_right_vector()
    spin = -side
    phi_end = traj[-1][3]
    phi0 = -(phi_end % (2.0 * math.pi))   # so that it ends at rotation zero, on its flat face
    seed = sum(ord(c) for c in str(a.get('id', 'rock')))
    wa, wb = 10.0 + seed % 7, 6.0 + seed % 5

    def pose(p, prog):
        tt, u, z, phi, v = p
        ph = phi0 + phi
        left = phi_end - phi   # the last quarter turn: it tips onto its flat face (centre from r down to rest_z)
        k = max(0.0, 1.0 - left / (0.5 * math.pi)) if prog > 0.0 else 0.0
        fade = max(0.0, 1.0 - prog) if prog > 0.0 else 1.0
        t_ = _pose(base, right, side, yaw, w_start - u, z - k * (r - rest_z), math.degrees(spin * ph),
                   pitch=wa * math.sin(1.3 * ph) * fade, dyaw=wb * math.sin(0.7 * ph + 1.0) * fade)
        # (the mesh's pivot is off its centre: the centre goes where the plan says, turning about it)
        return carla.Transform(t_.location - _rotated(t_.rotation, centre), t_.rotation)
    t0_ = pose(traj[0], 0.0)
    actor = scn._spawn(a, carla.Transform(t0_.location + carla.Location(z=40.0), t0_.rotation))
    no_physics(actor)
    actor.set_transform(t0_)
    proxy = _UprightC(actor, ext, centre)
    rest = _pose(base, right, side, yaw, w_start - traj[-1][1], 0.0, 0.0).location
    h = scn._hazard(a, proxy, rest, _pose(base, right, side, yaw, w_start, 0.0, 0.0).location, tf.get_forward_vector(),
                    rest, 'rockfall')
    v_foot = max((p[4] for p in traj if w_start - p[1] <= near + 1.0), default=0.0)
    h.update(travel_s=round(traj[-1][0], 2), moving_state='falling',
             source_info={'side': 'right' if side > 0 else 'left', 'start_w_m': round(w_start, 1),
                          'start_dz_m': round(ground(w_start), 2), 'rest_w_m': round(w_start - traj[-1][1], 2),
                          'fall_s': round(traj[-1][0], 2), 'speed_at_foot_ms': round(v_foot, 2),
                          'road_decel_mps2': crr_road})
    if outcrop:
        h['source_info']['bank'] = 'outcrop of CARLA cliff rocks, foot {:.1f} m from the lane centre'.format(w_foot)
    if bank and not outcrop and m.get('sign_m'):   # the rock cut, spawned once (with the first rock), as scenery
        btf = carla.Transform(carla.Location(base.x + right.x * side * w_foot, base.y + right.y * side * w_foot,
                                             base.z + z_foot), carla.Rotation(yaw=yaw if side > 0 else yaw + 180.0))
        # (spawned in the air, then set into the hillside: overlapping the ground, the spawn was refused)
        cut = scn._spawn({'asset': BANK, 'id': 'rockcut', 'hazard': False},
                         carla.Transform(btf.location + carla.Location(z=80.0), btf.rotation))
        no_physics(cut)
        cut.set_transform(btf)
        h['source_info']['bank'] = 'rock cut, foot {:.1f} m from the lane centre'.format(w_foot)
    if m.get('sign_m'):   # the warning sign on the right verge, sign_m before this rock, facing the ego
        stf = scn._route_at(along - float(m['sign_m']))
        swp = scn._map.get_waypoint(stf.location)
        _, sr = carriageway(swp)
        sl = stf.location + stf.get_right_vector() * (sr + float(m.get('sign_out_m', 1.2)))
        sl.z = ground_z(scn._world, sl, stf.location.z)
        sign = scn._spawn({'asset': SIGNS[side], 'id': 'rocksign', 'hazard': False},
                          carla.Transform(sl, carla.Rotation(yaw=stf.rotation.yaw + 90.0)))
        no_physics(sign)
        h['warn_at'] = stf.location   # the expert slows to WARN_SPEED from WARN_M before it until past the rocks
        h['source_info']['sign_m'] = float(m['sign_m'])
    frames = {'traj': traj, 'pose': pose, 'rock': lambda d: pose(traj[0], 0.0)}
    return proxy, h, _Roll(actor, h, frames, 0.0, _wait(scn, m, along, h)), rest


# ---- the expert --------------------------------------------------------------------------------------------------------

def expert_bale(agent, h, route_points, target_speed, brake, reduced):
    """Once the bale rolls (not before: it sits in a field like any other), stop short of where it crosses the route
    until it has crossed the ego's lane and 1.5 m beyond; then drive on."""
    if h.get('state') in (None, 'armed'):
        return target_speed, brake, reduced
    c = h['cross_line']
    loc = h['actor'].get_location()
    b, r = c['base'], c['right']
    w = c['side'] * ((loc.x - b.x) * r.x + (loc.y - b.y) * r.y)   # its centre, m from the lane centre towards the hill
    clear = -(c['lane_edge'] + BALE_R + 1.5)
    if w < clear or (h.get('state') == 'resting' and abs(w) > c['lane_edge'] + BALE_R + 1.0):
        return target_speed, brake, reduced
    return stop_short(agent, route_points, b, 7.0, target_speed, brake, reduced, 'hay bale', h)


# ---- compile: where ----------------------------------------------------------------------------------------------------

_SITES = None


def _sites():
    global _SITES
    if _SITES is None:
        import json
        import os
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'config', 'hill_sites.json')
        try:
            _SITES = json.load(open(p))
        except (OSError, ValueError):
            _SITES = {}
    return _SITES


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 100.0))) / 2.0)


def _suitable(kind):
    def test(world, path, a, trig0, reject):
        """Cheap: the spot within 15 m of a place tools/hill_pick.py listed for this kind (same direction of travel),
        within motion.max_turn_deg (20) of its heading from 60 m before it to 20 m after, no junction."""
        i = spot(a, trig0)
        if 'spot_along_m' in (a.get('motion') or {}):
            i = int((trig0 + float(a['motion']['spot_along_m'])) / 2.0)
        if i - 30 < 0 or i + 10 >= len(path):
            reject['{}: past the stretch'.format(kind)] += 1
            return False
        town = world.get_map().name.split('/')[-1]
        q = path[i].transform
        ok = False
        mo = a.get('motion') or {}
        key = 'rockcut' if mo.get('bank') or mo.get('outcrop') else kind   # (a rock cut or outcrop: places listed apart)
        for s in _sites().get(town, {}).get(key, []):
            dy = abs((q.rotation.yaw - s['yaw'] + 180.0) % 360.0 - 180.0)
            if dy < 30.0 and math.hypot(q.location.x - s['x'], q.location.y - s['y']) < 15.0:
                ok = True
                break
        if not ok:
            reject['{}: no hill site here'.format(kind)] += 1
            return False
        y0 = q.rotation.yaw
        turn = max(abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) for wp in path[i - 30:i + 10])
        if any(wp.is_junction for wp in path[i - 30:i + 10]) or turn > float(a['motion'].get('max_turn_deg', 20.0)):
            reject['{}: junction or bend ({:.0f} deg at {:.0f},{:.0f})'.format(kind, turn, q.location.x, q.location.y)] += 1
            return False
        return True
    return test


_HERO = []


def _with_hero(world, loc, fn):
    """fn() once the ground answers around loc: large maps stream their tiles around the hero only. A stand-in hero (as
    compile_spec's hidden_from), kept for the whole compile and moved from place to place (destroyed between two
    measurements, its tiles were unloaded before the next one: haybale-0001's hill side came back empty), destroyed at
    exit."""
    if world.get_map().name.split('/')[-1] in ('Town12', 'Town13', 'Town15'):
        tf = carla.Transform(loc + carla.Location(z=1.0))
        if _HERO and _HERO[0].is_alive:
            _HERO[0].set_transform(tf)
        elif not any(x.attributes.get('role_name') == 'hero' for x in world.get_actors().filter('vehicle.*')):
            hb = world.get_blueprint_library().find('vehicle.lincoln.mkz')
            hb.set_attribute('role_name', 'hero')
            hero = world.try_spawn_actor(hb, carla.Transform(loc + carla.Location(z=3.0)))
            if hero is not None:
                hero.set_simulate_physics(False)
                hero.set_transform(tf)
                _HERO[:] = [hero]
                import atexit
                atexit.register(lambda: _HERO and _HERO[0].is_alive and _HERO[0].destroy())
    t0 = _time.time()
    while _time.time() - t0 < 60.0 and _probe(world, loc) is None:
        _time.sleep(1.0)
    _time.sleep(2.0)
    out = fn()
    t0 = _time.time()
    while _time.time() - t0 < 60.0 and any(z is None for row in out['rows'].values() for z in row):
        _time.sleep(3.0)   # (the tiles further out still streaming in)
        out = fn()
    return out


def _verify(kind):
    def test(world, path, a, trig0, reject):
        """The ground measured at the spot (and 3 and 6 m either side along the road, for a rockfall's other rocks) on
        the hill's side: a bale needs a field rising steadily from the verge (start_dz_m within 15-55 m of the edge, no
        step over 0.8 m between samples: a wall, a fence's footing), the far side no higher than 1.5 m within 15 m of
        its edge (it rolls on into it); a rockfall a bank rising 4+ m within 14 m of the edge. Every sample on the ground
        (no building, fence, pole, or vehicle). The profile goes into the actor's motion (the route carries it)."""
        m = a['motion']
        i = spot(a, trig0)
        wp = path[i]
        best = None
        for side in (1, -1):
            if m.get('side') in ('right', 'left') and (1 if m['side'] == 'right' else -1) != side:
                continue
            offs = (0.0,) if kind == 'haybale' else (-6.0, -3.0, 0.0, 3.0, 6.0)
            # (the stand-in hero 30 m back: at the spot its own body was in the profile)
            prof = _with_hero(world, path[max(0, i - 15)].transform.location, lambda: measure_profile(world, wp, side, offs))
            bad = [l for lab in prof['labels'].values() for l in lab if l not in GROUND_LABELS]
            if bad:
                reject['{}: not bare ground ({})'.format(kind, ','.join(sorted(set(bad))))] += 1
                continue
            ok, why = True, ''
            for key, row in prof['rows'].items():
                if any(z is None for z in row):
                    miss = [prof['w0'] + k * prof['step'] for k, z in enumerate(row) if z is None]
                    ok, why = False, 'ground not loaded: {} samples, w {:.0f}..{:.0f}, at {:.0f},{:.0f}'.format(
                        len(miss), min(miss), max(miss), wp.transform.location.x, wp.transform.location.y)
                    break
                g = Ground(prof, float(key))
                near, far = prof['near_edge'], prof['far_edge']
                if kind == 'haybale':
                    dz = float(m.get('start_dz_m', 6.0))
                    ws = _start_w(g, near + 4.0, near + 60.0, dz)
                    if not (near + 8.0 <= ws <= near + 55.0):
                        ok, why = False, 'start {:.0f} m out'.format(ws - near)
                    w = far - 15.0
                    while ok and w < ws:
                        if abs(g(w + PROFILE_STEP) - g(w)) > 0.8:
                            ok, why = False, 'step at {:.0f}'.format(w)
                        w += PROFILE_STEP
                    if ok and max(g(far - d) for d in range(0, 16)) > 1.5:
                        ok, why = False, 'far side rises'
                elif m.get('bank') or m.get('outcrop'):   # a rock cut or outcrop set on the verge: the ground there level with the road or rising
                    foot = g(near + float(m.get('bank_verge_m', 1.0)))
                    if not -0.8 <= foot <= 2.0 or g(near + 12.0) < foot - 0.5:
                        ok, why = False, 'no footing for the rock cut ({:.1f} m)'.format(foot)
                else:
                    if g(near + 14.0) < 4.0:
                        ok, why = False, 'bank under 4 m'
                if not ok:
                    break
            if ok:
                best = prof
                break
            reject['{}: ground profile, side {} ({})'.format(kind, side, why)] += 1
        if best is None:
            return False
        m['profile'] = best
        m['side'] = 'right' if best['side'] > 0 else 'left'
        m['spot_along_m'] = float((a.get('place') or {}).get('along_m', 100.0))
        return True
    return test


BUILDERS = {'haybale': build_bale, 'rockfall': build_rock}
EXPERT = {'haybale': expert_bale}   # (rocks: the generic logic: stop before where it will rest, pass it once it rests)
SUITABLE = {'haybale': _suitable('haybale'), 'rockfall': _suitable('rockfall')}
SPOT = {'haybale': spot, 'rockfall': spot}
VERIFY = {'haybale': _verify('haybale'), 'rockfall': _verify('rockfall')}
BLOCKING = {'haybale', 'rockfall'}
ONSET_WORDS = {'haybale': ('', 'bale rolls'), 'rockfall': ('', 'rocks fall')}
