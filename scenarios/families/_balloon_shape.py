"""The hot-air balloon's geometry and timeline, shared by the asset baker (assets/sources/make_balloon.py: the envelope's
morph frames) and the runtime (scenarios/families/balloon.py: where the basket is, which frame shows, the contact box,
the expert's stop line). Pure Python (Blender's interpreter has no numpy), CARLA's axes (x forward, y right, z up).

The drag frame D: origin at the pivot (the top of the burner frame, where the load cables meet), x downwind, z up.
After touchdown (tau seconds), the basket bounces once, tips onto its side and is dragged downwind until it stops. The
envelope, still full, goes over downwind with the wind denting its upwind face; once its crown is near the ground the
air leaves through the open vent: a collapse runs from the crown back to the mouth, each part falling flat as it
passes, until the envelope lies as a long wrinkled sheet downwind of the basket.

CARLA cannot scale or deform an actor after its spawn: the envelope is NF rigid meshes, frame k its shape at
tau_k = k * DT (one per 20 Hz tick, so a frame never shows a shape between two of its own), swapped in place each tick
(the new one spawned, then the old one destroyed, before the tick renders: no gap, runs/n4/swap_test.py). Before
touchdown frame 0 flies, turned by the flight's small lean.
"""
import math

DT = 0.05             # s between the envelope's morph frames: one per tick
NF = 220              # frames: tau 0 ... 10.95 s
NU, NV = 36, 48       # the envelope's grid: rings from the mouth (0) to the crown (NU), meridians round it
GORES = 24            # coloured panels round the envelope (NV / GORES meridians each)

# the basket and its burner frame (assets/sources/make_balloon.py BalloonBasket)
BASKET = (1.5, 1.2, 1.15)    # length (x), width (y), height
FRAME_H = 1.30               # the burner frame's uprights above the basket's rim
PIVOT_H = BASKET[2] + FRAME_H   # the pivot above the basket's floor (2.45 m)
# the envelope (a 2600 m3 balloon): the mouth ring above the pivot, the equator, the crown
Z_MOUTH, R_MOUTH = 3.2, 1.9
Z_EQ, R_EQ = 14.5, 8.3
R_CAP = 8.0                  # the cap's height over the equator (crown at 22.5 m)

# the landing (tau from touchdown)
V_TD = 4.0                   # m/s downwind at touchdown
HOP_S, HOP_H = 0.8, 0.45     # the bounce: its length (s) and height (m)
V_HOP_END = 3.6
LEAN_FLIGHT = 6.0            # deg, the envelope ahead of the basket in flight (the wind's drag)
COLLAPSE_T0, COLLAPSE_SPAN, COLLAPSE_EACH = 3.6, 4.4, 2.4   # the crown starts at 3.6 s, the mouth 4.4 s later; 2.4 s each
XM_FLAT = 1.0                # m from the pivot to the mouth once flat (CBBalloonEnv 1.0.1; 1.0.0: 3 m, the heap began
#                              past the ego's lane)


def smooth(a, b, x):
    """0 below a, 1 above b, smoothstep between."""
    if x <= a:
        return 0.0
    if x >= b:
        return 1.0
    u = (x - a) / (b - a)
    return u * u * (3.0 - 2.0 * u)


# ---- the envelope's profile (inflated, axis vertical, from the pivot)
def _profile_dense(n=400):
    pts = []
    for i in range(n + 1):   # mouth to equator: a flared cone
        q = i / n
        z = Z_MOUTH + (Z_EQ - Z_MOUTH) * q
        r = R_MOUTH + (R_EQ - R_MOUTH) * math.sin(0.5 * math.pi * q) ** 0.8
        pts.append((r, z))
    for i in range(1, n + 1):   # the cap: a flattened half dome
        a = 0.5 * math.pi * i / n
        pts.append((R_EQ * math.cos(a), Z_EQ + R_CAP * math.sin(a)))
    return pts


def _resample(pts, n):
    acc = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        acc.append(acc[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    out, j = [], 0
    for k in range(n + 1):
        s = acc[-1] * k / n
        while j < len(acc) - 2 and acc[j + 1] < s:
            j += 1
        u = (s - acc[j]) / max(1e-9, acc[j + 1] - acc[j])
        out.append((pts[j][0] + (pts[j + 1][0] - pts[j][0]) * u, pts[j][1] + (pts[j + 1][1] - pts[j][1]) * u))
    return out, acc[-1]


PROFILE, MERIDIAN = _resample(_profile_dense(), NU)    # (r, z) per ring (ring NU: the crown, r = 0), its length
Z_TOP = PROFILE[-1][1]


# ---- the basket after touchdown
def basket_travel(tau, stop_m):
    """(metres downwind from the touchdown point, hop height) of the basket's floor at tau; it stops stop_m from the
    touchdown point, its speed falling evenly from V_HOP_END after the bounce (before touchdown: V_TD, no hop)."""
    if tau <= 0.0:
        return V_TD * tau, 0.0
    if tau < HOP_S:
        v = V_TD + (V_HOP_END - V_TD) * tau / HOP_S
        return 0.5 * (V_TD + v) * tau, HOP_H * math.sin(math.pi * tau / HOP_S)
    s_hop = 0.5 * (V_TD + V_HOP_END) * HOP_S
    d = max(0.5, stop_m - s_hop)
    t_drag = 2.0 * d / V_HOP_END
    u = min(tau - HOP_S, t_drag)
    return s_hop + V_HOP_END * u - 0.5 * (V_HOP_END / t_drag) * u * u, 0.0


def drag_end(stop_m):
    return HOP_S + 2.0 * max(0.5, stop_m - 0.5 * (V_TD + V_HOP_END) * HOP_S) / V_HOP_END


def tip(tau):
    """The basket's tip towards downwind (deg): over onto its side on the second touch, then lying on it."""
    return 72.0 * smooth(HOP_S, HOP_S + 1.4, tau) + 16.0 * smooth(HOP_S + 1.4, 7.0, tau)


def pivot_of(tau, stop_m):
    """(x downwind from the touchdown point, z above the ground) of the pivot, the floor's travel, hop and the tip:
    the basket tips about its downwind bottom edge."""
    s, hop = basket_travel(tau, stop_m)
    b = math.radians(tip(tau))
    hx = 0.5 * BASKET[0]
    px = s + hx - hx * math.cos(b) + PIVOT_H * math.sin(b)
    pz = hop + hx * math.sin(b) + PIVOT_H * math.cos(b)
    return px, pz, s, hop, tip(tau)


def pivot_height(tau):
    return pivot_of(tau, 16.0)[1]   # (the height does not depend on where it stops)


# ---- the envelope at tau, in the drag frame D
def lean(tau):
    """The envelope's lean downwind (deg) at tau (before touchdown: the flight's few degrees)."""
    if tau <= 0.0:
        return LEAN_FLIGHT
    return LEAN_FLIGHT + 42.0 * smooth(0.0, 2.4, tau) + 32.0 * smooth(2.2, 5.6, tau)


def collapse(s, tau):
    """How far ring s (0 mouth .. 1 crown) has fallen flat at tau: the crown first."""
    t0 = COLLAPSE_T0 + COLLAPSE_SPAN * (1.0 - s)
    return smooth(t0, t0 + COLLAPSE_EACH, tau)


def _wrinkle(s, v):
    return (0.55 * math.sin(11.0 * v + 2.7 * math.sin(4.0 * s * math.pi))
            + 0.30 * math.sin(23.0 * v - 9.0 * s + 1.9)
            + 0.25 * math.sin(5.0 * v + 17.0 * s + 0.4))


ARC = [0.0]
for _a, _b in zip(PROFILE[:-1], PROFILE[1:]):
    ARC.append(ARC[-1] + math.hypot(_b[0] - _a[0], _b[1] - _a[1]))


def point(i, j, tau, ground=None):
    """Ring i (0 mouth .. NU crown), meridian j (0 .. NV-1; 0 faces downwind) at tau, in D (ground: its z in D, by
    default the basket's then)."""
    r0, z0 = PROFILE[i]
    s = i / float(NU)
    v = 2.0 * math.pi * j / NV
    if ground is None:
        ground = -pivot_height(tau)
    dent = smooth(0.2, 3.0, tau)
    air = smooth(1.0, 6.0, tau)
    q = collapse(s, tau)
    bump = math.sin(math.pi * min(1.0, max(0.0, (s - 0.06) / 0.86))) ** 0.8
    # full and leaning: the upwind side dented in by the wind (v = pi faces upwind), a little air gone, wrinkles
    r = r0 * (1.0 - dent * 0.5 * max(0.0, -math.cos(v)) ** 1.6 * bump) * (1.0 - 0.12 * air)
    r += (0.04 + 0.3 * air) * (0.3 + 0.7 * bump) * _wrinkle(s, v)
    x, y, z = r * math.cos(v), r * math.sin(v), Z_MOUTH + (z0 - Z_MOUTH) * (1.0 - 0.06 * air)
    th = math.radians(lean(tau))
    x, z = x * math.cos(th) + z * math.sin(th), -x * math.sin(th) + z * math.cos(th)
    # the ground: fabric pooled on it (a soft floor 5 cm up), spreading sideways where it piles
    d = 0.2
    h = z - ground
    z = ground + 0.05 + (d * math.log1p(math.exp(h / d)) if h < 40.0 * d else h)
    y *= 1.0 + 0.04 * min(max(0.0, 0.3 - h), 4.0)
    if q <= 0.0:
        return x, y, z
    # flat: the ring laid out along the ground downwind of the mouth (the fabric's own length), the sheet's two layers
    # (v = 0 underneath, v = pi on top) a little apart, as wide as the gathered fabric lies
    xm = XM_FLAT   # the mouth falls back towards the basket as the cables go slack
    xf = xm + 0.9 * ARC[i] + 0.35 * math.sin(3.0 * v + 5.0 * s)
    w = 0.24 * math.pi * max(r0, R_MOUTH)
    yf = w * math.sin(v) * (1.0 + 0.06 * _wrinkle(s, v))
    hf = (0.18 + 0.55 * bump) * (1.0 + 0.5 * _wrinkle(s, v + 0.7))
    zf = ground + 0.06 + max(0.0, hf) * 0.5 * (1.0 - math.cos(v))
    return x + (xf - x) * q, y + (yf - y) * q, z + (zf - z) * q


def cable_ends(tau, ground=None):
    """The 8 load cables: from the pivot (0, 0, 0) to these points of the mouth ring."""
    return [point(0, j, tau, ground) for j in range(0, NV, NV // 8)]


def samples(tau, ground=None, di=3, dj=4):
    """A coarse sampling of the envelope (every di-th ring, dj-th meridian) and the cables' ends, for the runtime."""
    return [point(i, j, tau, ground) for i in range(0, NU + 1, di) for j in range(0, NV, dj)] + cable_ends(tau, ground)


def frame_of(tau):
    """The frame index shown at tau (frame 0 before touchdown)."""
    return min(NF - 1, max(0, int(round(tau / DT))))
