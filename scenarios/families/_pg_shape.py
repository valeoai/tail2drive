"""A paraglider's wing, its shape in flight and as it collapses after the landing (shared by
assets/sources/make_runaway.py, which bakes the frames PgWing000..PgWing030 of pack CBRunawaySoft, and
scenarios/families/paraglider.py, which shows them and reads their low parts for the contact box).

Frame: the hang point (the pilot's carabiners) at the origin, x the flight's direction, y right, z up (CARLA's). The wing
in flight: an arc of radius R about a point HC - R above the hang point (its middle HC up, its tips at about 3.9 m), the
span 10.5 m, the chord 2.7 m in the middle to 1.8 m at the tips, the leading edge ahead of the hang point; an airfoil
tube of NV points round each of NU + 1 span stations; lines from 4 rows under the wing to the two risers.

The collapse (tau s after it starts; frame k = tau / DT): the wing stops flying; each point falls from where it was with
an effective gravity G_EFF (cloth in air), after a delay that grows from the tips to the middle (the tips fold first),
drifting forward at VX (the wing's way on), and comes to lie on the ground (GROUND_Z below the hang point: the pilot
standing) with a crumple of a few cm; the upper surface 3 cm over the lower one. The lines go slack: each a polyline
whose middle sags towards the ground.
"""
import math

R, HC, PHI = 6.2, 6.8, math.radians(58.0)
NU, NV = 26, 12
C_MID, C_TIP, THICK = 2.7, 1.8, 0.14
LE_FRAC = 0.35                         # the leading edge this share of the chord ahead of the span line
X_SPAN = 0.55                          # the span line this far ahead of the hang point
GROUND_Z = -1.35                       # the ground under a standing pilot's carabiners
G_EFF, VX, TIP_DELAY, MID_DELAY = 3.2, 2.0, 0.0, 0.35
DT, NF = 0.1, 31                       # frames 0 (flying) .. 30 (lying)
RISER_Y, RISER_Z = 0.22, 0.45          # the risers' tops (the lines meet there)
LINE_ROWS = (0.1, 0.35, 0.6, 0.85)     # chord fractions (from the leading edge) where lines attach under the wing
LINE_EVERY = 2                         # every 2nd span station


def chord(i):
    s = abs(2.0 * i / NU - 1.0)
    return C_MID + (C_TIP - C_MID) * s * s


def station(i):
    """(y, z, ny, nz) of span station i's mid line and the arc's outward normal (in y-z)."""
    phi = -PHI + 2.0 * PHI * i / NU
    y, z = R * math.sin(phi), HC - R * (1.0 - math.cos(phi))
    return y, z, math.sin(phi), math.cos(phi)


def flying(i, j):
    """Point j round the airfoil of station i (j 0 the leading edge, up the top to the trailing edge at NV/2, back
    under the bottom), in flight."""
    y, z, ny, nz = station(i)
    c = chord(i)
    a = 2.0 * math.pi * j / NV
    u = 0.5 - 0.5 * math.cos(a)                    # 0 at the leading edge, 1 at the trailing edge
    x = X_SPAN + LE_FRAC * c - u * c
    th = THICK * c * math.sin(math.pi * math.sqrt(max(u, 0.0))) * (0.5 if j > NV // 2 else 1.0)
    side = 1.0 if j <= NV // 2 else -1.0           # top (outwards along the arc's normal) or bottom
    return (x, y + side * th * ny * 0.5, z + side * th * nz * 0.5)


def _smooth(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def crumple(i, j):
    return 0.05 + 0.11 * abs(math.sin(2.3 * i + 1.1 * j) * math.cos(0.7 * i - 1.9 * j))


def fall(p, i, tau, top):
    """A point p of the flying wing (station i) tau s into the collapse."""
    if tau <= 0.0:
        return p
    s = abs(2.0 * i / NU - 1.0)                    # 0 middle, 1 tips
    d = MID_DELAY + (TIP_DELAY - MID_DELAY) * s
    t = max(0.0, tau - d)
    x0, y0, z0 = p
    rest = GROUND_Z + crumple(i, 0 if top else 3) + (0.03 if top else 0.0)
    h = z0 - rest
    t_land = math.sqrt(2.0 * max(h, 0.0) / G_EFF)
    tt = min(t, t_land)
    z = z0 - 0.5 * G_EFF * tt * tt
    x = x0 + VX * tt
    # the span closes in a little as the arc loses its pressure
    y = y0 * (1.0 - 0.12 * _smooth(0.0, 1.5, tau))
    # the airfoil flattens as it deflates (its thickness about the mid line)
    return (x, y, max(z, rest))


def point(i, j, tau):
    return fall(flying(i, j), i, tau, j <= NV // 2)


def attach(i, f):
    """The line attachment under station i at chord fraction f (from the leading edge), in flight."""
    y, z, ny, nz = station(i)
    c = chord(i)
    x = X_SPAN + LE_FRAC * c - f * c
    th = THICK * c * math.sin(math.pi * math.sqrt(f)) * 0.25
    return (x, y - th * ny, z - th * nz)


def lines(tau):
    """Polylines [(p0, p1, p2)] from a riser to its attachment, at tau (slack: the middle sags to the ground)."""
    out = []
    w = _smooth(0.0, 1.2, tau)
    for i in range(0, NU + 1, LINE_EVERY):
        y, _, _, _ = station(i)
        r = (0.0, RISER_Y if y >= 0 else -RISER_Y, RISER_Z)
        for f in LINE_ROWS:
            a = fall(attach(i, f), i, tau, False)
            m = tuple(0.5 * (r[k] + a[k]) for k in range(3))
            # the risers fall with the pilot's arms down: their tops come to the harness
            r2 = (r[0] + 0.25 * w, r[1], r[2] - 0.35 * w)
            m2 = (m[0] + 0.4 * w, m[1], m[2] + (GROUND_Z + 0.05 - m[2]) * w)
            out.append((r2, m2, a))
    return out


def frame_of(tau):
    return max(0, min(NF - 1, int(round(tau / DT))))


def samples(tau, every=3):
    """A sparse set of the wing's points at tau (for the runtime's contact box)."""
    out = []
    for i in range(0, NU + 1, every):
        for j in (0, NV // 4, NV // 2):
            out.append(point(i, j, tau))
    return out
