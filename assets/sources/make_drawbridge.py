"""
Blender (headless): an opening road bridge (a single-leaf bascule) for Town04's motorway bridge, for Tail2Drive
(scenarios/families/drawbridge.py). Two packs: CBDrawbridge (no collision: the leaf, rails, signals, signs: the car drives
on the map's own deck under the leaf) and CBDrawbridgeBoom (with collision: the barrier booms and their housings, which a
car that does not stop hits). From make_airfield.py's helpers; metres; Blender +X forwards, Blender +Y is CARLA's left.

    DrawbridgeLeaf      the leaf: 41.0 m long (Blender -X from its hinge at the origin), 42.8 m wide (Blender Y
                        -21.4..21.4: world x - x_mid on Town04's bridge, x_mid -499.2), the asphalt deck's top at
                        z 0.03 with the motorway's markings (both carriageways: solid edges, dashed lanes 2.05 m every
                        7.3 m), a white median curb, a W-beam guard rail on brown posts along each outer edge, steel box
                        girders and cross girders under it (pale blue-grey), a yellow-and-black nose plate at its tip, the
                        trunnion drum at the hinge and a concrete counterweight beyond it
    BridgeRail7         7 m of the same guard rail (the fixed spans beside the leaf: the map's rails there are hidden)
    BridgePier          a hinge pier: a concrete block 3 x 6 m, from the water (z -8.5) to 3.2 m above the deck, with a
                        small control cabin on top (windows, a flat roof), pivot at its centre on deck level
    BridgeSignalOff/L/R a bridge signal (runway_signal's twin red lamps, STOP WHEN LIGHTS FLASH) under a warning triangle
                        with an opening-bridge pictogram; facing -Y
    OpeningBridgeSign   the advance warning sign: a red-bordered triangle with an opening-bridge pictogram, OPENING BRIDGE,
                        STOP WHEN RED LIGHTS FLASH; facing -Y
    BridgeBoom          (pack CBDrawbridgeBoom) a 10.6 m barrier boom, red and white stripes, three red lamps along it,
                        pivot at its hinge, lying along Blender +Y (CARLA's left) when down
    BridgeBoomPost      (pack CBDrawbridgeBoom) its drive housing: a grey cabinet 0.7 x 0.9 x 1.25 m, pivot on the ground

    blender -b --python assets/sources/make_drawbridge.py -- <out dir> [name ...]     (default: all)
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_airfield as A   # noqa: E402

ONLY = sys.argv[sys.argv.index('--') + 2:]
X_MID, Y_HINGE, LEAF_L, HALF_W = -499.2, 241.0, 41.0, 21.4
DASH_L, DASH_P, DASH_0 = 2.05, 7.3, 199.5     # the motorway's dashes (Town04: measured from a top view)
# lane boundaries (world x) at world y 200, 220, 241: (solid?, x200, x220, x241); Town04 road 6, both carriageways
LINES = [(True, -519.77, -520.37, -520.50),     # the ego carriageway's outer shoulder edge
         (True, -516.27, -516.87, -517.00),     # its edge line
         (False, -512.77, -513.37, -513.50),
         (False, -509.28, -509.87, -510.00),
         (False, -505.78, -506.37, -506.50),
         (True, -502.28, -502.87, -503.00),     # its inner edge
         (True, -495.27, -495.88, -496.00),     # the other carriageway's inner edge
         (False, -491.77, -492.38, -492.50),
         (False, -488.27, -488.88, -489.00),
         (False, -484.77, -485.38, -485.50),
         (True, -481.27, -481.88, -482.00),     # its edge line
         (True, -477.77, -478.38, -478.50)]
CURB_X = (-499.75, -499.05)                    # the white median curb (world x)


def bx(y_world):
    return y_world - Y_HINGE


def by(x_world):
    return x_world - X_MID


def strip(p0, p1, w, z, m, t=0.006):
    """A flat strip from p0 to p1 (Blender x, y), w wide, its top at z."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    return A.box(L, w, t, ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, z - t / 2), m, rot=(0, 0, math.atan2(dy, dx)))


def line_x(spec, y):
    """The world x of a boundary at world y (piecewise linear through 200, 220, 241)."""
    _, a, b, c = spec
    if y <= 220.0:
        return a + (b - a) * (y - 200.0) / 20.0
    return b + (c - b) * (y - 220.0) / 21.0


def guard_rail(x0, x1, y, mats, face=1):
    """A W-beam rail from Blender x0 to x1 at Blender y (posts every 2 m), on a deck at z 0.03."""
    rail, post = mats
    p = [A.box(x1 - x0, 0.08, 0.32, ((x0 + x1) / 2, y, 0.72), rail, bevel=0.02),
         A.box(x1 - x0, 0.05, 0.06, ((x0 + x1) / 2, y + face * 0.05, 0.88), rail)]
    n = int((x1 - x0) / 2.0)
    for k in range(n + 1):
        x = x0 + (x1 - x0) * k / max(1, n)
        p.append(A.box(0.16, 0.12, 0.82, (x, y - face * 0.1, 0.44), post))
    return p


def rail_mats():
    return (A.mat('RailSteel', (0.72, 0.73, 0.74), rough=0.35, metal=0.8), A.mat('RailPost', (0.36, 0.2, 0.12), rough=0.8))


def leaf():
    asphalt = A.mat('LeafAsphalt', (0.42, 0.42, 0.43), rough=0.92)
    paint = A.mat('LeafLine', (0.93, 0.93, 0.90), rough=0.6)
    steel = A.mat('LeafSteel', (0.48, 0.58, 0.66), rough=0.5, metal=0.5)
    dark = A.mat('LeafDark', (0.18, 0.2, 0.22), rough=0.6, metal=0.4)
    concrete = A.mat('LeafConcrete', (0.66, 0.66, 0.64), rough=0.85)
    yellow, black = A.mat('NoseYellow', (0.95, 0.75, 0.05), rough=0.5), A.mat('NoseBlack', (0.04, 0.04, 0.04), rough=0.5)
    curb = A.mat('CurbWhite', (0.85, 0.85, 0.83), rough=0.7)
    p = [A.box(LEAF_L, 2 * HALF_W, 0.25, (-LEAF_L / 2, 0, 0.03 - 0.125), asphalt)]
    # the markings
    for spec in LINES:
        solid = spec[0]
        if solid:
            for ya, yb in ((200.0, 220.0), (220.0, 241.0)):
                p.append(strip((bx(ya), by(line_x(spec, ya))), (bx(yb), by(line_x(spec, yb))), 0.15, 0.036, paint))
        else:
            k = 0
            while True:
                y0 = DASH_0 + DASH_P * k
                if y0 > 241.0:
                    break
                ya, yb = max(200.0, y0), min(241.0, y0 + DASH_L)
                if yb - ya > 0.2:
                    p.append(strip((bx(ya), by(line_x(spec, ya))), (bx(yb), by(line_x(spec, yb))), 0.15, 0.036, paint))
                k += 1
    # the median curb
    p.append(A.box(LEAF_L, CURB_X[1] - CURB_X[0], 0.22, (-LEAF_L / 2, by(sum(CURB_X) / 2), 0.03 + 0.11), curb, bevel=0.03))
    # guard rails along the outer edges (the ego's right: Blender -Y; the far side: +Y)
    rm = rail_mats()
    p += guard_rail(-LEAF_L + 0.1, -0.1, -HALF_W + 0.45, rm, face=1)
    p += guard_rail(-LEAF_L + 0.1, -0.1, HALF_W - 0.45, rm, face=-1)
    # girders under the deck: six box girders along, cross girders every 4 m, a deep end girder at the nose
    for y in (-19.5, -12.0, -4.5, 4.5, 12.0, 19.5):
        p.append(A.box(LEAF_L - 0.4, 0.9, 1.5, (-LEAF_L / 2, y, -0.22 - 0.75), steel))
    for k in range(11):
        x = -LEAF_L + 0.5 + k * (LEAF_L - 1.0) / 10
        p.append(A.box(0.35, 2 * HALF_W - 1.0, 1.1, (x, 0, -0.22 - 0.55), steel))
    p.append(A.box(0.5, 2 * HALF_W, 1.6, (-LEAF_L + 0.25, 0, -0.22 - 0.8), dark))
    # the nose plate at the tip (seen by a car waiting when the leaf stands up): yellow and black chevrons
    n = 30
    for k in range(n):
        y = -HALF_W + (k + 0.5) * 2 * HALF_W / n
        p.append(A.box(0.04, 2 * HALF_W / n, 0.32, (-LEAF_L - 0.02, y, -0.13), yellow if k % 2 == 0 else black))
    # the trunnion drum along the hinge, the counterweight beyond it
    p.append(A.cyl(0.7, 2 * HALF_W - 1.0, (0.2, 0, -1.0), (math.pi / 2, 0, 0), dark, 32))
    p.append(A.box(5.0, 2 * HALF_W - 2.0, 3.6, (3.0, 0, -2.4 - 1.8), concrete))
    A.finish('DrawbridgeLeaf', p)


def rail7():
    p = guard_rail(-3.5, 3.5, 0.0, rail_mats(), face=1)
    A.finish('BridgeRail7', p)


def pier():
    concrete = A.mat('PierConcrete', (0.68, 0.68, 0.66), rough=0.85)
    cabin = A.mat('CabinWhite', (0.9, 0.9, 0.88), rough=0.6)
    glass = A.mat('CabinGlass', (0.15, 0.22, 0.28), rough=0.1, metal=0.3)
    roof = A.mat('CabinRoof', (0.25, 0.27, 0.3), rough=0.6)
    p = [A.box(3.0, 6.0, 11.7, (0, 0, -8.5 + 11.7 / 2), concrete, bevel=0.05)]
    p += [A.box(2.6, 3.6, 2.4, (0, 0, 3.2 + 1.2), cabin), A.box(3.0, 4.0, 0.2, (0, 0, 3.2 + 2.5), roof)]
    for s in (-1, 1):
        p.append(A.box(0.04, 2.8, 1.0, (s * 1.31, 0, 3.2 + 1.5), glass))
        p.append(A.box(2.0, 0.04, 1.0, (0, s * 1.81, 3.2 + 1.5), glass))
    A.finish('BridgePier', p)


def bridge_icon(s, at, m):
    """An opening bridge, side on: the banks, the water, a leaf raised from its hinge on the right; in the XZ plane
    facing -Y, s m wide."""
    x, y, z = at
    p = [A.box(0.30 * s, 0.012, 0.07 * s, (x - 0.33 * s, y, z - 0.12 * s), m),                  # the near bank's deck
         A.box(0.22 * s, 0.012, 0.07 * s, (x + 0.37 * s, y, z - 0.12 * s), m),                  # the far one
         A.box(0.06 * s, 0.012, 0.45 * s, (x + 0.22 * s, y, z + 0.02 * s), m, rot=(0, -0.45, 0)),   # the raised leaf
         A.box(0.36 * s, 0.012, 0.035 * s, (x - 0.02 * s, y, z - 0.30 * s), m),                # water: two waves
         A.box(0.30 * s, 0.012, 0.035 * s, (x + 0.02 * s, y, z - 0.38 * s), m)]
    return p


def warning_bridge(size, at, red, white, black):
    x, y, z = at
    p = [A.triangle(size, (x, y, z), red), A.triangle(size * 0.72, (x, y - 0.008, z), white)]
    p += bridge_icon(0.5 * size, (x, y - 0.016, z - 0.04 * size), black)
    return p


def signal(lit):
    white, black = A.mat('PlateWhite', (0.95, 0.95, 0.93), rough=0.4), A.mat('SignalBlack', (0.03, 0.03, 0.03), rough=0.5)
    red = A.mat('PlateRed', (0.82, 0.05, 0.05), rough=0.4)
    grey = A.mat('MastGrey', (0.6, 0.61, 0.62), rough=0.4, metal=0.6)
    on, off = A.mat('LampOn', (1.0, 0.07, 0.04), rough=0.2, glow=14.0), A.mat('LampOff', (0.25, 0.04, 0.03), rough=0.3)
    p = [A.cyl(0.07, 4.4, (0, 0, 2.2), (0, 0, 0), grey, 16), A.box(0.5, 0.5, 0.25, (0, 0, 0.12), grey)]
    p.append(A.box(1.1, 0.03, 1.0, (0, -0.08, 3.75), white, bevel=0.03))
    p += warning_bridge(0.92, (0, -0.1, 3.72), red, white, black)
    p.append(A.box(1.25, 0.04, 0.45, (0, -0.05, 2.75), black))
    for x, side in ((-0.38, 'L'), (0.38, 'R')):
        p += [A.cyl(0.15, 0.06, (x, -0.1, 2.75), (math.pi / 2, 0, 0), on if lit == side else off, 24),
              A.box(0.36, 0.22, 0.03, (x, -0.2, 2.92), black)]
    p.append(A.box(1.25, 0.03, 0.62, (0, -0.06, 2.08), white, bevel=0.02))
    p += [A.word('STOP', 0.62, (0, -0.085, 2.23), red), A.word('WHEN LIGHTS FLASH', 1.1, (0, -0.085, 1.96), black)]
    A.finish('BridgeSignal' + (lit or 'Off'), p)


def advance_sign():
    white, black = A.mat('SignWhite', (0.96, 0.96, 0.94), rough=0.45), A.mat('SignBlack', (0.03, 0.03, 0.03), rough=0.5)
    red = A.mat('SignRed', (0.82, 0.05, 0.05), rough=0.4)
    grey = A.mat('PostGrey', (0.6, 0.61, 0.62), rough=0.4, metal=0.6)
    W, H, z0 = 3.6, 2.9, 1.2
    zc = z0 + H / 2
    p = [A.cyl(0.07, z0 + H, (x, 0.06, (z0 + H) / 2), (0, 0, 0), grey, 16) for x in (-1.2, 1.2)]
    p += [A.box(W, 0.04, H, (0, 0.0, zc), red, bevel=0.04), A.box(W - 0.16, 0.04, H - 0.16, (0, -0.012, zc), white, bevel=0.03)]
    p += warning_bridge(1.25, (0, -0.04, z0 + H - 0.12 - 1.25 / math.sqrt(3.0)), red, white, black)
    p += [A.word('OPENING', 3.0, (0, -0.045, z0 + 1.05), black), A.word('BRIDGE', 3.0, (0, -0.045, z0 + 0.6), black),
          A.word('STOP WHEN RED LIGHTS FLASH', 3.0, (0, -0.045, z0 + 0.23), red)]
    A.finish('OpeningBridgeSign', p)


BOOM_L = 10.6


def boom():
    white, red = A.mat('BoomWhite', (0.96, 0.96, 0.94), rough=0.45), A.mat('BoomRed', (0.85, 0.06, 0.05), rough=0.45)
    lamp = A.mat('BoomLamp', (1.0, 0.1, 0.05), rough=0.2, glow=6.0)
    grey = A.mat('BoomGrey', (0.55, 0.56, 0.58), rough=0.4, metal=0.5)
    p = [A.box(0.5, 0.6, 0.5, (0, 0.0, 0), grey)]                      # the hub at the hinge
    n = 14
    seg = (BOOM_L - 0.3) / n
    for k in range(n):                                                    # stripes along Blender +Y
        y = 0.3 + (k + 0.5) * seg
        p.append(A.box(0.12, seg, 0.14 - 0.04 * k / n, (0, y, 0), red if k % 2 == 0 else white))
    for f in (0.35, 0.65, 0.97):
        p.append(A.cyl(0.06, 0.05, (-0.08, 0.3 + f * (BOOM_L - 0.4), 0.1), (0, math.pi / 2, 0), lamp, 12))
    A.finish('BridgeBoom', p)


def boom_post():
    grey = A.mat('HouseGrey', (0.62, 0.63, 0.64), rough=0.5, metal=0.3)
    yellow = A.mat('HouseYellow', (0.95, 0.75, 0.05), rough=0.5)
    p = [A.box(0.7, 0.9, 1.25, (0, 0, 0.625), grey, bevel=0.03), A.box(0.72, 0.92, 0.1, (0, 0, 0.12), yellow)]
    A.finish('BridgeBoomPost', p)


def main():
    makers = [('DrawbridgeLeaf', leaf), ('BridgeRail7', rail7), ('BridgePier', pier), ('BridgeSignalOff', lambda: signal(None)),
              ('BridgeSignalL', lambda: signal('L')), ('BridgeSignalR', lambda: signal('R')), ('OpeningBridgeSign', advance_sign),
              ('BridgeBoom', boom), ('BridgeBoomPost', boom_post)]
    for name, make in makers:
        if ONLY and name not in ONLY:
            continue
        A.reset()
        make()


if __name__ == '__main__':
    main()
