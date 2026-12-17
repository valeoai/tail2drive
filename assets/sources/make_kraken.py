"""
Blender (headless): a kraken by the shore road, for Tail2Drive (pack CBKraken, no collision: the runtime's monitor
reads the tentacles' true boxes; scenarios/families/kraken.py). One FBX each, metres, from primitives (make_airfield.py's
helpers). License-free.

    KrakenHead          the mantle and eyes of a giant octopus rising from the water: a 7 m tall, 5 m wide mottled
                        red-brown dome, two yellow eyes with black slit pupils 1.1 m across, a fringe of tentacle roots
                        at the waterline; pivot at its waterline centre, facing -Y (towards the road)
    TentacleSeg<k>      k = 0..13: one link of a tentacle, 0.9 m long along +X from the pivot, tapering from radius
                        R0 * 0.86^k at the pivot to R0 * 0.86^(k+1) at its tip (R0 0.55 m: the thickest 1.1 m across),
                        red-brown on top, pale on the underside with two rows of suckers; the runtime chains them along
                        a tentacle's curve (14 links: 12.6 m)
    KrakenSign          a warning sign in the Vienna Convention's style: a red-bordered white triangle (1.2 m a side) on a
                        grey post, its bottom 1.4 m up, the pictogram a kraken rising from waves with a car in its
                        tentacles, in black; KRAKEN under it on a white plate; pivot at the post's foot, facing -Y

    blender -b --python assets/sources/make_kraken.py -- <out dir> [name ...]     (default: all)
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_airfield as A   # noqa: E402

ONLY = sys.argv[sys.argv.index('--') + 2:]
R0, SEG_L, TAPER, N_SEG = 0.6, 0.9, 0.93, 20   # (1.0.1: 20 sizes, 0.6 m to 0.15 m; at 0.86 over 14 the far half read as thin rods)
S = 1.5                                         # the head's scale


def mats():
    return dict(skin=A.mat('KrakenSkin', (0.47, 0.13, 0.10), rough=0.35, metal=0.05),
                dark=A.mat('KrakenDark', (0.26, 0.06, 0.06), rough=0.4),
                pale=A.mat('KrakenPale', (0.86, 0.66, 0.58), rough=0.45),
                sucker=A.mat('KrakenSucker', (0.93, 0.78, 0.70), rough=0.3),
                eye=A.mat('KrakenEye', (0.95, 0.78, 0.10), rough=0.15, glow=0.6),
                pupil=A.mat('KrakenPupil', (0.02, 0.02, 0.02), rough=0.1),
                wet=A.mat('KrakenWet', (0.35, 0.10, 0.09), rough=0.12, metal=0.1))


def head():
    m = mats()

    def E(rx, ry, rz, c, mat, n):
        return A.ellipsoid(S * rx, S * ry, S * rz, (S * c[0], S * c[1], S * c[2]), mat, n)
    p = [E(2.5, 2.3, 3.6, (0, 0, 2.6), m['skin'], 48),           # the mantle
         E(2.6, 2.4, 1.2, (0, 0, 0.3), m['dark'], 40)]           # the waterline bulge
    for k in range(14):                                          # mottling
        a = 2 * math.pi * k / 14
        p.append(E(0.45, 0.35, 0.5, (2.2 * math.cos(a) * 0.9, 2.0 * math.sin(a) * 0.9, 3.0 + 0.9 * math.sin(3 * a)), m['dark'], 16))
    for s in (-1, 1):                                            # the eyes, towards -Y (the road)
        x = s * 1.2
        p += [E(0.62, 0.35, 0.62, (x, -2.05, 1.6), m['eye'], 24),
              E(0.12, 0.2, 0.5, (x, -2.3, 1.6), m['pupil'], 16),
              E(0.75, 0.3, 0.25, (x, -2.0, 2.25), m['dark'], 16)]  # brows
    for k in range(8):                                           # tentacle roots at the waterline
        a = 2 * math.pi * k / 8 + 0.2
        p.append(A.tube((S * 2.0 * math.cos(a), S * 2.0 * math.sin(a), S * 0.4), (S * 3.3 * math.cos(a), S * 3.3 * math.sin(a), -S * 0.3),
                        S * 0.6, m['wet'], 16, r1=S * 0.45))
    A.finish('KrakenHead', p)


def segment(k):
    m = mats()
    r_a, r_b = R0 * TAPER ** k, R0 * TAPER ** (k + 1)
    p = [A.tube((0, 0, 0), (SEG_L + 0.04, 0, 0), r_a, m['skin'], 18, r1=r_b)]
    # the pale underside and its suckers (two rows)
    p.append(A.tube((0, 0, -0.35 * r_a), (SEG_L + 0.04, 0, -0.35 * r_b), 0.72 * r_a, m['pale'], 14, r1=0.72 * r_b))
    for j in range(3):
        x = (j + 0.5) * SEG_L / 3
        r = r_a + (r_b - r_a) * x / SEG_L
        for s in (-1, 1):
            p.append(A.ellipsoid(0.28 * r, 0.28 * r, 0.12 * r, (x, s * 0.32 * r, -0.92 * r), m['sucker'], 12))
    A.finish('TentacleSeg%d' % k, p)


def sign():
    """Built in CARLA's frame with make_trolley's helpers, as make_prioright.py's AB1 (facing -x; the runtime turns it by
    90 deg to face the traffic, as KrakenHead faces -Y)."""
    import bmesh
    import make_prioright as PR
    import make_trolley as T
    T.OUT = A.OUT
    M = T.Mats()
    R = M.add('KSignRed', (0.80, 0.07, 0.07), 0.35)
    W = M.add('KSignWhite', (0.96, 0.96, 0.96), 0.35)
    K = M.add('KSignBlack', (0.04, 0.04, 0.04), 0.4)
    G = M.add('KSignGalv', (0.62, 0.63, 0.64), 0.45, 0.8)
    Bk = M.add('KSignBack', (0.55, 0.56, 0.58), 0.5, 0.6)
    side, border, z0 = 1.2, 0.1, 1.4
    bm = bmesh.new()
    h = side * math.sqrt(3) / 2
    T.rod(bm, (0.045, 0, 0), (0.045, 0, z0 + h + 0.05), 0.035, G, 12, caps=True)
    PR.tri(bm, -0.004, 0.0, side, z0, R)
    inner = side - 2 * math.sqrt(3) * border
    PR.tri(bm, -0.006, -0.004, inner, z0 + border, W)
    PR.tri(bm, 0.0, 0.012, side, z0, Bk)
    # the pictogram on the white (x -0.008, facing -x; y to the viewer's right): waves, a kraken, a car in its grip
    zc = z0 + border + inner * math.sqrt(3) / 6
    x = -0.008
    for k in range(4):                                                            # waves: zigzags
        y0 = -0.27 + 0.15 * k
        T.rod(bm, (x, y0, zc - 0.16), (x, y0 + 0.075, zc - 0.11), 0.014, K, 6)
        T.rod(bm, (x, y0 + 0.075, zc - 0.11), (x, y0 + 0.15, zc - 0.16), 0.014, K, 6)
    T.box(bm, (x, 0.1, zc - 0.07), (0.003, 0.16, 0.12), K)                       # its head over the waves
    for dy, dz in ((-0.18, 0.06), (-0.1, 0.16), (0.02, 0.2), (0.24, 0.02), (0.2, -0.06)):   # tentacles
        T.rod(bm, (x, 0.06, zc - 0.05), (x, 0.06 + dy, zc - 0.05 + dz), 0.015, K, 6)
    rot = T.Matrix.Rotation(math.radians(25), 3, 'X')                              # the car, tipped up
    T.box(bm, (x, -0.06, zc + 0.17), (0.003, 0.2, 0.07), K, rot=rot)
    T.box(bm, (x, -0.07, zc + 0.215), (0.003, 0.1, 0.05), K, rot=rot)
    # KRAKEN on a plate under the triangle
    T.box(bm, (-0.003, 0.0, z0 - 0.2), (0.006, 0.86, 0.26), K)
    T.box(bm, (-0.0065, 0.0, z0 - 0.2), (0.001, 0.82, 0.22), W)
    txt = T.word('KRAKEN', 0.62, (-0.009, 0.0, z0 - 0.2), M.mats['KSignBlack'])
    T.export(T.finish(bm, M, 'KrakenSign', extra=(txt,)), 'KrakenSign')


def main():
    makers = [('KrakenHead', head), ('KrakenSign', sign)] + [('TentacleSeg%d' % k, (lambda k=k: segment(k))) for k in range(N_SEG)]
    for name, make in makers:
        if ONLY and name not in ONLY:
            continue
        A.reset()
        make()


if __name__ == '__main__':
    main()
