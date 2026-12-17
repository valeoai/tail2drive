"""
Blender (headless): a mallard duck and her ducklings crossing the road, for Tail2Drive (pack CBDucks, no collision: the
runtime scores contact from proxy boxes; scenarios/families/ducks.py). One FBX each, metres, front +X, pivot on the
ground under the bird's centre. License-free: built here from primitives, with make_airfield.py's helpers.

    DuckHen         a mallard hen walking: a 0.55 m mottled brown body (buff edges, dark chevrons), a darker crown and
                    eye stripe, an orange bill with a dark saddle, the blue speculum edged white on each wing, a pointed
                    tail, orange webbed feet; 0.32 m tall
    Duckling        a mallard duckling a few days old: a round 0.16 m body, dark olive-brown back with four yellow spots,
                    yellow face, breast and belly, a dark eye stripe and crown, a short grey bill, grey-orange feet; 0.11
                    m tall
    DucksSign       a warning sign (Vienna-Convention style): a red-bordered white triangle (0.9 m a side, its bottom 1.4 m
                    up) with a black duck and two ducklings walking, DUCKS CROSSING on a white plate under it, on a
                    galvanised post; built in CARLA's frame facing -x (the runtime turns it to face the traffic)

    blender -b --python assets/sources/make_ducks.py -- <out dir> [name ...]     (default: all)
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_airfield as A   # noqa: E402

ONLY = sys.argv[sys.argv.index('--') + 2:]


def hen():
    brown = A.mat('HenBrown', (0.47, 0.34, 0.22), rough=0.8)
    buff = A.mat('HenBuff', (0.70, 0.56, 0.38), rough=0.8)
    dark = A.mat('HenDark', (0.20, 0.14, 0.09), rough=0.8)
    bill = A.mat('HenBill', (0.88, 0.50, 0.14), rough=0.5)
    saddle = A.mat('HenSaddle', (0.18, 0.16, 0.14), rough=0.5)
    blue = A.mat('HenSpeculum', (0.12, 0.20, 0.62), rough=0.3, metal=0.3)
    white = A.mat('HenWhite', (0.95, 0.95, 0.93), rough=0.6)
    eye = A.mat('HenEye', (0.03, 0.03, 0.03), rough=0.1)
    foot = A.mat('HenFoot', (0.95, 0.52, 0.16), rough=0.6)
    z0 = 0.165   # the body's centre above the ground
    p = [A.ellipsoid(0.24, 0.115, 0.105, (0.0, 0, z0), brown, 40),            # the body
         A.ellipsoid(0.15, 0.105, 0.085, (0.07, 0, z0 - 0.02), buff, 32),        # the paler breast
         A.ellipsoid(0.10, 0.07, 0.035, (-0.22, 0, z0 + 0.03), brown, 24),       # the tail, pointed up a little
         A.ellipsoid(0.045, 0.04, 0.06, (0.17, 0, z0 + 0.09), brown, 24),        # the neck
         A.ellipsoid(0.065, 0.048, 0.055, (0.21, 0, z0 + 0.15), buff, 32),       # the head
         A.ellipsoid(0.05, 0.045, 0.02, (0.20, 0, z0 + 0.19), dark, 24),         # the crown
         A.tube((0.255, 0, z0 + 0.14), (0.33, 0, z0 + 0.125), 0.022, bill, 16, r1=0.012),   # the bill
         A.ellipsoid(0.03, 0.016, 0.006, (0.29, 0, z0 + 0.145), saddle, 16)]    # its dark saddle
    for s in (-1, 1):
        p += [A.box(0.06, 0.004, 0.012, (0.22, s * 0.046, z0 + 0.155), dark),   # the eye stripe
              A.ellipsoid(0.008, 0.005, 0.008, (0.235, s * 0.047, z0 + 0.158), eye, 12),
              A.ellipsoid(0.16, 0.025, 0.06, (-0.05, s * 0.105, z0 + 0.03), dark, 24),     # the folded wing
              A.box(0.07, 0.006, 0.022, (-0.08, s * 0.128, z0 + 0.02), blue),            # the speculum
              A.box(0.004, 0.007, 0.024, (-0.045, s * 0.128, z0 + 0.02), white),
              A.box(0.004, 0.007, 0.024, (-0.115, s * 0.128, z0 + 0.02), white)]
        for k in range(5):   # dark chevrons on the flank
            p.append(A.ellipsoid(0.02, 0.006, 0.01, (0.06 - 0.045 * k, s * 0.108, z0 - 0.03 + 0.008 * (k % 2)), dark, 12))
        # the legs and webbed feet
        p += [A.tube((0.0, s * 0.04, z0 - 0.08), (0.01, s * 0.045, 0.012), 0.009, foot, 8),
              A.ellipsoid(0.045, 0.028, 0.006, (0.035, s * 0.045, 0.006), foot, 16)]
    A.finish('DuckHen', p)


def duckling():
    back = A.mat('DucklingBack', (0.30, 0.25, 0.13), rough=0.95)
    yellow = A.mat('DucklingYellow', (0.93, 0.80, 0.34), rough=0.95)
    dark = A.mat('DucklingDark', (0.16, 0.13, 0.07), rough=0.9)
    bill = A.mat('DucklingBill', (0.32, 0.30, 0.27), rough=0.6)
    eye = A.mat('DucklingEye', (0.02, 0.02, 0.02), rough=0.1)
    foot = A.mat('DucklingFoot', (0.62, 0.48, 0.30), rough=0.7)
    z0 = 0.05
    p = [A.ellipsoid(0.075, 0.05, 0.045, (0.0, 0, z0), yellow, 32),           # the body: yellow below
         A.ellipsoid(0.07, 0.047, 0.03, (-0.005, 0, z0 + 0.018), back, 32),     # the dark back
         A.ellipsoid(0.03, 0.025, 0.014, (-0.075, 0, z0 + 0.015), back, 16),     # the stubby tail
         A.ellipsoid(0.034, 0.03, 0.033, (0.055, 0, z0 + 0.045), yellow, 24),    # the head
         A.ellipsoid(0.03, 0.026, 0.012, (0.05, 0, z0 + 0.07), dark, 16),        # the crown
         A.tube((0.083, 0, z0 + 0.042), (0.107, 0, z0 + 0.038), 0.009, bill, 10, r1=0.005)]
    for s in (-1, 1):
        p += [A.box(0.03, 0.003, 0.005, (0.06, s * 0.028, z0 + 0.05), dark),     # the eye stripe
              A.ellipsoid(0.005, 0.004, 0.005, (0.07, s * 0.028, z0 + 0.053), eye, 10),
              A.ellipsoid(0.012, 0.004, 0.009, (0.0, s * 0.046, z0 + 0.025), yellow, 10),   # the yellow spots
              A.ellipsoid(0.010, 0.004, 0.008, (-0.04, s * 0.042, z0 + 0.03), yellow, 10),
              A.tube((0.0, s * 0.018, z0 - 0.035), (0.005, s * 0.02, 0.005), 0.004, foot, 6),
              A.ellipsoid(0.018, 0.012, 0.003, (0.015, s * 0.02, 0.003), foot, 10)]
    A.finish('Duckling', p)


def sign():
    """DucksSign, as make_lorry.py's TruckSign (make_prioright's triangle, make_trolley's helpers)."""
    import bmesh
    import make_prioright as PR
    import make_trolley as T
    T.OUT = A.OUT
    M = T.Mats()
    R = M.add('DSRed', (0.80, 0.07, 0.07), 0.35)
    W = M.add('DSWhite', (0.96, 0.96, 0.96), 0.35)
    K = M.add('DSBlack', (0.04, 0.04, 0.04), 0.4)
    G = M.add('DSGalv', (0.62, 0.63, 0.64), 0.45, 0.8)
    Bk = M.add('DSBack', (0.55, 0.56, 0.58), 0.5, 0.6)
    side, border, z0 = 0.9, 0.085, 1.4
    bm = bmesh.new()
    h = side * math.sqrt(3) / 2
    T.rod(bm, (0.04, 0, 0), (0.04, 0, z0 + h + 0.05), 0.03, G, 12, caps=True)
    PR.tri(bm, -0.004, 0.0, side, z0, R)
    inner = side - 2 * math.sqrt(3) * border
    PR.tri(bm, -0.006, -0.004, inner, z0 + border, W)
    PR.tri(bm, 0.0, 0.012, side, z0, Bk)
    # the pictogram (x -0.008, facing -x; y to the viewer's right): a duck walking left, two ducklings behind it
    zc, x = z0 + border + inner * math.sqrt(3) / 6 - 0.03, -0.008
    T.box(bm, (x, -0.02, zc), (0.003, 0.20, 0.09), K)               # the duck's body
    T.box(bm, (x, -0.09, zc + 0.04), (0.003, 0.05, 0.05), K)        # its breast and neck
    T.box(bm, (x, -0.12, zc + 0.09), (0.003, 0.06, 0.06), K)        # its head
    T.box(bm, (x, -0.165, zc + 0.08), (0.003, 0.04, 0.02), K)       # its bill
    T.box(bm, (x, 0.09, zc + 0.03), (0.003, 0.05, 0.03), K)         # its tail
    for y in (0.13, 0.20):                                          # the ducklings
        T.box(bm, (x, y, zc - 0.07), (0.003, 0.05, 0.035), K)
        T.box(bm, (x, y - 0.025, zc - 0.04), (0.003, 0.025, 0.025), K)
    T.box(bm, (x, -0.04, zc - 0.075), (0.003, 0.012, 0.05), K)      # the duck's legs
    T.box(bm, (x, 0.01, zc - 0.075), (0.003, 0.012, 0.05), K)
    # the plate
    T.box(bm, (-0.003, 0.0, z0 - 0.2), (0.006, 0.86, 0.24), K)
    T.box(bm, (-0.0065, 0.0, z0 - 0.2), (0.001, 0.82, 0.20), W)
    txt = T.word('DUCKS CROSSING', 0.76, (-0.009, 0.0, z0 - 0.2), M.mats['DSBlack'])
    T.export(T.finish(bm, M, 'DucksSign', extra=(txt,)), 'DucksSign')


def main():
    for name, make in (('DuckHen', hen), ('Duckling', duckling), ('DucksSign', sign)):
        if ONLY and name not in ONLY:
            continue
        A.reset()
        make()


if __name__ == '__main__':
    main()
