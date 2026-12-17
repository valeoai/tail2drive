"""
Blender (headless): a counterbalance forklift crossing an industrial street with its load raised, for Tail2Drive (pack
CBForklift, with collision; scenarios/families/forklift.py). One FBX each, metres, front (the forks) towards +X, left
towards +Y (CARLA's -Y: the FBX import flips it), from make_convoy.py's helpers. License-free.

    ForkliftLoaded   a 2.5 t counterbalance forklift in safety yellow: chassis and engine cover, a black cast counterweight
                     at the back (towing pin), drive wheels (r 0.33 m) at the front and steer wheels (r 0.25 m) at the back,
                     a black overhead guard on four posts, seat, steering wheel and levers, a duplex mast (two grey
                     channels, chains, hydraulic ram), the carriage and two fork tines raised 1.3 m, carrying a pallet
                     with six shrink-wrapped cartons (1.2 x 1.0 x 0.95 m); pivot on the ground under the drive axle;
                     the chassis from -2.0 to +0.45 m, the forks to +1.75 m, 2.35 m tall
    ForkliftBeacon   its amber beacon, lit (a dome on a short stalk); the runtime sets it on the guard's rear edge and
                     blinks it; pivot at its foot
    ForkliftSign     a warning sign: a red-bordered white triangle (1.0 m a side, its bottom 1.4 m up) with a black
                     forklift pictogram, a white plate FORKLIFTS CROSSING under it, on a galvanised post; faces -x (the
                     runtime turns it to face the traffic, as make_lorry.py's TruckSign)

    blender -b --python assets/sources/make_forklift.py -- <out dir> [name ...]     (default: all)
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_convoy as C   # noqa: E402  (its helpers; it reads the same argv)

AXIS_Y = (math.pi / 2, 0, 0)
FORK_Z = 1.30                # the fork tines' top, m above the ground


def forklift():
    yellow = C.mat('FLYellow', (0.96, 0.74, 0.06), rough=0.45)
    black = C.mat('FLBlack', (0.05, 0.05, 0.05), rough=0.55)
    cast = C.mat('FLCast', (0.12, 0.12, 0.12), rough=0.7, metal=0.3)
    grey = C.mat('FLMast', (0.22, 0.23, 0.24), rough=0.5, metal=0.6)
    steel = C.mat('FLSteel', (0.55, 0.56, 0.57), rough=0.35, metal=0.9)
    tyre = C.mat('FLTyre', (0.03, 0.03, 0.03), rough=0.9)
    rim = C.mat('FLRim', (0.70, 0.12, 0.10), rough=0.5, metal=0.3)
    seat = C.mat('FLSeat', (0.08, 0.08, 0.09), rough=0.8)
    wood = C.mat('FLPallet', (0.62, 0.47, 0.30), rough=0.9)
    carton = C.mat('FLCarton', (0.66, 0.50, 0.33), rough=0.85)
    tape = C.mat('FLTape', (0.82, 0.68, 0.44), rough=0.6)
    wrap = C.mat('FLWrap', (0.86, 0.88, 0.90), rough=0.15)
    label = C.mat('FLLabel', (0.95, 0.95, 0.95), rough=0.6)
    amber = C.mat('FLAmberLens', (1.0, 0.55, 0.05), rough=0.3, glow=2.0)
    red = C.mat('FLTailRed', (0.85, 0.05, 0.04), rough=0.3, glow=1.5)
    p = []
    # chassis: the frame between the axles, the engine cover over the rear half, the operator's step
    p += [C.box(2.0, 1.08, 0.45, (-0.75, 0, 0.55), yellow, bevel=0.04),
          C.box(1.15, 1.05, 0.30, (-1.15, 0, 0.92), yellow, bevel=0.06),          # engine cover (the seat on it)
          C.box(0.55, 1.0, 0.08, (-0.15, 0, 0.36), black),                          # floor plate
          C.box(0.45, 1.12, 0.22, (0.20, 0, 0.45), yellow, bevel=0.03)]             # the front cowl by the mast
    # counterweight: a heavy black casting at the back, rounded, with a towing pin
    p += [C.box(0.50, 1.15, 0.80, (-1.78, 0, 0.62), cast, bevel=0.12),
          C.cyl(0.04, 0.18, (-2.06, 0, 0.55), AXIS_Y, steel, 10),
          C.box(0.04, 0.10, 0.06, (-2.03, 0.40, 0.95), red), C.box(0.04, 0.10, 0.06, (-2.03, -0.40, 0.95), red)]
    # wheels: drive (front, under the mast) and steer (rear, under the counterweight)
    for s in (-1, 1):
        p += [C.cyl(0.33, 0.24, (0.0, s * 0.47, 0.33), AXIS_Y, tyre, 28),
              C.cyl(0.18, 0.25, (0.0, s * 0.47, 0.33), AXIS_Y, rim, 20),
              C.cyl(0.25, 0.18, (-1.60, s * 0.42, 0.25), AXIS_Y, tyre, 24),
              C.cyl(0.13, 0.19, (-1.60, s * 0.42, 0.25), AXIS_Y, rim, 18),
              C.box(0.75, 0.10, 0.10, (0.0, s * 0.47, 0.70), yellow)]                # front mudguards
    # the operator's place: seat with backrest, steering column and wheel, hydraulic levers
    p += [C.box(0.45, 0.48, 0.10, (-1.05, 0, 1.13), seat, bevel=0.03),
          C.box(0.10, 0.48, 0.48, (-1.30, 0, 1.40), seat, bevel=0.03),
          C.cyl(0.03, 0.55, (-0.40, 0.0, 1.00), (0.0, math.radians(-25.0), 0), black, 10),
          C.cyl(0.17, 0.035, (-0.52, 0.0, 1.27), (0.0, math.radians(-25.0), 0), black, 24)]
    for k in range(3):
        p.append(C.cyl(0.012, 0.32, (-0.30, -0.25 - 0.06 * k, 1.05), (0, math.radians(-15), 0), black, 8))
    # overhead guard: four black posts and a slatted roof
    for x, s in ((0.15, 1), (0.15, -1), (-1.40, 1), (-1.40, -1)):
        p.append(C.box(0.07, 0.07, 1.25, (x, s * 0.50, 1.55), black))
    p += [C.box(1.62, 1.08, 0.06, (-0.62, 0, 2.17), black)]
    for k in range(5):
        p.append(C.box(1.60, 0.05, 0.05, (-0.62, -0.40 + 0.2 * k, 2.21), black))
    p += [C.box(0.06, 0.20, 0.12, (0.18, 0.40, 1.95), amber)]                       # work lamp
    # mast: two outer channels, two inner channels raised a little, crossheads, chains, the lift ram
    for s in (-1, 1):
        p += [C.box(0.10, 0.08, 2.15, (0.40, s * 0.36, 1.10), grey),
              C.box(0.08, 0.07, 1.45, (0.46, s * 0.28, 1.55), grey),
              C.box(0.015, 0.03, 1.35, (0.52, s * 0.20, 1.55), steel)]
    p += [C.box(0.10, 0.80, 0.10, (0.42, 0, 2.15), grey), C.box(0.10, 0.80, 0.08, (0.42, 0, 0.12), grey),
          C.cyl(0.05, 1.6, (0.36, 0, 0.95), (0, 0, 0), steel, 14)]
    # carriage and forks raised to FORK_Z: the backrest, two tines (1.15 m long, 12 cm wide)
    z = FORK_Z
    p += [C.box(0.08, 1.00, 0.42, (0.55, 0, z + 0.15), grey)]
    for x in range(5):
        p.append(C.box(0.04, 0.04, 0.70, (0.56, -0.40 + 0.2 * x, z + 0.55), grey))
    p += [C.box(0.04, 1.00, 0.04, (0.56, 0, z + 0.90), grey)]
    for s in (-1, 1):
        p += [C.box(0.05, 0.12, 0.50, (0.58, s * 0.30, z + 0.20), steel),
              C.box(1.15, 0.12, 0.05, (1.15, s * 0.30, z - 0.025), steel)]
    # the load: a pallet on the tines, six cartons in two layers, stretch-wrapped, a shipping label
    zp = z
    for y in (-0.45, 0.0, 0.45):
        p.append(C.box(1.20, 0.10, 0.10, (1.18, y, zp + 0.05), wood))
    for x in (0.62, 1.18, 1.74):
        p.append(C.box(0.10, 1.00, 0.04, (x, 0, zp + 0.12), wood))
    p.append(C.box(1.20, 1.00, 0.025, (1.18, 0, zp + 0.152), wood))
    zc = zp + 0.165
    for layer in range(2):
        for i in range(3):
            for j in range(2):
                p.append(C.box(0.39, 0.49, 0.44, (0.80 + 0.39 * i, -0.25 + 0.5 * j, zc + 0.23 + 0.46 * layer), carton,
                               bevel=0.01))
                p.append(C.box(0.40, 0.05, 0.005, (0.80 + 0.39 * i, -0.25 + 0.5 * j, zc + 0.452 + 0.46 * layer), tape))
    for s in (-1, 1):   # stretch wrap: pale bands round the stack
        for zz in (0.25, 0.70):
            p.append(C.box(1.21, 0.004, 0.12, (1.18, s * 0.50, zc + zz), wrap))
    for xx in (0.585, 1.775):
        for zz in (0.25, 0.70):
            p.append(C.box(0.004, 1.0, 0.12, (xx, 0, zc + zz), wrap))
    p.append(C.box(0.005, 0.20, 0.14, (1.795, 0.15, zc + 0.60), label))
    C.finish('ForkliftLoaded', p)


def beacon():
    amber = C.mat('FLBeacon', (1.0, 0.52, 0.02), rough=0.2, glow=40.0)
    black = C.mat('FLBeaconBase', (0.05, 0.05, 0.05), rough=0.5)
    C.finish('ForkliftBeacon', [C.cyl(0.07, 0.06, (0, 0, 0.03), (0, 0, 0), black, 16),
                                C.cyl(0.065, 0.12, (0, 0, 0.12), (0, 0, 0), amber, 16)])


def sign():
    """Built in CARLA's frame with make_trolley's helpers, as make_lorry.py's TruckSign (faces -x)."""
    import bmesh
    import make_prioright as PR
    import make_trolley as T
    T.OUT = C.OUT
    M = T.Mats()
    R = M.add('FSRed', (0.80, 0.07, 0.07), 0.35)
    W = M.add('FSWhite', (0.96, 0.96, 0.96), 0.35)
    K = M.add('FSBlack', (0.04, 0.04, 0.04), 0.4)
    G = M.add('FSGalv', (0.62, 0.63, 0.64), 0.45, 0.8)
    Bk = M.add('FSBack', (0.55, 0.56, 0.58), 0.5, 0.6)
    side, border, z0 = 1.0, 0.09, 1.4
    bm = bmesh.new()
    h = side * math.sqrt(3) / 2
    T.rod(bm, (0.04, 0, 0), (0.04, 0, z0 + h + 0.05), 0.03, G, 12, caps=True)
    PR.tri(bm, -0.004, 0.0, side, z0, R)
    inner = side - 2 * math.sqrt(3) * border
    PR.tri(bm, -0.006, -0.004, inner, z0 + border, W)
    PR.tri(bm, 0.0, 0.012, side, z0, Bk)
    # the forklift, side on, forks to the viewer's left (y < 0): body, mast, guard, forks with a load, wheels
    zc, x = z0 + border + inner * math.sqrt(3) / 6 - 0.06, -0.008
    T.box(bm, (x, 0.07, zc - 0.01), (0.003, 0.22, 0.10), K)            # body
    T.box(bm, (x, 0.15, zc + 0.02), (0.003, 0.08, 0.14), K)            # counterweight
    T.box(bm, (x, -0.06, zc + 0.08), (0.003, 0.025, 0.30), K)          # mast
    T.box(bm, (x, 0.04, zc + 0.16), (0.003, 0.18, 0.02), K)            # guard roof
    T.box(bm, (x, 0.12, zc + 0.10), (0.003, 0.015, 0.12), K)           # guard post
    T.box(bm, (x, -0.14, zc + 0.04), (0.003, 0.14, 0.018), K)          # forks (raised)
    T.box(bm, (x, -0.14, zc + 0.10), (0.003, 0.12, 0.10), K)           # load
    for y in (-0.03, 0.14):
        T.box(bm, (x, y, zc - 0.08), (0.004, 0.06, 0.06), K)           # wheels
    T.box(bm, (-0.003, 0.0, z0 - 0.2), (0.006, 0.96, 0.24), K)
    T.box(bm, (-0.0065, 0.0, z0 - 0.2), (0.001, 0.92, 0.20), W)
    txt = T.word('FORKLIFTS CROSSING', 0.84, (-0.009, 0.0, z0 - 0.2), M.mats['FSBlack'])
    T.export(T.finish(bm, M, 'ForkliftSign', extra=(txt,)), 'ForkliftSign')


def main():
    for name, make in (('ForkliftLoaded', forklift), ('ForkliftBeacon', beacon), ('ForkliftSign', sign)):
        if C.ONLY and name not in C.ONLY:
            continue
        C.reset()
        C._MATS.clear()
        make()


if __name__ == '__main__':
    main()
