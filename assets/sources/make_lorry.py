"""
Blender (headless): a box semi-trailer for an articulated lorry reversing into a loading bay (pack CBLorry, with
collision; scenarios/families/lorryreverse.py), built to CBConvoy's HaulTractor and HaulWheelDual (the same kingpin and
axles as StepDeckTrailer: the runtime reuses wideload's geometry). License-free, from make_convoy.py's helpers.

    BoxTrailer          a 13.6 m box semi-trailer: white walls with a blue band and FRESH FOODS DISTRIBUTION on both
                        sides, a ribbed roof, rear doors with locking bars, red-and-white chevrons and lamps at the back,
                        an under-run bar, side guards, landing legs; kingpin at the pivot (on the ground below it), axles
                        of duals at -13.2 and -14.4 m (wheels apart); the box from +1.2 to -15.0 m, 1.25 to 4.0 m up
    BoxTrailerReversing the same, its reversing lamps lit white and the rear amber beacons on (the runtime swaps it in
                        while the lorry backs up)

Since CBLorry 1.0.5 the pack's catalog names BoxTrailer static.prop.lorryboxtrailer and IndicatorLamp
static.prop.lorryindicatorlamp (CBRunaway and CBCues define boxtrailer and indicatorlamp; tools/check_pack_names.py).

    blender -b --python assets/sources/make_lorry.py -- <out dir> [name ...]     (default: all)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_convoy as C   # noqa: E402  (its helpers; it reads the same argv)

X0, X1 = 1.2, -15.0          # the box's front and back
Z0, Z1 = 1.25, 4.0           # its floor and roof
HW = 1.275                   # half its width (2.55 m)


def box_trailer(reversing=False):
    white = C.mat('BoxWhite', (0.93, 0.94, 0.95), rough=0.45)
    blue = C.mat('BoxBlue', (0.06, 0.25, 0.62), rough=0.4)
    steel = C.mat('TrailerSteel', (0.18, 0.19, 0.2), rough=0.5, metal=0.6)
    grey = C.mat('DoorGrey', (0.72, 0.73, 0.74), rough=0.5, metal=0.3)
    red = C.mat('TailRed', (0.95, 0.06, 0.04), rough=0.3, glow=4.0)
    chev_r = C.mat('ChevronRed', (0.85, 0.05, 0.05), rough=0.4)
    rev = C.mat('ReverseLamp', (1.0, 1.0, 0.95), rough=0.2, glow=10.0 if reversing else 0.0)
    amber = C.mat('BeaconAmber', (1.0, 0.55, 0.02), rough=0.3, glow=8.0 if reversing else 0.0)
    L, xc, zc = X0 - X1, 0.5 * (X0 + X1), 0.5 * (Z0 + Z1)
    p = [C.box(L, 2 * HW, Z1 - Z0, (xc, 0, zc), white, bevel=0.03),                       # the box
         C.box(13.0, 2 * HW - 0.4, 0.25, (-8.0, 0, 1.0), steel),                           # chassis rails
         C.cyl(0.06, 0.4, (0, 0, 1.06), (0, 0, 0), steel, 12)]                             # kingpin
    for k in range(int(L / 0.6)):                                                             # roof ribs
        p.append(C.box(0.06, 2 * HW + 0.02, 0.03, (X0 - 0.3 - 0.6 * k, 0, Z1 + 0.01), white))
    for s in (-1, 1):
        y = s * (HW + 0.006)
        p += [C.box(L - 0.4, 0.01, 0.55, (xc, y, 2.0), blue),                                # the band
              C.box(2.6, 0.06, 0.4, (-13.8, s * (HW - 0.05), 0.95), steel)]                  # mud guards
        for x in (-4.0, -7.0, -10.0):                                                         # side guards
            p.append(C.box(2.8, 0.04, 0.06, (x, s * (HW - 0.08), 0.75), steel))
        p.append(C.box(0.12, 0.12, 0.9, (-2.5, s * 0.9, 0.55), steel))                       # landing legs
        p.append(C.word('FRESH FOODS', 6.5, (-6.5, y + s * 0.006, 3.15), blue, '+y' if s > 0 else '-y'))
        p.append(C.word('DISTRIBUTION', 3.6, (-6.5, y + s * 0.006, 2.0), C.mat('BandWhite', (0.97, 0.97, 0.97), rough=0.4),
                        '+y' if s > 0 else '-y'))
    for a in (C.AXIS_Y,):
        for x in (-13.2, -14.4):
            p.append(C.cyl(0.05, 2 * HW + 0.1, (x, 0, 0.52), a, steel, 12))                  # axles
    # the back: doors, locking bars, chevrons, lamps, under-run bar
    p += [C.box(0.02, 2 * HW - 0.1, Z1 - Z0 - 0.1, (X1 - 0.01, 0, zc), grey),
          C.box(0.025, 0.02, Z1 - Z0 - 0.1, (X1 - 0.02, 0, zc), steel)]
    for y in (-0.75, -0.35, 0.35, 0.75):
        p.append(C.box(0.04, 0.04, Z1 - Z0 - 0.3, (X1 - 0.035, y, zc), steel))
    for k in range(6):
        y = -HW + 0.21 + k * 0.43
        p.append(C.box(0.02, 0.2, 0.2, (X1 - 0.04, y, Z0 + 0.12), chev_r if k % 2 == 0 else white))
    for s in (-1, 1):
        p += [C.box(0.05, 0.25, 0.12, (X1 - 0.04, s * (HW - 0.25), Z0 - 0.15), red),
              C.box(0.05, 0.12, 0.10, (X1 - 0.04, s * (HW - 0.55), Z0 - 0.15), rev),
              C.cyl(0.07, 0.12, (X1 + 0.1, s * (HW - 0.2), Z1 + 0.07), (0, 0, 0), amber, 12)]
    p.append(C.box(0.1, 2 * HW - 0.2, 0.14, (X1 + 0.1, 0, 0.55), steel))                       # under-run bar
    C.finish('BoxTrailerReversing' if reversing else 'BoxTrailer', p)


def main():
    for name, rev in (('BoxTrailer', False), ('BoxTrailerReversing', True)):
        if C.ONLY and name not in C.ONLY:
            continue
        C.reset()
        C._MATS.clear()   # (its cache held the reset scene's materials: the second prop failed to build)
        box_trailer(rev)


if __name__ == '__main__':
    main()


def truck_sign():
    """TruckSign: a warning sign for lorries turning in and out: a red-bordered white triangle (1.0 m a side, its bottom 1.4 m
    up) with a black lorry pictogram, a white plate TRUCKS TURNING under it, on a galvanised post; built in CARLA's frame
    with make_trolley's helpers, as make_prioright.py's AB1 (it faces -x: the runtime turns it to face the traffic)."""
    import math
    import bmesh
    import make_prioright as PR
    import make_trolley as T
    T.OUT = C.OUT
    M = T.Mats()
    R = M.add('TSRed', (0.80, 0.07, 0.07), 0.35)
    W = M.add('TSWhite', (0.96, 0.96, 0.96), 0.35)
    K = M.add('TSBlack', (0.04, 0.04, 0.04), 0.4)
    G = M.add('TSGalv', (0.62, 0.63, 0.64), 0.45, 0.8)
    Bk = M.add('TSBack', (0.55, 0.56, 0.58), 0.5, 0.6)
    side, border, z0 = 1.0, 0.09, 1.4
    bm = bmesh.new()
    h = side * math.sqrt(3) / 2
    T.rod(bm, (0.04, 0, 0), (0.04, 0, z0 + h + 0.05), 0.03, G, 12, caps=True)
    PR.tri(bm, -0.004, 0.0, side, z0, R)
    inner = side - 2 * math.sqrt(3) * border
    PR.tri(bm, -0.006, -0.004, inner, z0 + border, W)
    PR.tri(bm, 0.0, 0.012, side, z0, Bk)
    # the lorry, side on, facing the viewer's left: cab, box trailer, wheels
    zc, x = z0 + border + inner * math.sqrt(3) / 6 - 0.04, -0.008
    T.box(bm, (x, 0.06, zc + 0.04), (0.003, 0.34, 0.15), K)           # the box
    T.box(bm, (x, -0.17, zc + 0.0), (0.003, 0.1, 0.11), K)            # the cab
    for y in (-0.17, 0.0, 0.17):
        T.cylinder_y(bm, (x, y, zc - 0.07), 0.035, 0.004, K) if False else T.box(bm, (x, y, zc - 0.07), (0.004, 0.06, 0.06), K)
    # the plate
    T.box(bm, (-0.003, 0.0, z0 - 0.2), (0.006, 0.92, 0.24), K)
    T.box(bm, (-0.0065, 0.0, z0 - 0.2), (0.001, 0.88, 0.20), W)
    txt = T.word('TRUCKS TURNING', 0.8, (-0.009, 0.0, z0 - 0.2), M.mats['TSBlack'])
    T.export(T.finish(bm, M, 'TruckSign', extra=(txt,)), 'TruckSign')


if __name__ == '__main__' and (not C.ONLY or 'TruckSign' in C.ONLY):
    C.reset()
    C._MATS.clear()
    truck_sign()


def indicator_lamp():
    """IndicatorLamp: an amber turn-signal lamp, lit. The runtime sets it at the lorry's corners and side, and blinks it by
    hiding it under the road every other half-period. Pivot at its centre."""
    # (1.0.4: 0.45 x 0.10 x 0.26 m, glow 150; at 0.30 m, glow 30, it read as a dull orange speck in daylight)
    lit = C.mat('IndicatorAmber', (1.0, 0.45, 0.0), rough=0.2, glow=150.0)
    C.finish('IndicatorLamp', [C.box(0.45, 0.10, 0.26, (0, 0, 0), lit, bevel=0.02)])


if __name__ == '__main__' and (not C.ONLY or 'IndicatorLamp' in C.ONLY):
    C.reset()
    C._MATS.clear()
    indicator_lamp()
