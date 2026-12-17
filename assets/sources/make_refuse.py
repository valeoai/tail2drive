"""
Blender (headless): a refuse lorry's body and wheelie bins, for Tail2Drive (pack CBRefuse, no collision;
scenarios/families/refuse.py). From make_convoy.py's helpers; metres, +X forward, Z up. License-free.

    RefuseBody      a refuse compactor body in municipal green with a white band and CITY WASTE SERVICES on both sides,
                    worn by CARLA's vehicle.carlacola.actors (attached to it, in its frame: the actor's origin on the
                    ground under its centre): it covers the truck's box (x -4.25..1.85, 2.95 m wide, up to 4.1 m), with
                    the rear hopper and tailgate behind it (to x -4.95), a bin lift, two rear steps with yellow grab
                    rails, red-and-yellow chevrons, rear lamps and four amber beacons (lit)
    WheelieBinGreen a two-wheeled 240 l wheelie bin (0.58 m wide, 0.73 m deep, 1.07 m tall), green with a dark lid;
    WheelieBinGrey  the same, grey with a blue lid; pivot at the wheels' axle on the ground (the back), body forward
                    along +X; the runtime tips it back about the axle when it is wheeled

    blender -b --python assets/sources/make_refuse.py -- <out dir> [name ...]     (default: all)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_convoy as C   # noqa: E402  (its helpers; it reads the same argv)

X0, X1 = 1.85, -4.25         # the body's front and back (over the truck's box)
Z0, Z1 = 1.15, 4.1
HW = 1.475


def body():
    green = C.mat('RefuseGreen', (0.10, 0.42, 0.17), rough=0.4)
    white = C.mat('RefuseWhite', (0.94, 0.95, 0.95), rough=0.45)
    steel = C.mat('RefuseSteel', (0.25, 0.26, 0.27), rough=0.5, metal=0.6)
    dark = C.mat('RefuseHopper', (0.05, 0.05, 0.05), rough=0.8)
    yellow = C.mat('RefuseYellow', (0.98, 0.78, 0.05), rough=0.4)
    red = C.mat('RefuseRed', (0.85, 0.05, 0.04), rough=0.4)
    lamp = C.mat('RefuseLamp', (0.95, 0.06, 0.04), rough=0.3, glow=4.0)
    amber = C.mat('RefuseBeacon', (1.0, 0.55, 0.02), rough=0.3, glow=10.0)
    L, xc, zc = X0 - X1, 0.5 * (X0 + X1), 0.5 * (Z0 + Z1)
    p = [C.box(L, 2 * HW, Z1 - Z0, (xc, 0, zc), green, bevel=0.12)]
    for s in (-1, 1):
        y = s * (HW + 0.006)
        p.append(C.box(L - 0.3, 0.01, 0.55, (xc, y, 2.0), white))                                   # the band
        p.append(C.word('CITY WASTE SERVICES', 4.6, (xc - 0.1, y + s * 0.006, 2.0), green, '+y' if s > 0 else '-y'))
        p.append(C.word('RECYCLE - REUSE', 3.0, (xc - 0.1, y + s * 0.006, 3.15), white, '+y' if s > 0 else '-y'))
        for x in (-1.0, -2.6):                                                                      # side ribs
            p.append(C.box(0.08, 0.03, Z1 - Z0 - 0.2, (x, s * (HW + 0.01), zc), green))
    # the tailgate and hopper behind the body
    tg0, tg1 = X1 + 0.02, -4.95
    p += [C.box(tg0 - tg1, 2.75, 2.6, (0.5 * (tg0 + tg1), 0, 1.0 + 1.3), C.mat('RefuseGate', (0.09, 0.36, 0.15), rough=0.45), bevel=0.15),
          C.box(0.04, 2.3, 0.85, (tg1 - 0.01, 0, 1.45), dark)]                                     # the hopper's mouth
    for k in range(8):                                                                              # chevrons
        y = -1.2 + k * 0.343
        p.append(C.box(0.02, 0.3, 0.3, (tg1 - 0.02, y, 2.15), red if k % 2 == 0 else yellow))
    # the bin lift: two arms and a comb bar
    for s in (-1, 1):
        p.append(C.box(0.1, 0.1, 0.7, (tg1 - 0.08, s * 0.55, 0.85), steel))
    p.append(C.box(0.12, 1.5, 0.1, (tg1 - 0.12, 0, 0.62), steel))
    # rear steps and grab rails
    for s in (-1, 1):
        p += [C.box(0.38, 0.6, 0.05, (tg1 - 0.2, s * 1.0, 0.45), steel),
              C.cyl(0.03, 1.7, (tg1 - 0.06, s * 1.3, 1.75), (0, 0, 0), yellow, 10),
              C.cyl(0.03, 1.7, (tg1 - 0.06, s * 0.72, 1.75), (0, 0, 0), yellow, 10),
              C.box(0.05, 0.3, 0.18, (tg1 - 0.03, s * 1.15, 0.95), lamp),
              C.cyl(0.09, 0.16, (tg1 + 0.15, s * 1.2, 3.68), (0, 0, 0), amber, 14),
              C.cyl(0.09, 0.16, (X0 - 0.2, s * 1.05, Z1 + 0.08), (0, 0, 0), amber, 14)]
    p.append(C.box(0.1, 2.5, 0.12, (tg1 - 0.05, 0, 0.3), steel))                                    # under-run bar
    C.finish('RefuseBody', p)


def bin_(name, body_rgb, lid_rgb):
    bm = C.mat(name + 'Body', body_rgb, rough=0.55)
    lm = C.mat(name + 'Lid', lid_rgb, rough=0.5)
    blk = C.mat('BinRubber', (0.03, 0.03, 0.03), rough=0.8)
    D, W, H = 0.73, 0.58, 1.07
    p = [C.box(D - 0.06, W - 0.04, H - 0.18, (0.06 + 0.5 * (D - 0.06), 0, 0.1 + 0.5 * (H - 0.18)), bm, bevel=0.03),
         C.box(D + 0.02, W + 0.02, 0.06, (0.03 + 0.5 * D, 0, H - 0.05), lm, bevel=0.01),                 # the lid
         C.cyl(0.02, W - 0.08, (0.02, 0, H - 0.14), C.AXIS_Y, bm, 10),                                   # the handle
         C.cyl(0.03, W - 0.1, (0.05, 0, 0.1), C.AXIS_Y, blk, 10)]                                        # the axle
    for s in (-1, 1):
        p.append(C.cyl(0.1, 0.05, (0.05, s * (0.5 * W - 0.02), 0.1), C.AXIS_Y, blk, 18))                # wheels
    C.finish(name, p)


def main():
    makers = [('RefuseBody', body), ('WheelieBinGreen', lambda: bin_('WheelieBinGreen', (0.12, 0.36, 0.14), (0.06, 0.08, 0.07))),
              ('WheelieBinGrey', lambda: bin_('WheelieBinGrey', (0.42, 0.44, 0.46), (0.08, 0.22, 0.6)))]
    for name, make in makers:
        if C.ONLY and name not in C.ONLY:
            continue
        C.reset()
        C._MATS.clear()
        make()


if __name__ == '__main__':
    main()
