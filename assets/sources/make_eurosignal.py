"""
Blender (headless): a European near-side traffic signal, for Tail2Drive (pack CBEuroSignal, with collision;
scenarios/families/bikebox.py). In Europe the signal for a lane stands at its stop line on the near side (right),
not across the junction as on CARLA's American-style masts. One FBX per lamp state, metres, pivot at the post's foot.
License-free: built here from primitives, with make_airfield.py's helpers (as make_firestation.py: it faces -Y, the
runtime turns it by SIGNAL_YAW 90 to face the traffic).

    EuroSignalRed / EuroSignalRedAmber / EuroSignalGreen / EuroSignalAmber / EuroSignalOff
                    a galvanised post (3.2 m), a three-lamp head (200 mm lenses red, amber, green, top to bottom) under
                    hoods, a black backplate with a white border (the UK's and many European cities' style), the head's
                    bottom 2.1 m up, a push-button box for pedestrians on the post. The named lamps lit (emissive), the
                    others dark.

    blender -b --python assets/sources/make_eurosignal.py -- <out dir> [name ...]     (default: all)
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_airfield as A   # noqa: E402  (its helpers; it reads the same argv)

ONLY = sys.argv[sys.argv.index('--') + 2:]
LAMP_R = 0.1
HEAD_Z0 = 2.1                       # the head's bottom
LAMPS = (('R', 0.75, (1.0, 0.08, 0.04), (0.28, 0.04, 0.03)),
         ('A', 0.50, (1.0, 0.55, 0.02), (0.30, 0.18, 0.02)),
         ('G', 0.25, (0.10, 1.0, 0.45), (0.03, 0.20, 0.10)))


def signal(lit, name):
    black = A.mat('HeadBlack', (0.03, 0.03, 0.03), rough=0.5)
    white = A.mat('BorderWhite', (0.93, 0.93, 0.92), rough=0.4)
    galv = A.mat('PostGalv', (0.60, 0.61, 0.62), rough=0.4, metal=0.6)
    grey = A.mat('ButtonGrey', (0.85, 0.82, 0.30), rough=0.5)
    p = [A.cyl(0.055, 3.2, (0, 0, 1.6), (0, 0, 0), galv, 16), A.cyl(0.07, 0.06, (0, 0, 3.23), (0, 0, 0), galv, 16)]
    # the head: a housing, the backplate behind it (white border around black)
    zc = HEAD_Z0 + 0.5
    p += [A.box(0.30, 0.22, 0.95, (0, -0.16, zc), black, bevel=0.02),
          A.box(0.62, 0.02, 1.20, (0, -0.04, zc), white),
          A.box(0.54, 0.025, 1.12, (0, -0.045, zc), black),
          A.box(0.12, 0.12, 0.10, (0, -0.07, zc + 0.3), galv), A.box(0.12, 0.12, 0.10, (0, -0.07, zc - 0.3), galv)]
    for key, dz, on_rgb, off_rgb in LAMPS:
        on = A.mat('Lamp%sOn' % key, on_rgb, rough=0.2, glow=16.0)
        off = A.mat('Lamp%sOff' % key, off_rgb, rough=0.3)
        z = HEAD_Z0 + 0.05 + dz + 0.06
        p += [A.cyl(LAMP_R, 0.03, (0, -0.28, z), (math.pi / 2, 0, 0), on if key in lit else off, 28),
              A.box(0.26, 0.16, 0.025, (0, -0.36, z + LAMP_R + 0.02), black, rot=(math.radians(-12), 0, 0))]
    # a pedestrian push-button box on the post, as at most junctions
    p.append(A.box(0.12, 0.08, 0.20, (0, -0.09, 1.1), grey))
    A.finish(name, p)


MAKERS = {'EuroSignalRed': 'R', 'EuroSignalRedAmber': 'RA', 'EuroSignalGreen': 'G', 'EuroSignalAmber': 'A',
          'EuroSignalOff': ''}


def main():
    for name, lit in MAKERS.items():
        if ONLY and name not in ONLY:
            continue
        A.reset()
        signal(lit, name)


if __name__ == '__main__':
    main()
