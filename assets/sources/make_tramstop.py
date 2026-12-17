"""
Blender (headless): a street tram stop's sign, as Germany's and Austria's Z224 "Haltestelle": a round yellow disc,
0.45 m across, a green ring and a green H, on a galvanised post 2.9 m tall, with a white plate under it reading TRAM
and a timetable case on the post (pack CBTramStop, no collision; scenarios/families/tramstop.py). One FBX, metres,
origin at the post's foot, the faces towards -x (the traffic it faces). License-free, from primitives (helpers from
make_trolley.py).

    blender -b --python assets/sources/make_tramstop.py -- <out dir>
"""
import os
import sys

import bmesh
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_trolley as T  # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
DISC_Z, DISC_R, RING = 2.55, 0.225, 0.035
PLATE_Z, PLATE_W, PLATE_H = 2.05, 0.50, 0.20


def make_sign():
    M = T.Mats()
    Y = M.add('TSYellow', (0.98, 0.80, 0.05), 0.35)
    G = M.add('TSGreen', (0.02, 0.45, 0.22), 0.35)
    W = M.add('TSWhite', (0.96, 0.96, 0.96), 0.35)
    K = M.add('TSBlack', (0.05, 0.05, 0.05), 0.45)
    Gv = M.add('TSGalv', (0.62, 0.63, 0.64), 0.45, 0.8)
    Bk = M.add('TSBack', (0.55, 0.56, 0.58), 0.5, 0.6)
    Gl = M.add('TSGlass', (0.85, 0.88, 0.90), 0.15, 0.2)
    bm = bmesh.new()
    T.rod(bm, (0.05, 0, 0), (0.05, 0, DISC_Z + DISC_R + 0.08), 0.035, Gv, 12, caps=True)
    # the disc: the green ring (the full disc), the yellow inside it, a grey back
    T.rod(bm, (-0.004, 0, DISC_Z), (0.0, 0, DISC_Z), DISC_R, G, 40, caps=True)
    T.rod(bm, (-0.006, 0, DISC_Z), (-0.004, 0, DISC_Z), DISC_R - RING, Y, 40, caps=True)
    T.rod(bm, (0.0, 0, DISC_Z), (0.012, 0, DISC_Z), DISC_R, Bk, 40, caps=True)
    # the plate under it: white, a black rim
    T.box(bm, (-0.002, 0.0, PLATE_Z), (0.006, PLATE_W + 0.02, PLATE_H + 0.02), K)
    T.box(bm, (-0.0055, 0.0, PLATE_Z), (0.001, PLATE_W, PLATE_H), W)
    # the timetable case on the post, below
    T.box(bm, (0.0, 0.0, 1.45), (0.05, 0.42, 0.56), Gv)
    T.box(bm, (-0.026, 0.0, 1.45), (0.002, 0.36, 0.48), Gl)
    for k in range(5):   # printed lines behind the glass
        T.box(bm, (-0.0245, 0.0, 1.62 - 0.07 * k), (0.001, 0.28, 0.012), K)
    h = T.word('H', 0.20, (-0.0075, 0.0, DISC_Z), M.mats['TSGreen'])
    tram = T.word('TRAM', 0.40, (-0.008, 0.0, PLATE_Z), M.mats['TSBlack'])
    T.OUT = OUT
    T.export(T.finish(bm, M, 'TramStopSign', extra=(h, tram)), 'TramStopSign')


if __name__ == '__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True)
    make_sign()
