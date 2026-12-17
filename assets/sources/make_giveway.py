"""
Blender (headless): the Vienna Convention's give-way sign B1 (an inverted white triangle with a red border, 0.9 m a
side, its lower point 1.6 m up) on a galvanised post, for a junction whose traffic lights only flash amber (pack
CBGiveWay, no collision; scenarios/families/flashamber.py): with the lights out of service the signs rule, and this
one tells the ego to give way to the crossing road. One FBX, metres, origin at the post's foot, facing -x (the traffic
it addresses), as make_prioright.py's AB1. License-free, from primitives (helpers from make_trolley.py).

    blender -b --python assets/sources/make_giveway.py -- <out dir>
"""
import math
import os
import sys

import bmesh
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_trolley as T  # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
SIDE, BORDER, BOTTOM = 0.9, 0.1, 1.6


def tri_down(bm, x0, x1, side, zb, mi):
    """A triangle point down, its point at height zb, its top edge `side` wide, from x0 to x1 thick."""
    h = side * math.sqrt(3) / 2
    pts = [(-side / 2, zb + h), (side / 2, zb + h), (0.0, zb)]
    f = [bm.verts.new(T.B((x0, y, z))) for y, z in pts]
    b = [bm.verts.new(T.B((x1, y, z))) for y, z in pts]
    fs = [bm.faces.new(f), bm.faces.new(list(reversed(b)))]
    for k in range(3):
        fs.append(bm.faces.new((f[k], f[(k + 1) % 3], b[(k + 1) % 3], b[k])))
    for x in fs:
        x.material_index = mi
    bmesh.ops.recalc_face_normals(bm, faces=fs)


def make_sign():
    M = T.Mats()
    R = M.add('B1Red', (0.80, 0.08, 0.08), 0.35)
    W = M.add('B1White', (0.96, 0.96, 0.96), 0.35)
    G = M.add('B1Galv', (0.62, 0.63, 0.64), 0.45, 0.8)
    Bk = M.add('B1Back', (0.55, 0.56, 0.58), 0.5, 0.6)
    bm = bmesh.new()
    h = SIDE * math.sqrt(3) / 2
    T.rod(bm, (0.04, 0, 0), (0.04, 0, BOTTOM + h + 0.05), 0.035, G, 12, caps=True)
    tri_down(bm, -0.004, 0.0, SIDE, BOTTOM, R)                              # red, the border
    inner = SIDE - 2 * math.sqrt(3) * BORDER
    tri_down(bm, -0.006, -0.004, inner, BOTTOM + 2 * BORDER, W)             # white inside it
    tri_down(bm, 0.0, 0.012, SIDE, BOTTOM, Bk)                              # the plate's back
    T.OUT = OUT
    T.export(T.finish(bm, M, 'GiveWaySign'), 'GiveWaySign')


if __name__ == '__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True)
    make_sign()
