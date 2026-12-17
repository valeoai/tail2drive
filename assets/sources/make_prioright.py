"""
Blender (headless): France's warning sign AB1, "intersection où vous devez céder le passage à droite" (priority to
traffic from the right at the next junction): a white equilateral triangle, point up, 1.0 m a side, a red border,
a black St Andrew's cross (X) in the middle, on a galvanised post, its bottom edge 1.0 m up (pack CBPrioRight, no
collision; scenarios/families/prioright.py). One FBX, metres, origin at the post's foot, facing -x (the traffic it
warns). License-free, from primitives (helpers from make_trolley.py).

    blender -b --python assets/sources/make_prioright.py -- <out dir>
"""
import math
import os
import sys

import bmesh
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_trolley as T  # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]
SIDE, BORDER, BOTTOM = 1.0, 0.09, 1.0


def tri(bm, x0, x1, side, zb, mi):
    """A triangle point up, its base `side` wide at height zb, from x0 to x1 thick."""
    h = side * math.sqrt(3) / 2
    pts = [(-side / 2, zb), (side / 2, zb), (0.0, zb + h)]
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
    R = M.add('AB1Red', (0.80, 0.08, 0.08), 0.35)
    W = M.add('AB1White', (0.96, 0.96, 0.96), 0.35)
    K = M.add('AB1Black', (0.04, 0.04, 0.04), 0.4)
    G = M.add('AB1Galv', (0.62, 0.63, 0.64), 0.45, 0.8)
    Bk = M.add('AB1Back', (0.55, 0.56, 0.58), 0.5, 0.6)
    bm = bmesh.new()
    h = SIDE * math.sqrt(3) / 2
    T.rod(bm, (0.04, 0, 0), (0.04, 0, BOTTOM + h + 0.05), 0.03, G, 12, caps=True)
    tri(bm, -0.004, 0.0, SIDE, BOTTOM, R)                       # red, the border
    inner = SIDE - 2 * math.sqrt(3) * BORDER
    tri(bm, -0.006, -0.004, inner, BOTTOM + BORDER, W)          # white inside it
    tri(bm, 0.0, 0.012, SIDE, BOTTOM, Bk)                       # the plate's back
    # the X: two black bars crossing at the white triangle's centroid
    cz = BOTTOM + BORDER + inner * math.sqrt(3) / 6
    L, Wd = 0.34, 0.075
    for a in (45.0, -45.0):
        r = math.radians(a)
        rot = T.Matrix.Rotation(r, 3, 'X')
        T.box(bm, (-0.0075, 0.0, cz), (0.003, Wd, L), K, rot=rot)
    T.OUT = OUT
    T.export(T.finish(bm, M, 'PrioRightSign'), 'PrioRightSign')


if __name__ == '__main__':
    bpy.ops.wm.read_factory_settings(use_empty=True)
    make_sign()
