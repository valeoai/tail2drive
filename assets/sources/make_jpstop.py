"""
Blender (headless): Japan's stop sign and its road markings, for Tail2Drive (pack CBJpStop, built with no collision:
the sign stands on the pavement, the markings are flat; scenarios/families/jpstop.py). One FBX each, metres.
The lettering is the Noto Sans CJK JP Bold font's outlines (SIL Open Font License 1.1; Debian/Ubuntu package
fonts-noto-cjk), extruded as geometry: CARLA's prop import takes material colours, not textures.

Modelled in CARLA's frame (x forward, y right, z up) and written to Blender's (x, -y, z): the FBX import flips Y back.
Spawned at the road's yaw, the sign faces the traffic coming along the road (it faces -x) and the markings read for it.

    JpStopSign      Japan's regulatory stop sign (sign 330, 一時停止): a red equilateral triangle, point down, 120 cm a side (the large size),
                    a white border, 止まれ in white, its point 1.8 m up on a 60.5 mm galvanised post, the back of the
                    plate grey with its clamps (origin: the post's foot). The classic sign, without the English STOP that
                    signs made since 2017 add under the characters.
    JpTomare        止まれ painted on the lane, white: three characters each 1.4 m wide and 2.4 m long along the road,
                    止 nearest the stop line (read from the far end as the driver comes: tops towards +x). Origin on the
                    lane's centre line at the stop line's near edge; the characters lie before it (-x).
    JpStopLine      the stop line: a white bar 0.45 m along the road, 3.3 m across (origin at its centre)

    blender -b --python assets/sources/make_jpstop.py -- <out dir> [font file]

Writes <out dir>/Dynamic/<Name>.fbx.
"""
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['/tmp/jpstop']
OUT = ARGS[0]
FONT = ARGS[1] if len(ARGS) > 1 else '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'

SIDE = 1.20            # the triangle's side: the large size (1.5x the standard 80 cm), for wide roads
BORDER = 0.06          # its white border
POINT_Z = 1.80         # its lower point above the ground
CHAR_W, CHAR_L, CHAR_GAP = 1.4, 2.4, 0.5   # the painted characters
LINE_GAP = 1.0         # from the stop line's near edge to the first character


def B(p):
    return (p[0], -p[1], p[2])


def linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def mat(name, rgb, rough=0.5, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    lin = tuple(linear(c) for c in rgb)
    b.inputs['Base Color'].default_value = (*lin, 1.0)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    m.diffuse_color = (*lin, 1.0)
    return m


def mesh_obj(name, build, mats):
    bm = bmesh.new()
    build(bm)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def glyphs(text, width, height, extrude, R, at, m):
    """`text` in the CJK font, scaled to width x height (its own x, y), extruded, turned by R (3x3: the glyph's +x,
    +y, +z columns in CARLA's frame), moved to `at` (CARLA). A mesh object with material m."""
    font = bpy.data.fonts.load(FONT)
    bpy.ops.object.text_add(location=(0, 0, 0))
    t = bpy.context.object
    t.data.font = font
    t.data.body = text
    t.data.align_x, t.data.align_y = 'CENTER', 'CENTER'
    t.data.extrude = extrude
    bpy.ops.object.convert(target='MESH')
    t = bpy.context.object
    w, h = t.dimensions.x or 1.0, t.dimensions.y or 1.0
    me = t.data
    # centre the glyphs' box on the origin, scale, turn into CARLA's frame, then into Blender's (y flipped)
    vs = [v.co.copy() for v in me.vertices]
    cx = 0.5 * (min(v.x for v in vs) + max(v.x for v in vs))
    cy = 0.5 * (min(v.y for v in vs) + max(v.y for v in vs))
    flip = Matrix(((1, 0, 0), (0, -1, 0), (0, 0, 1)))
    for v in me.vertices:
        p = Vector(((v.co.x - cx) * width / w, (v.co.y - cy) * height / h, v.co.z))
        q = R @ p + Vector(at)
        v.co = flip @ q
    # (CARLA's frame is left-handed: R's mirror and the y flip cancel, the faces keep their winding)
    me.materials.clear()
    me.materials.append(m)
    return t


def join(objs, name):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    o = bpy.context.object
    o.name = name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return o


def export(o, name):
    d = os.path.join(OUT, 'Dynamic')
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + '.fbx')
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.export_scene.fbx(filepath=p, use_selection=True, apply_unit_scale=True, global_scale=1.0,
                             axis_forward='-Z', axis_up='Y', path_mode='COPY')
    print('BUILT {} {:.2f} x {:.2f} x {:.2f} m -> {}'.format(name, o.dimensions.x, o.dimensions.y, o.dimensions.z, p))


def tri_prism(bm, x0, x1, side, zc, mi):
    """An equilateral triangle point down, `side` wide at its top edge, its centroid at height zc, from x0 to x1 thick."""
    h = side * math.sqrt(3) / 2
    top_z, pt_z = zc + h / 3, zc - 2 * h / 3
    pts = [(-side / 2, top_z), (side / 2, top_z), (0.0, pt_z)]
    f = [bm.verts.new(B((x0, y, z))) for y, z in pts]
    b = [bm.verts.new(B((x1, y, z))) for y, z in pts]
    fs = [bm.faces.new(f), bm.faces.new(list(reversed(b)))]
    for k in range(3):
        k2 = (k + 1) % 3
        fs.append(bm.faces.new((f[k], f[k2], b[k2], b[k])))
    for x in fs:
        x.material_index = mi
    bmesh.ops.recalc_face_normals(bm, faces=fs)


def cyl(bm, a, b, r, mi, n=12):
    a, b = Vector(a), Vector(b)
    d = b - a
    q = Vector((0, 0, 1)).rotation_difference(d.normalized())
    ra = [bm.verts.new(B(a + q @ Vector((r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), 0)))) for k in range(n)]
    rb = [bm.verts.new(B(b + q @ Vector((r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), 0)))) for k in range(n)]
    fs = [bm.faces.new(ra), bm.faces.new(list(reversed(rb)))]
    for k in range(n):
        k2 = (k + 1) % n
        fs.append(bm.faces.new((ra[k], ra[k2], rb[k2], rb[k])))
    for x in fs:
        x.material_index = mi
    bmesh.ops.recalc_face_normals(bm, faces=fs)


def make_sign():
    red, white = mat('JpSignRed', (0.80, 0.07, 0.10), 0.35), mat('JpSignWhite', (0.96, 0.96, 0.96), 0.35)
    galv, back = mat('JpGalv', (0.68, 0.69, 0.70), 0.45, 0.8), mat('JpPlateBack', (0.55, 0.56, 0.58), 0.5, 0.6)
    h = SIDE * math.sqrt(3) / 2
    zc = POINT_Z + 2 * h / 3            # the triangle's centroid
    inner = SIDE - 2 * math.sqrt(3) * BORDER

    def build(bm):
        tri_prism(bm, -0.004, 0.0, SIDE, zc, 1)              # white face (the border)
        tri_prism(bm, -0.006, -0.004, inner, zc, 0)          # red inside it
        tri_prism(bm, 0.0, 0.012, SIDE, zc, 3)               # the grey back of the plate
        cyl(bm, (0.045, 0, 0.0), (0.045, 0, POINT_Z + h + 0.05), 0.03025, 2)   # the post, behind the plate
        for z in (zc - 0.12, zc + 0.12):                    # clamps
            cyl(bm, (0.012, -0.05, z), (0.012, 0.05, z), 0.012, 2, 8)
        cyl(bm, (0.045, 0, POINT_Z + h + 0.05), (0.045, 0, POINT_Z + h + 0.07), 0.034, 2)   # the post's cap
    o = mesh_obj('JpStopSign', build, [red, white, galv, back])
    # 止まれ: white, in the upper (wide) part of the red triangle, reading left to right for a driver facing +x
    # columns: the glyph's +x -> CARLA +y, +y -> +z, +z (its extrusion) -> -x
    R = Matrix(((0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    k = SIDE / 0.80   # the lettering scales with the sign
    t = glyphs('止まれ', 0.40 * k, 0.14 * k, 0.002, R, (-0.009, 0.0, zc + 0.088 * k), white)   # inside the red where it is wide
    export(join([o, t], 'JpStopSign'), 'JpStopSign')


def make_tomare():
    white = mat('JpPaint', (0.93, 0.93, 0.91), 0.6)
    objs = []
    # lying: the glyph's +x -> CARLA +y (the driver's right), +y (its top) -> +x (away from him), +z -> up
    R = Matrix(((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    for k, ch in enumerate('止まれ'):
        x = -LINE_GAP - CHAR_L / 2 - k * (CHAR_L + CHAR_GAP)
        objs.append(glyphs(ch, CHAR_W, CHAR_L, 0.002, R, (x, 0.0, 0.004), white))
    export(join(objs, 'JpTomare'), 'JpTomare')


def make_line():
    white = mat('JpLinePaint', (0.93, 0.93, 0.91), 0.6)

    def build(bm):
        pts = [(0.0, -1.65, 0.004), (0.45, -1.65, 0.004), (0.45, 1.65, 0.004), (0.0, 1.65, 0.004)]
        vs = [bm.verts.new(B(p)) for p in pts]
        f = bm.faces.new(vs)
        f.normal_update()
        if f.normal.z < 0:
            f.normal_flip()
    export(mesh_obj('JpStopLine', build, [white]), 'JpStopLine')


def main():
    for make in (make_sign, make_tomare, make_line):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        make()


if __name__ == '__main__':
    main()
