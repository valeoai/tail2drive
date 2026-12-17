"""
Blender (headless): a supermarket's loose shopping trolley and the car park it rolls out of, for Tail2Drive (pack
CBTrolley, built with no collision: the runtime's monitor reads the trolley's true box, scenarios/families/trolley.py).
One FBX each, metres. License-free: built here from primitives (CARLA's own shopping cart did not show on Town_C and
has no collision either, 15 Dec).

Modelled in CARLA's frame (x forward, y right, z up) and written to Blender's (x, -y, z): the FBX import flips Y back.

    Trolley         a European supermarket trolley (1.0 m long, 0.55 m wide, its handle 1.0 m up): a zinc wire basket
                    (a grid of 6 mm wires, 9 mm rims) narrowing to the front, a swing gate at the back with a red child
                    seat, a red handle with its coin lock, a wire tray low down, four grey castors (the front ones
                    swivelled). Its nose is +x; origin on the ground under its centre.
    TrolleyNest3    three trolleys nested in a row (0.26 m apart), as they stand in a bay (origin under the first)
    TrolleyBay      a trolley shelter: a galvanised frame, a curved clear-grey roof, side rails, a red TROLLEYS plate
                    (3.4 m long, 1.4 m wide, 2.3 m high; origin on the ground at its centre, its open end towards -x)
    CarParkRamp     a supermarket car park's exit ramp down to the street: 14 m at 10 % (1.4 m) between open railings on
                    low concrete upstands, a level deck behind it (10 m deep, 13 m wide, parking bays marked), the whole built
                    down to the ground (a podium car park); asphalt, a white EXIT arrow and SLOW on the ramp, a drain at
                    its foot. Its foot is at the origin (its centre line along +x, rising away from the street: spawned
                    at the road's yaw + 90 deg on the road's right).
    ParkingSign     a blue P sign on a post (origin at the post's foot, facing -x)
    MarketTotem     the supermarket's totem sign: a 3.6 m pylon, a green panel with MARKET in white and a red stripe
                    (origin at its foot, facing -x)

    blender -b --python assets/sources/make_trolley.py -- <out dir> [name ...]     (default: all)

Writes <out dir>/Dynamic/<Name>.fbx.
"""
import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

OUT = sys.argv[sys.argv.index('--') + 1] if '--' in sys.argv else '/tmp/trolley'
ONLY = sys.argv[sys.argv.index('--') + 2:] if '--' in sys.argv else []

RAMP_L, RAMP_H, RAMP_W = 14.0, 1.4, 6.5        # the ramp: run, rise, width between its parapets
DECK_D, DECK_W = 10.0, 13.0                    # the deck behind it
PARAPET = 1.0                                  # the railings' height over the ramp's surface
UPSTAND = 0.25                                 # the concrete upstand under them


def B(p):
    return (p[0], -p[1], p[2])


def linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


class Mats(object):
    def __init__(self):
        self.names, self.mats = [], {}

    def add(self, name, rgb, rough=0.6, metal=0.0):
        lin = tuple(linear(c) for c in rgb)
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes['Principled BSDF']
        b.inputs['Base Color'].default_value = (*lin, 1.0)
        b.inputs['Roughness'].default_value = rough
        b.inputs['Metallic'].default_value = metal
        m.diffuse_color = (*lin, 1.0)
        self.mats[name] = m
        self.names.append(name)
        return len(self.names) - 1

    def idx(self, name):
        return self.names.index(name)


def finish(bm, M, name, extra=()):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    for n in M.names:
        me.materials.append(M.mats[n])
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    if extra:   # text objects (converted to meshes, their materials already from M): joined in
        bpy.ops.object.select_all(action='DESELECT')
        for x in (o,) + tuple(extra):
            x.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.join()
        o = bpy.context.object
        o.name = name
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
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
    me = o.data
    print('BUILT {} {:.2f} x {:.2f} x {:.2f} m, {} tris -> {}'.format(
        name, o.dimensions.x, o.dimensions.y, o.dimensions.z, sum(len(p.vertices) - 2 for p in me.polygons), p))


# ---- bmesh primitives (CARLA coordinates)

def rod(bm, a, b, r, mat, n=6, r1=None, caps=False):
    a, b = Vector(a), Vector(b)
    d = b - a
    if d.length < 1e-6:
        return
    q = Vector((0, 0, 1)).rotation_difference(d.normalized())
    r1 = r if r1 is None else r1
    ra, rb = [], []
    for k in range(n):
        t = 2 * math.pi * k / n
        o = q @ Vector((math.cos(t), math.sin(t), 0.0))
        ra.append(bm.verts.new(B(a + o * r)))
        rb.append(bm.verts.new(B(b + o * r1)))
    for k in range(n):
        k2 = (k + 1) % n
        bm.faces.new((ra[k], ra[k2], rb[k2], rb[k])).material_index = mat
    if caps:
        bm.faces.new(list(reversed(ra))).material_index = mat
        bm.faces.new(rb).material_index = mat


def poly_rod(bm, pts, r, mat, n=6):
    for a, b in zip(pts, pts[1:]):
        rod(bm, a, b, r, mat, n)


def box(bm, c, size, mat, rot=None):
    """A box centred at c, size (x, y, z), turned by the 3x3 matrix rot about its centre."""
    c = Vector(c)
    hx, hy, hz = (s / 2 for s in size)
    corners = [Vector((sx * hx, sy * hy, sz * hz)) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    vs = [bm.verts.new(B(c + ((rot @ p) if rot is not None else p))) for p in corners]
    fs = []
    for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        face = bm.faces.new([vs[i] for i in f])
        face.material_index = mat
        fs.append(face)
    bmesh.ops.recalc_face_normals(bm, faces=fs)


def quad(bm, pts, mat):
    vs = [bm.verts.new(B(p)) for p in pts]
    bm.faces.new(vs).material_index = mat


def solid(bm, top, bottom, mat):
    """A prism between two loops of points (same count, same order): its sides, top and bottom."""
    t = [bm.verts.new(B(p)) for p in top]
    b = [bm.verts.new(B(p)) for p in bottom]
    n = len(t)
    fs = [bm.faces.new(t), bm.faces.new(list(reversed(b)))]
    for k in range(n):
        k2 = (k + 1) % n
        fs.append(bm.faces.new((b[k], b[k2], t[k2], t[k])))
    for f in fs:
        f.material_index = mat
    bmesh.ops.recalc_face_normals(bm, faces=fs)


def cylinder_y(bm, c, r, w, mat, n=14):
    """A wheel: a cylinder along y centred at c."""
    c = Vector(c)
    a = [bm.verts.new(B(c + Vector((r * math.cos(2 * math.pi * k / n), -w / 2, r * math.sin(2 * math.pi * k / n)))))
         for k in range(n)]
    b = [bm.verts.new(B(c + Vector((r * math.cos(2 * math.pi * k / n), w / 2, r * math.sin(2 * math.pi * k / n)))))
         for k in range(n)]
    for k in range(n):
        k2 = (k + 1) % n
        bm.faces.new((a[k], a[k2], b[k2], b[k])).material_index = mat
    bm.faces.new(a).material_index = mat
    bm.faces.new(list(reversed(b))).material_index = mat


def word(text, width, at, mat_obj, upright=True, length=None, facing_minus_x=True):
    """Block letters `width` m wide (upright: on a panel facing -x; else lying on the ground, read by someone coming
    along -x, `length` m long along x), at `at` (CARLA). Returns the mesh object."""
    bpy.ops.object.text_add(location=(0, 0, 0))
    t = bpy.context.object
    t.data.body = text
    t.data.align_x, t.data.align_y = 'CENTER', 'CENTER'
    t.data.extrude = 0.004 if upright else 0.002
    bpy.ops.object.convert(target='MESH')
    t = bpy.context.object
    w, h = t.dimensions.x or 1.0, t.dimensions.y or 1.0
    sy = (length / h) if (length and not upright) else width / w
    t.scale = (width / w, sy, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    if upright:   # standing, facing -x (CARLA), reading along +y (left to right for a viewer facing +x)
        t.rotation_euler = (math.pi / 2, 0, -math.pi / 2)
    else:         # lying, read by a driver coming along -x: its tops towards -x
        t.rotation_euler = (0, 0, math.pi / 2)
    bpy.ops.object.transform_apply(rotation=True)
    t.location = B(at)
    bpy.ops.object.transform_apply(location=True)
    t.data.materials.clear()
    t.data.materials.append(mat_obj)
    return t


# ---- the trolley

def trolley_mats(M):
    M.add('Zinc', (0.74, 0.75, 0.77), 0.32, 0.9)
    M.add('PlasticRed', (0.78, 0.09, 0.07), 0.45)
    M.add('PlasticDark', (0.08, 0.08, 0.09), 0.6)
    M.add('Rubber', (0.30, 0.31, 0.32), 0.8)
    M.add('Hub', (0.62, 0.63, 0.65), 0.4, 0.6)


def grid(bm, p00, p10, p01, p11, nu, nv, r, mat):
    """Wires over a quad (p00 at u=0,v=0; p10 at u=1; p01 at v=1): nu wires along v (at u steps), nv along u."""
    P = [Vector(p) for p in (p00, p10, p01, p11)]

    def at(u, v):
        return P[0] * (1 - u) * (1 - v) + P[1] * u * (1 - v) + P[2] * (1 - u) * v + P[3] * u * v
    for i in range(1, nu):
        u = i / nu
        rod(bm, at(u, 0.0), at(u, 1.0), r, mat, 5)
    for j in range(1, nv):
        v = j / nv
        rod(bm, at(0.0, v), at(1.0, v), r, mat, 5)


def build_trolley(bm, M, ox=0.0, rng=None, gate_open=0.0):
    """One trolley, its nose +x, shifted by ox along x."""
    rng = rng or random.Random(5)
    Z, R, D, RB, HB = (M.idx(n) for n in ('Zinc', 'PlasticRed', 'PlasticDark', 'Rubber', 'Hub'))
    o = Vector((ox, 0.0, 0.0))

    def P(x, y, z):
        return o + Vector((x, y, z))
    W, w = 0.6, 0.006       # wire radius (6 mm wires: thinner vanished at range on other props)
    rim = 0.0095
    # the basket's corners: rear top, rear bottom, front top, front bottom
    rt, rbm, ft, fb = (-0.44, 0.265, 0.90), (-0.38, 0.24, 0.50), (0.47, 0.22, 0.88), (0.38, 0.19, 0.53)
    for s in (1, -1):   # sides
        grid(bm, P(rbm[0], s * rbm[1], rbm[2]), P(fb[0], s * fb[1], fb[2]), P(rt[0], s * rt[1], rt[2]),
             P(ft[0], s * ft[1], ft[2]), 20, 6, w, Z)
    grid(bm, P(fb[0], fb[1], fb[2]), P(fb[0], -fb[1], fb[2]), P(ft[0], ft[1], ft[2]), P(ft[0], -ft[1], ft[2]), 9, 6, w, Z)
    grid(bm, P(rbm[0], rbm[1], rbm[2]), P(rbm[0], -rbm[1], rbm[2]), P(fb[0], fb[1], fb[2]), P(fb[0], -fb[1], fb[2]),
         10, 18, w, Z)   # the floor
    # the swing gate at the back (hinged at its top, swung in by gate_open rad)
    gb = (rt[0] + 0.02 + 0.38 * math.sin(gate_open), rt[2] - 0.38 * math.cos(gate_open))
    grid(bm, P(gb[0], rt[1] - 0.02, gb[1]), P(gb[0], -rt[1] + 0.02, gb[1]), P(rt[0], rt[1] - 0.02, rt[2] - 0.02),
         P(rt[0], -rt[1] + 0.02, rt[2] - 0.02), 11, 4, w, Z)
    # rims: the top all round, the bottom edges
    top = [P(rt[0], rt[1], rt[2]), P(ft[0], ft[1], ft[2]), P(ft[0], -ft[1], ft[2]), P(rt[0], -rt[1], rt[2])]
    poly_rod(bm, top + [top[0]], rim, Z, 8)
    bot = [P(rbm[0], rbm[1], rbm[2]), P(fb[0], fb[1], fb[2]), P(fb[0], -fb[1], fb[2]), P(rbm[0], -rbm[1], rbm[2])]
    poly_rod(bm, bot + [bot[0]], rim * 0.8, Z, 6)
    for s in (1, -1):
        rod(bm, P(fb[0], s * fb[1], fb[2]), P(ft[0], s * ft[1], ft[2]), rim * 0.8, Z, 6)
        # front corner bumpers (red plastic)
        box(bm, P(ft[0] + 0.01, s * (ft[1] - 0.01), ft[2] - 0.03), (0.05, 0.05, 0.08), R)
    # the child seat: a red plastic panel inside the back, its leg holes dark
    box(bm, P(rt[0] + 0.05, 0.0, rt[2] - 0.11), (0.02, 0.44, 0.17), R)
    for s in (1, -1):
        box(bm, P(rt[0] + 0.041, s * 0.09, rt[2] - 0.14), (0.004, 0.08, 0.06), D)
    # chassis: base frame, rear uprights to the handle, basket supports, the tray
    zb = 0.15
    base = [P(-0.42, 0.235, zb), P(0.42, 0.19, zb), P(0.42, -0.19, zb), P(-0.42, -0.235, zb)]
    poly_rod(bm, base + [base[0]], 0.011, Z, 8)
    for s in (1, -1):
        rod(bm, P(-0.42, s * 0.235, zb), P(-0.56, s * 0.25, 0.99), 0.012, Z, 8)   # rear uprights
        rod(bm, P(-0.05, s * 0.215, zb), P(0.06, s * 0.2, fb[2] - 0.005), 0.009, Z, 6)   # basket supports
        rod(bm, P(-0.5, s * 0.245, 0.62), P(rbm[0], s * rbm[1], rbm[2] + 0.06), 0.008, Z, 6)
    grid(bm, P(-0.36, 0.2, zb + 0.03), P(0.36, 0.17, zb + 0.03), P(-0.36, -0.2, zb + 0.03), P(0.36, -0.17, zb + 0.03),
         14, 6, w * 0.9, Z)
    # the handle: a red plastic bar, its end caps, the coin lock and its chain
    rod(bm, P(-0.565, 0.275, 1.0), P(-0.565, -0.275, 1.0), 0.019, R, 10, caps=True)
    box(bm, P(-0.565, -0.12, 0.985), (0.06, 0.08, 0.06), R)
    box(bm, P(-0.53, -0.12, 0.985), (0.01, 0.03, 0.012), D)
    rod(bm, P(-0.565, -0.16, 0.96), P(-0.57, -0.2, 0.86), 0.004, Z, 4)
    # castors: a fork, a grey wheel, a hub
    for x, y, swivel in ((-0.40, 0.22, 0.0), (-0.40, -0.22, 0.0), (0.40, 0.18, rng.uniform(-0.7, 0.7)),
                         (0.40, -0.18, rng.uniform(-0.7, 0.7))):
        c = P(x, y, 0.0)
        box(bm, c + Vector((0, 0, zb - 0.015)), (0.07, 0.06, 0.012), Z)
        rot = Matrix.Rotation(swivel, 3, 'Z')
        for s in (1, -1):
            a = c + rot @ Vector((0.0, s * 0.024, zb - 0.02))
            b = c + rot @ Vector((-0.035, s * 0.024, 0.06))
            rod(bm, a, b, 0.005, Z, 4)
        wc = c + rot @ Vector((-0.035, 0.0, 0.062))
        # the wheel's axis turned with the castor
        n = 14
        rr, ww = 0.062, 0.032
        a = [bm.verts.new(B(wc + rot @ Vector((rr * math.cos(2 * math.pi * k / n), -ww / 2, rr * math.sin(2 * math.pi * k / n)))))
             for k in range(n)]
        bb = [bm.verts.new(B(wc + rot @ Vector((rr * math.cos(2 * math.pi * k / n), ww / 2, rr * math.sin(2 * math.pi * k / n)))))
              for k in range(n)]
        for k in range(n):
            k2 = (k + 1) % n
            bm.faces.new((a[k], a[k2], bb[k2], bb[k])).material_index = RB
        bm.faces.new(a).material_index = HB
        bm.faces.new(list(reversed(bb))).material_index = HB


def make_trolley():
    M = Mats()
    trolley_mats(M)
    bm = bmesh.new()
    build_trolley(bm, M)
    export(finish(bm, M, 'Trolley'), 'Trolley')


def make_nest():
    M = Mats()
    trolley_mats(M)
    bm = bmesh.new()
    rng = random.Random(9)
    for k in range(3):   # nested: each one's nose under the one in front's swung-up gate
        build_trolley(bm, M, ox=-0.26 * k, rng=rng, gate_open=1.1 if k < 2 else 0.0)
    export(finish(bm, M, 'TrolleyNest3'), 'TrolleyNest3')


def make_bay():
    M = Mats()
    G = M.add('Galv', (0.66, 0.67, 0.68), 0.45, 0.8)
    C = M.add('RoofClear', (0.55, 0.62, 0.66), 0.15)
    R = M.add('PlateRed', (0.78, 0.09, 0.07), 0.45)
    Wt = M.add('White', (0.95, 0.95, 0.95), 0.4)
    bm = bmesh.new()
    L, Wd, H = 3.4, 1.4, 2.1
    for x in (-L / 2, 0.0, L / 2):
        for s in (1, -1):
            rod(bm, (x, s * Wd / 2, 0.0), (x, s * Wd / 2, H), 0.035, G, 8)
        # the roof's arch
        pts = [(x, Wd / 2 * math.cos(math.pi * k / 10), H + 0.25 * math.sin(math.pi * k / 10)) for k in range(11)]
        poly_rod(bm, pts, 0.025, G, 6)
    for s in (1, -1):
        for z in (0.45, 0.9):
            rod(bm, (-L / 2, s * Wd / 2, z), (L / 2, s * Wd / 2, z), 0.022, G, 6)   # side rails
        rod(bm, (-L / 2, s * Wd / 2, H), (L / 2, s * Wd / 2, H), 0.025, G, 6)
    rod(bm, (L / 2, Wd / 2, 0.9), (L / 2, -Wd / 2, 0.9), 0.022, G, 6)   # the closed end
    for k in range(10):   # the roof sheet
        a0, a1 = math.pi * k / 10, math.pi * (k + 1) / 10
        p = [(-L / 2 - 0.1, Wd / 2 * math.cos(a0), H + 0.26 * math.sin(a0)), (L / 2 + 0.1, Wd / 2 * math.cos(a0), H + 0.26 * math.sin(a0)),
             (L / 2 + 0.1, Wd / 2 * math.cos(a1), H + 0.26 * math.sin(a1)), (-L / 2 - 0.1, Wd / 2 * math.cos(a1), H + 0.26 * math.sin(a1))]
        quad(bm, p, C)
        quad(bm, list(reversed([(q[0], q[1], q[2] - 0.006) for q in p])), C)
    box(bm, (-L / 2 - 0.03, 0.0, H - 0.05), (0.02, 0.9, 0.22), R)   # the plate over the open end
    o = finish(bm, M, 'TrolleyBay')
    t = word('TROLLEYS', 0.75, (-L / 2 - 0.045, 0.0, H - 0.05), M.mats['White'])
    o = finish_join(o, [t])
    export(o, 'TrolleyBay')


def finish_join(o, extra):
    bpy.ops.object.select_all(action='DESELECT')
    for x in [o] + list(extra):
        x.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.join()
    o = bpy.context.object
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return o


# ---- the car park

def make_ramp():
    M = Mats()
    A = M.add('Asphalt', (0.21, 0.21, 0.22), 0.9)
    Cc = M.add('Concrete', (0.62, 0.61, 0.58), 0.85)
    Cd = M.add('ConcreteDark', (0.46, 0.45, 0.43), 0.9)
    Wt = M.add('Paint', (0.92, 0.92, 0.9), 0.6)
    Y = M.add('Yellow', (0.92, 0.75, 0.12), 0.6)
    G = M.add('Galv', (0.66, 0.67, 0.68), 0.45, 0.8)
    Dr = M.add('Grate', (0.12, 0.12, 0.13), 0.5, 0.6)
    bm = bmesh.new()
    hw = RAMP_W / 2
    zb = -0.4   # built down into the ground
    g = RAMP_H / RAMP_L
    # the ramp's slab: its surface from the street up to the deck
    solid(bm, [(0, -hw, 0.0), (RAMP_L, -hw, RAMP_H), (RAMP_L, hw, RAMP_H), (0, hw, 0.0)],
          [(0, -hw, zb), (RAMP_L, -hw, zb), (RAMP_L, hw, zb), (0, hw, zb)], A)
    # each side: a low concrete upstand (UPSTAND over the surface, down to the ground) under an open galvanised railing
    # (posts every 1.75 m, a top and a middle rail, PARAPET high): solid walls hid a rolling trolley from the street
    for s in (1, -1):
        y0, y1 = s * hw, s * (hw + 0.25)
        n = 8
        for k in range(n):
            x0, x1 = RAMP_L * k / n, RAMP_L * (k + 1) / n
            z0, z1 = RAMP_H * k / n + UPSTAND, RAMP_H * (k + 1) / n + UPSTAND
            solid(bm, [(x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0)],
                  [(x0, y0, zb), (x1, y0, zb), (x1, y1, zb), (x0, y1, zb)], Cc)
        yr = s * (hw + 0.125)
        for k in range(9):
            x = RAMP_L * k / 8
            zs = g * x + UPSTAND
            rod(bm, (x, yr, zs), (x, yr, g * x + PARAPET), 0.025, G, 6)
        for h in (0.55, PARAPET):
            rod(bm, (0.0, yr, h), (RAMP_L, yr, RAMP_H + h), 0.028, G, 6)
        # a yellow-painted kerb at the upstand's foot
        rod(bm, (0.0, s * (hw - 0.08), 0.06), (RAMP_L, s * (hw - 0.08), RAMP_H + 0.06), 0.06, Y, 4)
    # the deck: a level block behind the ramp, its edge walls (not across the ramp's top), a rail along them
    x0, x1, hd = RAMP_L, RAMP_L + DECK_D, DECK_W / 2
    solid(bm, [(x0, -hd, RAMP_H), (x1, -hd, RAMP_H), (x1, hd, RAMP_H), (x0, hd, RAMP_H)],
          [(x0, -hd, zb), (x1, -hd, zb), (x1, hd, zb), (x0, hd, zb)], A)
    for s in (1, -1):   # the deck's street-side wall, left and right of the ramp's top
        solid(bm, [(x0, s * (hw + 0.25), RAMP_H + 0.6), (x0 + 0.25, s * (hw + 0.25), RAMP_H + 0.6), (x0 + 0.25, s * hd, RAMP_H + 0.6), (x0, s * hd, RAMP_H + 0.6)],
              [(x0, s * (hw + 0.25), zb), (x0 + 0.25, s * (hw + 0.25), zb), (x0 + 0.25, s * hd, zb), (x0, s * hd, zb)], Cd)
        solid(bm, [(x0, s * hd, RAMP_H + 0.6), (x1, s * hd, RAMP_H + 0.6), (x1, s * (hd - 0.25), RAMP_H + 0.6), (x0, s * (hd - 0.25), RAMP_H + 0.6)],
              [(x0, s * hd, zb), (x1, s * hd, zb), (x1, s * (hd - 0.25), zb), (x0, s * (hd - 0.25), zb)], Cd)
        for k in range(7):   # rail posts and a top rail on the deck's front wall
            y = s * (hw + 0.4 + (hd - hw - 0.6) * k / 6)
            rod(bm, (x0 + 0.12, y, RAMP_H + 0.6), (x0 + 0.12, y, RAMP_H + 1.1), 0.025, G, 6)
        rod(bm, (x0 + 0.12, s * (hw + 0.4), RAMP_H + 1.1), (x0 + 0.12, s * (hd - 0.2), RAMP_H + 1.1), 0.03, G, 6)
    # parking bays on the deck: white lines across, each side of the aisle
    for s in (1, -1):
        for k in range(5):
            y = s * (1.6 + 2.5 * k)
            if abs(y) > hd - 0.3:
                continue
            quad(bm, [(x0 + 4.6, y - 0.06, RAMP_H + 0.005), (x1 - 0.3, y - 0.06, RAMP_H + 0.005),
                      (x1 - 0.3, y + 0.06, RAMP_H + 0.005), (x0 + 4.6, y + 0.06, RAMP_H + 0.005)][::1], Wt)
    # a drain across the ramp's foot, a white exit arrow down the ramp (towards -x), give-way dashes at the foot
    quad(bm, [(0.25, -hw, 0.024), (0.55, -hw, 0.054), (0.55, hw, 0.054), (0.25, hw, 0.024)], Dr)
    def on(x, y, dz=0.006):
        return (x, y, g * x + dz)
    quad(bm, [on(4.0, -0.12), on(8.0, -0.12), on(8.0, 0.12), on(4.0, 0.12)], Wt)
    tri = [bm.verts.new(B(q)) for q in (on(4.0, -0.45), on(4.0, 0.45), on(2.6, 0.0))]
    bm.faces.new(tri).material_index = Wt
    for k in range(8):
        y = -hw + 0.4 + k * (RAMP_W - 0.8) / 7
        quad(bm, [on(0.9, y - 0.25), on(1.2, y - 0.25), on(1.2, y + 0.25), on(0.9, y + 0.25)], Wt)
    o = finish(bm, M, 'CarParkRamp')
    # SLOW on the ramp, read by a driver coming down it (along -x), tilted with the slope
    t = word('SLOW', 2.2, (0.0, 0.0, 0.0), M.mats['Paint'], upright=False, length=1.4)
    bpy.ops.object.select_all(action='DESELECT')
    t.select_set(True)
    bpy.context.view_layer.objects.active = t
    t.rotation_euler = (0.0, -math.atan(g), 0.0)
    bpy.ops.object.transform_apply(rotation=True)
    t.location = B((10.0, 0.0, g * 10.0 + 0.01))
    bpy.ops.object.transform_apply(location=True)
    o = finish_join(o, [t])
    export(o, 'CarParkRamp')


def make_psign():
    M = Mats()
    G = M.add('Galv', (0.66, 0.67, 0.68), 0.45, 0.8)
    Bl = M.add('SignBlue', (0.05, 0.27, 0.62), 0.45)
    Wt = M.add('SignWhite', (0.95, 0.95, 0.95), 0.4)
    bm = bmesh.new()
    rod(bm, (0.03, 0, 0), (0.03, 0, 2.9), 0.035, G, 8)
    box(bm, (-0.01, 0, 2.5), (0.02, 0.7, 0.7), Bl)
    box(bm, (-0.012, 0, 2.5), (0.018, 0.66, 0.66), Wt)
    box(bm, (-0.016, 0, 2.5), (0.018, 0.62, 0.62), Bl)
    o = finish(bm, M, 'ParkingSign')
    t = word('P', 0.38, (-0.03, 0.0, 2.5), M.mats['SignWhite'])
    export(finish_join(o, [t]), 'ParkingSign')


def make_totem():
    M = Mats()
    Gr = M.add('BrandGreen', (0.05, 0.45, 0.22), 0.45)
    R = M.add('BrandRed', (0.80, 0.10, 0.08), 0.45)
    Wt = M.add('BrandWhite', (0.97, 0.97, 0.97), 0.4)
    Gy = M.add('PylonGrey', (0.30, 0.31, 0.33), 0.6)
    bm = bmesh.new()
    box(bm, (0.0, 0.0, 0.6), (0.4, 1.2, 1.2), Gy)
    box(bm, (0.0, 0.0, 2.4), (0.32, 1.5, 2.4), Gr)
    box(bm, (-0.17, 0.0, 1.55), (0.02, 1.5, 0.22), R)
    o = finish(bm, M, 'MarketTotem')
    t1 = word('MARKET', 1.25, (-0.175, 0.0, 2.9), M.mats['BrandWhite'])
    t2 = word('OPEN 8-21', 0.9, (-0.175, 0.0, 2.2), M.mats['BrandWhite'])
    export(finish_join(o, [t1, t2]), 'MarketTotem')


MAKERS = {'Trolley': make_trolley, 'TrolleyNest3': make_nest, 'TrolleyBay': make_bay, 'CarParkRamp': make_ramp,
          'ParkingSign': make_psign, 'MarketTotem': make_totem}


def main():
    for name, make in MAKERS.items():
        if ONLY and name not in ONLY:
            continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        make()


if __name__ == '__main__':
    main()
