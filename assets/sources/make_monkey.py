"""
Blender (headless): a spider monkey hanging head-down by its very long prehensile tail from a tree's limb over the road,
for Tail2Drive (pack CBHangMonkey, built with no collision, as CBHangSignal: assets/sources/make_hangsignal.py).
One FBX each, metres. License-free: built here from primitives and procedural geometry (no textures: CARLA's prop
import takes material colours, so the realism is in the shapes and the fur, as thousands of tapered tufts).

Modelled in CARLA's frame (x forward, y right, z up) and written to Blender's (x, -y, z): the FBX import flips Y back.
Spawned at the road's yaw, the monkey faces the traffic coming along the road (it faces -x).

    HangMonkey      a black-handed spider monkey (Ateles geoffroyi; head and body 0.5 m): golden-brown, a darker back,
                    a pale buff belly, a near-black crown, forearms, shins, hands and feet, a bare dark face with a pale
                    mask round the eyes and muzzle. It hangs head-down by its tail: the tail grips the limb in 1.6 turns
                    and hangs 3.6 m (4.7 m in all, about five times a real one's length) to its rump, the head at a
                    car's windscreen (its centre 1.22 m above the road), one arm reaching towards the oncoming car, the
                    other hanging, a foot gripping its own tail. Origin: the pivot, on the limb's axis where the tail
                    grips it, PIVOT_Z above the road; the limb runs along y there, BRANCH_R thick.
    HangTree        a broad-leaved roadside tree (8.5 m) whose main limb reaches across the road: its axis passes the
                    monkey's pivot at HANG (from the trunk's base: left of it, PIVOT_Z up), level and along -y there,
                    BRANCH_R thick. Leaves in clumps on the limbs' ends, none in the 0.8 m round the monkey's line.
                    Origin: the trunk's base.

    blender -b --python assets/sources/make_monkey.py -- <out dir> [name ...]     (default: all)

Writes <out dir>/Dynamic/<Name>.fbx.
"""
import math
import os
import random
import sys

import bmesh
import bpy
import mathutils
from mathutils import Vector

OUT = sys.argv[sys.argv.index('--') + 1] if '--' in sys.argv else '/tmp/monkey'
ONLY = sys.argv[sys.argv.index('--') + 2:] if '--' in sys.argv else []

PIVOT_Z = 5.6          # the limb's axis at the pivot, above the road
BRANCH_R = 0.085       # the limb's radius there
HANG = (0.0, -3.3, PIVOT_Z)   # the pivot from the tree's trunk base (CARLA frame)
HEAD_Z = 1.22 - PIVOT_Z       # the monkey's head centre (above the road: 1.22 m)
RUMP_Z = 1.86 - PIVOT_Z       # its rump, where the tail leaves the body


def B(p):
    """CARLA (x, y, z) -> Blender."""
    return (p[0], -p[1], p[2])


def linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


class Mats(object):
    """Materials by name, in the order they are first used (the mesh's slots)."""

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

    def idx(self, name):
        return self.names.index(name)


NORMALS = {}   # bmesh vert -> the normal it is shaded with (fur: the skin's; leaves: tilted up), CARLA frame


def finish(bm, M, name):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.verts.index_update()
    custom = {v.index: n for v, n in NORMALS.items()}
    NORMALS.clear()
    bm.to_mesh(me)
    bm.free()
    if custom:
        # fur shaded as the skin under it and leaves as the crown's surface (the usual trick for strands and cards):
        # strands' own normals glinted grey in CARLA's light (15 Dec)
        me.use_auto_smooth = True
        me.auto_smooth_angle = math.pi
        me.calc_normals_split()
        nv = [tuple(v.normal) for v in me.vertices]
        for i, n in custom.items():
            nv[i] = B(n)
        me.normals_split_custom_set_from_vertices(nv)
    for n in M.names:
        me.materials.append(M.mats[n])
    for p in me.polygons:
        p.use_smooth = True
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def export(o, name):
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    d = os.path.join(OUT, 'Dynamic')
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + '.fbx')
    bpy.ops.export_scene.fbx(filepath=p, use_selection=True, apply_unit_scale=True, global_scale=1.0,
                             axis_forward='-Z', axis_up='Y', path_mode='COPY')
    me = o.data
    print('BUILT {} {:.2f} x {:.2f} x {:.2f} m, {} verts, {} tris -> {}'.format(
        name, o.dimensions.x, o.dimensions.y, o.dimensions.z, len(me.vertices),
        sum(len(p.vertices) - 2 for p in me.polygons), p))


# ---- geometry helpers (CARLA coordinates throughout; B() at the vertex)

def V(p):
    return Vector(p)


def catmull(pts, sub=24):
    """A Catmull-Rom curve through pts (ends extended), densely sampled."""
    P = [V(p) for p in pts]
    P = [2 * P[0] - P[1]] + P + [2 * P[-1] - P[-2]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(sub):
            t = k / sub
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t * t * t))
    out.append(P[-2])
    return out


def resample(pts, step):
    """Points every `step` along a polyline (the last one kept)."""
    acc = [0.0]
    for a, b in zip(pts, pts[1:]):
        acc.append(acc[-1] + (b - a).length)
    L = acc[-1]
    n = max(2, int(round(L / step)) + 1)
    out, j = [], 0
    for k in range(n):
        s = L * k / (n - 1)
        while j < len(acc) - 2 and acc[j + 1] < s:
            j += 1
        w = (s - acc[j]) / max(acc[j + 1] - acc[j], 1e-9)
        out.append(pts[j].lerp(pts[j + 1], w))
    return out, L


class Tube(object):
    """A swept tube along a smooth curve through `pts`: cross-sections ellipses (ra along the frame's N, rb along its
    binormal) from radius(u) at u = arc length fraction, optionally modulated by bump(u, theta, s) (a multiplier),
    frames by parallel transport from `up` (N starts as `up` made normal to the curve)."""

    def __init__(self, pts, radius, step=0.01, n=12, up=(0, 0, 1), bump=None, dense=False):
        raw = pts if dense else catmull(pts)
        self.c, self.L = resample([V(p) for p in raw], step)
        self.n, self.radius, self.bump = n, radius, bump
        T = []
        for i in range(len(self.c)):
            a, b = self.c[max(0, i - 1)], self.c[min(len(self.c) - 1, i + 1)]
            T.append((b - a).normalized())
        up = V(up)
        N0 = up - up.dot(T[0]) * T[0]
        if N0.length < 1e-6:
            N0 = V((1, 0, 0)) - T[0].x * T[0]
        N = [N0.normalized()]
        for i in range(1, len(T)):
            r = T[i - 1].rotation_difference(T[i])
            N.append((r @ N[-1]).normalized())
        self.T, self.N = T, N
        self.Bv = [t.cross(nv) for t, nv in zip(T, N)]

    def u(self, i):
        return i / (len(self.c) - 1)

    def surf(self, i, th):
        """Point and outward normal at ring i, angle th."""
        u = self.u(i)
        ra, rb = self.radius(u)
        m = self.bump(u, th, u * self.L) if self.bump else 1.0
        c, s = math.cos(th), math.sin(th)
        p = self.c[i] + (ra * c * self.N[i] + rb * s * self.Bv[i]) * m
        nrm = (rb * c * self.N[i] + ra * s * self.Bv[i]).normalized()
        return p, nrm

    def build(self, bm, mat, caps=True, mat_fn=None):
        rings = []
        for i in range(len(self.c)):
            rings.append([bm.verts.new(B(self.surf(i, 2 * math.pi * k / self.n)[0])) for k in range(self.n)])
        for i in range(len(rings) - 1):
            for k in range(self.n):
                k2 = (k + 1) % self.n
                f = bm.faces.new((rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]))
                f.material_index = mat_fn(self.u(i), 2 * math.pi * (k + 0.5) / self.n) if mat_fn else mat
        if caps:
            for i, sgn in ((0, -1), (len(rings) - 1, 1)):
                ctr = bm.verts.new(B(self.c[i] + sgn * 0.3 * min(self.radius(self.u(i))) * self.T[i]))
                for k in range(self.n):
                    k2 = (k + 1) % self.n
                    vs = (rings[i][k2], rings[i][k], ctr) if sgn < 0 else (rings[i][k], rings[i][k2], ctr)
                    bm.faces.new(vs).material_index = mat_fn(self.u(i), 0.0) if mat_fn else mat
        return rings

    def samples(self, density, rng, u0=0.0, u1=1.0):
        """Random surface points (i, th) about `density` per m2, between u0 and u1: (point, normal, tangent, u, th)."""
        out = []
        for i in range(len(self.c) - 1):
            u = self.u(i)
            if u < u0 or u > u1:
                continue
            ra, rb = self.radius(u)
            per = 2 * math.pi * math.sqrt(0.5 * (ra * ra + rb * rb))
            seg = (self.c[i + 1] - self.c[i]).length
            want = density * per * seg
            k = int(want) + (1 if rng.random() < want - int(want) else 0)
            for _ in range(k):
                th = rng.uniform(0, 2 * math.pi)
                j = i + (1 if rng.random() < 0.5 else 0)
                p, nrm = self.surf(j, th)
                out.append((p, nrm, self.T[j], self.u(j), th))
        return out


def ellipsoid(bm, c, r, mat, rot=None, seg=16, ring=10, deform=None):
    """An ellipsoid at c with radii r (x, y, z), rotated by the matrix rot; deform(unit dir) -> scale multiplier."""
    verts = []
    for a in range(1, ring):
        phi = math.pi * a / ring
        row = []
        for b in range(seg):
            th = 2 * math.pi * b / seg
            d = V((math.sin(phi) * math.cos(th), math.sin(phi) * math.sin(th), math.cos(phi)))
            m = deform(d) if deform else 1.0
            p = V((d.x * r[0] * m, d.y * r[1] * m, d.z * r[2] * m))
            if rot is not None:
                p = rot @ p
            row.append(bm.verts.new(B(V(c) + p)))
        verts.append(row)
    top = bm.verts.new(B(V(c) + ((rot @ V((0, 0, r[2]))) if rot is not None else V((0, 0, r[2])))))
    bot = bm.verts.new(B(V(c) + ((rot @ V((0, 0, -r[2]))) if rot is not None else V((0, 0, -r[2])))))
    for b in range(seg):
        b2 = (b + 1) % seg
        bm.faces.new((top, verts[0][b2], verts[0][b])).material_index = mat
        bm.faces.new((bot, verts[-1][b], verts[-1][b2])).material_index = mat
        for a in range(len(verts) - 1):
            bm.faces.new((verts[a][b], verts[a][b2], verts[a + 1][b2], verts[a + 1][b])).material_index = mat


def tuft(bm, p, nrm, flow, L, w, mat, rng, lift=0.35, droop=0.5, sink=0.003):
    """A tuft of fur: a tapered three-sided strand in two segments, from p (on the surface, normal nrm) along `flow`
    (made tangent), lifted off the skin by `lift` rad, its outer half bent down (gravity) by `droop`."""
    t = flow - flow.dot(nrm) * nrm
    if t.length < 1e-6:
        t = nrm.orthogonal()
    t.normalize()
    lift += rng.uniform(-0.15, 0.15)
    d1 = (t * math.cos(lift) + nrm * math.sin(lift)).normalized()
    side = nrm.cross(t).normalized()
    d1 = (d1 + side * rng.uniform(-0.35, 0.35)).normalized()
    d2 = (d1 + V((0, 0, -droop)) + nrm * 0.1).normalized()
    base = p - nrm * sink
    mid = base + d1 * (0.5 * L)
    tip = mid + d2 * (0.5 * L)
    if droop <= 0.0:   # straight: three sides to a point
        a = d1.cross(nrm).normalized()
        b = d1.cross(a).normalized()
        ring0 = []
        for k in range(3):
            ang = 2 * math.pi * k / 3 + rng.uniform(0, 0.5)
            ring0.append(bm.verts.new(B(base + (a * math.cos(ang) + b * math.sin(ang)) * (0.5 * w))))
        tv = bm.verts.new(B(base + d1 * L))
        for k in range(3):
            bm.faces.new((ring0[k], ring0[(k + 1) % 3], tv)).material_index = mat
        for v in ring0 + [tv]:
            NORMALS[v] = nrm
        return
    a = d1.cross(nrm).normalized()
    b = d1.cross(a).normalized()
    ring0, ring1 = [], []
    for k in range(3):
        ang = 2 * math.pi * k / 3 + rng.uniform(0, 0.5)
        off = a * math.cos(ang) + b * math.sin(ang)
        ring0.append(bm.verts.new(B(base + off * (0.5 * w))))
        ring1.append(bm.verts.new(B(mid + off * (0.3 * w))))
    tv = bm.verts.new(B(tip))
    for k in range(3):
        k2 = (k + 1) % 3
        bm.faces.new((ring0[k], ring0[k2], ring1[k2], ring1[k])).material_index = mat
        bm.faces.new((ring1[k], ring1[k2], tv)).material_index = mat
    for v in ring0 + ring1 + [tv]:
        NORMALS[v] = nrm


# ---- the monkey

def monkey_mats():
    M = Mats()
    for name, rgb, rough in (('FurUnder', (0.42, 0.26, 0.12), 1.0),
                             ('FurGoldA', (0.86, 0.58, 0.28), 1.0), ('FurGoldB', (0.74, 0.47, 0.21), 1.0),
                             ('FurGoldC', (0.92, 0.70, 0.42), 1.0), ('FurRufous', (0.64, 0.36, 0.15), 1.0),
                             ('FurBuff', (0.93, 0.80, 0.58), 1.0), ('FurBrown', (0.46, 0.29, 0.14), 1.0),
                             ('FurDarkA', (0.15, 0.10, 0.07), 0.95), ('FurDarkB', (0.08, 0.06, 0.05), 0.95),
                             ('SkinBlack', (0.13, 0.10, 0.09), 0.55), ('SkinPale', (0.34, 0.25, 0.20), 0.5),
                             ('Lip', (0.16, 0.10, 0.09), 0.4), ('Eye', (0.26, 0.14, 0.05), 0.03),
                             ('Pupil', (0.01, 0.01, 0.01), 0.04), ('Nail', (0.30, 0.27, 0.24), 0.4)):
        M.add(name, rgb, rough)
    return M


def pick(rng, *names_weights):
    tot = sum(w for _, w in names_weights)
    x = rng.random() * tot
    for n, w in names_weights:
        x -= w
        if x <= 0:
            return n
    return names_weights[-1][0]


def limb(a, b, c, r0, r1, r2):
    """A two-segment limb through joints a, b, c (radii r0 at a, r1 at b, r2 at c), with a slight muscle bulge."""
    def radius(u):
        if u < 0.5:
            r = r0 + (r1 - r0) * (u / 0.5)
            r *= 1.0 + 0.12 * math.sin(math.pi * u / 0.5)
        else:
            r = r1 + (r2 - r1) * ((u - 0.5) / 0.5)
            r *= 1.0 + 0.10 * math.sin(math.pi * (u - 0.5) / 0.5)
        return (r, r * 0.92)
    return Tube([a, b, c], radius, step=0.008, n=12)


def hand(bm, M, wrist, d, palm_n, length, width, digits, rng, curl=(0.35, 0.55, 0.55), thumb=False):
    """A hand or foot: a flat palm from the wrist along d (palm facing palm_n), `digits` long curled fingers (spider
    monkeys: four hooked fingers, the thumb a stub; feet: a big toe set apart). Black skin, pale nails."""
    d = V(d).normalized()
    pn = V(palm_n)
    pn = (pn - pn.dot(d) * d).normalized()
    s = d.cross(pn).normalized()
    wr = V(wrist)
    end = wr + d * length
    palm = Tube([wr, wr + d * (0.5 * length), end],
                lambda u: (0.011 + 0.002 * math.sin(math.pi * u), (0.5 * width) * (0.75 + 0.25 * u)),
                step=0.006, n=10, up=pn)
    palm.build(bm, M.idx('SkinBlack'))
    fl = 1.0 * length
    for k in range(digits):
        off = (k - (digits - 1) / 2) / max(1, digits - 1) * width * 0.8
        base = end + s * off - d * 0.004
        L = fl * (0.85 + 0.15 * (1 - abs(off) / (0.5 * width + 1e-6)))
        pts, p, dirn = [base], base, d.copy()
        for j, cu in enumerate(curl):
            dirn = (dirn * math.cos(cu) - pn * math.sin(cu)).normalized()
            p = p + dirn * (L / len(curl))
            pts.append(p)
        f = Tube(pts, lambda u: (0.0068 - 0.002 * u, 0.0062 - 0.0018 * u), step=0.004, n=8, up=pn)
        f.build(bm, M.idx('SkinBlack'))
        ellipsoid(bm, pts[-1] + dirn * 0.002 + pn * 0.002, (0.005, 0.004, 0.0025), M.idx('Nail'),
                  rot=V((0, 0, 1)).rotation_difference(pn).to_matrix(), seg=8, ring=5)
    if thumb:   # the stub of a thumb, or a foot's big toe, set apart on the palm's side
        base = wr + d * (0.35 * length) - s * (0.5 * width)
        pts = [base, base - s * 0.008 + d * 0.012 - pn * 0.004, base - s * 0.006 + d * 0.026 - pn * 0.012]
        Tube(pts, lambda u: (0.0075 - 0.003 * u, 0.007 - 0.003 * u), step=0.004, n=8, up=pn).build(bm, M.idx('SkinBlack'))
    return palm


def head_shape(d):
    """The head's radius multiplier along unit direction d, upright head frame (x back, z up, the face towards -x)."""
    m = 1.0
    if d.x < 0:   # a flatter face
        m *= 1.0 - 0.16 * (-d.x) ** 2
    # muzzle: forward and down
    for c, a, wdt in (((-0.86, 0.0, -0.5), 0.30, 0.30),      # muzzle
                      ((-0.80, 0.0, 0.32), 0.07, 0.18),      # brow
                      ((-0.62, 0.55, -0.35), 0.08, 0.25), ((-0.62, -0.55, -0.35), 0.08, 0.25),   # cheeks
                      ((0.75, 0.0, 0.25), 0.07, 0.5)):       # the back of the skull
        cv = V(c).normalized()
        m += a * math.exp(-(1.0 - d.dot(cv)) / (wdt * wdt) * 2.0)
    for c in ((-0.80, 0.38, 0.06), (-0.80, -0.38, 0.06)):    # eye sockets
        cv = V(c).normalized()
        m -= 0.075 * math.exp(-(1.0 - d.dot(cv)) / 0.012)
    if d.z < -0.3:   # a narrower jaw
        m *= 1.0 - 0.12 * (-d.z - 0.3)
    return m


HEAD_R = (0.063, 0.056, 0.065)


def face_region(d):
    """'bare' (dark face skin), 'mask' (the pale skin round the eyes and on the muzzle) or 'fur', by direction d."""
    if d.x < -0.08 and d.z < 0.5 and abs(d.y) < 0.86:
        for c, w0, w1 in (((-0.80, 0.38, 0.06), 0.012, 0.045), ((-0.80, -0.38, 0.06), 0.012, 0.045),
                          ((-0.86, 0.0, -0.62), 0.0, 0.05)):
            if w0 < 1.0 - d.dot(V(c).normalized()) < w1:
                return 'mask'
        return 'bare'
    return 'fur'


def make_monkey():
    rng = random.Random(7)
    M = monkey_mats()
    bm = bmesh.new()
    fur_jobs = []   # (samples, rules)

    # head: upright frame turned upside down (crown down, face still towards -x), a little turned and tilted
    hc = V((-0.012, 0.0, HEAD_Z))
    R = (mathutils.Matrix.Rotation(math.radians(14), 3, 'Z') @ mathutils.Matrix.Rotation(math.radians(-12), 3, 'Y')
         @ mathutils.Matrix.Rotation(math.pi, 3, 'X'))
    seg, ring = 72, 44
    rows = []
    for a in range(ring + 1):
        phi = math.pi * a / ring
        row = []
        for b in range(seg):
            th = 2 * math.pi * b / seg
            d = V((math.sin(phi) * math.cos(th), math.sin(phi) * math.sin(th), math.cos(phi)))
            m = head_shape(d)
            p = V((d.x * HEAD_R[0] * m, d.y * HEAD_R[1] * m, d.z * HEAD_R[2] * m))
            row.append((bm.verts.new(B(hc + R @ p)), d))
            if a in (0, ring):
                break
        rows.append(row)
    head_faces = []
    for a in range(ring):
        for b in range(seg):
            b2 = (b + 1) % seg
            if a == 0:
                vs = (rows[0][0][0], rows[1][b2][0], rows[1][b][0])
                ds = rows[1][b][1]
            elif a == ring - 1:
                vs = (rows[a][b][0], rows[a][b2][0], rows[ring][0][0])
                ds = rows[a][b][1]
            else:
                vs = (rows[a][b][0], rows[a][b2][0], rows[a + 1][b2][0], rows[a + 1][b][0])
                ds = (rows[a][b][1] + rows[a + 1][b2][1]).normalized()
            f = bm.faces.new(vs)
            reg = face_region(ds)
            f.material_index = M.idx({'bare': 'SkinBlack', 'mask': 'SkinPale', 'fur': 'FurDarkA'}[reg])
            head_faces.append((f, ds, reg))
    # eyes, pupils, nostrils, mouth, ears (in the upright head frame, then turned)
    def at(dl, extra=0.0):
        d = V(dl).normalized()
        m = head_shape(d)
        return hc + R @ V((d.x * HEAD_R[0] * m, d.y * HEAD_R[1] * m, d.z * HEAD_R[2] * m)) + R @ (d * extra)
    for sy in (1, -1):
        e = at((-0.80, 0.38 * sy, 0.06), -0.0055)
        ellipsoid(bm, e, (0.0102, 0.0102, 0.0102), M.idx('Eye'), seg=20, ring=12)
        fwd = (R @ V((-0.80, 0.30 * sy, 0.06)).normalized())
        ellipsoid(bm, e + fwd * 0.0072, (0.0042, 0.0042, 0.0042), M.idx('Pupil'), seg=10, ring=6)
        # upper lid: a dark rim over the eye
        ellipsoid(bm, e + fwd * 0.0035 + R @ V((0, 0, 0.0072)), (0.0115, 0.0125, 0.0048), M.idx('SkinBlack'),
                  rot=R, seg=12, ring=6)
        ellipsoid(bm, e + fwd * 0.003 + R @ V((0, 0, -0.0085)), (0.0105, 0.012, 0.0032), M.idx('SkinBlack'),
                  rot=R, seg=12, ring=6)
        ellipsoid(bm, at((-0.93, 0.11 * sy, -0.34), -0.0015), (0.0035, 0.005, 0.0022), M.idx('Pupil'), rot=R, seg=8, ring=5)
        ear = at((0.05, 0.98 * sy, 0.12), -0.006)
        ellipsoid(bm, ear, (0.012, 0.005, 0.015), M.idx('SkinBlack'), rot=R, seg=10, ring=6)
    ellipsoid(bm, at((-0.86, 0.0, -0.62), -0.001), (0.004, 0.019, 0.0028), M.idx('Lip'), rot=R, seg=12, ring=6)

    # torso: rump (top) to neck (bottom), deeper at the chest, a spider monkey's pot belly
    neck_z = HEAD_Z + 0.06
    spine = [(0.01, 0.0, RUMP_Z + 0.02), (0.0, 0.0, RUMP_Z - 0.06), (-0.015, 0.0, RUMP_Z - 0.17),
             (-0.02, 0.0, RUMP_Z - 0.30), (-0.015, 0.0, RUMP_Z - 0.42), (-0.01, 0.0, neck_z - 0.02),
             (-0.012, 0.0, HEAD_Z + 0.03)]
    prof = [(0.0, 0.055, 0.06), (0.08, 0.075, 0.082), (0.28, 0.085, 0.082), (0.5, 0.092, 0.085),
            (0.72, 0.085, 0.095), (0.86, 0.07, 0.10), (0.94, 0.04, 0.05), (1.0, 0.032, 0.036)]

    def torso_r(u):
        for (u0, a0, b0), (u1, a1, b1) in zip(prof, prof[1:]):
            if u <= u1:
                w = (u - u0) / (u1 - u0)
                w = w * w * (3 - 2 * w)
                return (a0 + (a1 - a0) * w, b0 + (b1 - b0) * w)
        return prof[-1][1:]
    torso = Tube(spine, torso_r, step=0.008, n=20, up=(-1, 0, 0))
    torso.build(bm, M.idx('FurUnder'))

    def torso_rule(p, nrm, t, u, th):
        back = nrm.dot(V((1, 0, 0)))
        if back < -0.45 and 0.15 < u < 0.8:
            return pick(rng, ('FurBuff', 4), ('FurGoldC', 2)), 0.024
        if back > 0.35:
            return pick(rng, ('FurRufous', 3), ('FurGoldB', 3), ('FurBrown', 1)), 0.036
        if u > 0.84:
            return pick(rng, ('FurDarkA', 3), ('FurBrown', 2)), 0.022
        return pick(rng, ('FurGoldA', 3), ('FurGoldB', 2), ('FurGoldC', 2)), 0.032
    # hanging head-down, its fur falls towards the ground (the head), lying close
    fur_jobs.append((torso.samples(46000, rng), torso_rule, lambda t: V((0.0, 0.0, -1.0)), 0.25))

    # tail: from the rump up the back, a long hang with a gentle sway, then 1.6 turns round the limb (axis y through
    # the origin), its tip curled
    rb = BRANCH_R + 0.026
    tail_pts = [(0.03, 0.0, RUMP_Z + 0.01), (0.075, 0.0, RUMP_Z + 0.06), (0.09, 0.01, RUMP_Z + 0.16),
                (0.08, 0.02, RUMP_Z + 0.45), (0.06, -0.01, -2.9), (0.035, 0.02, -2.1), (0.03, -0.01, -1.3),
                (0.02, 0.01, -0.6), (0.01, 0.0, -0.25)]
    helix = []
    turns, pitch = 1.6, 0.05
    nh = 64
    for k in range(nh + 1):
        a = 2 * math.pi * turns * k / nh    # from under the limb, round its back (+x), over, down its front
        helix.append((rb * math.sin(a) * 1.0, 0.012 + pitch * a / (2 * math.pi), -rb * math.cos(a)))
    a_end = 2 * math.pi * turns
    tipdir = V((math.cos(a_end), 0.0, math.sin(a_end)))
    last = V(helix[-1])
    tail_curve = catmull(tail_pts) + [V(p) for p in helix] + [last + tipdir * 0.03 + V((0, 0.01, -0.02)),
                                                             last + tipdir * 0.045 + V((0, 0.02, -0.05))]
    u_grip = None

    def tail_r(u):
        r = 0.033 - 0.016 * u ** 0.7
        if u < 0.03:
            r += 0.014 * (1 - u / 0.03)
        if u > 0.95:   # the tip tapers to a rounded point
            r *= max(0.2, math.sqrt(max(0.0, 1 - ((u - 0.95) / 0.05) ** 2)))
        return (r, r)
    tail = Tube(catmull([tuple(p) for p in tail_curve[::4]] + [tuple(tail_curve[-1])], sub=6), tail_r,
                step=0.008, n=10, dense=True)
    # where the grip on the limb starts (u), for the bare pad
    for i, c in enumerate(tail.c):
        if c.z > -rb - 0.02:
            u_grip = tail.u(i)
            break
    tail.build(bm, M.idx('FurBrown'))

    def tail_rule(p, nrm, t, u, th):
        if u >= u_grip:
            # on the limb: the underside (towards the limb's axis) is the bare grip pad
            axis = V((0.0, p.y, 0.0))
            if nrm.dot((axis - p).normalized()) > 0.1:
                return None, 0.0
            return pick(rng, ('FurBrown', 2), ('FurDarkA', 2)), 0.016
        if u > 0.75:
            return pick(rng, ('FurBrown', 3), ('FurDarkA', 2), ('FurRufous', 1)), 0.016
        return pick(rng, ('FurRufous', 2), ('FurGoldB', 2), ('FurBrown', 2)), 0.02
    fur_jobs.append((tail.samples(24000, rng), tail_rule, lambda t: t, 0.0))

    # arms: shoulders near the bottom (head-down), one reaching towards the car, one hanging
    sh_z = HEAD_Z + 0.16
    arms = [((-0.01, -0.095, sh_z), (-0.17, -0.17, sh_z - 0.2), (-0.31, -0.16, sh_z - 0.41),
             (-1.0, 0.05, -0.7), (0.15, 0.0, -1.0)),
            ((0.0, 0.095, sh_z), (0.03, 0.19, sh_z - 0.23), (-0.02, 0.215, sh_z - 0.47),
             (-0.08, 0.05, -1.0), (-0.3, -1.0, 0.0))]
    legs = [((0.0, -0.065, RUMP_Z - 0.03), (-0.13, -0.12, RUMP_Z - 0.21), (-0.05, -0.15, RUMP_Z - 0.42),
             (-0.25, -0.05, -1.0), (0.4, 0.3, -0.3)),
            ((0.0, 0.065, RUMP_Z - 0.03), (-0.1, 0.13, RUMP_Z - 0.23), (0.0, 0.16, RUMP_Z - 0.44),
             (-0.1, 0.1, -1.0), (0.5, -0.2, -0.2))]
    def hand_fur(palm, pn):
        # short black hair on the back of a hand or foot (the palm and sole bare)
        pn = V(pn)
        smp = [x for x in palm.samples(70000, rng, 0.0, 0.8) if x[1].dot(pn) < -0.15]
        fur_jobs.append((smp, lambda p, nrm, t, u, th: (pick(rng, ('FurDarkB', 3), ('FurDarkA', 1)), 0.009),
                         lambda t: t, 0.0))

    for k, (s, e, w, d, pn) in enumerate(arms):
        lt = limb(s, e, w, 0.036, 0.026, 0.019)
        lt.build(bm, M.idx('FurUnder'))
        palm = hand(bm, M, w, d, pn, 0.075, 0.042, 4, rng, curl=(0.25, 0.45, 0.5) if k == 0 else (0.5, 0.7, 0.7),
                    thumb=True)
        hand_fur(palm, pn)

        def arm_rule(p, nrm, t, u, th):
            if u > 0.55:
                return pick(rng, ('FurDarkA', 3), ('FurDarkB', 2)), 0.018
            return pick(rng, ('FurGoldA', 2), ('FurGoldB', 2), ('FurBrown', 1)), 0.026
        fur_jobs.append((lt.samples(42000, rng, 0.0, 0.97), arm_rule, lambda t: (t + V((0, 0, -0.6))), 0.2))
    for k, (s, e, w, d, pn) in enumerate(legs):
        lt = limb(s, e, w, 0.042, 0.03, 0.021)
        lt.build(bm, M.idx('FurUnder'))
        palm = hand(bm, M, w, d, pn, 0.09, 0.044, 4, rng, curl=(0.35, 0.5, 0.5), thumb=True)
        hand_fur(palm, pn)

        def leg_rule(p, nrm, t, u, th):
            if u > 0.55:
                return pick(rng, ('FurDarkA', 3), ('FurDarkB', 2)), 0.018
            return pick(rng, ('FurGoldA', 2), ('FurGoldB', 2), ('FurRufous', 1)), 0.028
        fur_jobs.append((lt.samples(42000, rng, 0.0, 0.97), leg_rule, lambda t: (t + V((0, 0, -0.6))), 0.2))

    # the head's fur: a cap over the crown, the nape and the sides (not the face), lying back from the brow
    head_samples = []
    for f, ds, reg in head_faces:
        if reg != 'fur':
            continue
        area = f.calc_area()
        want = 70000 * area
        k = int(want) + (1 if rng.random() < want - int(want) else 0)
        f.normal_update()
        for _ in range(k):
            a, b = rng.random(), rng.random()
            if a + b > 1:
                a, b = 1 - a, 1 - b
            vs = [v.co for v in f.verts]
            pb = vs[0] + (vs[1] - vs[0]) * a + (vs[-1] - vs[0]) * b
            p = V((pb.x, -pb.y, pb.z))
            nrm = (p - hc).normalized()
            flow = R @ V((0.9, 0.0, -0.45))   # back from the brow and down the nape, upright frame
            head_samples.append((p, nrm, flow, 0.0, 0.0))

    def head_rule(p, nrm, t, u, th):
        side = abs((R.transposed() @ nrm).y)
        if side > 0.6:   # the cheeks and sides of the head: browner, a little longer (whiskery)
            return pick(rng, ('FurBrown', 2), ('FurDarkA', 2), ('FurRufous', 1)), 0.026
        return pick(rng, ('FurDarkA', 3), ('FurDarkB', 2), ('FurBrown', 1)), 0.024
    fur_jobs.append((head_samples, head_rule, None, 0.0))

    n_tufts = 0
    for samples, rule, flowf, droop in fur_jobs:
        for p, nrm, t, u, th in samples:
            mat, L = rule(p, nrm, t, u, th)
            if mat is None:
                continue
            flow = t if flowf is None else flowf(t)
            L *= rng.uniform(0.7, 1.25)
            tuft(bm, p, nrm, flow, L, rng.uniform(0.0045, 0.0065), M.idx(mat), rng, lift=0.14, droop=droop)
            n_tufts += 1
    print('fur tufts', n_tufts)
    o = finish(bm, M, 'HangMonkey')
    export(o, 'HangMonkey')


# ---- the tree

def make_tree():
    rng = random.Random(3)
    M = Mats()
    M.add('Bark', (0.30, 0.25, 0.20), 0.95)
    M.add('BarkDark', (0.19, 0.16, 0.13), 0.95)
    M.add('LeafA', (0.16, 0.30, 0.09), 0.75)
    M.add('LeafB', (0.22, 0.38, 0.11), 0.75)
    M.add('LeafC', (0.12, 0.24, 0.08), 0.8)
    M.add('LeafD', (0.28, 0.40, 0.14), 0.7)
    bm = bmesh.new()

    def bark(u, th, s):   # ridged bark: vertical fissures that wander
        return 1.0 + 0.05 * math.sin(11 * th + 2.5 * math.sin(1.7 * s)) + 0.025 * math.sin(23 * th + 4 * s)

    def bark_mat(u, th):
        return M.idx('BarkDark') if math.sin(11 * th) > 0.55 else M.idx('Bark')

    # trunk, flaring at the roots, leaning a little over the road
    trunk = Tube([(0, 0, -0.05), (0, 0, 0.6), (0.02, -0.08, 2.0), (0.03, -0.15, 3.4), (0.03, -0.2, 4.3)],
                 lambda u: ((0.34 - 0.16 * min(1, u * 5)) * (1 - 0.35 * u),) * 2, step=0.04, n=28, bump=bark)
    trunk.build(bm, 0, mat_fn=bark_mat)
    hx, hy, hz = HANG
    # the limb over the road: level and along -y at the pivot, BRANCH_R there
    limb_pts = [(0.03, -0.18, 3.9), (0.02, -0.9, 4.6), (0.0, -2.0, 5.35), (hx, hy + 0.7, hz), (hx, hy, hz),
                (hx, hy - 0.7, hz), (0.15, -4.9, 5.7), (0.35, -6.0, 6.0), (0.5, -6.9, 6.4)]
    lim = Tube(limb_pts, lambda u: (max(0.022, 0.15 - 0.13 * u),) * 2, step=0.02, n=28, bump=bark)
    # the radius at the pivot is BRANCH_R: find u there and rescale the profile
    i_p = min(range(len(lim.c)), key=lambda i: (lim.c[i] - V(HANG)).length)
    u_p = lim.u(i_p)
    base_r = 0.15 - 0.13 * u_p
    lim.radius = lambda u, k=BRANCH_R / base_r: (max(0.022, (0.15 - 0.13 * u) * k),) * 2
    lim.bump = lambda u, th, s: (1.0 + 0.045 * math.sin(9 * th + 2 * math.sin(2.1 * s)) + 0.02 * math.sin(17 * th + 5 * s)
                                 + 0.06 * math.exp(-((s % 1.9) - 0.9) ** 2 / 0.01) * max(0.0, math.cos(th - 1.0)))
    lim.build(bm, 0, mat_fn=bark_mat)
    tips = [V(limb_pts[-1]), V(limb_pts[-2]), V((0.3, -5.2, 5.9))]
    # the other limbs (up, back, forward, over the verge), with side branches
    others = [[(0.03, -0.2, 4.2), (0.4, 0.3, 5.6), (0.7, 0.6, 7.0), (0.6, 0.5, 8.3)],
              [(0.03, -0.15, 3.6), (1.0, 0.4, 4.8), (2.0, 0.9, 5.9), (2.8, 1.2, 6.6)],
              [(0.03, -0.15, 3.8), (-1.0, 0.3, 5.0), (-2.1, 0.6, 6.1), (-2.9, 0.9, 6.8)],
              [(0.03, -0.18, 4.4), (0.2, 1.0, 5.6), (0.4, 2.0, 6.6), (0.5, 2.6, 7.4)],
              [(0.03, -0.2, 4.3), (-0.6, -0.9, 5.9), (-1.1, -1.6, 7.0), (-1.3, -2.1, 7.8)],
              [(0.03, -0.2, 4.3), (0.8, -0.8, 6.0), (1.2, -1.5, 7.1), (1.4, -1.9, 7.9)]]
    for pts in others:
        t = Tube(pts, lambda u: (max(0.02, 0.12 - 0.1 * u),) * 2, step=0.04, n=12, bump=bark)
        t.build(bm, 0, mat_fn=bark_mat)
        tips.append(V(pts[-1]))
        for f in (0.45, 0.7):   # side branches
            i = int(f * (len(t.c) - 1))
            p0 = t.c[i]
            side = t.N[i] * rng.choice((1, -1))
            p1 = p0 + side * rng.uniform(0.8, 1.3) + V((0, 0, rng.uniform(0.4, 0.9)))
            p2 = p1 + side * 0.6 + V((rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), 0.5))
            Tube([p0, p1, p2], lambda u: (max(0.012, 0.05 - 0.04 * u),) * 2, step=0.05, n=8).build(bm, M.idx('Bark'))
            tips += [p1, p2]
    # side branches off the road limb beyond the pivot and before it (up and away, clear of the monkey's line)
    for f, sx in ((0.15, 1), (0.3, -1), (0.72, 1), (0.85, -1)):
        i = int(f * (len(lim.c) - 1))
        p0 = lim.c[i]
        p1 = p0 + V((sx * rng.uniform(0.7, 1.1), rng.uniform(-0.3, 0.3), rng.uniform(0.5, 0.8)))
        p2 = p1 + V((sx * 0.5, rng.uniform(-0.4, 0.4), 0.45))
        Tube([p0, p1, p2], lambda u: (max(0.012, 0.045 - 0.035 * u),) * 2, step=0.05, n=8).build(bm, M.idx('Bark'))
        tips += [p1, p2]
    # leaves: clumps round each tip, and a crown filling between them; none near the monkey's line
    line = V(HANG)

    def clear_of_monkey(c):
        return math.hypot(c.x - line.x, c.y - line.y) > 0.8 or c.z > line.z + 0.9

    clumps = list(tips)
    for _ in range(110):   # the crown's mass
        a = rng.choice(tips)
        b = rng.choice(tips)
        w = rng.random()
        c = a.lerp(b, w) + V((rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.2, 0.6)))
        if c.z > 4.6:
            clumps.append(c)
    n_leaves = 0
    leaf_mats = [M.idx(n) for n in ('LeafA', 'LeafB', 'LeafC', 'LeafD')]
    for c0 in clumps:
        for _ in range(180):
            a, e = rng.uniform(0, 2 * math.pi), rng.uniform(-0.5, 1.0)
            rr = 1.0 * rng.random() ** 0.4
            c = c0 + V((rr * math.cos(a) * math.cos(e), rr * math.sin(a) * math.cos(e), 0.7 * rr * math.sin(e)))
            if not clear_of_monkey(c) or c.z < 4.2:
                continue
            # a leaf: a pointed oval (a diamond of 4 + 2 points), both sides, facing mostly up
            nrm = V((rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), 1.0)).normalized()
            ax = nrm.orthogonal().normalized()
            rot = mathutils.Matrix.Rotation(rng.uniform(0, 2 * math.pi), 3, nrm)
            ax = rot @ ax
            sd = nrm.cross(ax).normalized()
            Ln, Wd = rng.uniform(0.13, 0.2), rng.uniform(0.08, 0.12)
            pts = [c - ax * (0.5 * Ln), c - ax * (0.15 * Ln) + sd * (0.5 * Wd) - nrm * 0.008,
                   c + ax * (0.22 * Ln) + sd * (0.36 * Wd) - nrm * 0.006, c + ax * (0.5 * Ln) + nrm * 0.006,
                   c + ax * (0.22 * Ln) - sd * (0.36 * Wd) - nrm * 0.006, c - ax * (0.15 * Ln) - sd * (0.5 * Wd) - nrm * 0.008]
            mid = c + nrm * 0.004
            m = rng.choice(leaf_mats)
            shade_n = ((c - c0).normalized() * 0.6 + V((0, 0, 1))).normalized()
            for off, rev in ((0.0, False), (-0.0015, True)):
                vs = [bm.verts.new(B(p + nrm * off)) for p in pts]
                cv = bm.verts.new(B(mid + nrm * off))
                for k in range(len(vs)):
                    tri = (cv, vs[k], vs[(k + 1) % len(vs)])
                    bm.faces.new(tuple(reversed(tri)) if rev else tri).material_index = m
                for v in vs + [cv]:
                    NORMALS[v] = shade_n
            n_leaves += 1
    print('leaves', n_leaves)
    o = finish(bm, M, 'HangTree')
    export(o, 'HangTree')


MAKERS = {'HangMonkey': make_monkey, 'HangTree': make_tree}


def main():
    for name, make in MAKERS.items():
        if ONLY and name not in ONLY:
            continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        make()


if __name__ == '__main__':
    main()
