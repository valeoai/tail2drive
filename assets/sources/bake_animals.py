"""
Not used by the runtime any more: whole poses swapped every tick smeared under the cameras' motion blur (29 Nov); the
animals walk as articulated parts (assets/sources/split_animals.py, which imports this file's helpers).

Blender (headless): walk and idle cycles of the animals (pack CBAnimals), baked to one static FBX per pose.
CARLA 1.0's content packs hold static props only, so an animated animal was a flipbook of poses that the runtime swapped
as it moved (the walk advanced with the distance walked, so the feet did not skate, and the idle played in time).
Same frame of reference as assets/sources/convert_animals.py (scaled to the height
of ANIMALS.md, body along +X, standing on z = 0 at the origin), with the head towards +X.

    blender -b --factory-startup -Y --python assets/sources/bake_animals.py -- <archives root> <out dir> [Name ...]

<archives root>: the extracted archives of ANIMALS.md (folders farm, vol2, five, deer). Sources: the FBX files (rig and
animations; never the .blend files), the deer's OBJ (it has no FBX). Clips:
    walk   N_WALK poses over one cycle of the model's own walk (Quaternius: Walk, Walking; the fox's only action), its
           stride (m per cycle) measured from the vertices that touch the ground. Models without a walk (the deer: OBJ
           only; sheep and pig: idle and jump only) get a procedural one: the legs found from the mesh (what lies below
           the belly, front and hind, left and right), each swung from above the belly in a lateral-sequence walk (left
           hind, left fore, right hind, right fore), its foot lifted as it swings forward
    idle   N_IDLE poses of the model's idle (breathing, head, tail) over its length, when it has one
    stand  one pose, the model standing still (its rest pose): what a model without an idle shows when it stops
Writes <out dir>/Dynamic/<Name><Clip><kk>.fbx (static.prop.<name><clip><kk> once packed) and <out dir>/cycles.json:
{static.prop.<name>: {walk: {frames, stride_m, procedural}, idle: {frames, period_s}, stand: {frames}}}.
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

ARGS = sys.argv[sys.argv.index('--') + 1:]
ROOT, OUT, ONLY = ARGS[0], ARGS[1], ARGS[2:]
N_WALK, N_IDLE = 12, 10
# name: (source under ROOT, height m, walk action ('' = procedural), idle action (None: none))
ANIMALS = {
    'Cow': ('farm/x/Farm Animals by @Quaternius/FBX/Cow.fbx', 1.6, 'Walk', 'Idle'),
    'Horse': ('farm/x/Farm Animals by @Quaternius/FBX/Horse.fbx', 1.9, 'Walk', 'Idle'),
    'Sheep': ('farm/x/Farm Animals by @Quaternius/FBX/Sheep.fbx', 1.0, '', 'Idle'),
    'Pig': ('farm/x/Farm Animals by @Quaternius/FBX/Pig.fbx', 0.85, '', 'Idle'),
    'Dog': ('vol2/x/Animal Pack Vol.2 by @Quaternius/FBX/Dog.fbx', 0.6, 'Walking', 'Idle'),
    'Wolf': ('vol2/x/Animal Pack Vol.2 by @Quaternius/FBX/Wolf.fbx', 0.85, 'Walking', 'Idle'),
    'Fox': ('five/x/Animals Pack by Quaternius/FBX/Red Fox.fbx', 0.5, 'ArmatureAction', None),
    'Deer': ('deer/x/Deer/Other formats/Deer.obj', 1.6, '', None),
}
# as convert_animals.py: models shipped without colour (flat grey), per material name ('*' = all)
COLOURS = {
    'Dog': {'*': (0.45, 0.31, 0.20)},
    'Wolf': {'*': (0.44, 0.43, 0.41)},
    'Fox': {'Material.001': (0.78, 0.36, 0.12), 'Material.002': (0.93, 0.90, 0.84), '*': (0.78, 0.36, 0.12)},
}
PROC_AMPLITUDE_DEG = 28.0    # procedural walk: leg swing either side of vertical
PROC_LIFT = 0.04             # foot lift while swinging forward, x height
PROC_PHASES = {'LH': 0.0, 'LF': 0.25, 'RH': 0.5, 'RF': 0.75}   # lateral-sequence walk


def linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def recolour(meshes, table):
    for o in meshes:
        for m in o.data.materials:
            if not m:
                continue
            rgb = table.get(m.name, table.get('*'))
            if rgb is None:
                continue
            lin = tuple(linear(c) for c in rgb)
            m.use_nodes = True
            for n in m.node_tree.nodes:
                if n.type == 'BSDF_PRINCIPLED':
                    n.inputs['Base Color'].default_value = (*lin, 1.0)
            m.diffuse_color = (*lin, 1.0)


def load(name):
    src, height, walk, idle = ANIMALS[name]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = 'METRIC'
    p = os.path.join(ROOT, src)
    if p.lower().endswith('.fbx'):
        bpy.ops.import_scene.fbx(filepath=p, automatic_bone_orientation=True)
    else:
        try:
            bpy.ops.wm.obj_import(filepath=p)
        except (AttributeError, RuntimeError):
            bpy.ops.import_scene.obj(filepath=p)
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    arm = next((o for o in bpy.data.objects if o.type == 'ARMATURE'), None)
    if name in COLOURS:
        recolour(meshes, COLOURS[name])
    opaque(meshes)
    return meshes, arm


def opaque(meshes):
    """Every material fully opaque: the Quaternius FBX materials carry alpha 0, which UE imports as transparent: the
    first build of the poses (CBAnimals 1.1.0, 29 Nov) spawned with their boxes but drew nothing."""
    for o in meshes:
        for m in o.data.materials:
            if not m:
                continue
            m.blend_method = 'OPAQUE'
            if m.use_nodes:
                for n in m.node_tree.nodes:
                    if n.type == 'BSDF_PRINCIPLED':
                        n.inputs['Alpha'].default_value = 1.0


def posed(meshes):
    """World-space vertices of the meshes as the depsgraph has them now, and the meshes (one copy each)."""
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    out = []
    for o in meshes:
        ev = o.evaluated_get(dg)
        me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
        me.transform(o.matrix_world)
        out.append(me)
    return out


def verts(mes):
    return np.concatenate([np.array([v.co[:] for v in me.vertices]) for me in mes], axis=0)


def frame_ref(v, height):
    """The transform (4x4) from world space to the prop's frame: body along +X, height `height`, base centre at 0."""
    lo, hi = v.min(axis=0), v.max(axis=0)
    size = hi - lo
    R = Matrix.Rotation(math.pi / 2, 4, 'Z') if size[1] > size[0] else Matrix.Identity(4)
    vr = (np.array(R)[:3, :3] @ v.T).T
    lo, hi = vr.min(axis=0), vr.max(axis=0)
    s = height / (hi[2] - lo[2])
    S = Matrix.Scale(s, 4)
    c = Vector(((lo[0] + hi[0]) / 2 * s, (lo[1] + hi[1]) / 2 * s, lo[2] * s))
    return Matrix.Translation(-c) @ S @ R


def apply(M, v):
    A = np.array(M)
    return (A[:3, :3] @ v.T).T + A[:3, 3]


def flip_x():
    return Matrix.Rotation(math.pi, 4, 'Z')


def set_frame(f):
    sc = bpy.context.scene
    sc.frame_set(int(math.floor(f)), subframe=f - math.floor(f))


def export(mes, M, path, offset=None):
    """One static mesh from posed meshes `mes` (world space), transformed by M (then shifted by offset), to an FBX."""
    for me in mes:
        me.transform(M)
        if offset is not None:
            me.transform(Matrix.Translation(Vector(offset)))
    objs = []
    for i, me in enumerate(mes):
        o = bpy.data.objects.new('pose%d' % i, me)
        bpy.context.scene.collection.objects.link(o)
        objs.append(o)
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = os.path.splitext(os.path.basename(path))[0]
    bpy.ops.export_scene.fbx(filepath=path, use_selection=True, apply_unit_scale=True, global_scale=1.0,
                             object_types={'MESH'}, axis_forward='-Z', axis_up='Y', path_mode='COPY', bake_anim=False)
    lo = np.array([min((o.matrix_world @ Vector(c))[k] for c in o.bound_box) for k in range(3)])
    hi = np.array([max((o.matrix_world @ Vector(c))[k] for c in o.bound_box) for k in range(3)])
    me = o.data
    bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.meshes.remove(me)
    return hi - lo


def action(arm, key):
    for a in bpy.data.actions:
        parts = a.name.split('|')
        if key in parts or a.name == key:
            return a
    return None


def walk_stride(samples, height):
    """Ground advance per cycle from in-place walk poses (prop frame, head +X unknown yet): the median x motion of the
    vertices touching the ground between consecutive poses, summed; and the centroid's drift (root motion)."""
    zmin = min(s[:, 2].min() for s in samples)
    c = zmin + 0.03 * height
    adv = 0.0
    for k in range(len(samples)):
        p, q = samples[k], samples[(k + 1) % len(samples)]
        m = (p[:, 2] < c) & (q[:, 2] < c)
        if m.sum() >= 3:
            adv += -float(np.median(q[m, 0] - p[m, 0]))
    drift = float(samples[-1][:, 0].mean() - samples[0][:, 0].mean()) * len(samples) / max(1, len(samples) - 1)
    return adv, drift


def leg_groups(v, height):
    """The four legs of a pose (prop frame): vertices below the belly (the lowest point of the body's middle, where no
    leg is), split front / hind about the legs' own middle and left / right. ({LF, RF, LH, RH: mask}, belly z)."""
    x0, x1 = v[:, 0].min(), v[:, 0].max()
    L = x1 - x0
    xm = 0.5 * (x0 + x1)
    mid = np.abs(v[:, 0] - xm) < 0.08 * L
    belly = float(v[mid, 2].min()) if mid.any() else 0.45 * height
    legs = v[:, 2] < belly
    lx = v[legs, 0]
    split = 0.5 * (lx.min() + lx.max()) if legs.any() else xm
    groups = {'LF': legs & (v[:, 0] >= split) & (v[:, 1] >= 0), 'RF': legs & (v[:, 0] >= split) & (v[:, 1] < 0),
              'LH': legs & (v[:, 0] < split) & (v[:, 1] >= 0), 'RH': legs & (v[:, 0] < split) & (v[:, 1] < 0)}
    return groups, belly


def foot_travel(samples, groups):
    """Stride (m per cycle) of an in-place walk: how far each foot (the lowest vertex of its leg) travels back and forth
    along x over the cycle, the median over the legs; a foot that does not slip moves the body that far per cycle."""
    out = []
    for g in groups.values():
        if g.sum() < 3:
            continue
        xs = []
        for s in samples:
            sv = s[g]
            xs.append(sv[np.argmin(sv[:, 2]), 0])
        out.append(max(xs) - min(xs))
    return float(np.median(out)) if out else 0.0


def procedural_walk(v, height, n):
    """n poses of a lateral-sequence walk of the mesh vertices v (prop frame, head +X): legs below the belly swung from
    above it. Returns (poses, stride m, legs info)."""
    masks, belly = leg_groups(v, height)
    pivot_z = belly + 0.15 * (height - belly)
    xm = 0.5 * (v[:, 0].min() + v[:, 0].max())
    groups = {k: (g, float(v[g, 0].mean()) if g.any() else xm) for k, g in masks.items()}
    A = math.radians(PROC_AMPLITUDE_DEG)
    ramp = max(0.05, 0.15 * belly)
    w = np.clip((belly - v[:, 2]) / ramp, 0.0, 1.0)
    poses = []
    for k in range(n):
        p = k / n
        out = v.copy()
        for key, (g, px) in groups.items():
            ph = 2 * math.pi * (p + PROC_PHASES[key])
            th = A * math.sin(ph) * w[g]
            dx, dz = v[g, 0] - px, v[g, 2] - pivot_z
            out[g, 0] = px + dx * np.cos(th) - dz * np.sin(th)
            out[g, 2] = pivot_z + dx * np.sin(th) + dz * np.cos(th)
            swing = max(0.0, math.cos(ph))   # moving forward: lift the foot
            out[g, 2] += PROC_LIFT * height * swing * w[g]
        out[:, 2] += 0.006 * height * math.sin(4 * math.pi * p)   # the body's bob, twice a cycle
        out[:, 2] -= min(0.0, out[:, 2].min())   # never below the ground
        poses.append(out)
    stride = foot_travel(poses, masks)
    return poses, stride, {'belly_m': round(belly, 3), 'pivot_m': round(pivot_z, 3),
                           'leg_vertices': {k: int(g.sum()) for k, (g, _) in groups.items()}}


def head_sign(v):
    """+1 if the head is towards +X (prop frame), from what reaches furthest beyond the legs and how high it is."""
    x0, x1 = v[:, 0].min(), v[:, 0].max()
    L = x1 - x0
    front, back = v[:, 0] > x1 - 0.25 * L, v[:, 0] < x0 + 0.25 * L
    return 1.0 if v[front, 2].max() >= v[back, 2].max() else -1.0


def set_mesh_verts(mes, v):
    k = 0
    for me in mes:
        n = len(me.vertices)
        me.vertices.foreach_set('co', v[k:k + n].ravel())
        me.update()
        k += n


def bake(name):
    src, height, walk, idle = ANIMALS[name]
    meshes, arm = load(name)
    out = {}
    d = os.path.join(OUT, 'Dynamic')
    os.makedirs(d, exist_ok=True)
    if arm is not None:
        arm.data.pose_position = 'REST'
    rest = posed(meshes)
    vr = verts(rest)
    M = frame_ref(vr, height)
    if arm is not None:
        arm.data.pose_position = 'POSE'
    info = {}
    if walk:
        act = action(arm, walk)
        if act is None:
            raise SystemExit('{}: no action {} ({})'.format(name, walk, [a.name for a in bpy.data.actions]))
        arm.animation_data_create()
        arm.animation_data.action = act
        a, b = act.frame_range
        length = b - a
        # one loop or two: the pose half-way the same as the first (to 1 % of the height)
        set_frame(a)
        v0 = apply(M, verts(posed(meshes)))
        set_frame(a + length / 2.0)
        vh = apply(M, verts(posed(meshes)))
        if np.mean(np.linalg.norm(v0 - vh, axis=1)) < 0.01 * height:
            length /= 2.0
        dense = []
        for k in range(48):
            set_frame(a + length * k / 48.0)
            dense.append(apply(M, verts(posed(meshes))))
        adv, drift = walk_stride(dense, height)
        sign = 1.0 if adv >= 0 else -1.0   # the feet push backwards: it walks towards +X when adv > 0
        groups, _ = leg_groups(apply(M, vr), height)
        travel = foot_travel(dense, groups)
        if abs(drift) > 0.05 * height:     # root motion: it walks out of place; strip the drift, the stride is the drift
            stride = abs(drift)
            sign = 1.0 if drift > 0 else -1.0
        else:
            drift, stride = 0.0, travel
        if sign < 0:
            M = flip_x() @ M
            drift = -drift
        frames = []
        for k in range(N_WALK):
            set_frame(a + length * k / N_WALK)
            mes = posed(meshes)
            fn = '{}Walk{:02d}'.format(name, k)
            size = export(mes, M, os.path.join(d, fn + '.fbx'), offset=(-drift * k / N_WALK, 0.0, 0.0) if drift else None)
            frames.append('static.prop.' + fn.lower())
        fps = bpy.context.scene.render.fps
        out['walk'] = {'frames': frames, 'stride_m': round(stride, 3), 'procedural': False,
                       'source_period_s': round(length / fps, 3)}
        info['walk'] = '{} ({:.0f} frames of {}), stride {:.2f} m (feet in contact: {:.2f} m){}'.format(
            act.name.split('|')[-1], length, fps, stride, abs(adv), ', root motion' if drift else '')
    else:
        vv = apply(M, vr)
        if head_sign(vv) < 0:
            M = flip_x() @ M
            vv = apply(M, vr)
        poses, stride, li = procedural_walk(vv, height, N_WALK)
        frames = []
        for k, pv in enumerate(poses):
            mes = posed(meshes) if arm is None else rest_copy(meshes, arm)
            set_mesh_verts(mes, pv)   # (already in the prop frame)
            fn = '{}Walk{:02d}'.format(name, k)
            size = export(mes, Matrix.Identity(4), os.path.join(d, fn + '.fbx'))
            frames.append('static.prop.' + fn.lower())
        out['walk'] = {'frames': frames, 'stride_m': round(stride, 3), 'procedural': True}
        info['walk'] = 'procedural, stride {:.2f} m, {}'.format(stride, li)
    # stand: the rest pose in the same frame
    mes = rest_copy(meshes, arm) if arm is not None else posed(meshes)
    fn = '{}Stand00'.format(name)
    size = export(mes, M, os.path.join(d, fn + '.fbx'))
    out['stand'] = {'frames': ['static.prop.' + fn.lower()]}
    info['size'] = [round(float(x), 2) for x in size]
    if idle:
        act = action(arm, idle)
        if act is not None:
            arm.animation_data.action = act
            a, b = act.frame_range
            frames = []
            for k in range(N_IDLE):
                set_frame(a + (b - a) * k / N_IDLE)
                fn = '{}Idle{:02d}'.format(name, k)
                export(posed(meshes), M, os.path.join(d, fn + '.fbx'))
                frames.append('static.prop.' + fn.lower())
            out['idle'] = {'frames': frames, 'period_s': round((b - a) / bpy.context.scene.render.fps, 3)}
            info['idle'] = '{} frames over {:.1f} s'.format(N_IDLE, out['idle']['period_s'])
    print('BAKED', name, json.dumps(info))
    return out


def rest_copy(meshes, arm):
    arm.data.pose_position = 'REST'
    mes = posed(meshes)
    arm.data.pose_position = 'POSE'
    return mes


def main():
    names = ONLY or list(ANIMALS)
    p = os.path.join(OUT, 'cycles.json')
    cycles = json.load(open(p)) if os.path.exists(p) else {}
    for n in names:
        cycles['static.prop.' + n.lower()] = bake(n)
    with open(p, 'w') as f:
        json.dump(cycles, f, indent=1)
    print('wrote', p)


if __name__ == '__main__':   # (imported by split_animals.py for its helpers)
    main()
