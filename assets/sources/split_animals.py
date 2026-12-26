"""
Blender (headless): each animal of pack CBAnimals as articulated parts, a body and four legs, for walking animals in
CARLA 1.0 (content packs hold static meshes, and swapping baked poses smeared under the cameras' motion blur: a pose
appears from far away in one tick). The runtime (scenarios/corner_scenario.py Articulated) moves the body and swings
each leg about its hip as the animal walks, every part moving a little each tick.

    blender -b --factory-startup -Y --python assets/sources/split_animals.py -- <archives root> <out dir> [Name ...]

Same sources and frame as assets/sources/bake_animals.py (rest pose, scaled to its height, body along +X, head at +X,
standing on z = 0). The legs are what lies below the belly (the lowest point of the body's middle, where no leg is),
front and hind, left and right; a face belongs to a leg when all its vertices do. Writes <out dir>/Dynamic/<Name>Body.fbx
(prop frame) and <Name>Leg<LF|RF|LH|RH>.fbx (the leg's hip at its origin: the runtime rotates it there), and
<out dir>/articulated.json: per static.prop.<name>, the body, each leg's blueprint and hip (m, prop frame), the whole
animal's box and its stride (the walk advances one cycle per stride walked).
"""
import importlib.util
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('bake_animals', os.path.join(HERE, 'bake_animals.py'))
bake = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bake)   # its helpers; its main() runs only as a script

ARGS = sys.argv[sys.argv.index('--') + 1:]
ROOT, OUT, ONLY = ARGS[0], ARGS[1], ARGS[2:]
AMPLITUDE_DEG = 26.0
PHASES = {'LH': 0.0, 'LF': 0.25, 'RH': 0.5, 'RF': 0.75}   # lateral-sequence walk
STRIDE_BODY_LENGTHS = 0.6   # one gait cycle per 0.6 body lengths walked (a natural cadence; as bake_animals' floor)


def joined_rest(name):
    """One mesh object of the animal in the prop frame (rest pose, head +X), materials kept."""
    meshes, arm = bake.load(name)
    if arm is not None:
        arm.data.pose_position = 'REST'
    mes = bake.posed(meshes)
    vr = bake.verts(mes)
    M = bake.frame_ref(vr, bake.ANIMALS[name][1])
    if bake.head_sign(bake.apply(M, vr)) < 0:
        M = bake.flip_x() @ M
    objs = []
    for i, me in enumerate(mes):
        me.transform(M)
        o = bpy.data.objects.new('part%d' % i, me)
        bpy.context.scene.collection.objects.link(o)
        objs.append(o)
    for o in list(bpy.data.objects):   # the imported originals and the rig: not exported
        if o not in objs:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def copy_with_faces(src, keep, name, origin=(0.0, 0.0, 0.0)):
    """A copy of src holding only the faces keep(face) accepts, its vertices shifted by -origin."""
    me = src.data.copy()
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    gone = [f for f in bm.faces if not keep(f)]
    bmesh.ops.delete(bm, geom=gone, context='FACES')
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context='VERTS')
    for v in bm.verts:
        v.co -= Vector(origin)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def leg_masks(obj, v, belly, height):
    """{LF, RF, LH, RH: vertex mask}: the connected pieces of the mesh below the belly that reach the ground, by the
    quadrant of their centre (front or hind of the legs' middle, left or right); what hangs below the belly without
    reaching the ground (a cow's udder, a tail) stays with the body (the first split swung the udder with a hind leg)."""
    polys = [list(p.vertices) for p in obj.data.polygons]
    below = [p for p in polys if all(v[i, 2] < belly for i in p)]
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for p in below:
        for i in p[1:]:
            ra, rb = find(p[0]), find(i)
            if ra != rb:
                parent[ra] = rb
    comps = {}
    for p in below:
        for i in p:
            comps.setdefault(find(i), set()).add(i)
    n = len(v)
    ground = np.zeros(n, bool)
    for c in comps.values():
        c = sorted(c)
        if v[c, 2].min() < 0.05 * height:
            ground[c] = True
    out = {k: np.zeros(n, bool) for k in ('LF', 'RF', 'LH', 'RH')}
    if not ground.any():
        return out
    # each vertex by its own quadrant: legs joined below the belly (the dog's four, two of the cow's) come apart
    split = 0.5 * (v[ground, 0].min() + v[ground, 0].max())
    for k in out:
        side = v[:, 1] >= 0 if k[0] == 'L' else v[:, 1] < 0
        end = v[:, 0] >= split if k[1] == 'F' else v[:, 0] < split
        out[k] = ground & side & end
    return out


def export(o, path):
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.export_scene.fbx(filepath=path, use_selection=True, apply_unit_scale=True, global_scale=1.0,
                             object_types={'MESH'}, axis_forward='-Z', axis_up='Y', path_mode='COPY', bake_anim=False)


def split(name):
    height = bake.ANIMALS[name][1]
    whole = joined_rest(name)
    v = np.array([x.co[:] for x in whole.data.vertices])
    _, belly = bake.leg_groups(v, height)
    pivot_z = belly + 0.15 * (height - belly)
    d = os.path.join(OUT, 'Dynamic')
    os.makedirs(d, exist_ok=True)
    masks = leg_masks(whole, v, belly, height)
    member = {}
    for k, m in masks.items():
        for i in np.nonzero(m)[0]:
            member[int(i)] = k

    def leg_of(f):
        ks = {member.get(vv.index) for vv in f.verts}
        return ks.pop() if len(ks) == 1 else None

    body = copy_with_faces(whole, lambda f: leg_of(f) is None, name + 'Body')
    export(body, os.path.join(d, name + 'Body.fbx'))
    parts = []
    for k in ('LF', 'RF', 'LH', 'RH'):
        g = masks[k]
        if g.sum() < 3:
            continue
        hip = (float(v[g, 0].mean()), float(v[g, 1].mean()), float(pivot_z))
        leg = copy_with_faces(whole, lambda f, k=k: leg_of(f) == k, name + 'Leg' + k, origin=hip)
        if not leg.data.polygons:
            continue
        export(leg, os.path.join(d, name + 'Leg' + k + '.fbx'))
        parts.append({'bp': 'static.prop.' + (name + 'Leg' + k).lower(), 'kind': 'leg', 'pivot': [round(c, 4) for c in hip],
                      'phase': PHASES[k]})
    lo, hi = v.min(axis=0), v.max(axis=0)
    rec = {'body': 'static.prop.' + (name + 'Body').lower(), 'parts': parts,
           'extent': [round(float(hi[0] - lo[0]) / 2, 3), round(float(hi[1] - lo[1]) / 2, 3), round(float(hi[2] - lo[2]) / 2, 3)],
           'center': [round(float(hi[0] + lo[0]) / 2, 3), round(float(hi[1] + lo[1]) / 2, 3), round(float(hi[2] + lo[2]) / 2, 3)],
           'stride_m': round(STRIDE_BODY_LENGTHS * float(hi[0] - lo[0]), 2), 'amplitude_deg': AMPLITUDE_DEG,
           'lift_m': round(0.04 * height, 3), 'belly_m': round(belly, 3)}
    print('SPLIT', name, json.dumps({'parts': len(parts), 'belly_m': rec['belly_m'], 'body_faces': len(body.data.polygons),
                                     'leg_faces': [len(bpy.data.objects[name + 'Leg' + p['bp'][-2:].upper()].data.polygons) for p in parts]}))
    return rec


def main():
    names = ONLY or list(bake.ANIMALS)
    p = os.path.join(OUT, 'articulated.json')
    rec = json.load(open(p)) if os.path.exists(p) else {}
    for n in names:
        rec['static.prop.' + n.lower()] = split(n)
    with open(p, 'w') as f:
        json.dump(rec, f, indent=1)
    print('wrote', p)


main()
