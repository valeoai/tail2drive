"""
Blender (headless): CC0 animal models (assets/sources/ANIMALS.md) -> one FBX per animal for the asset forge, in metres,
body along +X, standing on z = 0 at the origin, rig removed (the mesh keeps its rest pose), materials kept as authored.

    blender -b --python assets/sources/convert_animals.py -- <out dir> <Name>=<source file>:<height m> ...

<source file> is an .fbx or .obj (never a .blend: a .blend can carry scripts). The height is the animal's total height
standing (head included). Writes <out dir>/Dynamic/<Name>.fbx and prints its size.
"""
import os
import sys

import bpy
from mathutils import Vector

# models shipped without any colour (flat grey in their FBX, OBJ and .blend alike): colours set here, as seen (sRGB),
# per material name ('*' = all)
COLOURS = {
    'Dog': {'*': (0.45, 0.31, 0.20)},                                      # brown
    'Wolf': {'*': (0.44, 0.43, 0.41)},                                     # grey
    'Fox': {'Material.001': (0.78, 0.36, 0.12), 'Material.002': (0.93, 0.90, 0.84)},   # red-orange body, cream chest/tail tip
}


def linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def recolour(obj, table):
    for m in obj.data.materials:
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


args = sys.argv[sys.argv.index('--') + 1:]
OUT, ITEMS = args[0], args[1:]


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = 'METRIC'


def world_bbox(objs):
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


for item in ITEMS:
    name, _, rest = item.partition('=')
    src, _, height = rest.rpartition(':')
    height = float(height)
    reset()
    if src.lower().endswith('.fbx'):
        bpy.ops.import_scene.fbx(filepath=src, automatic_bone_orientation=True)
    elif src.lower().endswith('.obj'):
        try:   # Blender >= 3.2
            bpy.ops.wm.obj_import(filepath=src)
        except (AttributeError, RuntimeError):
            bpy.ops.import_scene.obj(filepath=src)
    else:
        raise SystemExit('only .fbx or .obj sources: ' + src)
    # the rest pose: drop animation, apply armature deformation as it stands, delete armatures and empties
    for o in list(bpy.data.objects):
        if o.animation_data:
            o.animation_data_clear()
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    for o in meshes:
        bpy.context.view_layer.objects.active = o
        for m in list(o.modifiers):
            if m.type == 'ARMATURE':
                try:
                    bpy.ops.object.modifier_apply(modifier=m.name)
                except RuntimeError:
                    o.modifiers.remove(m)
    for o in list(bpy.data.objects):
        if o.type != 'MESH':
            bpy.data.objects.remove(o, do_unlink=True)
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    bpy.ops.object.select_all(action='DESELECT')
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = name
    if name in COLOURS:
        recolour(o, COLOURS[name])
    lo, hi = world_bbox([o])
    size = hi - lo
    # up axis: the shortest of the two horizontal candidates is not "up"; trust Z after import (Blender converts Y-up FBX/OBJ)
    if size.y > size.x:   # body along +X
        o.rotation_euler = (0.0, 0.0, 1.5707963)
        bpy.ops.object.transform_apply(rotation=True)
        lo, hi = world_bbox([o])
        size = hi - lo
    s = height / size.z
    o.scale = (s, s, s)
    bpy.ops.object.transform_apply(scale=True)
    lo, hi = world_bbox([o])
    o.location = (-(lo.x + hi.x) / 2.0, -(lo.y + hi.y) / 2.0, -lo.z)
    bpy.ops.object.transform_apply(location=True)
    lo, hi = world_bbox([o])
    d = os.path.join(OUT, 'Dynamic')
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + '.fbx')
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.ops.export_scene.fbx(filepath=p, use_selection=True, apply_unit_scale=True, global_scale=1.0, object_types={'MESH'},
                             axis_forward='-Z', axis_up='Y', path_mode='COPY', bake_anim=False)
    mats = [m.name for m in o.data.materials if m]
    print('ANIMAL {} {:.2f} x {:.2f} x {:.2f} m, {} verts, materials {} -> {}'.format(
        name, hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, len(o.data.vertices), mats, p))
