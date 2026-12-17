"""
Blender (headless): a fire station's exit onto a street, for Tail2Drive, one FBX each, metres, front +X, pivot on the
ground. License-free: built here from primitives, with make_airfield.py's helpers (the runway crossing's road signal is
the model: the same mast, backboard, lamps and hoods).

Pack CBFireStation (with collision):
    FireSignalOff / FireSignalL / FireSignalR
                    the station's road signal: two red lamps on a black backboard (none, left or right lit: swapped every
                    half second, as the level crossing's), under hoods; above them a white plate with a red border and
                    FIRE STATION in red; under them STOP WHEN LIGHTS FLASH; a 4.2 m mast. Faces -Y
    FireStationSign a 3.2 m advance sign on two posts: a red border, FIRE STATION in big letters, STOP WHEN RED LIGHTS
                    FLASH under it. Faces -Y
Pack CBFireStationFlat (no collision: driven over):
    KeepClearMarking  KEEP CLEAR in white letters 1.6 m tall lying on the road, reading towards -X (to a driver coming
                    along +X), 3.2 m across (Y): one lane
    ApronHatch      white diagonal hatching for the station's apron across a lane: 3.2 m (Y) by 6 m (X), 0.15 m bars

    blender -b --python assets/sources/make_firestation.py -- <out dir> [name ...]     (default: all)

Writes <out dir>/Dynamic/<Name>.fbx (CBFireStation) and <out dir>_flat/Dynamic/<Name>.fbx (CBFireStationFlat, built
with CB_NOCOLLISION=1).
"""
import math
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_airfield as A   # noqa: E402  (its helpers; it reads the same argv)

OUT = sys.argv[sys.argv.index('--') + 1]
ONLY = sys.argv[sys.argv.index('--') + 2:]


def fire_signal(lit):
    white, black = A.mat('PlateWhite', (0.95, 0.95, 0.93), rough=0.4), A.mat('SignalBlack', (0.03, 0.03, 0.03), rough=0.5)
    red = A.mat('PlateRed', (0.82, 0.05, 0.05), rough=0.4)
    grey = A.mat('MastGrey', (0.6, 0.61, 0.62), rough=0.4, metal=0.6)
    on, off = A.mat('LampOn', (1.0, 0.07, 0.04), rough=0.2, glow=14.0), A.mat('LampOff', (0.25, 0.04, 0.03), rough=0.3)
    p = [A.cyl(0.06, 4.2, (0, 0, 2.1), (0, 0, 0), grey, 16), A.box(0.5, 0.5, 0.25, (0, 0, 0.12), grey)]
    # the plate above: a red border, white inside, FIRE / STATION in red
    p += [A.box(1.25, 0.03, 0.8, (0, -0.07, 3.45), red, bevel=0.03),
          A.box(1.13, 0.03, 0.68, (0, -0.08, 3.45), white, bevel=0.02),
          A.word('FIRE', 0.8, (0, -0.1, 3.6), red), A.word('STATION', 1.0, (0, -0.1, 3.3), red)]
    # the lamps: a black backboard, two lamps 0.75 m apart, hoods
    p.append(A.box(1.25, 0.04, 0.45, (0, -0.05, 2.65), black))
    for x, side in ((-0.38, 'L'), (0.38, 'R')):
        p += [A.cyl(0.15, 0.06, (x, -0.1, 2.65), (math.pi / 2, 0, 0), on if lit == side else off, 24),
              A.box(0.36, 0.22, 0.03, (x, -0.2, 2.82), black)]
    # STOP WHEN LIGHTS FLASH on a white plate under the lamps
    p.append(A.box(1.25, 0.03, 0.62, (0, -0.06, 1.98), white, bevel=0.02))
    p += [A.word('STOP', 0.62, (0, -0.085, 2.13), red), A.word('WHEN LIGHTS FLASH', 1.1, (0, -0.085, 1.86), black)]
    A.finish('FireSignal' + (lit or 'Off'), p)


def station_sign():
    white, black = A.mat('SignWhite', (0.96, 0.96, 0.94), rough=0.45), A.mat('SignBlack', (0.03, 0.03, 0.03), rough=0.5)
    red = A.mat('SignRed', (0.82, 0.05, 0.05), rough=0.4)
    grey = A.mat('PostGrey', (0.6, 0.61, 0.62), rough=0.4, metal=0.6)
    W, H, z0 = 3.2, 1.9, 1.4
    zc = z0 + H / 2
    p = [A.cyl(0.07, z0 + H, (x, 0.06, (z0 + H) / 2), (0, 0, 0), grey, 16) for x in (-1.1, 1.1)]
    p += [A.box(W, 0.04, H, (0, 0.0, zc), red, bevel=0.04), A.box(W - 0.16, 0.04, H - 0.16, (0, -0.012, zc), white, bevel=0.03)]
    p += [A.word('FIRE STATION', 2.7, (0, -0.045, z0 + 1.25), red),
          A.word('STOP WHEN RED', 2.4, (0, -0.045, z0 + 0.72), black),
          A.word('LIGHTS FLASH', 2.4, (0, -0.045, z0 + 0.36), black)]
    A.finish('FireStationSign', p)


def finish_flat(name, parts):
    """make_airfield's finish, into <out>_flat/Dynamic (the no-collision pack's folder)."""
    bpy.ops.object.select_all(action='DESELECT')
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    o = bpy.context.object
    o.name = name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    d = os.path.join(OUT.rstrip('/') + '_flat', 'Dynamic')   # the no-collision pack's own folder (CB_NOCOLLISION=1)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name + '.fbx')
    bpy.ops.export_scene.fbx(filepath=path, use_selection=True, apply_unit_scale=True, global_scale=1.0,
                             axis_forward='-Z', axis_up='Y', path_mode='COPY')
    print('PROP {} {:.2f} x {:.2f} x {:.2f} m -> {}'.format(name, o.dimensions.x, o.dimensions.y, o.dimensions.z, path))


def flat_word(text, length, at, m):
    """Letters lying on the road, `length` m along +X (the reading direction for a driver coming along +X is from the
    near letters up: the text's baseline across Y), 4 mm thick."""
    bpy.ops.object.text_add(location=(0, 0, 0))
    t = bpy.context.object
    t.data.body = text
    t.data.align_x, t.data.align_y = 'CENTER', 'CENTER'
    t.data.extrude = 0.002
    bpy.ops.object.convert(target='MESH')
    t = bpy.context.object
    w, hgt = t.dimensions.x or 1.0, t.dimensions.y or 1.0
    t.scale = (2.9 / w, length / hgt, 1.0)       # 2.9 m across the lane, stretched along it (road markings are long)
    A._apply(t, rot=False)
    t.rotation_euler = (0.0, 0.0, -math.pi / 2)  # the text's up (+Y) to +X: read by a driver coming along +X
    A._apply(t, scale=False)
    t.location = at
    t.data.materials.clear()
    t.data.materials.append(m)
    return t


def keep_clear():
    paint = A.mat('RoadWhite', (0.92, 0.92, 0.9), rough=0.7)
    # read from the near word up, as road words are: KEEP nearer the driver (-X), CLEAR beyond it
    p = [flat_word('KEEP', 1.6, (-1.15, 0.0, 0.006), paint), flat_word('CLEAR', 1.6, (1.15, 0.0, 0.006), paint)]
    finish_flat('KeepClearMarking', p)


def apron_hatch():
    paint = A.mat('RoadWhite', (0.92, 0.92, 0.9), rough=0.7)
    p = [A.box(6.0, 0.15, 0.004, (0.0, s * 1.55, 0.004), paint) for s in (-1, 1)]
    # diagonal bars at 45 deg between the two edge lines, each clipped to the 6 m x 3.1 m box: a bar through (k, 0)
    # spans x in [k - 1.55, k + 1.55]; keep only its part inside x in [-3, 3]
    k = -4.0
    while k <= 4.0:
        x0, x1 = max(-3.0, k - 1.5), min(3.0, k + 1.5)
        if x1 - x0 > 0.3:
            L = (x1 - x0) * math.sqrt(2.0)
            p.append(A.box(L, 0.15, 0.004, ((x0 + x1) / 2.0, (x0 + x1) / 2.0 - k, 0.004), paint, rot=(0, 0, math.radians(45))))
        k += 1.0
    p += [A.box(0.15, 3.25, 0.004, (x, 0.0, 0.004), paint) for x in (-3.0, 3.0)]   # the box's ends
    finish_flat('ApronHatch', p)


MAKERS = {'FireSignalOff': lambda: fire_signal(None), 'FireSignalL': lambda: fire_signal('L'),
          'FireSignalR': lambda: fire_signal('R'), 'FireStationSign': station_sign,
          'KeepClearMarking': keep_clear, 'ApronHatch': apron_hatch}


def main():
    for name, make in MAKERS.items():
        if ONLY and name not in ONLY:
            continue
        A.reset()
        make()


if __name__ == '__main__':
    main()
