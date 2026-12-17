"""
Blender (headless): a pedestrian zone's rising-bollard entrance, for Tail2Drive (packs CBBollard, with collision: a
car that follows the authorised van strikes the rising bollard; and CBBollardFlat, no collision: the road markings).
scenarios/families/bollard.py. One FBX each, metres. License-free: built here from primitives (helpers from
make_trolley.py). UK-style signs, in English.

Modelled in CARLA's frame (x forward, y right, z up) and written to Blender's (x, -y, z). Spawned at the road's yaw, the
signs and the signal face the traffic coming along the road (they face -x).

    RisingBollard       an automatic bollard: a 220 mm stainless steel column, 0.8 m out of the ground when up, a red
                        retroreflective band and a ring of red LEDs round its crown (origin: its foot; the runtime
                        sinks it 0.8 m into its pit when down)
    BollardPit          the cast steel ring round its pit, flush with the road (flat pack)
    FixedBollard        a black steel post (150 mm, 0.95 m) with a white band
    BollardSignalOff    a two-aspect signal on a 2.5 m post at the stop line, both lenses dark, with its plate RISING
    BollardSignalRed    BOLLARDS / ONE VEHICLE ONLY / WAIT FOR GREEN; the red lit (emissive), or the green
    BollardSignalGreen
    PermitReader        a grey pillar with a card reader and a small screen, at a driver's window
    PedZoneSign         a post with a blue PEDESTRIAN ZONE sign and its plate EXCEPT AUTHORISED VEHICLES
    PermitMarking       PERMIT HOLDERS ONLY in white on the lane, read by a driver coming along +x (flat pack); origin on
                        the lane's centre at the stop line, the words before it
    StopLineWide        a white stop line, 0.3 m by 3.4 m (flat pack)

    blender -b --python assets/sources/make_bollard.py -- <out dir>

Writes <out dir>/Dynamic/<Name>.fbx and <out dir>_flat/Dynamic/<Name>.fbx.
"""
import math
import os
import sys

import bmesh
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_trolley as T  # noqa: E402  (geometry helpers; its OUT is this script's)

OUT = sys.argv[sys.argv.index('--') + 1]
BOLLARD_H, BOLLARD_R = 0.80, 0.110
SIGNAL_Z = 2.15            # the signal head's centre


def glow_mat(M, name, rgb, rough=0.3, glow=0.0, metal=0.0):
    i = M.add(name, rgb, rough, metal)
    if glow:
        b = M.mats[name].node_tree.nodes['Principled BSDF']
        key = 'Emission Color' if 'Emission Color' in b.inputs else 'Emission'
        b.inputs[key].default_value = (*(T.linear(c) for c in rgb), 1.0)
        b.inputs['Emission Strength'].default_value = glow
    return i


def done(bm, M, name, flat=False, extra=()):
    o = T.finish(bm, M, name)
    if extra:
        o = T.finish_join(o, list(extra))
    T.OUT = OUT + ('_flat' if flat else '')
    T.export(o, name)


def make_rising():
    M = T.Mats()
    S = glow_mat(M, 'Stainless', (0.78, 0.79, 0.80), 0.25, metal=0.9)
    R = glow_mat(M, 'ReflectRed', (0.85, 0.08, 0.06), 0.3)
    L = glow_mat(M, 'LedRed', (1.0, 0.12, 0.08), 0.2, glow=6.0)
    bm = bmesh.new()
    T.rod(bm, (0, 0, -0.02), (0, 0, BOLLARD_H - 0.03), BOLLARD_R, S, 24, caps=True)
    T.rod(bm, (0, 0, BOLLARD_H - 0.03), (0, 0, BOLLARD_H), BOLLARD_R, S, 24, r1=BOLLARD_R * 0.85, caps=True)
    T.rod(bm, (0, 0, 0.52), (0, 0, 0.64), BOLLARD_R + 0.002, R, 24)
    for k in range(12):   # the LED crown
        a = 2 * math.pi * k / 12
        T.box(bm, (math.cos(a) * (BOLLARD_R + 0.001), math.sin(a) * (BOLLARD_R + 0.001), BOLLARD_H - 0.06), (0.012, 0.025, 0.02), L)
    done(bm, M, 'RisingBollard')


def make_pit():
    M = T.Mats()
    I = glow_mat(M, 'CastIron', (0.22, 0.22, 0.23), 0.6, metal=0.7)
    Y = glow_mat(M, 'PitYellow', (0.90, 0.72, 0.10), 0.6)
    bm = bmesh.new()
    n = 32
    for k in range(n):   # a flat ring 0.11..0.30 m, a yellow outer edge
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        for r0, r1, m in ((BOLLARD_R + 0.005, 0.26, I), (0.26, 0.30, Y)):
            T.quad(bm, [(r0 * math.cos(a0), r0 * math.sin(a0), 0.004), (r1 * math.cos(a0), r1 * math.sin(a0), 0.004),
                        (r1 * math.cos(a1), r1 * math.sin(a1), 0.004), (r0 * math.cos(a1), r0 * math.sin(a1), 0.004)], m)
    done(bm, M, 'BollardPit', flat=True)


def make_fixed():
    M = T.Mats()
    K = glow_mat(M, 'PostBlack', (0.06, 0.06, 0.07), 0.5, metal=0.4)
    W = glow_mat(M, 'BandWhite', (0.94, 0.94, 0.94), 0.4)
    bm = bmesh.new()
    T.rod(bm, (0, 0, 0), (0, 0, 0.95), 0.075, K, 20, caps=True)
    T.rod(bm, (0, 0, 0.78), (0, 0, 0.86), 0.077, W, 20)
    T.rod(bm, (0, 0, 0.95), (0, 0, 0.98), 0.075, K, 20, r1=0.05, caps=True)
    done(bm, M, 'FixedBollard')


def make_signal(state):
    M = T.Mats()
    G = glow_mat(M, 'SigGalv', (0.62, 0.63, 0.64), 0.45, metal=0.8)
    K = glow_mat(M, 'SigHousing', (0.07, 0.07, 0.08), 0.5)
    RD = glow_mat(M, 'LensRed' + state, (0.95, 0.12, 0.08) if state == 'Red' else (0.30, 0.05, 0.04), 0.15,
                  glow=12.0 if state == 'Red' else 0.0)
    GN = glow_mat(M, 'LensGreen' + state, (0.10, 0.95, 0.45) if state == 'Green' else (0.03, 0.18, 0.10), 0.15,
                  glow=12.0 if state == 'Green' else 0.0)
    W = glow_mat(M, 'PlateWhite', (0.95, 0.95, 0.95), 0.4)
    Rb = glow_mat(M, 'PlateRed', (0.80, 0.08, 0.07), 0.4)
    bm = bmesh.new()
    T.rod(bm, (0.04, 0, 0), (0.04, 0, SIGNAL_Z + 0.3), 0.045, G, 12, caps=True)
    T.box(bm, (-0.03, 0, SIGNAL_Z), (0.16, 0.26, 0.56), K)
    for z, m in ((SIGNAL_Z + 0.13, RD), (SIGNAL_Z - 0.13, GN)):
        T.rod(bm, (-0.115, 0, z), (-0.112, 0, z), 0.095, m, 20, caps=True)          # the lens
        T.rod(bm, (-0.112, 0, z + 0.07), (-0.2, 0, z + 0.09), 0.11, K, 12, r1=0.1)   # its visor (open at the bottom: a hood)
    T.box(bm, (-0.012, 0, 1.25), (0.012, 0.62, 0.62), W)   # the plate
    T.box(bm, (-0.015, 0, 1.25), (0.008, 0.66, 0.66), Rb)
    T.box(bm, (-0.0185, 0, 1.25), (0.006, 0.58, 0.58), W)
    o = T.finish(bm, M, 'BollardSignal' + state)
    words = [T.word('RISING BOLLARDS', 0.50, (-0.024, 0.0, 1.42), M.mats['PlateRed']),
             T.word('ONE VEHICLE', 0.46, (-0.024, 0.0, 1.27), M.mats['PlateRed']),
             T.word('ONLY', 0.20, (-0.024, 0.0, 1.17), M.mats['PlateRed']),
             T.word('WAIT FOR GREEN', 0.48, (-0.024, 0.0, 1.06), M.mats['PlateRed'])]
    o = T.finish_join(o, words)
    T.OUT = OUT
    T.export(o, 'BollardSignal' + state)


def make_reader():
    M = T.Mats()
    Gy = glow_mat(M, 'PillarGrey', (0.42, 0.44, 0.46), 0.5, metal=0.3)
    K = glow_mat(M, 'ReaderBlack', (0.05, 0.05, 0.06), 0.4)
    Sc = glow_mat(M, 'ReaderScreen', (0.15, 0.45, 0.95), 0.2, glow=3.0)
    bm = bmesh.new()
    T.box(bm, (0, 0, 0.6), (0.22, 0.25, 1.2), Gy)
    T.box(bm, (0, -0.13, 1.05), (0.16, 0.012, 0.22), K)       # the reader face, towards the lane (-y: its left)
    T.box(bm, (0, -0.137, 1.12), (0.08, 0.004, 0.05), Sc)
    done(bm, M, 'PermitReader')


def make_pedsign():
    M = T.Mats()
    G = glow_mat(M, 'SignGalv', (0.62, 0.63, 0.64), 0.45, metal=0.8)
    Bl = glow_mat(M, 'SignBlue', (0.05, 0.27, 0.62), 0.45)
    W = glow_mat(M, 'SignWhite2', (0.96, 0.96, 0.96), 0.4)
    bm = bmesh.new()
    T.rod(bm, (0.03, 0, 0), (0.03, 0, 3.0), 0.038, G, 12, caps=True)
    T.box(bm, (-0.01, 0, 2.55), (0.02, 0.75, 0.75), Bl)
    T.box(bm, (-0.01, 0, 2.02), (0.02, 0.75, 0.28), W)
    o = T.finish(bm, M, 'PedZoneSign')
    words = [T.word('PEDESTRIAN', 0.62, (-0.022, 0.0, 2.68), M.mats['SignWhite2']),
             T.word('ZONE', 0.40, (-0.022, 0.0, 2.48), M.mats['SignWhite2']),
             T.word('EXCEPT AUTHORISED', 0.66, (-0.022, 0.0, 2.07), M.mats['SignBlue']),
             T.word('VEHICLES', 0.36, (-0.022, 0.0, 1.96), M.mats['SignBlue'])]
    o = T.finish_join(o, words)
    T.OUT = OUT
    T.export(o, 'PedZoneSign')


def make_markings():
    M = T.Mats()
    W = glow_mat(M, 'RoadWhite', (0.93, 0.93, 0.91), 0.6)
    bm = bmesh.new()
    T.quad(bm, [(-0.3, -1.7, 0.004), (0.0, -1.7, 0.004), (0.0, 1.7, 0.004), (-0.3, 1.7, 0.004)], W)
    done(bm, M, 'StopLineWide', flat=True)
    M = T.Mats()
    W = glow_mat(M, 'RoadWhite2', (0.93, 0.93, 0.91), 0.6)
    bm = bmesh.new()
    o = T.finish(bm, M, 'PermitMarking')
    # lying letters read by a driver coming along +x: T.word's lying text reads along -x, so turn it round
    ws = []
    for k, (txt, w) in enumerate((('ONLY', 1.3), ('HOLDERS', 2.3), ('PERMIT', 2.1))):   # nearest the line first
        t = T.word(txt, w, (0.0, 0.0, 0.0), M.mats['RoadWhite2'], upright=False, length=1.6)
        bpy.ops.object.select_all(action='DESELECT')
        t.select_set(True)
        bpy.context.view_layer.objects.active = t
        t.rotation_euler = (0.0, 0.0, math.pi)
        bpy.ops.object.transform_apply(rotation=True)
        t.location = T.B((-2.2 - k * 2.6, 0.0, 0.004))
        bpy.ops.object.transform_apply(location=True)
        ws.append(t)
    o = T.finish_join(o, ws)
    T.OUT = OUT + '_flat'
    T.export(o, 'PermitMarking')


def main():
    for make in (make_rising, make_pit, make_fixed, lambda: make_signal('Off'), lambda: make_signal('Red'),
                 lambda: make_signal('Green'), make_reader, make_pedsign, make_markings):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        make()


if __name__ == '__main__':
    main()
