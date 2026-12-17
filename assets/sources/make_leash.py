"""
Blender (headless): an extendable dog lead, for Tail2Drive (pack CBLeash, no collision: the runtime's monitor reads
the lead's true line, scenarios/families/leash.py). One FBX each, metres. License-free, built from primitives.

    LeadCord050     0.5 m of a flexi lead's cord: bright red, 28 mm round (a real lead's tape is 10-15 mm wide and
                    edge-on all but vanishes to a camera; round, it shows the same from every side), along +x from the
                    origin. The runtime chains them along the lead's sag between the owner's hand and the dog's collar.
    LeadHandle      the lead's handle: a red and grey plastic grip with its cord drum (0.16 m), its exit at the origin,
                    pointing +x (the owner's hand holds it)

    blender -b --python assets/sources/make_leash.py -- <out dir>
"""
import os
import sys

import bmesh
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_trolley as T  # noqa: E402

OUT = sys.argv[sys.argv.index('--') + 1]


def make_cord():
    M = T.Mats()
    R = M.add('LeadRed', (0.90, 0.10, 0.08), 0.45)
    bm = bmesh.new()
    T.rod(bm, (0.0, 0, 0), (0.5, 0, 0), 0.014, R, 12, caps=True)
    T.OUT = OUT
    T.export(T.finish(bm, M, 'LeadCord050'), 'LeadCord050')


def make_handle():
    M = T.Mats()
    R = M.add('HandleRed', (0.85, 0.10, 0.08), 0.45)
    G = M.add('HandleGrey', (0.30, 0.31, 0.33), 0.5)
    bm = bmesh.new()
    T.cylinder_y(bm, (-0.06, 0.0, 0.0), 0.055, 0.04, R, 18)                  # the drum
    T.box(bm, (-0.14, 0.0, -0.02), (0.08, 0.03, 0.03), G)                     # the grip
    T.box(bm, (-0.11, 0.0, 0.03), (0.03, 0.03, 0.02), G)                      # the button
    T.OUT = OUT
    T.export(T.finish(bm, M, 'LeadHandle'), 'LeadHandle')


def main():
    for make in (make_cord, make_handle):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        make()


if __name__ == '__main__':
    main()
