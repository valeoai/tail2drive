"""The true boxes of static props (CARLA 1.0 bug workaround), imported for its effect by the runtime and the expert.

CARLA 1.0 gives every static prop (its own and the packs') the box of its bounds in WORLD axes at spawn time: spawned at
yaw 90 a prop has its length and width swapped, at 45 deg a wrong, inflated box, and the box never follows a later
turn (tools/prop_box_table.py measured 218 static props on 2 Dec: all 141 that are not square in plan come back wrong
at yaw 90; a kayak 3.6 m long read 0.6 m long and 3.6 m wide). Everything that reads actor.bounding_box (the hazard
monitor's gaps, times to collision and overlap contacts, the expert's obstacle checks, a slippery patch's footprint)
was off for props not spawned at yaw 0 or 180 in world axes. This patches carla.Actor.bounding_box so that a static prop
measured in scenarios/prop_boxes.json (spawned at yaw 0, where world and local axes agree) returns that box, in its own
frame, whatever its yaw; anything else (vehicles, walkers, a prop not in the table) returns the server's box as before.
CORNER_SERVER_BOXES=1 turns the patch off (to reproduce runs from before 2 Dec)."""
import json
import os

import carla

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prop_boxes.json')
TRUE = {}
try:
    with open(_PATH) as f:
        TRUE = {k: v for k, v in json.load(f).items() if k.startswith('static.prop.')}
except (OSError, ValueError):
    TRUE = {}
# the server's own property, kept once on the class (a second import of this module, under another name, must not wrap
# the patched property in itself)
if not hasattr(carla.Actor, '_corner_server_box'):
    carla.Actor._corner_server_box = carla.Actor.bounding_box
_SERVER = carla.Actor._corner_server_box
PATCHED = bool(getattr(carla.Actor, '_corner_true_boxes', False))


def server_box(actor):
    """The box the server gives (world axes at spawn, for a static prop)."""
    return _SERVER.__get__(actor)


def _true_box(self):
    t = TRUE.get(self.type_id) if self.type_id.startswith('static.prop.') else None
    if t is None:
        return _SERVER.__get__(self)
    return carla.BoundingBox(carla.Location(*t['location']), carla.Vector3D(*t['extent']))


if TRUE and os.environ.get('CORNER_SERVER_BOXES') != '1' and not PATCHED:
    carla.Actor.bounding_box = property(_true_box)
    carla.Actor._corner_true_boxes = True
    PATCHED = True
