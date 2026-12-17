"""Shared by the events families (crane, hoses, plane): their props' true boxes.

CARLA's bounding box of an imported prop is not its mesh's (tools/bbox_probe.py, 2 Dec): the light aircraft (8.7 m long,
11 m span) came back 14 m by 0.6 m, a 9 m hose 7.8 m by 4.6 m, so the hazard monitor measured gaps and TTCs against
boxes that were not there (a 0 m gap to a plane 9 m away, a 1.7 s TTC to a hose the expert stopped 6.5 m short of).
BoxProxy hands the monitor and the expert the true box; everything else goes to the actor."""
try:
    import carla
except ImportError:
    carla = None

# (extent, offset) in the prop's own frame (x forward, y right, z up), from assets/sources/make_events.py
PLANE_BOX = ((4.35, 5.5, 1.46), (-1.05, 0.0, 1.46))
LOAD_BOXES = {'beam': ((0.13, 3.0, 0.23), (0.0, 0.0, -13.33)),    # the beam alone, 13.10-13.56 m under the boom head
              'slab': ((1.1, 1.7, 0.14), (0.0, 0.0, -13.19))}     # (CBEvents 1.2.0's Lower loads, 10.45 m of cable; the
#                                                    Low ones of 1.1.0: -12.88 / -12.74; 1.0.0's: -8.48 / -8.34)


def hose_box(length):
    """A hose prop lies along its left (Blender +Y: CARLA -y) from its pivot, bends 0.42 m either way, 0.52 m high."""
    return (0.45, 0.5 * length, 0.26), (0.0, -0.5 * length, 0.26)


class BoxProxy(object):
    """The actor with its true box: the hazard monitor and the expert read bounding_box from here; id, type_id,
    get_transform, get_location ... come from the actor."""

    def __init__(self, actor, extent, offset):
        self._actor = actor
        self.bounding_box = carla.BoundingBox(carla.Location(*offset), carla.Vector3D(*extent))

    def __getattr__(self, name):
        return getattr(self._actor, name)
