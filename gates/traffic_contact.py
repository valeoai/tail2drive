"""Supplement collision events with persistent overlap of vehicle footprints."""

import math


def vehicle_box(vehicle, transform):
    """Yaw-oriented bounds, inset to avoid counting close passes at box edges."""
    box = vehicle.bounding_box
    yaw = math.radians(transform.rotation.yaw + box.rotation.yaw)
    forward = (math.cos(yaw), math.sin(yaw))
    right = (-forward[1], forward[0])
    center = transform.transform(box.location)
    extents = (max(0.0, box.extent.x - 0.10), max(0.0, box.extent.y - 0.10))
    return center, (forward, right), extents, box.extent.z


def overlaps(first, second):
    a, axes_a, ext_a, height_a = first
    b, axes_b, ext_b, height_b = second
    if abs(b.z - a.z) >= height_a + height_b:
        return False
    dx, dy = b.x - a.x, b.y - a.y
    for x, y in (*axes_a, *axes_b):
        radius_a = sum(e * abs(u * x + v * y) for e, (u, v) in zip(ext_a, axes_a))
        radius_b = sum(e * abs(u * x + v * y) for e, (u, v) in zip(ext_b, axes_b))
        if abs(dx * x + dy * y) >= radius_a + radius_b:
            return False
    return True


class VehicleContactAudit:
    """Record each surrounding vehicle after overlap persists for three simulation frames."""

    def __init__(self):
        self._actors = []
        self._world = None
        self._refresh_frame = None
        self._active = {}
        self._recorded = set()

    def observe(self, world, ego, frame, hazard_ids):
        if world.id != self._world:
            self._world = world.id
            self._refresh_frame = None
            self._active.clear()
            self._recorded.clear()
        if self._refresh_frame is None or frame - self._refresh_frame >= 20:
            self._actors = [v for v in world.get_actors().filter('vehicle.*') if v.id != ego.id]
            self._refresh_frame = frame
        snapshot = world.get_snapshot()
        ego_snapshot = snapshot.find(ego.id)
        if ego_snapshot is None:
            return []
        tf = ego_snapshot.get_transform()
        ego_box = vehicle_box(ego, tf)
        active = {}
        contacts = []
        for actor in self._actors:
            if actor.id in self._recorded or actor.id in hazard_ids:
                continue
            actor_snapshot = snapshot.find(actor.id)
            if actor_snapshot is None:
                continue
            pose = actor_snapshot.get_transform()
            if pose.location.distance(tf.location) > 20.0:
                continue
            if not overlaps(ego_box, vehicle_box(actor, pose)):
                continue
            first, previous = self._active.get(actor.id, (frame, frame))
            if previous != frame - 1:
                first = frame
            if frame - first >= 2:
                self._recorded.add(actor.id)
                contacts.append({'actor_id': actor.id, 'frame': first, 'type': actor.type_id,
                                 'source': 'persistent_vehicle_overlap'})
            else:
                active[actor.id] = (first, frame)
        self._active = active
        return contacts
