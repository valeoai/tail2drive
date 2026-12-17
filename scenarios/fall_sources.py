"""
Where a falling object starts when the source is part of the world itself (category 2, realistic sources), for
scenarios/corner_scenario.py's drop motion:

    start, info = world_source(world, cmap, ego_wp, impact, motion)

`motion` is the actor's drop motion from the spec ({type: drop, source: tree | overpass | slope, ...}); `ego_wp` the ego
lane's waypoint at the landing point, `impact` the landing point. Returns the start location (the object rests there,
visible, until the fall: in the tree, on the bridge's edge, on the slope) and a dict recorded in the hazard log (what
was found). Raises ValueError when the world has no such source near the landing point, so the spec fails gate 1 loudly
instead of falling from thin air.

The same finders serve loop/compile_spec.py, which picks route stretches whose landing point has the feature
(location.kind tree | overpass | slope); the runtime then finds it again at the landing point (deterministic).
    tree      a vegetation object 2+ m tall standing 0.5-8 m beyond the lane edge, within 6 m along the road; the fall
              starts in its crown, over the lane edge, 4-8 m up
    overpass  a structure labelled Bridge 4-9 m above the lane within 12 m ahead of the landing point; the fall starts at
              its near edge, 1 m above its deck (a parapet's height)
    slope     ground (Terrain, Rock) 3+ m above the road 6-15 m to one side; the fall starts resting on it
"""
import math

import carla

WORLD_SOURCES = ('tree', 'overpass', 'slope')
TREE_LATERAL = (0.5, 8.0)        # m beyond the lane edge (the trunk's box centre)
TREE_CROWN_REACH = 3.0           # the crown must reach within this of the lane edge (25 Nov: 1.5 m left only Town07)
TREE_ALONG = 6.0                 # m along the road from the landing point
OVERPASS_DZ = (4.0, 9.0)         # m above the lane
OVERPASS_AHEAD = 12.0            # m ahead of the landing point searched for the bridge's near edge
SLOPE_OFFSETS = (6.0, 9.0, 12.0, 15.0)   # m beyond the lane edge
SLOPE_MIN_DZ = 3.0
SLOPE_LABELS = ('Terrain', 'Rock', 'Ground')


def _offset(loc, vec, d, dz=0.0):
    return carla.Location(loc.x + vec.x * d, loc.y + vec.y * d, loc.z + dz)


def overhead_hit(world, loc):
    """The first Bridge hit 4-9 m above `loc`, or None."""
    for h in world.cast_ray(loc + carla.Location(z=1.0), loc + carla.Location(z=OVERPASS_DZ[1] + 1.0)):
        dz = h.location.z - loc.z
        if OVERPASS_DZ[0] <= dz <= OVERPASS_DZ[1] and str(h.label) == 'Bridge':
            return h
    return None


def overpass_near_edge(world, wp, ahead=OVERPASS_AHEAD, step=0.5):
    """(metres ahead of wp to the bridge's near edge, underside z) for the first bridge within `ahead` m, or None."""
    d = 0.0
    cur = wp
    while d <= ahead:
        h = overhead_hit(world, cur.transform.location)
        if h is not None:
            return d, h.location.z
        nxt = cur.next(step)
        if not nxt:
            return None
        cur, d = nxt[0], d + step
    return None


def slope_beside(world, wp, sides=(1, -1)):
    """(side, start location on the ground, its height above the road, label) for the nearest ground 3+ m above the road
    6-15 m beyond the lane edge, or None. side +1 = the ego's right."""
    l, r = wp.transform.location, wp.transform.get_right_vector()
    for d in SLOPE_OFFSETS:
        for side in sides:
            p = _offset(l, r, side * (0.5 * wp.lane_width + d))
            hits = world.cast_ray(p + carla.Location(z=60.0), p - carla.Location(z=20.0))
            if hits and str(hits[0].label) in SLOPE_LABELS and hits[0].location.z - l.z >= SLOPE_MIN_DZ:
                return side, hits[0].location, hits[0].location.z - l.z, str(hits[0].label)
    return None


def roadside_trees(world):
    """Vegetation objects 2+ m tall (per instance), with their boxes."""
    return [t for t in world.get_environment_objects(carla.CityObjectLabel.Vegetation)
            if 2.0 < t.bounding_box.extent.z < 15.0 and max(t.bounding_box.extent.x, t.bounding_box.extent.y) < 10.0]


def tree_beside(trees, wp, sides=(1, -1)):
    """(side, tree, its distance beyond the lane edge, along) for the nearest tree 0.5-8 m beyond the lane edge within
    6 m along the road, or None."""
    l, r, f = wp.transform.location, wp.transform.get_right_vector(), wp.transform.get_forward_vector()
    best = None
    for t in trees:
        b = t.bounding_box.location
        lat = (b.x - l.x) * r.x + (b.y - l.y) * r.y
        lon = (b.x - l.x) * f.x + (b.y - l.y) * f.y
        side = 1 if lat > 0 else -1
        beyond = abs(lat) - 0.5 * wp.lane_width
        crown_gap = beyond - max(t.bounding_box.extent.x, t.bounding_box.extent.y)
        if side in sides and abs(lon) <= TREE_ALONG and TREE_LATERAL[0] <= beyond <= TREE_LATERAL[1] \
                and crown_gap <= TREE_CROWN_REACH:
            if best is None or beyond + abs(lon) < best[2] + abs(best[3]):
                best = (side, t, beyond, lon)
    return best


def world_source(world, cmap, ego_wp, impact, motion):
    kind = motion.get('source')
    side_pref = {'right': (1,), 'left': (-1,)}.get(motion.get('side'), (1, -1))
    road_z = ego_wp.transform.location.z
    r, f = ego_wp.transform.get_right_vector(), ego_wp.transform.get_forward_vector()
    if kind == 'tree':
        found = tree_beside(roadside_trees(world), ego_wp, side_pref)
        if found is None:
            raise ValueError('no tree within {} m beyond the lane edge at the landing point'.format(TREE_LATERAL[1]))
        side, t, beyond, lon = found
        b, e = t.bounding_box.location, t.bounding_box.extent
        top = b.z + e.z
        z = min(max(road_z + 4.0, top - 0.35 * 2 * e.z), road_z + 8.0)       # in the crown, 4-8 m up
        reach = max(0.3, beyond - max(e.x, e.y) + 0.3)                        # inside the crown, as near the lane as it reaches
        edge = _offset(impact, r, side * (0.5 * ego_wp.lane_width + reach))
        start = carla.Location(edge.x + f.x * lon, edge.y + f.y * lon, z)
        return start, {'tree': t.name, 'tree_box': [round(b.x, 1), round(b.y, 1), round(b.z, 1), round(e.x, 1), round(e.y, 1), round(e.z, 1)],
                       'side': 'right' if side > 0 else 'left', 'beyond_lane_edge_m': round(beyond, 1), 'start_above_road_m': round(z - road_z, 1)}
    if kind == 'overpass':
        found = overpass_near_edge(world, ego_wp)
        if found is None:
            raise ValueError('no bridge 4-9 m above the lane within {} m ahead of the landing point'.format(OVERPASS_AHEAD))
        d, under = found
        p = _offset(ego_wp.transform.location, f, d + 1.0)          # 1 m inside the bridge: its deck's top surface
        deck = [h for h in world.cast_ray(p + carla.Location(z=30.0), p + carla.Location(z=1.0)) if str(h.label) == 'Bridge']
        top = deck[0].location.z if deck else under + 1.0
        edge = _offset(ego_wp.transform.location, f, max(d - 0.4, 0.0))
        start = carla.Location(edge.x, edge.y, top + 1.0)            # over the near edge, a parapet's height above the deck
        return start, {'bridge_edge_ahead_m': round(d, 1), 'underside_above_road_m': round(under - road_z, 1),
                       'deck_above_road_m': round(top - road_z, 1), 'start_above_road_m': round(top + 1.0 - road_z, 1)}
    if kind == 'slope':
        found = slope_beside(world, ego_wp, side_pref)
        if found is None:
            raise ValueError('no slope 3+ m above the road 6-15 m beside the landing point')
        side, ground, dz, label = found
        start = carla.Location(ground.x, ground.y, ground.z + 0.6)
        return start, {'side': 'right' if side > 0 else 'left', 'ground_above_road_m': round(dz, 1), 'label': label,
                       'beyond_lane_edge_m': round(math.hypot(ground.x - impact.x, ground.y - impact.y) - 0.5 * ego_wp.lane_width, 1)}
    raise ValueError('unknown world source {}'.format(kind))


def feature_at(world, wp, kind, trees=None, sides=(1, -1)):
    """True when the landing point at wp has the feature `kind` (the compiler's test)."""
    if kind == 'tree':
        return tree_beside(trees if trees is not None else roadside_trees(world), wp, sides) is not None
    if kind == 'overpass':
        found = overpass_near_edge(world, wp)
        return found is not None and found[0] >= 1.5   # the landing point just before the bridge, not under it
    if kind == 'slope':
        return slope_beside(world, wp, sides) is not None
    return False
