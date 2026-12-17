"""
Compile a scenario spec (YAML, the Worker spec's format) into a Bench2Drive route XML and its in-distribution twin.

    python loop/compile_spec.py specs/falls_from_environment/fall-0001.yaml --port 2000 [--out routes/falling_objects]

Needs a running CARLA 1.0 server (a GPU-less one is enough): the route is laid on a straight, junction-free driving
lane of `map`, picked deterministically from `location.pick` (an index into the candidate stretches), with waypoints
every 2 m as in Bench2Drive's own routes. Writes <id>.xml (scenario armed at the trigger point) and <id>_twin.xml
(same route, same weather, no scenario), and records the chosen stretch back into the spec under `compiled`.
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET

import carla
import yaml

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scenarios'))
import families  # noqa: E402  (scenario families in their own modules: their place tests, SUITABLE and SPOT)

WEATHERS = {  # presets the specs may name; values are carla.WeatherParameters fields
    'ClearNoon': dict(cloudiness=5, precipitation=0, precipitation_deposits=0, wind_intensity=10, sun_azimuth_angle=150,
                      sun_altitude_angle=60, fog_density=0, wetness=0),
    'CloudyNoon': dict(cloudiness=70, precipitation=0, precipitation_deposits=0, wind_intensity=20,
                       sun_azimuth_angle=150, sun_altitude_angle=55, fog_density=5, wetness=0),
    'WetSunset': dict(cloudiness=30, precipitation=10, precipitation_deposits=30, wind_intensity=30,
                      sun_azimuth_angle=260, sun_altitude_angle=8, fog_density=5, wetness=60),
    'Night': dict(cloudiness=20, precipitation=0, precipitation_deposits=0, wind_intensity=10, sun_azimuth_angle=0,
                  sun_altitude_angle=-25, fog_density=3, wetness=0),
    # a downpour (standing water on the road): CARLA's HardRainNoon, a little less fog so that the road ahead shows
    'HardRain': dict(cloudiness=100, precipitation=90, precipitation_deposits=80, wind_intensity=60, sun_azimuth_angle=150,
                     sun_altitude_angle=45, fog_density=8, wetness=100),
}
OPT = {'Town01', 'Town02', 'Town03', 'Town04', 'Town05', 'Town06', 'Town07', 'Town10HD'}


def falling_object_params(spec, act):
    """Route parameters of the FallingObject scenario (the pilot's own class)."""
    params = {'object': act['blueprint'], 'drivable': str(bool(act.get('drivable', False))).lower(),
              'source': act.get('source', 'roadside'), 'impact_distance': spec['difficulty'].get('impact_distance_m', 45),
              'lateral': act.get('lateral_m', 0.0), 'height': act.get('height_m', 3.5),
              'onset_ttc': spec['difficulty']['onset_ttc_s'], 'slide': act.get('slide_m', 1.5), 'spec_id': spec['id']}
    if 'rest_yaw_deg' in act:   # only when the spec sets it, so existing routes compile byte-identical
        params['rest_yaw'] = act['rest_yaw_deg']
    return params


def straight_stretches(cmap, length, step=2.0, max_heading_change=20.0):
    """Driving-lane start waypoints with `length` m ahead that stay in one lane, off junctions, nearly straight."""
    out = []
    for wp in cmap.generate_waypoints(25.0):
        if wp.lane_type != carla.LaneType.Driving or wp.is_junction:
            continue
        path, cur, ok = [wp], wp, True
        for _ in range(int(length / step)):
            nxt = cur.next(step)
            if not nxt or nxt[0].is_junction:
                ok = False
                break
            cur = nxt[0]
            path.append(cur)
        if not ok:
            continue
        dyaw = abs((path[-1].transform.rotation.yaw - path[0].transform.rotation.yaw + 180) % 360 - 180)
        if dyaw <= max_heading_change:
            out.append(path)
    out.sort(key=lambda p: (round(p[0].transform.location.x, 1), round(p[0].transform.location.y, 1)))
    return out


def speed_limits(town):
    """(locations Nx3, limits km/h) of Bench2Drive's per-town speed-limit file (what PDM-Lite's route planner reads), or
    None when the file is not there."""
    import numpy as np
    root = os.environ.get('CORNER_RVLA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'rvla_carla10'))
    f = os.path.join(root, 'simlingo', 'Bench2Drive', 'leaderboard', 'team_code', 'speed_limits', town + '_speed_limits.npy')
    if not os.path.isfile(f):
        return None
    d = np.load(f, allow_pickle=True).item()
    return np.asarray(d['locations'], dtype=float), np.asarray(d['speed_limits'], dtype=float)


def hidden_from(world, path, hazard_i, dists, step=2.0, lateral=(-0.8, 0.0, 0.8), heights=(0.9, 1.4), eye_z=1.4,
                cam=None):
    """True when, seen from the driver's eye (eye_z up, on the route) d m before the hazard for every d in dists, every
    point of the hazard's body (its lane centre + lateral, heights up) lies behind something nearer: a depth camera aimed
    at it renders the slope, buildings, walls and foliage (CARLA 1.0's ray casts pass through trees and label what they
    hit NONE). A car there stays out of sight until the driver is nearer than min(dists). `cam`: a depth camera
    (narrow, small) to reuse, else one is spawned and destroyed."""
    import math as _m
    import queue as _q
    # large maps (Town12, 13, 15) stream their tiles around the hero car only: a stand-in hero 6 m behind the eye
    # (none there: the camera saw sky over an empty plane), and each view waits until the ground shows in its depth
    hero = None
    if world.get_map().name.split('/')[-1] in ('Town12', 'Town13', 'Town15'):
        hb = world.get_blueprint_library().find('vehicle.lincoln.mkz')
        hb.set_attribute('role_name', 'hero')
        s0 = path[max(0, hazard_i - int(round(max(dists) / step)) - 3)].transform
        hero = world.try_spawn_actor(hb, carla.Transform(s0.location + carla.Location(z=0.5), s0.rotation))
        if hero is not None:
            hero.set_simulate_physics(False)
    own = cam is None
    if own:
        bp = world.get_blueprint_library().find('sensor.camera.depth')
        for k, v in (('image_size_x', '240'), ('image_size_y', '135'), ('fov', '40')):
            bp.set_attribute(k, v)
        cam = world.spawn_actor(bp, carla.Transform(carla.Location(z=-500)))
    q = _q.Queue()
    cam.listen(q.put)
    W, H, F = 240, 135, 240 / (2.0 * _m.tan(_m.radians(40) / 2.0))
    try:
        h = path[hazard_i].transform
        r = h.get_right_vector()
        aim = carla.Location(h.location.x, h.location.y, h.location.z + 1.1)
        targets = [carla.Location(h.location.x + r.x * l, h.location.y + r.y * l, h.location.z + z) for l in lateral for z in heights]
        for d in dists:
            i = hazard_i - int(round(d / step))
            if i < 0:
                return False
            e = path[i].transform.location
            eye = carla.Location(e.x, e.y, e.z + eye_z)
            v = aim - eye
            yaw = _m.degrees(_m.atan2(v.y, v.x))
            pitch = _m.degrees(_m.atan2(v.z, _m.hypot(v.x, v.y)))
            tf = carla.Transform(eye, carla.Rotation(pitch=pitch, yaw=yaw))
            cam.set_transform(tf)
            if hero is not None:   # the stand-in hero 6 m behind the eye, the tiles around it streamed in
                b6 = path[max(0, i - 3)].transform
                hero.set_transform(carla.Transform(b6.location + carla.Location(z=0.3), b6.rotation))
            f0 = world.wait_for_tick(30.0).frame
            img, t_end = None, None
            import time as _t
            t_end = _t.time() + (20.0 if hero is not None else 5.0)
            while _t.time() < t_end:
                try:
                    x = q.get(timeout=5.0)
                except _q.Empty:
                    break
                if x.frame < f0 + 2:
                    continue
                img = x
                rw = x.raw_data   # loaded: the bottom row (the road towards the hazard) nearer than 200 m
                kb = 4 * ((H - 2) * W + W // 2)
                if 1000.0 * (rw[kb + 2] + rw[kb + 1] * 256 + rw[kb] * 65536) / (256 ** 3 - 1) < 200.0 or hero is None:
                    break
            if img is None:
                return False
            raw = img.raw_data
            fw, rt, up = tf.get_forward_vector(), tf.get_right_vector(), tf.get_up_vector()
            for t in targets:
                u = t - eye
                xf = u.x * fw.x + u.y * fw.y + u.z * fw.z
                xr = u.x * rt.x + u.y * rt.y + u.z * rt.z
                xu = u.x * up.x + u.y * up.y + u.z * up.z
                px, py = int(round(W / 2 + F * xr / xf)), int(round(H / 2 - F * xu / xf))
                if not (0 <= px < W and 0 <= py < H):
                    return False
                k = 4 * (py * W + px)
                b_, g_, r_ = raw[k], raw[k + 1], raw[k + 2]   # BGRA
                depth = 1000.0 * (r_ + g_ * 256 + b_ * 65536) / (256 ** 3 - 1)
                if depth >= xf - 2.0:   # nothing nearer at that pixel: this point of the car is in sight
                    return False
        return True
    finally:
        cam.stop()
        if own:
            cam.destroy()
        if hero is not None:
            hero.destroy()


def bend_paths(cmap, length, trig_m, min_impact_m=90.0, min_turn=15.0, max_turn=60.0, straight_before_m=50.0,
               limits=None, min_limit_kmh=0.0, step=2.0, cap=300, steady_before_m=0.0):
    """(path, bend start in metres after the trigger, turn over the next 30 m in deg, speed limit km/h there) for
    junction-free driving-lane paths of `length` m with a bend: nearly straight (<= 5 deg) for straight_before_m, then
    turning min_turn..max_turn deg over 30 m, at least min_impact_m after the trigger (PDM-Lite at cruise speed by
    then: it does not slow for bends) and with 60 m of road after. With `limits`, only where the speed limit is at
    least min_limit_kmh (PDM-Lite cruises at 0.72 x the limit, at most 72 km/h). Deterministic order."""
    import numpy as np
    out = []
    starts = [w for w in cmap.generate_waypoints(25.0) if w.lane_type == carla.LaneType.Driving and not w.is_junction]
    starts.sort(key=lambda w: (round(w.transform.location.x, 1), round(w.transform.location.y, 1), w.lane_id))
    nb, ns = int(30.0 / step), int(straight_before_m / step)
    for wp in starts:
        path, cur, ok = [wp], wp, True
        for _ in range(int(length / step)):
            nxt = cur.next(step)
            if not nxt or nxt[0].is_junction:
                ok = False
                break
            cur = nxt[0]
            path.append(cur)
        if not ok:
            continue
        yaw = [p.transform.rotation.yaw for p in path]

        def dyaw(i, j):
            return abs((yaw[j] - yaw[i] + 180.0) % 360.0 - 180.0)
        for i in range(int((trig_m + min_impact_m) / step), len(path) - int(60.0 / step)):
            if i - ns < 0 or i + nb >= len(path):
                continue
            if dyaw(i - ns, i) <= 5.0 and dyaw(i, i + 3) >= 2.0 and min_turn <= dyaw(i, i + nb) <= max_turn:
                lim = None
                if limits is not None:
                    loc = path[i].transform.location
                    k = int(np.argmin(((limits[0][:, 0] - loc.x) ** 2 + (limits[0][:, 1] - loc.y) ** 2)))
                    lim = float(limits[1][k])
                    if lim < min_limit_kmh:
                        break
                    # PDM-Lite's target speed (0.72 x the limit, at most 20 m/s, the limit looked up as it does: nearest
                    # point of the same file, every 5 m) the same over steady_before_m before the bend and 40 m into it:
                    # the file flickers between 80 and 100 km/h on some roads, and slick-0021's bend sat on a jump to 100,
                    # so the ego cruised at 16.4 m/s and sped up to 19 m/s just before the patch (27 Nov)
                    if steady_before_m > 0:
                        lo, hi = max(0, i - int(steady_before_m / step)), min(len(path) - 1, i + int(40.0 / step))
                        tgt = set()
                        for j in range(lo, hi + 1, max(1, int(5.0 / step))):
                            q = path[j].transform.location
                            kk = int(np.argmin(((limits[0][:, 0] - q.x) ** 2 + (limits[0][:, 1] - q.y) ** 2)))
                            tgt.add(round(min(float(limits[1][kk]) * 0.72 / 3.6, 20.0), 1))
                        if len(tgt) > 1:
                            break
                out.append((path, i * step - trig_m, round(dyaw(i, i + nb), 1), lim))
                break
        if len(out) >= cap:
            break
    return out


def junction_paths(world, cmap, approach, exit_len, turn='straight', signalized=True, step=2.0, cross_straight=False,
                   native_stop_line=False):
    """Routes through one junction: `approach` m of junction-free lane before it, its connector for the turn asked
    (straight: heading change under 25 deg; left / right: 60-120 deg, CARLA's yaw grows clockwise so right is +), then
    `exit_len` m after it. signalized: only junctions with traffic lights ('none': only junctions without any, e.g. for a
    stop sign of the scenario's own, jpstop). cross_straight: only junctions where a side
    road crosses the ego's path straight (entering square to the ego's entry, under 25 deg of turn): a car crossing a
    T-junction turns into the ego's road and passes beside a waiting ego (keepclear-0001, Town01, 28 Nov). Sorted
    deterministically."""
    lit, stops = set(), {}
    if native_stop_line:
        for tl in world.get_actors().filter('traffic.traffic_light'):
            for wp in tl.get_stop_waypoints():
                stops.setdefault((wp.road_id, wp.lane_id), []).append(wp.transform.location)
    elif signalized:   # True, or 'none' (then the lit ones are skipped)
        for tl in world.get_actors().filter('traffic.traffic_light'):
            for wp in tl.get_affected_lane_waypoints():
                for n in wp.next(8.0):
                    if n.is_junction:
                        lit.add(n.get_junction().id)
            if signalized == 'none':   # also from the lights' stop waypoints: on Town_C the affected lanes' waypoints
                # never lead into a junction within 8 m, so every junction read as unlit (jpstop-0001's first place had
                # lights: a red-light infraction for the expert, 15 Dec); kept to 'none' so compiled routes stay put
                for sw in tl.get_stop_waypoints():
                    for n in sw.next(6.0):
                        if n.is_junction:
                            lit.add(n.get_junction().id)
    junctions = {}
    for a, b in cmap.get_topology():
        for w in (a, b):
            if w.is_junction:
                junctions[w.get_junction().id] = w.get_junction()
    out = []
    for jid in sorted(junctions):
        if signalized is True and not native_stop_line and jid not in lit:
            continue
        if signalized == 'none' and jid in lit:
            continue
        for entry, exit_ in junctions[jid].get_waypoints(carla.LaneType.Driving):
            dyaw = (exit_.transform.rotation.yaw - entry.transform.rotation.yaw + 180) % 360 - 180
            kind = 'straight' if abs(dyaw) < 25 else 'right' if 60 < dyaw < 120 else 'left' if -120 < dyaw < -60 else None
            if kind != turn:
                continue
            if cross_straight:
                ey = entry.transform.rotation.yaw
                if not any(abs(abs((en.transform.rotation.yaw - ey + 180) % 360 - 180) - 90) <= 30 and
                           abs((ex.transform.rotation.yaw - en.transform.rotation.yaw + 180) % 360 - 180) < 25
                           for en, ex in junctions[jid].get_waypoints(carla.LaneType.Driving)):
                    continue
            before, cur, ok = [], entry, True
            for _ in range(int(approach / step)):
                prv = cur.previous(step)
                if not prv or prv[0].is_junction:
                    ok = False
                    break
                cur = prv[0]
                before.append(cur)
            if not ok:
                continue
            if native_stop_line and not any(
                    s.distance(w.transform.location) < 3.0
                    for w in before[:8] for s in stops.get((w.road_id, w.lane_id), ())):
                continue
            inside, cur = [], entry
            for _ in range(200):
                nxt = cur.next(step)
                if not nxt:
                    break
                cur = nxt[0]
                if not cur.is_junction:
                    break
                inside.append(cur)
            after = [cur]
            for _ in range(int(exit_len / step)):
                nxt = cur.next(step)
                if not nxt:
                    break
                cur = nxt[0]
                after.append(cur)
            if len(after) * step < 0.6 * exit_len:
                continue
            out.append({'path': before[::-1] + [entry] + inside + after, 'junction_id': jid, 'turn': kind,
                        'entry_index': len(before)})
    out.sort(key=lambda c: (c['junction_id'], round(c['path'][0].transform.location.x, 1), round(c['path'][0].transform.location.y, 1)))
    return out


FEATURE_KINDS = ('tree', 'overpass', 'slope')   # realistic fall sources found in the map (scenarios/fall_sources.py)


def feature_matches(world, paths, kind, trig_m, min_impact_m=35.0, end_m=30.0, step=4.0, cap=200):
    """(path, impact metres after the trigger, side) for straight stretches whose landing point has the feature:
    the first point (every `step` m, from min_impact_m after the trigger to end_m before the end) where it is found.
    Deterministic in the stretches' order; stops after `cap` matches."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scenarios'))
    import fall_sources as fs
    trees, grid = None, {}
    if kind == 'tree':   # index the map's trees on a 20 m grid (towns hold up to 150k vegetation instances)
        trees = fs.roadside_trees(world)
        for t in trees:
            grid.setdefault((int(t.bounding_box.location.x // 20), int(t.bounding_box.location.y // 20)), []).append(t)
    out = []
    for path in paths:
        i0, i1 = int((trig_m + min_impact_m) / 2.0), len(path) - int(end_m / 2.0)
        for i in range(i0, i1, max(1, int(step / 2.0))):
            wp = path[i]
            local = None
            if kind == 'tree':
                gx, gy = int(wp.transform.location.x // 20), int(wp.transform.location.y // 20)
                local = [t for dx in (-1, 0, 1) for dy in (-1, 0, 1) for t in grid.get((gx + dx, gy + dy), [])]
                found = fs.tree_beside(local, wp)
                side = found[0] if found else None
            elif kind == 'slope':
                found = fs.slope_beside(world, wp)
                side = found[0] if found else None
            else:   # overpass: the landing point goes 2 m before the bridge's near edge
                ov = fs.overpass_near_edge(world, wp)
                found = ov is not None and ov[0] >= 1.5
                side = None
                if found:
                    out.append((path, i * 2.0 - trig_m + ov[0] - 2.0, side))
                    break
                continue
            if found:
                out.append((path, i * 2.0 - trig_m, side))
                break
        if len(out) >= cap:
            break
    return out


IGNORED_ABOVE = ('Vegetation', 'Sky', 'Vehicles', 'Car', 'Truck', 'Bus', 'Motorcycle', 'Bicycle', 'Pedestrians', 'Rider',
                 'Dynamic', 'NONE', 'Any')
TALL_CARRIERS = ('vehicle.carlacola.actors', 'vehicle.firetruck.actors', 'vehicle.european_hgv')


def overhead_clearance(world, path, every=3, top=8.0):
    """Lowest clearance (m) above the road along a path: rays cast upward every `every` points, ignoring trees and
    vehicles; `top` when nothing is hit, None when the server has no cast_ray. A box truck carrying a load got wedged
    under Town15's low footbridge (cargo-0012, 26 Nov): carrier routes must clear the carrier and its load."""
    lo = top
    for wp in path[::every]:
        p = wp.transform.location
        try:
            hits = world.cast_ray(p + carla.Location(z=0.3), p + carla.Location(z=top))
        except (AttributeError, RuntimeError):
            return None
        for h in hits:
            if str(h.label).split('.')[-1] in IGNORED_ABOVE:
                continue
            lo = min(lo, h.location.z - p.z)
    return lo


PASSABLE_SIDE = ('Roads', 'Sidewalks', 'Terrain', 'Ground', 'RoadLines', 'RoadLine', 'Water', 'Sky', 'NONE', 'Any',
                 'Pedestrians', 'Rider')


def side_room(world, wp, angle_deg, depth, start_gap=0.6, half_width=1.2, height=0.8):
    """Whether a car fits beside the lane at `wp`, nose away from the road at angle_deg (reverse_out): rays at `height`
    m from the lane's right edge + start_gap, out along the car's heading for `depth` m, from three points across its
    width, hit nothing solid (buildings, walls, fences, poles, trees, parked cars), and the ground under its far end is
    within 0.6 m of the road. None when the server has no cast_ray."""
    import math
    tf = wp.transform
    f, r, o = tf.get_forward_vector(), tf.get_right_vector(), tf.location
    a = math.radians(angle_deg)
    hx, hy = f.x * math.cos(a) + r.x * math.sin(a), f.y * math.cos(a) + r.y * math.sin(a)   # its heading (world)
    px, py = -hy, hx                                                                          # across it
    base = carla.Location(o.x + r.x * (0.5 * wp.lane_width + start_gap), o.y + r.y * (0.5 * wp.lane_width + start_gap),
                          o.z + height)
    try:
        for s in (-half_width, 0.0, half_width):
            p0 = carla.Location(base.x + px * s, base.y + py * s, base.z)
            p1 = carla.Location(p0.x + hx * depth, p0.y + hy * depth, p0.z)
            if any(str(h.label).split('.')[-1] not in PASSABLE_SIDE for h in world.cast_ray(p0, p1)):
                return False
        far = carla.Location(base.x + hx * (depth - 0.5), base.y + hy * (depth - 0.5), o.z + 3.0)
        hits = [h for h in world.cast_ray(far, carla.Location(far.x, far.y, o.z - 3.0))
                if str(h.label).split('.')[-1] in ('Roads', 'Sidewalks', 'Terrain', 'Ground', 'RoadLines', 'RoadLine')]
        return bool(hits) and abs(hits[0].location.z - o.z) <= 0.6
    except (AttributeError, RuntimeError):
        return None


REJECT = __import__('collections').Counter()   # why stretches were turned down (printed when none is found)


def bus_room(world, wp, length=9.5, half_width=1.0, height=0.8, min_width=2.4, shelter_gap=1.6):
    """Whether a bus fits at `wp` (the ego lane's waypoint at its stop) in the lane to the right: a parking lane (a town
    street's; a shoulder put the first bus on an expressway, its shelter behind the guard rail, 29 Nov) at least
    min_width wide there and `length`/2 m either side; rays at `height` m along its centre line and half_width either
    side, over `length` m, hit nothing solid (parked cars, poles, walls); and the ground shelter_gap m beyond the parking
    lane, where the scenario puts the bus shelter, is pavement. None when the server has no cast_ray."""
    side = wp.get_right_lane()
    kinds = (carla.LaneType.Parking,)
    if side is None or side.lane_type not in kinds or side.lane_width < min_width:
        REJECT['no parking lane at the spot ({})'.format(side.lane_type if side is not None else None)] += 1
        return False
    for d in (-0.5 * length, 0.5 * length):
        n = wp.next(d) if d > 0 else wp.previous(-d)
        if not n:
            REJECT['parking lane too short'] += 1
            return False
        sn = n[0].get_right_lane()
        if sn is None or sn.lane_type not in kinds or sn.lane_width < min_width:
            REJECT['parking lane too short'] += 1
            return False
    tf = side.transform
    f, r, o = tf.get_forward_vector(), tf.get_right_vector(), tf.location
    try:
        for lat in (-half_width, 0.0, half_width):
            p0 = carla.Location(o.x - f.x * 0.5 * length + r.x * lat, o.y - f.y * 0.5 * length + r.y * lat, o.z + height)
            p1 = carla.Location(p0.x + f.x * length, p0.y + f.y * length, p0.z)
            if any(str(h.label).split('.')[-1] not in PASSABLE_SIDE for h in world.cast_ray(p0, p1)):
                REJECT['no room in the parking lane'] += 1
                return False
        d = 0.5 * side.lane_width + shelter_gap
        q = carla.Location(o.x + r.x * d, o.y + r.y * d, o.z + 3.0)
        # the ground there (not a tree's crown or a lamp above it, which the ray meets first: the first hit put 15 of 20
        # bus stops on no stretch at all in Town12, Town13, Town03 and Town05, 29 Nov)
        hits = world.cast_ray(q, carla.Location(q.x, q.y, o.z - 3.0))
        if not hits:   # nothing at all: a large map's tile not loaded here (no hero yet), so neither this test nor the
            # rays above saw anything; the runtime puts the shelter on pavement only, and a spawn into a hidden obstacle
            # fails gate 1 (Town12: all 82 stretches with a parking lane at the spot were turned down, 29 Nov)
            REJECT['(accepted unverified: no geometry loaded)'] += 1
            return True
        ground = [h for h in hits if str(h.label).split('.')[-1] in ('Roads', 'Sidewalks', 'Terrain', 'Ground', 'RoadLines', 'RoadLine')]
        if not (ground and str(ground[0].label).split('.')[-1] == 'Sidewalks'):
            REJECT['no pavement beyond ({})'.format(str(ground[0].label).split('.')[-1] if ground else None)] += 1
            return False
        return True
    except (AttributeError, RuntimeError):
        return None


def route_xml(route_id, town, path, weather, scenario=None):
    routes = ET.Element('routes')
    r = ET.SubElement(routes, 'route', id=str(route_id), town=town)
    wps = ET.SubElement(r, 'waypoints')
    for wp in path:
        l = wp.transform.location
        ET.SubElement(wps, 'position', x='{:.1f}'.format(l.x), y='{:.1f}'.format(l.y), z='{:.1f}'.format(l.z))
    scs = ET.SubElement(r, 'scenarios')
    if scenario is not None:
        sc = ET.SubElement(scs, 'scenario', name=scenario['name'], type=scenario['type'])
        for k, v in scenario['params'].items():
            ET.SubElement(sc, k, value=str(v))
        tp = scenario['trigger']
        ET.SubElement(sc, 'trigger_point', x='{:.1f}'.format(tp.location.x), y='{:.1f}'.format(tp.location.y),
                      yaw='{:.1f}'.format(tp.rotation.yaw), z='{:.1f}'.format(tp.location.z))
    ws = ET.SubElement(r, 'weathers')
    for pct in ('0', '100'):
        ET.SubElement(ws, 'weather', route_percentage=pct, **{k: str(v) for k, v in weather.items()})
    ET.indent(routes, space='  ')
    return ET.tostring(routes, encoding='unicode')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spec')
    ap.add_argument('--host', default='localhost')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    spec = yaml.safe_load(open(args.spec))
    out = args.out or os.path.join('routes', spec['category'])
    os.makedirs(out, exist_ok=True)

    town = spec['map']
    client = carla.Client(args.host, args.port)
    client.set_timeout(600.0)
    world = client.get_world()
    want = town + '_Opt' if town in OPT else town
    if world.get_map().name.split('/')[-1] != want:
        world = client.load_world(want)
    s = world.get_settings()
    if s.synchronous_mode:   # a run stopped mid-route (after contact, at a time cap) leaves the server synchronous with
        # nobody ticking it; with the same town loaded nothing resets that, and wait_for_tick timed out (sig-0037, sig-0038,
        # overtake-0002 and slick-0024 got no verdict)
        s.synchronous_mode, s.fixed_delta_seconds = False, None
        world.apply_settings(s)
    for _ in range(3):   # right after a load the traffic lights may not be listed yet (junction routes look for them)
        world.wait_for_tick(30.0)
    cmap = world.get_map()
    length = float(spec['ego'].get('route_length_m', 200))
    loc_spec = spec.get('location', {})
    junction = None
    if loc_spec.get('kind') == 'junction':   # a route through one junction (categories 3 and 6)
        approach = float(loc_spec.get('approach_m', 90))
        jc = junction_paths(world, cmap, approach, float(loc_spec.get('exit_m', 60)), loc_spec.get('turn', 'straight'),
                            (loc_spec.get('signalized', True) if loc_spec.get('signalized') == 'none' else bool(loc_spec.get('signalized', True))), cross_straight=bool(loc_spec.get('cross_straight')),
                            native_stop_line=bool(loc_spec.get('native_stop_line')))
        if not jc:
            raise SystemExit('no {} {} junction route with {:.0f} m of approach on {}'.format(
                {'none': 'unsignalised'}.get(loc_spec.get('signalized'), 'signalised' if loc_spec.get('signalized', True) else 'any'), loc_spec.get('turn', 'straight'), approach, town))
        if loc_spec.get('avoid_starts'):   # junctions of earlier specs of the same kind: others first
            av = [carla.Location(float(x), float(y), 0.0) for x, y in loc_spec['avoid_starts']]
            away = [j for j in jc if all(carla.Location(j['path'][0].transform.location.x, j['path'][0].transform.location.y,
                                                        0.0).distance(a) > 100.0 for a in av)]
            print('{} of {} junction routes away from {} earlier places'.format(len(away), len(jc), len(av)))
            jc = away or jc
        junction = jc[int(loc_spec.get('pick', 0)) % len(jc)]
        cands, length = [junction['path']], len(junction['path']) * 2.0
    elif loc_spec.get('kind') == 'bend':   # a bend at cruise speed (slippery patches: the patch sits at its entry)
        bends = bend_paths(cmap, length, float(spec.get('trigger', {}).get('distance_from_start_m', 20)),
                           float(loc_spec.get('min_impact_m', 90)), float(loc_spec.get('min_turn_deg', 15)),
                           float(loc_spec.get('max_turn_deg', 60)), float(loc_spec.get('straight_before_m', 50)),
                           limits=speed_limits(town),
                           min_limit_kmh=float(loc_spec.get('min_speed_limit_kmh', 0)),
                           steady_before_m=float(loc_spec.get('steady_speed_before_m', 0)))
        if not bends:
            raise SystemExit('no {:.0f} m route on {} with a {}-{} deg bend at cruise speed'.format(
                length, town, loc_spec.get('min_turn_deg', 15), loc_spec.get('max_turn_deg', 60)))
        if loc_spec.get('turn_side') or loc_spec.get('one_lane_each_way'):
            # opt-in, so compiled routes stay put. turn_side: right | left, the bend's direction (CARLA's yaw grows
            # clockwise: a right-hand bend's signed turn is positive); a car that loses grip in a right-hand bend runs
            # wide to its left, across the oncoming lane. one_lane_each_way: the ego in the kerb-side lane, exactly one
            # oncoming lane beside it, through the bend (the slick's oncoming stream is that lane)
            trig = float(spec.get('trigger', {}).get('distance_from_start_m', 20))

            def side_ok(b):
                i = int(round((b[1] + trig) / 2.0))
                yaw = [p.transform.rotation.yaw for p in b[0]]
                signed = (yaw[min(i + 15, len(yaw) - 1)] - yaw[i] + 180.0) % 360.0 - 180.0
                want = loc_spec.get('turn_side')
                return not want or (signed > 0) == (want == 'right')

            def lanes_ok(b):
                if not loc_spec.get('one_lane_each_way'):
                    return True
                i = int(round((b[1] + trig) / 2.0))
                for wp in b[0][max(0, i - 15):i + 16:3]:
                    r, l = wp.get_right_lane(), wp.get_left_lane()
                    if r is not None and r.lane_type == carla.LaneType.Driving:
                        return False
                    if l is None or l.lane_type != carla.LaneType.Driving or l.lane_id * wp.lane_id > 0:
                        return False
                    o = l.get_right_lane()   # beyond the oncoming lane (its right: it runs the other way)
                    if o is not None and o.lane_type == carla.LaneType.Driving:
                        return False
                return True
            kept = [b for b in bends if side_ok(b) and lanes_ok(b)]
            print('{} bend candidates, {} {}-hand and one lane each way'.format(len(bends), len(kept), loc_spec.get('turn_side', 'any')))
            if not kept:
                raise SystemExit('no {}-hand bend with one lane each way on {}'.format(loc_spec.get('turn_side', 'any'), town))
            bends = kept
        if loc_spec.get('distinct_bends') or loc_spec.get('avoid_xy'):
            # distinct_bends: one candidate per bend (start points 25 m apart on one road reach the same bend: batch 2 had
            # 8 Town13 specs on one bend among 5 candidates, 27 Nov); avoid_xy: [[x, y], ...] places already used (patches
            # of earlier specs), no bend within 60 m of them. Both opt-in, so compiled routes stay put
            trig = float(spec.get('trigger', {}).get('distance_from_start_m', 20))
            avoid = [carla.Location(float(x), float(y), 0.0) for x, y in loc_spec.get('avoid_xy') or []]
            kept, at = [], []
            for b in bends:
                p = b[0][int(round((b[1] + trig) / 2.0))].transform.location
                flat = carla.Location(p.x, p.y, 0.0)
                if any(flat.distance(q) <= 60.0 for q in avoid):
                    continue
                if not loc_spec.get('distinct_bends') or all(flat.distance(q) > 60.0 for q in at):
                    kept.append(b)
                    at.append(flat)
            print('{} bend candidates, {} kept (distinct {}, {} places avoided)'.format(
                len(bends), len(kept), bool(loc_spec.get('distinct_bends')), len(avoid)))
            if not kept:
                raise SystemExit('no bend left on {} after distinct_bends / avoid_xy'.format(town))
            bends = kept
        if loc_spec.get('near_xy'):   # the bend whose start is nearest this [x, y] (tools/tri_probe.py's 'xy'), within 30 m
            trig = float(spec.get('trigger', {}).get('distance_from_start_m', 20))
            nx = carla.Location(float(loc_spec['near_xy'][0]), float(loc_spec['near_xy'][1]), 0.0)

            def _gap(b):
                p = b[0][min(len(b[0]) - 1, int(round((b[1] + trig) / 2.0)))].transform.location
                return carla.Location(p.x, p.y, 0.0).distance(nx)
            bends = sorted([b for b in bends if _gap(b) <= 30.0], key=_gap)[:1]
            if not bends:
                raise SystemExit('no bend on {} starts within 30 m of {}'.format(town, loc_spec['near_xy']))
        if loc_spec.get('hidden_from_m'):   # the hazard out of sight round the bend until hidden_from_m before it
            trig = float(spec.get('trigger', {}).get('distance_from_start_m', 20))
            off = float(loc_spec.get('patch_offset_m', 1.0))
            dmin = float(loc_spec['hidden_from_m'])
            kept = [b for b in bends if hidden_from(world, b[0], int(round((b[1] + off + trig) / 2.0)),
                                                    (dmin, dmin + 15.0, dmin + 30.0, dmin + 50.0))]
            print('{} bends, {} with the hazard out of sight from {:.0f} m'.format(len(bends), len(kept), dmin))
            if not kept:
                raise SystemExit('no bend on {} hides the hazard from {:.0f} m'.format(town, dmin))
            bends = kept
        cands = [b[0] for b in bends]
    elif loc_spec.get('kind') == 'via':   # a route through given points (via_xy: [[x, y], ...]) lane by lane: from the
        # first point's lane, following the lanes 2 m at a time, at each fork the branch whose next 50 m come nearest the
        # next point (a roundabout: points on its outer lane keep the route there); a point counts as passed within 2.5 m
        pts = [carla.Location(float(x), float(y), 0.0) for x, y in loc_spec['via_xy']]
        flat = lambda w: carla.Location(w.transform.location.x, w.transform.location.y, 0.0)
        cur = cmap.get_waypoint(pts[0])
        path, k = [cur], 1
        while k < len(pts) and len(path) < 1500:
            nxt = cur.next(2.0)
            if not nxt:
                break
            if len(nxt) > 1:
                def reach(c, tgt=pts[k], depth=25):   # the nearest the lanes from c come to tgt (best branch at each fork)
                    best = flat(c).distance(tgt)
                    if depth == 0 or best < 1.0:
                        return best
                    return min([best] + [reach(n2, tgt, depth - 1) for n2 in c.next(2.0)])
                nxt = sorted(nxt, key=reach)
            cur = nxt[0]
            path.append(cur)
            while k < len(pts) and flat(cur).distance(pts[k]) < 2.5:
                k += 1
        if k < len(pts):
            raise SystemExit('via route: point {} {} not reached'.format(k, loc_spec['via_xy'][k]))
        cands, length = [path], len(path) * 2.0
        print('via route: {} points, {:.0f} m'.format(len(path), length))
    else:
        # bend_before_deg (yellow works markings): the route may turn before the works, see works_road
        cands = straight_stretches(cmap, length, max_heading_change=max(20.0, float(loc_spec.get('bend_before_deg', 0)) + 15.0))
    # small towns (Town10HD) have no long straight stretch: shorten the route, never below the impact point + 20 m
    floor = float(spec.get('difficulty', {}).get('impact_distance_m', 50)) + float(spec.get('trigger', {}).get('distance_from_start_m', 20)) + 20.0
    while not cands and length - 10.0 >= floor and loc_spec.get('kind') != 'bend':
        length -= 10.0
        cands = straight_stretches(cmap, length)
    if not cands:
        raise SystemExit('no straight stretch of {} m on {} (tried down to {:.0f} m)'.format(spec['ego'].get('route_length_m'), town, length))
    if length != float(spec['ego'].get('route_length_m', 200)):
        print('route shortened to {:.0f} m on {}'.format(length, town))
    if loc_spec.get('avoid_starts'):   # places of earlier specs of the same kind: no route starting within 100 m of them
        av = [carla.Location(float(x), float(y), 0.0) for x, y in loc_spec['avoid_starts']]
        flat = lambda w: carla.Location(w.transform.location.x, w.transform.location.y, 0.0)
        if not junction:   # (junction routes: chosen among those away from them, above)
            kept = [c for c in cands if all(flat(c[0]).distance(a) > 100.0 for a in av)]
            print('{} of {} candidates away from {} earlier places'.format(len(kept), len(cands), len(av)))
            if kept:
                cands = kept
    if spec['ego'].get('lane') == 'rightmost':   # e.g. crossings from the right pavement: the shortest walk
        right = [c for c in cands if not (c[0].get_right_lane() and c[0].get_right_lane().lane_type == carla.LaneType.Driving)]
        if not right:
            raise SystemExit('no rightmost-lane stretch of {:.0f} m on {}'.format(length, town))
        cands = right
    if spec['ego'].get('lane') == 'next_to_rightmost':   # a multiple-threat crossing: a driving lane its way on the
        # ego's right, the rightmost (a van stops there), and a pavement beyond it within three lanes (the pedestrian's kerb)
        def nr(c):
            rl = c[0].get_right_lane()
            if rl is None or rl.lane_type != carla.LaneType.Driving or rl.lane_id * c[0].lane_id < 0:
                return False
            w = rl.get_right_lane()
            if w is not None and w.lane_type == carla.LaneType.Driving:
                return False
            for _ in range(3):   # (Town03, Town05: two narrow shoulders, then the pavement)
                if w is None:
                    return False
                if w.lane_type == carla.LaneType.Sidewalk:
                    return True
                w = w.get_right_lane()
            return False
        cands = [c for c in cands if nr(c)]
        if not cands:
            raise SystemExit('no stretch of {:.0f} m on {} in the lane next to the rightmost, a pavement beyond'.format(length, town))
    pick = 0 if junction else int(spec.get('location', {}).get('pick', 0)) % len(cands)
    blocking = [a for a in spec.get('actors') or [] if a.get('hazard', True) and (
                ((a.get('motion') or {}).get('type') in ('drop', 'static', 'follow_lane') and (a.get('place') or {}).get('lane', 'ego') == 'ego')
                # a prop crossing from the verge stops in the ego's lane (an animal stepping out): it blocks it too,
                # unless it crosses the whole road (across: true, a herd's animal, a delivery robot: no passing lane needed;
                # a prop with a rider, a wheelchair or an e-scooter, crosses it too, as scenarios/corner_scenario.py has it)
                or ((a.get('motion') or {}).get('type') == 'cross' and not str(a.get('asset', '')).startswith(('walker', 'vehicle'))
                    and not (a.get('motion') or {}).get('across') and not a.get('rider')))]
    carriers = [(a.get('motion') or {}).get('carrier', 'vehicle.sprinter.mercedes') for a in spec.get('actors') or []
                if (a.get('motion') or {}).get('source') == 'truck']
    need = 5.0 if any(c in TALL_CARRIERS for c in carriers) else 4.0

    def has_passing_lane(path):
        """A same-direction driving lane beside the ego's all along: the expert passes an object blocking its lane only
        by changing lane (load-0004, Town12: it stopped 4 m behind a pallet on a one-lane road until the time cap)."""
        for wp in path[::5]:
            if not any(nb is not None and nb.lane_type == carla.LaneType.Driving and nb.lane_id * wp.lane_id > 0
                       for nb in (wp.get_left_lane(), wp.get_right_lane())):
                return False
        return True

    reversing = [a for a in spec.get('actors') or [] if (a.get('motion') or {}).get('type') == 'reverse_out']
    buses = [a for a in spec.get('actors') or [] if (a.get('motion') or {}).get('type') == 'bus_depart']
    # a car parked in the lane right of the ego's (scenery, e.g. the van a child runs out from behind): a parking lane
    # there with room for it and pavement beyond (bus_room's test, shorter)
    parked = [a for a in spec.get('actors') or [] if (a.get('place') or {}).get('lane') == 'right'
              and str(a.get('asset', '')).startswith('vehicle.')
              and (a.get('motion') or {'type': 'static'})['type'] in ('static', 'door_open')   # (dooring: a parked car)
              and not (a.get('motion') or {}).get('in_lane')]   # (a van stopped in the driving lane at a zebra: no parking lane)
    overtaking = [a for a in spec.get('actors') or [] if (a.get('motion') or {}).get('type') == 'overtake']
    # a person riding across (a wheelchair, an e-scooter with a rider): only across a city street
    riders = [a for a in spec.get('actors') or [] if a.get('rider') and (a.get('motion') or {}).get('type') == 'cross']
    trig0 = float(spec.get('trigger', {}).get('distance_from_start_m', 20))
    # yellow works markings (category 6, motion works_shift): the ego in the inner of two lanes its way, the oncoming lane
    # right beside it (no median: the works move the oncoming traffic into the ego's lane), straight, no junction
    shifting = [a for a in spec.get('actors') or [] if (a.get('motion') or {}).get('type') == 'works_shift']
    # courtesy, a car parking ahead (motion park_ahead): a parking lane right of the ego's, with room at the slot
    parking = [a for a in spec.get('actors') or [] if (a.get('motion') or {}).get('type') == 'park_ahead']
    # courtesy, a traffic stop on the shoulder (motion moveover): the ego in the rightmost lane, a lane its way on its left
    # to move over into, a shoulder (or parking lane) at least 2.5 m wide on its right where the cars stand
    moving_over = [a for a in spec.get('actors') or [] if (a.get('motion') or {}).get('type') == 'moveover']
    # an overhead gantry of lane control signals (motion lane_signals): a lane its way to move into, a divided road (the
    # gantry's left post stands in the median), no junction from 150 m before it to 40 m after
    signalling = [a for a in spec.get('actors') or [] if (a.get('motion') or {}).get('type') == 'lane_signals']
    # scenario families (scenarios/families/): their own place tests, and those with a SPOT pick among distinct places
    famed = [a for a in spec.get('actors') or [] if (a.get('motion') or {}).get('type') in families.SUITABLE]
    spotted = [a for a in famed if a['motion']['type'] in families.SPOT]

    def kerb_side(wp, step, max_lanes=6):
        """(a Sidewalk lane reached, driving lanes passed) walking from wp lane by lane with step."""
        n, w = 0, wp
        for _ in range(max_lanes):
            w = step(w)
            if w is None:
                return False, n
            if w.lane_type == carla.LaneType.Sidewalk:
                return True, n
            if w.lane_type == carla.LaneType.Driving:
                n += 1
        return False, n

    def city_street(wp):
        """A street a person rides across: a sidewalk on both sides and at most two driving lanes each way (an e-scooter
        crossed a dual carriageway from a verge to a guard rail in Town12, escooter-0006, 29 Nov)."""
        ok_r, n_r = kerb_side(wp, lambda x: x.get_right_lane())
        same, w = 1 + n_r, wp
        while True:   # lanes left of the ego's that run its way
            nb = w.get_left_lane()
            if nb is None or nb.lane_type != carla.LaneType.Driving or nb.lane_id * wp.lane_id < 0:
                break
            same, w = same + 1, nb
        opp = w.get_left_lane()
        if opp is None or opp.lane_id * wp.lane_id > 0:   # a one-way street: the far kerb is on the left
            ok_l, n_o = kerb_side(w, lambda x: x.get_left_lane())
        else:   # through the oncoming lanes, whose right side is the far kerb
            ok_l, n_o = kerb_side(opp, lambda x: x.get_right_lane())
            n_o += 1 if opp.lane_type == carla.LaneType.Driving else 0
        return ok_r and ok_l and same <= 2 and n_o <= 2

    def two_lane_two_way(path):
        """One lane each way all along: the ego's left neighbour drives the other way, no same-direction lane beside
        it (an oncoming car overtaking comes into the ego's only lane); and straight all along, within 15 deg of its
        start (overtake-0003, Town07: an S-bend within the 20 deg end-to-end test, the pass happened round a bend)."""
        y0 = path[0].transform.rotation.yaw
        if any(abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 15.0 for wp in path):
            return False
        for wp in path[::5]:
            left, right = wp.get_left_lane(), wp.get_right_lane()
            if left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * wp.lane_id > 0:
                return False
            if right is not None and right.lane_type == carla.LaneType.Driving and right.lane_id * wp.lane_id > 0:
                return False
        return True

    def one_lane_each_way(path):
        """The ego's lane, the oncoming lane beside it, no same-direction lane (location two_way: the ego passes a
        closure in the oncoming lane, as Bench2Drive's ConstructionObstacleTwoWays; one-lane roadworks)."""
        for wp in path[::5]:
            left, right = wp.get_left_lane(), wp.get_right_lane()
            if left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * wp.lane_id > 0:
                return False
            if right is not None and right.lane_type == carla.LaneType.Driving and right.lane_id * wp.lane_id > 0:
                return False
        return True

    # the works section: from 60 m before the taper (the merge arrows, the sign) to the route's end
    works_from = 0
    if shifting:
        works_from = max(0, int((trig0 + float((shifting[0].get('place') or {}).get('along_m', 80.0)) - 60.0) / 2.0))

    def works_road(path):
        """Over the works section: two lanes the ego's way (the ego's the inner one) and an oncoming lane beside it, each
        at least 3 m wide, no junction, straight within 8 deg of the section's start."""
        sect = path[works_from:]
        if len(sect) < 10:
            return False
        straight = sect
        bb = float(loc_spec.get('bend_before_deg', 0) or 0)
        if bb:   # the taper just past a bend: straight from 10 m
            # before the taper on, and turning by at least bend_before_deg over the 50 m before that, so the taper and
            # the contraflow come into view only out of the bend
            ti = int((trig0 + float((shifting[0].get('place') or {}).get('along_m', 80.0))) / 2.0)
            if ti - 30 < 0 or ti >= len(path):
                return False
            straight = path[ti - 5:]
            turn = abs((path[ti - 5].transform.rotation.yaw - path[ti - 30].transform.rotation.yaw + 180) % 360 - 180)
            if not bb <= turn <= bb + 45.0:
                REJECT['works: no bend before the taper'] += 1
                return False
        y0 = straight[0].transform.rotation.yaw
        for wp in sect:
            if wp.is_junction:
                REJECT['works: junction or bend'] += 1
                return False
        for wp in straight:
            if abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 8.0:
                REJECT['works: junction or bend'] += 1
                return False
        for wp in sect[::3]:
            left, right = wp.get_left_lane(), wp.get_right_lane()
            if left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * wp.lane_id > 0:
                REJECT['works: no oncoming lane beside the ego'] += 1
                return False
            if right is None or right.lane_type != carla.LaneType.Driving or right.lane_id * wp.lane_id < 0:
                REJECT['works: no second lane the ego way'] += 1
                return False
            if min(wp.lane_width, left.lane_width, right.lane_width) < 3.0:
                REJECT['works: lane under 3 m'] += 1
                return False
        return True

    def suitable(path):   # cheap test first
        if blocking and loc_spec.get('two_way'):
            if not one_lane_each_way(path):
                return False
        elif blocking and not has_passing_lane(path):
            return False
        if overtaking and not two_lane_two_way(path):
            return False
        if shifting and not works_road(path):
            return False
        for a in moving_over:
            x0 = float((a.get('place') or {}).get('along_m', 100.0))
            i0, i1 = int((trig0 + x0 - 90.0) / 2.0), int((trig0 + x0 + 30.0) / 2.0)
            if i0 < 0 or i1 >= len(path):
                REJECT['moveover: past the stretch'] += 1
                return False
            for wp in path[i0:i1]:
                if wp.is_junction:
                    REJECT['moveover: junction near'] += 1
                    return False
            for wp in path[i0:i1:3]:
                left, right = wp.get_left_lane(), wp.get_right_lane()
                if left is None or left.lane_type != carla.LaneType.Driving or left.lane_id * wp.lane_id < 0:
                    REJECT['moveover: no lane its way on the left'] += 1
                    return False
                if right is None or right.lane_type not in (carla.LaneType.Shoulder, carla.LaneType.Parking) \
                        or right.lane_width < 2.5:
                    REJECT['moveover: no shoulder of 2.5 m on the right'] += 1
                    return False
        for a in signalling:
            x0 = float((a.get('place') or {}).get('along_m', 150.0))
            # (from the route's start when the gantry is nearer than 150 m to it)
            i0, i1 = max(0, int((trig0 + x0 - 150.0) / 2.0)), int((trig0 + x0 + 40.0) / 2.0)
            if i1 >= len(path):
                REJECT['gantry: past the stretch'] += 1
                return False
            if any(wp.is_junction for wp in path[i0:i1]):
                REJECT['gantry: junction near'] += 1
                return False
            for wp in path[i0:i1:5]:
                lft = wp.get_left_lane()
                if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id < 0:
                    REJECT['gantry: no lane its way on the left'] += 1
                    return False
                w = lft
                while w.get_left_lane() is not None and w.get_left_lane().lane_type == carla.LaneType.Driving \
                        and w.get_left_lane().lane_id * wp.lane_id > 0:
                    w = w.get_left_lane()
                o = w.get_left_lane()
                if o is not None and o.lane_type == carla.LaneType.Driving:   # the other way, right beside: undivided
                    REJECT['gantry: undivided road'] += 1
                    return False
        for a in parking:   # the slot and the two cars at its ends, in a parking lane, no junction near
            m = a.get('motion') or {}
            stop, slot = float(m.get('stop_m', 80.0)), float(m.get('slot_m', 8.0))
            i = int((trig0 + stop - 0.5 * slot - 4.0) / 2.0)
            if i + 12 >= len(path) or any(w.is_junction for w in path[max(0, i - 30):i + 12]):
                REJECT['parking: junction near the slot or past the stretch'] += 1
                return False
            side = path[i].get_right_lane()
            if side is not None and side.lane_width > 3.2:   # a row of bays before a car park (Town15's are 5 m): no
                REJECT['parking: lane wider than 3.2 m (bays)'] += 1   # kerbside space to reverse into (30 Nov)
                return False
            if bus_room(world, path[i], length=slot + 2 * 4.8 + 2.0, min_width=2.2) is False:
                return False
        for a in reversing:   # room beside the lane for the parked car, at its spot
            m = a.get('motion') or {}
            i = int((trig0 + float((a.get('place') or {}).get('along_m', 40.0))) / 2.0)
            if i >= len(path):
                return False
            ang = float(m.get('angle_deg', 90.0))
            import math as _m
            depth = 4.9 * _m.sin(_m.radians(ang)) + 0.8   # the car's reach away from the road, and a little more
            if side_room(world, path[i], ang, depth, float(m.get('start_gap_m', 0.6))) is False:
                return False
        for a in buses:   # a parking lane right of the ego's at the stop, room for the bus, pavement beyond it
            i = int((trig0 + float((a.get('place') or {}).get('along_m', 60.0))) / 2.0)
            if i >= len(path) or path[i].is_junction:
                REJECT['spot past the stretch or in a junction'] += 1
                return False
            # a 2.3 m minibus in a 2.5 m parking lane (Town12, Town13) leaned into the ego's lane: the expert queued behind
            # it and controls timed out (29 Nov); 3 m and more (Town15's are 5 m)
            if bus_room(world, path[i], min_width=3.0) is False:
                return False
        for a in riders:
            i = int((trig0 + float((a.get('place') or {}).get('along_m', 50.0))) / 2.0)
            if i >= len(path) or path[i].is_junction:
                REJECT['spot past the stretch or in a junction'] += 1
                return False
            if not city_street(path[i]):
                REJECT['no city street to ride across'] += 1
                return False
        for a in parked:
            i = int((trig0 + float((a.get('place') or {}).get('along_m', 60.0))) / 2.0)
            if i >= len(path) or path[i].is_junction:
                REJECT['spot past the stretch or in a junction'] += 1
                return False
            if bus_room(world, path[i], length=7.0) is False:
                return False
        for a in famed:
            if not families.SUITABLE[a['motion']['type']](world, path, a, trig0, REJECT):
                return False
        # a load rides a vehicle along the route: it must fit under everything above the road
        return not carriers or (overhead_clearance(world, path) or need) >= need

    if (shifting or parking or moving_over or signalling or spotted) and not junction:
        # suitable stretches are rare (one road of Town13 for three works specs, one of Town12 for eight parking ones,
        # 30 Nov): all of them, then one per place (the spot 250 m apart at least), the spec's pick among those
        if shifting:
            spot = works_from
        elif moving_over:
            spot = int((trig0 + float((moving_over[0].get('place') or {}).get('along_m', 100.0))) / 2.0)
        elif spotted:   # a family's place (scenarios/families/: SPOT)
            spot = int(families.SPOT[spotted[0]['motion']['type']](spotted[0], trig0))
        elif signalling:   # the gantry (three specs of Town04 had one stretch, 1 Dec)
            spot = int((trig0 + float((signalling[0].get('place') or {}).get('along_m', 150.0))) / 2.0)
        else:
            pm = parking[0].get('motion') or {}
            spot = int((trig0 + float(pm.get('stop_m', 80.0)) - 0.5 * float(pm.get('slot_m', 8.0)) - 4.0) / 2.0)
        good = [i for i in range(len(cands)) if len(cands[i]) > spot and suitable(cands[i])]
        places = []
        for i in good:
            q = cands[i][spot].transform.location
            if all(q.distance(cands[j][spot].transform.location) > 250.0 for j in places):
                places.append(i)
        if not places:
            raise SystemExit('no stretch of {:.0f} m on {} for it ({})'.format(length, town, dict(REJECT)))
        pick = places[int(loc_spec.get('pick', 0)) % len(places)]
        if spotted and spotted[0]['motion']['type'] in families.VERIFY:   # a family's costly test (the ground along a
            # railway's corridor): on the picked place, then the next ones, not on every candidate
            k0, test = places.index(pick), families.VERIFY[spotted[0]['motion']['type']]
            for k in range(len(places)):
                i = places[(k0 + k) % len(places)]
                if test(world, cands[i], spotted[0], trig0, REJECT):
                    if k:
                        print('{} place(s) from pick failed the family check: took stretch {}'.format(k, i))
                    pick = i
                    break
            else:
                raise SystemExit('no place on {} passes the {} check ({})'.format(town, spotted[0]['motion']['type'], dict(REJECT)))
        print('{}: {} suitable stretches, {} distinct places, took stretch {}'.format(
            'works' if shifting else 'moveover' if moving_over else spotted[0]['motion']['type'] if spotted else 'gantry' if signalling
            else 'parking', len(good), len(places), pick))
    elif (blocking or carriers or reversing or overtaking or buses or parked or riders or parking or signalling or famed) and not junction:   # the picked stretch or the next suitable one (testing them all took
        # Town12's thousands of stretches past the time limit)
        for k in range(len(cands)):
            i = (pick + k) % len(cands)
            if suitable(cands[i]):
                if k:
                    print('{} stretch(es) from pick {} unsuitable (no passing lane or no room above the road): took stretch {}'.format(k, pick, i))
                pick = i
                break
        else:
            raise SystemExit('no stretch of {:.0f} m on {} with a passing lane and room above the road{}'.format(
                length, town, ' ({})'.format(dict(REJECT)) if REJECT else ''))
    path = cands[pick]
    trig_m = float(spec.get('trigger', {}).get('distance_from_start_m', 20))
    feature = None
    if loc_spec.get('kind') in FEATURE_KINDS:   # a stretch whose landing point has a real tree, bridge or slope
        fm = feature_matches(world, cands, loc_spec['kind'], trig_m, float(loc_spec.get('min_impact_m', 35)))
        if not fm:
            raise SystemExit('no straight stretch of {:.0f} m on {} with a {} at its landing point'.format(length, town, loc_spec['kind']))
        pick = int(loc_spec.get('pick', 0)) % len(fm)
        path, impact_m, side = fm[pick]
        feature = {'kind': loc_spec['kind'], 'impact_m': impact_m, 'side': side, 'matches': len(fm)}
    elif loc_spec.get('kind') == 'bend':   # the first actor (the patch) centred patch_offset_m past the bend's start
        path, bend_m, turn, lim = bends[pick]
        b0 = path[min(len(path) - 1, int(round((bend_m + trig_m) / 2.0)))].transform.location
        feature = {'kind': 'bend', 'impact_m': round(bend_m + float(loc_spec.get('patch_offset_m', 1.0)), 1), 'side': None,
                   'matches': len(bends), 'turn_deg': turn, 'speed_limit_kmh': lim, 'xy': [round(b0.x, 1), round(b0.y, 1)]}
    trigger = path[min(len(path) - 1, int(trig_m / 2.0))].transform

    weather = spec.get('weather', 'ClearNoon')
    weather = WEATHERS[weather] if isinstance(weather, str) else weather
    act = spec['actors'][0]
    if spec['scenario_type'] == 'CornerScenario':   # generic runtime: the actors travel as JSON in the route
        payload = {'spec_id': spec['id'], 'actors': spec['actors']}
        if spec.get('traffic'):   # background traffic options (traffic.behind: false), only when set: others compile as before
            payload['traffic'] = spec['traffic']
        if junction:   # the runtime finds the junction's lights and centre from it
            payload['junction_id'] = junction['junction_id']
        if feature:    # the first actor lands where the feature is, on its side
            acts = json.loads(json.dumps(spec['actors']))
            acts[0].setdefault('place', {})['along_m'] = feature['impact_m']
            if feature['side'] is not None:
                acts[0].setdefault('motion', {})['side'] = 'right' if feature['side'] > 0 else 'left'
            payload['actors'] = acts
        params = {'spec': json.dumps(payload, separators=(',', ':'))}
    else:
        params = falling_object_params(spec, act)
    num = int(''.join(c for c in spec['id'] if c.isdigit()) or 0)
    scen = {'name': '{}_{}'.format(spec['scenario_type'], num), 'type': spec['scenario_type'], 'params': params,
            'trigger': trigger}
    # no keypoint inside a junction: there the connectors overlap, a keypoint snaps to whichever is nearest (often a turn
    # the route does not take), and the leaderboard's route planner loops round the block to pass through it (a 180 m
    # junction route became 1.26 km). Between the last point before and the first after, it takes the one connector.
    keys = [w for w in path if not w.is_junction] if junction else path
    if loc_spec.get('kind') == 'via':   # a roundabout is junctions all round, its connectors overlapping: keep a point only
        # if the leaderboard's planner goes there from the last kept one along the route (not round the block: wrongway_rb-0001
        # had 5.1 km for a 208 m route), as it will read it (to 0.1 m)
        sys.path.insert(0, os.path.join(os.environ.get('CARLA_ROOT', '/workspace'), 'PythonAPI', 'carla'))
        from agents.navigation.global_route_planner import GlobalRoutePlanner
        grp = GlobalRoutePlanner(cmap, 1.0)
        r1 = lambda w: carla.Location(round(w.transform.location.x, 1), round(w.transform.location.y, 1), round(w.transform.location.z, 1))
        keys, last = [path[0]], 0
        for i in range(1, len(path)):
            sn = cmap.get_waypoint(r1(path[i]))
            if sn is None or (sn.road_id, sn.lane_id) != (path[i].road_id, path[i].lane_id):
                continue
            hop = len(grp.trace_route(r1(path[last]), r1(path[i])))
            if hop <= 2.0 * (i - last) + 6:
                keys.append(path[i])
                last = i
        print('via route: {} of {} points kept as keypoints'.format(len(keys), len(path)))
    with open(os.path.join(out, spec['id'] + '.xml'), 'w') as f:
        f.write(route_xml(900000 + num, town, keys, weather, scen))
    twin_scen = None
    if junction and spec['scenario_type'] == 'CornerScenario':   # no actors, the same junction handling (background traffic)
        twin_scen = dict(scen, params={'spec': json.dumps({'spec_id': spec['id'] + '-twin', 'actors': [],
                                                           'junction_id': junction['junction_id']}, separators=(',', ':'))})
    with open(os.path.join(out, spec['id'] + '_twin.xml'), 'w') as f:
        f.write(route_xml(950000 + num, town, keys, weather, twin_scen))
    s0 = path[0].transform.location
    spec['compiled'] = {'route_length_m': length, 'candidates': len(cands), 'pick': pick, 'start': [round(s0.x, 1), round(s0.y, 1), round(s0.z, 1)],
                        'road_id': path[0].road_id, 'lane_id': path[0].lane_id, 'route_xml': os.path.join(out, spec['id'] + '.xml'),
                        'twin_xml': os.path.join(out, spec['id'] + '_twin.xml')}
    if feature:
        spec['compiled'].update(feature=feature['kind'], impact_after_trigger_m=feature['impact_m'],
                                feature_side=feature['side'], feature_matches=feature['matches'])
        if feature['kind'] == 'bend':
            spec['compiled'].update(bend_turn_deg=feature['turn_deg'], speed_limit_kmh=feature['speed_limit_kmh'],
                                    bend_xy=feature['xy'])
    if junction:
        spec['compiled'].update(junction_id=junction['junction_id'], turn=junction['turn'],
                                junction_after_m=junction['entry_index'] * 2.0, junction_candidates=len(jc))
    spec['status'] = 'built'
    with open(args.spec, 'w') as f:
        yaml.safe_dump(spec, f, sort_keys=False)
    print('compiled', spec['id'], spec['compiled'])


if __name__ == '__main__':
    main()
