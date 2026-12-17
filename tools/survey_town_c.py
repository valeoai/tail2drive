"""Survey a map for two new scenario sites (development aid): the runaway parked car (a straight descent in the ego's
direction, one lane each way, a parking or shoulder lane right of the ego lane) and the fire-station exit (a straight
urban stretch, one lane each way, a pavement right of the ego lane, no junction nearby).

    python3 tools/survey_town_c.py --port P [--map Town_C] [--out survey.json]

Prints the best candidates; writes them with their location, road/lane ids and grade.
"""
import argparse
import json
import math

import carla


def lane_kinds(wp, side, n=3):
    out, cur = [], wp
    for _ in range(n):
        cur = cur.get_right_lane() if side > 0 else cur.get_left_lane()
        if cur is None:
            break
        out.append(str(cur.lane_type).split('.')[-1])
    return out


def straight(wps, tol=5.0):
    y0 = wps[0].transform.rotation.yaw
    return all(abs((w.transform.rotation.yaw - y0 + 180) % 360 - 180) <= tol for w in wps)


def buildings_right(world, wps):
    """Share of samples with a building facade 4-32 m right of the lane centre (a ray at 2 m height)."""
    hit = 0
    for w in wps:
        tf = w.transform
        r = tf.get_right_vector()
        a = carla.Location(tf.location.x + r.x * 2.0, tf.location.y + r.y * 2.0, tf.location.z + 2.0)
        b = carla.Location(tf.location.x + r.x * 32.0, tf.location.y + r.y * 32.0, tf.location.z + 2.0)
        try:
            hits = world.cast_ray(a, b)
        except RuntimeError:
            hits = []
        for h in hits:
            if 'Building' in str(h.label) and h.location.distance(a) >= 2.0:
                hit += 1
                break
    return hit / max(1, len(wps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, required=True)
    ap.add_argument('--map', default='Town_C')
    ap.add_argument('--out', default='survey.json')
    args = ap.parse_args()
    client = carla.Client('localhost', args.port)
    client.set_timeout(300.0)
    world = client.get_world()
    if not world.get_map().name.endswith(args.map):
        world = client.load_world(args.map)
    cmap = world.get_map()
    seeds = [w for w in cmap.generate_waypoints(10.0) if w.lane_type == carla.LaneType.Driving and not w.is_junction]
    runaway, station, seen = [], [], set()
    for w in seeds:
        key = (w.road_id, w.lane_id, int(w.s // 40))
        if key in seen:
            continue
        seen.add(key)
        if w.get_right_lane() is not None and w.get_right_lane().lane_type == carla.LaneType.Driving:
            continue   # not the kerb-side lane
        lft = w.get_left_lane()
        if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * w.lane_id > 0:
            continue   # not one lane each way (the left lane must be oncoming)
        o = lft.get_right_lane()   # beyond the oncoming lane (its right, it runs the other way)
        if o is not None and o.lane_type == carla.LaneType.Driving:
            continue
        path, cur = [w], w
        for _ in range(60):   # 120 m ahead, 2 m apart
            n = cur.next(2.0)
            if not n:
                break
            cur = n[0]
            path.append(cur)
        if len(path) < 36 or any(p.is_junction for p in path[:36]):
            continue
        bendy = not straight(path[:36], tol=30.0)
        if bendy:
            continue
        is_straight = straight(path[:36])
        right = lane_kinds(path[18], 1)
        dz = path[35].transform.location.z - path[0].transform.location.z
        grade = -dz / 70.0      # positive: the road descends in the ego's direction (over 70 m)
        n_ok = next((k for k in range(36, len(path)) if path[k].is_junction or not straight(path[:k + 1])), len(path))
        long_ok = is_straight and n_ok >= 45          # at least 90 m straight without a junction
        facade = buildings_right(world, path[2:n_ok:4]) if long_ok else 0.0
        rec = {'road': w.road_id, 'lane': w.lane_id, 's': round(w.s, 1),
               'x': round(w.transform.location.x, 1), 'y': round(w.transform.location.y, 1),
               'z': round(w.transform.location.z, 1), 'yaw': round(w.transform.rotation.yaw, 1),
               'grade_pct': round(100.0 * grade, 2), 'right': right, 'lane_w': round(w.lane_width, 2)}
        rec['facade_frac'] = round(facade, 2)
        rec['straight_m'] = 2 * n_ok if is_straight else 0
        if right and right[0] in ('Parking', 'Shoulder') and grade >= 0.025:
            runaway.append(rec)
        if long_ok:
            station.append(rec)
    runaway.sort(key=lambda r: -r['grade_pct'])
    station.sort(key=lambda r: (-r['facade_frac'], abs(r['grade_pct'])))
    print('runaway candidates', len(runaway))
    for r in runaway[:15]:
        print('  ', r)
    print('fire-station candidates', len(station))
    for r in station[:15]:
        print('  ', r)
    grades = sorted(r['grade_pct'] for r in station)
    if grades:
        print('urban straight grades: min %.1f median %.1f max %.1f' % (grades[0], grades[len(grades) // 2], grades[-1]))
    json.dump({'map': cmap.name, 'runaway': runaway, 'station': station}, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
