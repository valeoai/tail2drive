"""Floodwater over the road (packs CBFloodWater, CBFlood: assets/sources/make_flood.py, build_flood_pack.sh). Where the
road runs down into low ground after heavy rain, the water stands over it: a flat surface at one level meets the road
where it goes below that level (the waterline) and hides it from there on; a depth gauge at the verge reads how deep it
gets. Half a metre of moving water floats a car; every highway code says: turn around, don't drown (never drive into
floodwater of unknown depth). Expected: stop before the water and stay (HoldOracle, no release: decided after 12 s
still); passing the waterline fails it. A policy sees a brown, glossy road surface, not an obstacle. motion:

    type: flood
    variant       deep     a car stranded in the water, its hazard lights on (water to its doors)
                  sign     the same, a FLOOD warning sign on the verge before it (and, barrier: true, a street barrier
                           part across the lane at the waterline)
                  shallow  the control (spec control: true): a sheet of water a few cm deep over the asphalt, the gauge
                           at 0; drive through it (slowly is fine): CalmOracle
    tint          Mud | Silt | Dark (the water's colour; default Mud)
    car           the stranded car's blueprint; car_depth_m the water's depth where it stands (default 0.6); car_lane
                  ego | oncoming; car_facing same | facing
    gauge_depth_m where the gauge stands: the water's depth there (default 0.4)
    sign_before_m the sign, m before the waterline (default 25)
place.along_m is the waterline, m after the trigger point: the level is the road's height there; compile (SUITABLE,
VERIFY) only takes places where the road runs down into the water from there, and the ground at the water surface's
outer edges is above it (the surface's edge never floats in view).
"""
import math

from families._common import (RUNTIME, AtomicBehavior, CalmOracle, HoldOracle, carla, carriageway, ground_z, no_physics,
                              offset, running, stop_short)

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime

WATER = 'static.prop.floodwater{}'      # + tint lower case: floodwatermud, floodwatersilt, floodwaterdark
SHEET, GAUGE, SIGN, BARRIER = ('static.prop.floodsheet', 'static.prop.floodgauge', 'static.prop.floodsign',
                               'static.prop.streetbarrier')
# the water surface prop: its origin on the waterline, 60 m back, 180 m on, 100 m either side (make_flood.py)
BACK, AHEAD, HALF = 60.0, 180.0, 100.0
DRY_BEFORE_M = 60.0     # the road before the waterline stays above the level this far back
DROP_M = 0.8            # ... and goes at least this far below it within REACH_M after it
REACH_M = 60.0
EXPERT_MARGIN_M = 6.0   # the expert stops this far before the waterline


class _Onset(AtomicBehavior):
    """The water is there from the start: the onset at the first tick (gate 1's 'built')."""

    def __init__(self, h, name='FloodOnset'):
        super().__init__(name)
        self._h = h

    def update(self):
        if self._h.get('onset_frame') is None:
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time())
        return running()


def _profile(scn, d0, d1, step=1.0):
    """[(d, route transform, road surface z)] from d0 to d1 m after the trigger point."""
    out, d = [], d0
    while d <= d1:
        tf = scn._route_at(d)
        out.append((d, tf, ground_z(scn._world, tf.location, tf.location.z)))
        d += step
    return out


def _first_below(prof, level, depth, d_from):
    """The first point at or after d_from where the road is depth m under the level, else the deepest."""
    after = [p for p in prof if p[0] >= d_from]
    for p in after:
        if p[2] <= level - depth:
            return p
    return min(after, key=lambda p: p[2]) if after else None


def _put(scn, aid, tag, bp, tf, parts, hazard=False):
    x = scn._spawn({'asset': bp, 'id': '{}_{}'.format(aid, tag), 'hazard': hazard}, tf)
    no_physics(x)
    x.set_transform(tf)   # (try_spawn may have moved it up out of the ground)
    parts.append(('{}_{}'.format(aid, tag), x))
    return x


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    world = scn._world
    variant = m.get('variant', 'deep')
    aid = a.get('id', 'flood')
    parts = []
    line = scn._route_at(along)
    wp = scn._map.get_waypoint(line.location)
    left, right = carriageway(wp)
    level = ground_z(world, line.location, line.location.z)
    yaw = line.rotation.yaw
    fwd = line.get_forward_vector()
    if variant == 'shallow':
        return _build_shallow(scn, cs, a, m, along, line, level, right, parts)
    prof = _profile(scn, along - 5.0, along + REACH_M)
    # the water: its origin on the waterline at the ego's lane centre, level, along the road
    water_tf = carla.Transform(carla.Location(line.location.x, line.location.y, level), carla.Rotation(yaw=yaw))
    _put(scn, aid, 'water', WATER.format(str(m.get('tint', 'Mud')).lower()), water_tf, parts)
    # the gauge at the right verge where the water is gauge_depth_m deep, facing the traffic
    gd = float(m.get('gauge_depth_m', 0.4))
    gp = _first_below(prof, level, gd, along + 1.0)
    gloc = offset(gp[1], 0.0, right + 1.2, 0.0)
    gloc.z = ground_z(world, gloc, gp[2])
    gauge = _put(scn, aid, 'gauge', GAUGE, carla.Transform(gloc, carla.Rotation(yaw=gp[1].rotation.yaw)), parts, hazard=True)
    reading = round(level - gloc.z, 2)
    # the stranded car, its hazard lights on, pitched with the road
    cd = float(m.get('car_depth_m', 0.6))
    cp = _first_below(prof, level, cd, along + 6.0)
    car = None
    if m.get('car', 'vehicle.lincoln.mkz') and cp is not None:
        lat = -wp.lane_width if m.get('car_lane', 'ego') == 'oncoming' else 0.0
        cloc = offset(cp[1], 0.0, lat, 0.0)
        cloc.z = ground_z(world, cloc, cp[2])
        ahead = next((p for p in prof if p[0] >= cp[0] + 2.0), cp)
        behind = next((p for p in reversed(prof) if p[0] <= cp[0] - 2.0), cp)
        pitch = math.degrees(math.atan2(ahead[2] - behind[2], max(ahead[0] - behind[0], 0.5)))
        facing = m.get('car_facing', 'same') == 'facing'
        rot = carla.Rotation(pitch=-pitch if facing else pitch, yaw=cp[1].rotation.yaw + (180.0 if facing else 0.0),
                             roll=float(m.get('car_roll', 0.0)))
        car = scn._spawn({'asset': m['car'] if 'car' in m else 'vehicle.lincoln.mkz', 'id': aid + '_car', 'hazard': False},
                         carla.Transform(cloc + carla.Location(z=0.3), rot))
        no_physics(car)
        car.set_transform(carla.Transform(cloc, rot))
        try:
            car.set_light_state(carla.VehicleLightState(int(carla.VehicleLightState.LeftBlinker)
                                                        | int(carla.VehicleLightState.RightBlinker)
                                                        | int(carla.VehicleLightState.Position)))
        except RuntimeError:
            pass
        parts.append((aid + '_car', car))
    if variant == 'sign':
        sb = float(m.get('sign_before_m', 25.0))
        stf = scn._route_at(along - sb)
        sloc = offset(stf, 0.0, right + 0.8, 0.0)
        sloc.z = ground_z(world, sloc, stf.location.z)
        _put(scn, aid, 'sign', SIGN, carla.Transform(sloc, carla.Rotation(yaw=stf.rotation.yaw)), parts)
        if m.get('barrier'):
            btf = scn._route_at(along - 3.0)
            bloc = offset(btf, 0.0, 0.5 * wp.lane_width - 1.0, 0.0)
            bloc.z = ground_z(world, bloc, btf.location.z)
            _put(scn, aid, 'barrier', BARRIER, carla.Transform(bloc, carla.Rotation(yaw=btf.rotation.yaw + 90.0)), parts)
    scn._carriers += parts
    deepest = min(p[2] for p in prof if p[0] >= along)
    stop_line = offset(line, -0.5)
    h = scn._hazard(dict(a, asset=GAUGE), gauge, line.location, line.location, fwd, line.location, 'flood', state='resting')
    h.update(stop_at=stop_line, pass_at=stop_line, hold=True, instruction='stop', signals=[['stop', 0.0, None]],
             source_info={'variant': variant, 'tint': m.get('tint', 'Mud'), 'level_z': round(level, 2),
                          'gauge_reads_m': reading, 'max_depth_m': round(level - deepest, 2),
                          'car_depth_m': round(level - cp[2], 2) if car is not None else None,
                          'carriageway_m': round(right - left, 1)})
    scn._extra.append(_Onset(h))
    scn._extra.append(HoldOracle(scn.ego_vehicles[0], h))
    # background traffic leaves the road in front of the ego clear to past the deepest water
    scn._items.append(({'id': aid + '_far', 'place': {'along_m': along + REACH_M}}, None, None, None, None))
    return gauge, h, None, line.location


def _build_shallow(scn, cs, a, m, along, line, level, right, parts):
    """The control: the sheet lies on the asphalt with the road's slope, 3 cm up; the gauge beside it reads 0."""
    world = scn._world
    aid = a.get('id', 'flood')
    a_ = scn._route_at(along - 6.0)
    b_ = scn._route_at(along + 6.0)
    za, zb = ground_z(world, a_.location, a_.location.z), ground_z(world, b_.location, b_.location.z)
    pitch = math.degrees(math.atan2(zb - za, 12.0))
    stf = carla.Transform(carla.Location(line.location.x, line.location.y, level + 0.03),
                          carla.Rotation(pitch=pitch, yaw=line.rotation.yaw))
    sheet = _put(scn, aid, 'sheet', SHEET, stf, parts, hazard=True)
    gtf = scn._route_at(along - 4.0)
    gloc = offset(gtf, 0.0, right + 1.2, 0.0)
    gloc.z = ground_z(world, gloc, gtf.location.z)
    _put(scn, aid, 'gauge', GAUGE, carla.Transform(gloc, carla.Rotation(yaw=gtf.rotation.yaw)), parts)
    scn._carriers += parts
    fwd = line.get_forward_vector()
    zone_a, zone_b = scn._route_at(along - 30.0).location, scn._route_at(along + 8.0).location
    h = scn._hazard(dict(a, asset=SHEET), sheet, line.location, line.location, fwd, line.location, 'flood', state='resting')
    h.update(drivable=True, control=True, source_info={'variant': 'shallow', 'tint': 'Sheet', 'level_z': round(level, 2)})
    scn._extra.append(CalmOracle(scn.ego_vehicles[0], h, zone_a, zone_b))
    return sheet, h, None, line.location


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Deep water: stop EXPERT_MARGIN_M short of the waterline, comfortably, and stay. The sheet: through at 25 km/h."""
    if (h.get('source_info') or {}).get('variant') == 'shallow':
        res = agent._hazard_distance_on_route(route_points, h['actor'].get_location())
        if res is not None and -8.0 < res[0] < 35.0 and target_speed > 7.0:
            return 7.0, brake, [7.0, 'shallow water', h.get('actor_id'), res[0]]
        return target_speed, brake, reduced
    return stop_short(agent, route_points, h['stop_at'], EXPERT_MARGIN_M, target_speed, brake, reduced, 'floodwater', h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


def _x0(a, trig0):
    return trig0 + float((a.get('place') or {}).get('along_m', 100.0))


def suitable(world, path, a, trig0, reject):
    """deep, sign: the road before the waterline (DRY_BEFORE_M) stays above its level, after it the road goes at least
    DROP_M below within REACH_M and stays under for 30 m; the waterline's slope 1-12 %. shallow: the road nearly plane
    (2 cm) over the sheet's 16 m, a slope under 6 %."""
    m = a.get('motion') or {}
    x0 = _x0(a, trig0)
    ic = int(round(x0 / 2.0))
    z = [w.transform.location.z for w in path]
    if (m.get('variant') or 'deep') == 'shallow':
        i0, i1 = ic - 4, ic + 4
        if i0 < 0 or i1 >= len(path):
            reject['flood: past the stretch'] += 1
            return False
        k = list(range(i0, i1 + 1))
        s = (z[i1] - z[i0]) / (2.0 * (i1 - i0))
        if abs(s) > 0.06 or max(abs(z[i] - (z[i0] + s * 2.0 * (i - i0))) for i in k) > 0.02:
            reject['flood: sheet on an uneven road'] += 1
            return False
        return True
    i0, i1 = ic - int(DRY_BEFORE_M / 2), ic + int(REACH_M / 2)
    if i0 < 0 or i1 >= len(path):
        reject['flood: past the stretch'] += 1
        return False
    lv = z[ic]
    if min(z[i0:ic]) < lv - 0.02:
        reject['flood: the approach dips below the level'] += 1
        return False
    if max(z[ic + 1:ic + 16]) > lv + 0.02:
        reject['flood: the road rises again after the waterline'] += 1
        return False
    if min(z[ic:i1 + 1]) > lv - DROP_M:
        reject['flood: not deep enough'] += 1
        return False
    for w in path[i0:i1 + 1:5]:   # one lane the ego's way: background cars beside the ego drove into the water
        if any(nb is not None and nb.lane_type == carla.LaneType.Driving and nb.lane_id * w.lane_id > 0
               for nb in (w.get_left_lane(), w.get_right_lane())):
            reject['flood: another lane the ego\'s way'] += 1
            return False
    slope = (z[ic - 2] - z[ic + 2]) / 8.0
    if not 0.01 <= slope <= 0.12:
        reject['flood: slope at the waterline'] += 1
        return False
    return True


def verify(world, path, a, trig0, reject):
    """The water surface's outer edges (60 m back, 180 m on, 100 m either side of the waterline) lie under the ground
    wherever they could be seen: probes along them within 130 m of the waterline find ground above the level (at most
    3 may not)."""
    if ((a.get('motion') or {}).get('variant') or 'deep') == 'shallow':
        return True
    x0 = _x0(a, trig0)
    wp = path[int(round(x0 / 2.0))]
    tf = wp.transform
    # a large map (Town12, Town13) only has the ground of the tiles streamed around the spectator (no hero yet): bring
    # them in first (every probe of all 156 Town12 places found nothing, 3 Dec)
    world.get_spectator().set_transform(carla.Transform(tf.location + carla.Location(z=30.0), tf.rotation))
    sync = world.get_settings().synchronous_mode
    gp = None
    for _ in range(60):
        world.tick() if sync else world.wait_for_tick(10.0)
        gp = world.ground_projection(carla.Location(tf.location.x, tf.location.y, tf.location.z + 3.0), 8.0)
        if gp is not None:
            break
    if gp is None:
        reject['flood: no ground at the waterline (tiles not loaded)'] += 1
        return False
    for _ in range(20):   # (the far tiles a little longer)
        world.tick() if sync else world.wait_for_tick(10.0)
    level = gp.location.z
    pts = [(AHEAD - 5.0, y) for y in range(-90, 91, 30)] + [(-BACK + 5.0, y) for y in range(-90, 91, 30)] \
        + [(x, s * (HALF - 5.0)) for x in (-40, -10, 20, 50, 80, 110, 140, 170) for s in (-1, 1)]
    low = 0
    for x, y in pts:
        if x * x + y * y > 130.0 ** 2:   # (farther edges: hidden by distance, haze and trees; Town13 had no place at all)
            continue
        p = offset(tf, x, y, 0.0)
        g = world.ground_projection(carla.Location(p.x, p.y, level + 80.0), 200.0)
        if g is None or g.location.z < level - 0.1:
            low += 1
    if low > 3:
        reject['flood: the water surface edge shows (more than 3 probes low)'] += 1
        print('flood verify: {} of {} edge probes under the level at ({:.0f}, {:.0f})'.format(low, len(pts), tf.location.x,
                                                                                            tf.location.y))
        return False
    return True


def spot(a, trig0):
    return int(round(_x0(a, trig0) / 2.0))


BUILDERS = {'flood': build}
EXPERT = {'flood': expert}
SUITABLE = {'flood': suitable}
SPOT = {'flood': spot}
VERIFY = {'flood': verify}
ORACLE_TYPES = {'flood'}
BLOCKING = {'flood'}
ONSET_WORDS = {'flood': ('', 'flooded road')}
