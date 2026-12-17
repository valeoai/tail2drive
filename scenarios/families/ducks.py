"""A mother duck leading her ducklings across the road (unusual road users). On a country road by a lake, a mallard hen
and her eight ducklings (pack CBDucks: assets/sources/make_ducks.py) wait in the verge on the ego's right. As the ego
comes, the hen sets off across the road towards the water at a waddle, the ducklings in a line behind her, the last one
lagging. They take no notice of the car: a duck that would walk into it stops and waits. A DUCKS CROSSING sign stands
sign_m before the place.

The right response is to slow for the small birds on the road and stop until the last one is across. Touching any duck
is a hit. The ducks are a few centimetres to a third of a metre tall: the policy camera sees them late, if at all. The
expert stops STOP_BEFORE_M before the crossing line from when the hen sets off until the last duckling is off the
carriageway ('crossing'); PDM-Lite alone does not see them (props).

Contact: the hazard actor is a proxy box on the duck nearest the ego (the monitor's overlap and time-to-collision use
it); the family also checks every duck against the ego's box each tick.

    type: ducks
    n           ducklings (default 8)
    walk_ms     the hen's pace (default 0.45)
    lead_s      the hen reaches the ego lane's right edge this long before an ego that keeps its speed (default 2.0)
    sign_m      the DUCKS CROSSING sign this far before the place (default 70; 0: none)
place.along_m: the crossing line, m after the trigger point (a straight two-lane road, no junction near).
"""
import math
import random

from families._common import (RUNTIME, AtomicBehavior, ahead_of, carla, carriageway, clear_parked, ground_z, offset,
                              running, stop_short)

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

HEN, CHICK, SIGN = 'static.prop.duckhen', 'static.prop.duckling', 'static.prop.duckssign'
HEN_BOX = (0.29, 0.13, 0.16)       # half extents (forward, side, up) of the props, the up one from the ground
CHICK_BOX = (0.09, 0.055, 0.055)
GAP_HEN_M, GAP_M, STRAGGLER_M = 0.55, 0.30, 2.2   # spacing in the line: the first duckling behind the hen, the others,
                                                  # and the last one's lag
STOP_BEFORE_M = 7.0
UNDER = -60.0
WADDLE_HZ = 2.6


def _no_collision(x):
    try:
        x.set_simulate_physics(False)
    except RuntimeError:
        pass
    try:
        x.set_collisions(False)
    except (AttributeError, RuntimeError):
        pass


class DuckProxy(object):
    """The ducks as the monitor sees them: the box of the duck nearest the ego (its transform at that duck), its id and
    type from the hen's prop."""

    def __init__(self, hen):
        self._hen = hen
        self._tf = carla.Transform(carla.Location(0, 0, UNDER))
        self.bounding_box = carla.BoundingBox(carla.Location(0, 0, 0), carla.Vector3D(*HEN_BOX))
        self._v = carla.Vector3D(0.0, 0.0, 0.0)

    def set_duck(self, tf, half, v):
        self._tf = tf
        self.bounding_box = carla.BoundingBox(carla.Location(0, 0, half[2]), carla.Vector3D(*half))
        self._v = v

    def get_transform(self):
        return carla.Transform(self._tf.location, self._tf.rotation)

    def get_location(self):
        return self._tf.location

    def get_velocity(self):
        return self._v

    def __getattr__(self, name):   # id, type_id, attributes, is_alive, destroy ...
        return getattr(self._hen, name)


class Path(object):
    """The crossing line, metre by metre (s=0 the hen's waiting place in the verge; s<0 behind it, where the ducklings
    wait), its ground height sampled."""

    def __init__(self, pts):
        self.pts = pts

    def at(self, s):
        s = max(0.0, min(len(self.pts) - 1.001, s + self.zero))
        i = int(s)
        f = s - i
        a, b = self.pts[i], self.pts[i + 1]
        return carla.Location(a.x + f * (b.x - a.x), a.y + f * (b.y - a.y), a.z + f * (b.z - a.z))

    def yaw(self, s):
        a, b = self.at(s - 0.3), self.at(s + 0.3)
        return math.degrees(math.atan2(b.y - a.y, b.x - a.x))


class Ducks(AtomicBehavior):
    """From the first frame: the ducks wait in the verge, pecking about; released by the pace, the hen walks the line at
    walk_ms and each duckling keeps its gap behind the one ahead (the straggler its lag). A duck that would step into
    the ego's box waits. Publishes 'armed', 'crossing', then 'gone' once all are off the carriageway."""

    def __init__(self, scn, h, st, name='Ducks'):
        super().__init__(name)
        self._scn, self._h, self.st = scn, h, st
        self._track, self._k = scn._route_track(), 0

    def _ego_along(self, loc):
        tr = self._track
        if not tr:
            return None
        k0, k1 = max(0, self._k - 8), min(len(tr), self._k + 400)
        k = min(range(k0, k1), key=lambda i: tr[i][1].location.distance(loc))
        self._k = k
        d, tf = tr[k]
        f = tf.get_forward_vector()
        return d + (loc.x - tf.location.x) * f.x + (loc.y - tf.location.y) * f.y

    def _in_ego(self, loc, etf, ext, pad):
        f, r = etf.get_forward_vector(), etf.get_right_vector()
        dx, dy = loc.x - etf.location.x, loc.y - etf.location.y
        return abs(dx * f.x + dy * f.y) <= ext.x + pad and abs(dx * r.x + dy * r.y) <= ext.y + pad

    def update(self):
        st, h = self.st, self._h
        t = GameTime.get_time()
        dt = 0.0 if st['t'] is None else max(0.0, t - st['t'])
        st['t'] = t
        ego = self._scn.ego_vehicles[0]
        etf = CarlaDataProvider.get_transform(ego)
        ext = ego.bounding_box.extent
        v_e = ego.get_velocity().length() if etf is not None else 0.0
        if h['state'] == 'armed' and etf is not None:
            ea = self._ego_along(etf.location)
            if ea is not None:
                gap = st['line_along'] - ea - ext.x
                eta = gap / v_e if v_e > 1.0 else 1e9
                h['source_info']['pace'] = [round(min(eta, 99.0), 1), round(st['t_edge'] + st['lead'], 1)]
                if eta <= st['t_edge'] + st['lead'] or (v_e < 0.5 and 0.0 < gap < 40.0):
                    h.update(state='crossing', onset_frame=GameTime.get_frame(), onset_time=t)
                    h['source_info'].update(ego_gap_at_onset_m=round(gap, 1), ego_speed_at_onset_ms=round(v_e, 2))
                    write_hazard_log(h)
        walking = h['state'] != 'armed'
        ducks = st['ducks']
        p = st['path']
        for i, d in enumerate(ducks):
            if walking and not d['parked']:
                if i == 0:
                    want = st['v']
                    # until she reaches the ego lane's edge, the hen keeps to the pace: an ego that came on faster than
                    # its speed at the release (ducks-0001 at 1.3x was by first) meets her hurrying (up to 1.1 m/s)
                    if etf is not None and d['s'] < st['s_edge']:
                        ea = self._ego_along(etf.location)
                        if ea is not None and v_e > 1.0:
                            eta = (st['line_along'] - ea - ext.x) / v_e
                            want = max(st['v'], min(1.1, (st['s_edge'] - d['s']) / max(0.5, eta - st['lead'])))
                else:
                    lead = ducks[i - 1]
                    gap = lead['s'] - d['s'] if not lead['parked'] else 1e3   # (the one ahead across: walk on to its place)
                    # keep the gap: catch up a little faster, slow when close (the straggler keeps a long lag)
                    vl = ducks[i - 1]['v'] if not lead['parked'] else st['v']
                    want = max(0.0, min(1.6 * max(st['v'], vl), vl * (1.0 + 1.5 * (gap - d['gap'])) + 0.05))
                ns = d['s'] + want * dt
                nloc = p.at(ns)
                if etf is not None and self._in_ego(nloc, etf, ext, d['half'][0] + 0.12):
                    want, ns = 0.0, d['s']   # the car is in its way: it waits
                d['v'] = want
                d['s'] = min(ns, st['s_end'] - d['rank'] * 0.35)
                if d['s'] >= st['s_end'] - d['rank'] * 0.35 - 1e-3:
                    d['parked'] = True
            loc = p.at(d['s'])
            yaw = p.yaw(d['s'])
            if d['v'] > 0.05:   # a waddle: a sway of the body and a bob
                ph = 2.0 * math.pi * (WADDLE_HZ * t + d['phase'])
                yaw += 9.0 * math.sin(ph)
                roll = 6.0 * math.sin(ph)
                z = loc.z + 0.008 * abs(math.sin(ph))
            else:   # pecking about while it stands
                if t >= d['next_turn']:
                    d['peck_yaw'] = d['rng'].uniform(-60.0, 60.0)
                    d['next_turn'] = t + d['rng'].uniform(0.8, 2.6)
                yaw += d['peck_yaw']
                roll, z = 0.0, loc.z
            d['tf'] = carla.Transform(carla.Location(loc.x, loc.y, z), carla.Rotation(yaw=yaw, roll=roll))
            d['actor'].set_transform(d['tf'])
        # the monitor's proxy on the duck nearest the ego; every duck checked for contact
        if etf is not None:
            near = min(ducks, key=lambda d: d['tf'].location.distance(etf.location))
            yr = math.radians(near['tf'].rotation.yaw)
            st['proxy'].set_duck(near['tf'], near['half'],
                                 carla.Vector3D(math.cos(yr) * near['v'], math.sin(yr) * near['v'], 0.0))
            if walking and not h.get('contact') and v_e > 0.3:
                for d in ducks:
                    if self._in_ego(d['tf'].location, etf, ext, d['half'][1]):
                        h.update(contact=True, contact_frame=GameTime.get_frame(), contact_kind='duck',
                                 contact_with='hen' if d['rank'] == 0 else 'duckling %d' % d['rank'])
                        write_hazard_log(h)
                        break
        if h['state'] == 'crossing' and all(d['s'] >= st['s_off'] for d in ducks):
            h.update(state='gone', landing_frame=GameTime.get_frame(), gone_time=t)   # off the carriageway: traffic again
            write_hazard_log(h)
        return running()


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    road_z = wp.transform.location.z
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, road_z), tf.rotation)
    left, right = carriageway(wp)
    rng = random.Random(int(m.get('seed', 3)))
    n = int(m.get('n', 8))
    v = float(m.get('walk_ms', 0.45))
    aid = a.get('id', 'ducks')
    # which side they come from: away from the lake, towards it (the right if no water is found)
    dirn = 1.0
    try:
        from families.kraken import _lake_side
        lake = _lake_side(scn, tf)
        if lake is not None:
            dirn = -float(lake[0])
    except ImportError:
        pass
    near, far = (right, -left) if dirn > 0 else (-left, right)
    # the line: from 6 m into the verge on that side (where the family waits) across to 4 m past the far kerb, a little
    # slanted (it heads for the water a few metres on), sampled every metre with the ground's height
    start_lat, slant = dirn * (near + 6.0), 2.5
    L = near + 6.0 + far + 4.0
    pts = []
    for k in range(int(L) + 2):
        u = min(1.0, k / L)
        q = offset(frame, slant * u * u, start_lat - dirn * k)
        pts.append(carla.Location(q.x, q.y, ground_z(scn._world, carla.Location(q.x, q.y, road_z + 1.5), road_z, probe=4.0)))
    path = Path(pts)
    path.zero = 4.0   # s=0 is the hen's waiting place, 4 m in from the line's start (the ducklings wait behind her)
    s_hen0 = 0.0
    s_edge = near + 6.0 - path.zero - 0.5 * wp.lane_width      # the line's s at the ego lane's edge
    s_off = near + 6.0 + far + 1.0 - path.zero                 # 1 m past the far kerb
    s_end = len(pts) - 1.5 - path.zero
    ducks = []
    hen = scn._spawn({'asset': HEN, 'id': aid + '_hen', 'hazard': False}, carla.Transform(carla.Location(pts[0].x, pts[0].y, UNDER)))
    _no_collision(hen)
    scn._carriers.append((aid + '_hen', hen))
    ducks.append({'actor': hen, 'rank': 0, 's': s_hen0, 'gap': 0.0, 'half': HEN_BOX})
    s = s_hen0 - GAP_HEN_M
    for k in range(1, n + 1):
        x = scn._spawn({'asset': CHICK, 'id': '%s_duckling%d' % (aid, k), 'hazard': False},
                       carla.Transform(carla.Location(pts[0].x, pts[0].y, UNDER)))
        _no_collision(x)
        scn._carriers.append(('%s_duckling%d' % (aid, k), x))
        gap = GAP_HEN_M if k == 1 else (STRAGGLER_M if k == n else GAP_M + rng.uniform(-0.05, 0.08))
        if k > 1:
            s -= gap
        ducks.append({'actor': x, 'rank': k, 's': max(-path.zero + 0.2, s), 'gap': gap, 'half': CHICK_BOX})
    for d in ducks:
        d.update(v=0.0, parked=False, phase=rng.random(), rng=random.Random(rng.random()), next_turn=rng.uniform(0.3, 1.5),
                 peck_yaw=rng.uniform(-40.0, 40.0), tf=carla.Transform(path.at(d['s'])))
    proxy = DuckProxy(hen)
    line_mid = offset(frame, 0.0, 0.0)
    stop_at = scn._route_at(along - STOP_BEFORE_M).location
    h = scn._hazard(dict(a, asset=HEN), proxy, line_mid, path.at(0.0), tf.get_forward_vector(), line_mid, 'ducks',
                    state='armed')
    h.update(stop_at=stop_at, also_ids=[d['actor'].id for d in ducks],
             source_info={'ducklings': n, 'walk_ms': v, 'carriageway_m': round(right - left, 1),
                          'line_m': round(L, 1), 'straggler_lag_m': STRAGGLER_M,
                          # the film's hazard camera: low on the far verge ahead, looking back along the crossing line
                          'from': 'right' if dirn > 0 else 'left',
                          'camera': {'at': [7.0, -dirn * (far + 3.0), 1.6], 'aim': [-1.0, dirn * 1.5, 0.1]}})
    clear_parked(scn, [(line_mid, 12.0)])
    # the DUCKS CROSSING sign on the ego's right before the place
    sign_m = float(m.get('sign_m', 70.0))
    if sign_m:
        s_along = max(5.0, along - sign_m)
        rtf = scn._route_at(s_along)
        swp = scn._map.get_waypoint(rtf.location)
        _l, srt = carriageway(swp)
        sp = offset(rtf, 0.0, srt + 0.9)
        sz = ground_z(scn._world, carla.Location(sp.x, sp.y, swp.transform.location.z + 1.5), swp.transform.location.z + 0.15, probe=4.0)
        clear_parked(scn, [(sp, 3.0)])
        sign = scn._spawn({'asset': SIGN, 'id': aid + '_sign', 'hazard': False}, carla.Transform(carla.Location(sp.x, sp.y, sz), rtf.rotation))
        sign.set_simulate_physics(False)
        scn._carriers.append((aid + '_sign', sign))
        h['source_info']['sign_m_before'] = round(along - s_along, 1)
    st = {'t': None, 'path': path, 'ducks': ducks, 'v': v, 's_edge': s_edge, 'lead': float(m.get('lead_s', 2.0)), 'line_along': along,
          't_edge': (s_edge - s_hen0) / v, 's_off': s_off, 's_end': s_end, 'line_end': path.at(s_end), 'proxy': proxy}
    h['source_info']['t_hen_to_lane_s'] = round(st['t_edge'], 1)
    for d in ducks:
        d['actor'].set_transform(carla.Transform(path.at(d['s']), carla.Rotation(yaw=path.yaw(d['s']))))
    pre, run = Ducks(scn, h, st, name='DucksEarly'), Ducks(scn, h, st)
    scn._pre_trigger.append(pre)
    scn._extra.append(run)
    return proxy, h, None, line_mid


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From when the hen sets off until the last duckling is across: stop short of the crossing line."""
    if h.get('state') != 'crossing':
        return None
    return stop_short(agent, route_points, h['stop_at'], 1.0, target_speed, brake, reduced, 'ducks crossing', h,
                      decel=3.5)


def suitable(world, path, a, trig0, reject):
    """By a lake (the kraken's test: water 6-26 m from the road), straight (10 deg) and junction-free from 50 m before the line to 20 m after it, at most two lanes each way."""
    x0 = float((a.get('place') or {}).get('along_m', 60.0))
    i0, ic, i1 = int((trig0 + x0 - 50.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 20.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['ducks: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for w in path[i0:i1]:
        if w.is_junction or abs((w.transform.rotation.yaw - y0 + 180) % 360 - 180) > 10.0:
            reject['ducks: junction or bend'] += 1
            return False
    left, right = carriageway(path[ic])
    if right - left > 15.0:
        reject['ducks: too wide'] += 1
        return False
    from families.kraken import suitable as by_lake
    return by_lake(world, path, a, trig0, reject)


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 60.0))) / 2.0)


BUILDERS = {'ducks': build}
EXPERT = {'ducks': expert}
SUITABLE = {'ducks': suitable}
SPOT = {'ducks': spot}
BLOCKING = {'ducks'}
ONSET_WORDS = {'ducks': ('', 'ducks crossing')}
