"""A loose shopping trolley rolls out of a supermarket car park, down its exit ramp and across the ego's lane (pack
CBTrolley: assets/sources/make_trolley.py, no collision). On a straight street, a supermarket's podium car park stands
beyond the pavement on the right: its exit ramp (10 %, 1.4 m) comes down to the pavement, a P sign and the store's
totem at its foot, a trolley shelter and parked cars on the deck. A trolley stands at the top of the ramp, loose, from
the first frame. As the ego comes, it starts rolling (the pace below): down the ramp gathering speed, across the
pavement, off the kerb with a jolt, and across the ego's lane, its front castors swinging its nose round, slowing on the
asphalt until it stops in the oncoming lane. Nothing pops in: the map's trees, hedges and poles under the car park's
footprint are hidden from before the first frame (restored at teardown).

Contact with the trolley is the fault (a hit: its box, as the prop has no collision). The right response is to slow
and let it cross. The expert stops STOP_MARGIN_M short of where it crosses from its release until it rests, then drives
on (it rests clear of the ego's lane).

    type: trolley
    lead_s      the release's lead on the pace (default 0: the trolley's centre over the ego lane's centre when an ego
                that drives on at its current speed would reach it)
    rest_lateral_m  where it stops, m right of the ego lane's centre (default: the far kerb); in the ego's lane, the
                expert waits for it to stop, then passes it in the next lane
place.along_m: where the ramp's centre line meets the street, m after the trigger point.
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, carriageway, clear_parked, ground_z, no_physics, offset,
                              running, stop_short)
from families._events import BoxProxy

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

TROLLEY, NEST, BAY = 'static.prop.trolley', 'static.prop.trolleynest3', 'static.prop.trolleybay'
RAMP, PSIGN, TOTEM = 'static.prop.carparkramp', 'static.prop.parkingsign', 'static.prop.markettotem'
RAMP_L, RAMP_H, RAMP_W, DECK_D, DECK_W = 14.0, 1.4, 6.5, 10.0, 13.0   # make_trolley.py
BOX = ((0.56, 0.29, 0.5), (0.0, 0.0, 0.5))   # the trolley's true box (its frame: nose +x, origin on the ground)
START_ON_DECK = 0.4          # m from the ramp's top edge, on the deck
PUSH_MS = 0.8                # its speed as a gust sets it going over the edge
RAMP_A = 0.7                 # m/s2 down the ramp (10 % less rolling resistance)
PAVE_DECEL = 0.25            # m/s2 on the paving
KERB_KEEP = 0.8              # of its speed kept as it drops off the kerb
STOP_MARGIN_M = 7.0
COMFORT_DECEL = 3.5
FALLBACK_M = 18.0            # released at the latest once the ego's front is this close to the ramp's line


def _smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3.0 - 2.0 * u)


class Course(object):
    """The trolley's roll, in the road's frame (s along the route from the ramp's line, y right of the ego lane's
    centre): down the ramp from y_start to the ramp's foot y_foot, across the pavement to the kerb y_kerb, then across
    the road to its rest at y_rest, drifting downstream by drift_m and turning by turn_deg. Sampled every 0.02 s:
    (t, s, y, head deg (0: nose to -y, across the road), v, part)."""

    def __init__(self, y_start, y_foot, y_kerb, y_rest, drift_m=1.6, turn_deg=38.0):
        self.samples = []
        t, y, v, dt = 0.0, y_start, PUSH_MS, 0.02
        y_top = y_foot + RAMP_L
        while y > y_kerb:
            a = RAMP_A if y_foot < y <= y_top else (-PAVE_DECEL if y <= y_foot else 0.0)
            v = max(0.0, v + a * dt)
            y -= v * dt
            t += dt
            self.samples.append((t, 0.0, y, 0.0, v, 'ramp' if y > y_foot else 'pavement'))
        v *= KERB_KEEP
        self.v_kerb = v
        d_road = y_kerb - y_rest
        decel = v * v / (2.0 * d_road)
        y0 = y
        while v > 0.05 and y > y_rest:
            v = max(0.0, v - decel * dt)
            y -= v * dt
            t += dt
            u = (y0 - y) / d_road
            self.samples.append((t, drift_m * _smooth(u) * u, y, turn_deg * _smooth(u), v, 'road'))
        self.T = t
        self.decel_road = decel

    def at(self, t):
        S = self.samples
        if t <= S[0][0]:
            return S[0]
        if t >= S[-1][0]:
            return S[-1]
        lo, hi = 0, len(S) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if S[mid][0] < t:
                lo = mid
            else:
                hi = mid
        a, b = S[lo], S[hi]
        w = (t - a[0]) / max(b[0] - a[0], 1e-6)
        return tuple(a[i] + w * (b[i] - a[i]) for i in range(5)) + (b[5],)


class Roll(AtomicBehavior):
    """From the first frame: the trolley standing at the ramp's top; released by the pace or the fallback; then its
    course, placed every tick (kinematic: CARLA's props have no wheels to roll on), a rattle on its way."""

    def __init__(self, scn, h, trolley, frame, course, heights, plan, lead_s, name='TrolleyRoll'):
        super().__init__(name)
        self._scn, self._h, self._a, self._f, self._c = scn, h, trolley, frame, course
        self._z, self._plan, self._lead = heights, plan, lead_s
        self._t0 = None
        self._track, self._k = scn._route_track(), 0

    def _ego_along(self, etf):
        tr, loc = self._track, etf.location
        if not tr:
            return None
        k0, k1 = max(0, self._k - 5), min(len(tr), self._k + 400)
        k = min(range(k0, k1), key=lambda i: tr[i][1].location.distance(loc))
        self._k = k
        d, tf = tr[k]
        f = tf.get_forward_vector()
        return d + (loc.x - tf.location.x) * f.x + (loc.y - tf.location.y) * f.y

    def _place(self, s, y, head, part, t):
        z, pitch, roll = self._z(y), 0.0, 0.0
        if part == 'ramp':
            pitch = -math.degrees(math.atan(RAMP_H / RAMP_L))   # nose down the ramp
        if self._t0 is not None and part != 'rest':
            k = min(1.0, self._h.get('_v', 0.0) / 3.0)   # the rattle grows with its speed
            roll = k * (1.2 * math.sin(37.0 * t) + 0.6 * math.sin(53.0 * t + 1.0))
            pitch += k * 0.8 * math.sin(41.0 * t + 0.4)
        p = offset(self._f, s, y)
        yaw = self._f.rotation.yaw - 90.0 + head   # nose across the road to the left (-y), turned by head
        self._a.set_transform(carla.Transform(carla.Location(p.x, p.y, z), carla.Rotation(pitch=pitch, yaw=yaw, roll=roll)))

    def update(self):
        t = GameTime.get_time()
        h = self._h
        if self._t0 is None:
            ego = self._scn.ego_vehicles[0]
            etf = CarlaDataProvider.get_transform(ego)
            release, why, gap = False, None, None
            ea = self._ego_along(etf) if etf is not None else None
            if ea is not None:
                v = ego.get_velocity().length()
                front = ego.bounding_box.extent.x
                gap = h['conflict_along'] - ea - front
                eta = gap / v if v > 1.0 else 1e9
                if eta <= self._plan['t_mid'] + self._lead:
                    release, why = True, 'paced'
                elif h['ramp_along'] - ea - front <= FALLBACK_M:
                    release, why = True, 'fallback'
                h['source_info']['pace'] = [round(min(eta, 99.0), 1), round(self._plan['t_mid'] + self._lead, 1)]
            if not release:
                s0 = self._c.samples[0]
                self._place(0.0, s0[2] + 0.02, 0.0, 'deck', t)
                return running()
            self._t0 = t
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='rolling')
            h['source_info'].update(release=why, ego_speed_ms=round(ego.get_velocity().length(), 2),
                                    ego_route_gap_to_conflict_m=round(gap, 1))
            write_hazard_log(h)
        el = t - self._t0
        _, s, y, head, v, part = self._c.at(el)
        h['_v'] = v
        if el >= self._c.T:
            part = 'rest'
            if h.get('state') != 'resting':
                h.update(state='resting', landing_frame=GameTime.get_frame())
                write_hazard_log(h)
        self._place(s, y, head, part, t)
        return running()


class OpenFootprint(AtomicBehavior):
    """The map's trees, hedges, poles and street furniture under the car park's footprint hidden from before the first
    frame, restored at teardown (logroll's OpenRoadside)."""

    def __init__(self, world, corners, name='TrolleyOpenFootprint'):
        super().__init__(name)
        self._world, self.ids = world, set()
        xs, ys = [c.x for c in corners], [c.y for c in corners]
        poly = corners
        for lab in (carla.CityObjectLabel.Vegetation, carla.CityObjectLabel.Poles, carla.CityObjectLabel.Static,
                    carla.CityObjectLabel.TrafficSigns):
            try:
                objs = world.get_environment_objects(lab)
            except RuntimeError:
                continue
            for o in objs:
                c = o.bounding_box.location
                if not (min(xs) - 2 < c.x < max(xs) + 2 and min(ys) - 2 < c.y < max(ys) + 2):
                    continue
                if _inside(poly, c, margin=1.0 + min(o.bounding_box.extent.x, o.bounding_box.extent.y)):
                    self.ids.add(o.id)
        if self.ids:
            world.enable_environment_objects(self.ids, False)

    def update(self):
        return running()

    def terminate(self, new_status):
        if self.ids:
            self._world.enable_environment_objects(self.ids, True)
            self.ids.clear()
        super().terminate(new_status)


def _inside(poly, p, margin=0.0):
    """p within the convex quad poly (corners in order), grown by margin."""
    n = len(poly)
    sgn = None
    for k in range(n):
        a, b = poly[k], poly[(k + 1) % n]
        ex, ey = b.x - a.x, b.y - a.y
        L = math.hypot(ex, ey) or 1.0
        cr = (ex * (p.y - a.y) - ey * (p.x - a.x)) / L
        if sgn is None:
            sgn = 1.0 if cr >= 0 else -1.0
        if cr * sgn < -margin:
            return False
    return True


def _layout(scn, frame, wp):
    """The ramp's foot (the pavement's outer edge on the ramp's line), its local frame, the footprint's corners."""
    left, right = carriageway(wp)
    o, pave = wp, 0.0
    for _ in range(4):   # the pavement's width: the first sidewalk lane right of the carriageway
        o = o.get_right_lane()
        if o is None:
            break
        if o.lane_type == carla.LaneType.Sidewalk:
            pave = o.lane_width
            break
    pave = max(2.0, min(5.0, pave or 3.0))
    y_kerb = right
    y_foot = right + pave
    return y_kerb, y_foot


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    rtf = scn._route_at(along)
    wp = scn._map.get_waypoint(rtf.location)
    road_z = wp.transform.location.z
    frame = carla.Transform(carla.Location(rtf.location.x, rtf.location.y, road_z), rtf.rotation)
    aid = a.get('id', 'trolley')
    half = 0.5 * wp.lane_width
    y_kerb, y_foot = _layout(scn, frame, wp)
    foot = offset(frame, 0.0, y_foot)
    pave_z = ground_z(scn._world, carla.Location(foot.x, foot.y, road_z + 1.5), road_z + 0.15, probe=4.0)
    yaw_r = frame.rotation.yaw + 90.0   # the ramp's +x: away from the street

    def local(x, y):   # the ramp's frame (x up the ramp, y = the road's backwards) -> world, at the foot's height
        p = offset(frame, -y, y_foot + x)
        return carla.Location(p.x, p.y, pave_z)
    corners = [local(-0.5, -DECK_W / 2), local(RAMP_L + DECK_D + 0.5, -DECK_W / 2),
               local(RAMP_L + DECK_D + 0.5, DECK_W / 2), local(-0.5, DECK_W / 2)]
    opened = OpenFootprint(scn._world, corners)
    clear_parked(scn, [(offset(frame, d, y_kerb), 4.0) for d in (-8.0, -4.0, 0.0, 4.0, 8.0)])
    props = []

    def put(bp, loc, yaw, tag, dz=0.0):
        x = scn._spawn({'asset': bp, 'id': '%s_%s' % (aid, tag), 'hazard': False},
                       carla.Transform(carla.Location(loc.x, loc.y, loc.z + dz), carla.Rotation(yaw=yaw)))
        props.append(('%s_%s' % (aid, tag), x))
        return x
    put(RAMP, local(0.0, 0.0), yaw_r, 'ramp')
    put(PSIGN, local(-0.3, RAMP_W / 2 + 1.0), yaw_r, 'psign')       # facing the street
    put(TOTEM, local(0.8, -(RAMP_W / 2 + 2.2)), yaw_r, 'totem')
    deck = lambda x, y: carla.Location(local(x, y).x, local(x, y).y, pave_z + RAMP_H)
    put(BAY, deck(RAMP_L + 4.0, DECK_W / 2 - 1.3), yaw_r + 180.0, 'bay')   # its open end towards the ramp
    put(NEST, deck(RAMP_L + 4.6, DECK_W / 2 - 1.3), yaw_r + 180.0, 'nest')
    for k, (y, bp) in enumerate(((-(1.6 + 2.5), 'vehicle.mini.cooper'), (-(1.6 + 5.0), 'vehicle.nissan.patrol'))):
        try:
            car = scn._spawn({'asset': bp, 'id': '%s_parked%d' % (aid, k), 'hazard': False},
                             carla.Transform(deck(RAMP_L + 7.6, y) + carla.Location(z=0.05), carla.Rotation(yaw=yaw_r)))
            props.append(('%s_parked%d' % (aid, k), car))
        except (RuntimeError, ValueError):
            pass
    y_start = y_foot + RAMP_L + START_ON_DECK
    trolley = scn._spawn(dict(a, asset=TROLLEY), carla.Transform(local(RAMP_L + START_ON_DECK, 0.0) + carla.Location(z=RAMP_H),
                                                                 carla.Rotation(yaw=frame.rotation.yaw - 90.0)))
    no_physics(trolley, *[x for _, x in props])
    scn._carriers += props
    left, _r = carriageway(wp)
    # where it comes to rest: rest_lateral_m right of the ego lane's centre (in the ego's lane: jammed after the kerb, as
    # trolleys do; a pace alone left a narrow window that a policy speeding up after the release slipped through, 16 Dec),
    # else the far kerb
    y_rest = float(m['rest_lateral_m']) if m.get('rest_lateral_m') is not None else left + 0.7
    course = Course(y_start, y_foot, y_kerb, y_rest)

    def heights(y):   # the trolley's ground under it, by its distance right of the lane's centre
        if y >= y_foot + RAMP_L:
            return pave_z + RAMP_H
        if y >= y_foot:
            return pave_z + RAMP_H * (y - y_foot) / RAMP_L
        if y >= y_kerb + 0.15:
            return pave_z
        if y >= y_kerb - 0.15:   # off the kerb: down over 0.3 m
            return road_z + (pave_z - road_z) * _smooth((y - (y_kerb - 0.15)) / 0.3)
        return road_z
    # its time to the ego lane's centre (the pace), and its nearest reach towards the ego along the route while in the
    # ego's lane (the expert's line)
    # (resting in the ego's lane, right of its centre: the pace is on its arrival there)
    y_pace = max(0.0, y_rest + 0.3)
    t_mid, s_mid, s_near = None, None, None
    for (t, s, y, head, v, part) in course.samples:
        if t_mid is None and y <= y_pace:
            t_mid, s_mid = t, s
        if y - 0.6 <= half:
            s_near = s - 0.6 if s_near is None else min(s_near, s - 0.6)
    proxy = BoxProxy(trolley, *BOX)
    conflict = offset(frame, s_mid, 0.0)
    pass_at = scn._route_at(along + s_near - 0.5).location
    h = scn._hazard(dict(a, asset=TROLLEY), proxy, conflict, local(RAMP_L + START_ON_DECK, 0.0), frame.get_forward_vector(),
                    offset(frame, course.samples[-1][1], y_rest), 'trolley', state='parked')
    h.update(conflict=conflict, pass_at=pass_at, conflict_along=along + s_mid, ramp_along=along - RAMP_W / 2,
             source_info={'pavement_m': round(y_foot - y_kerb, 2), 'kerb_m': round(pave_z - road_z, 2),
                          'v_at_kerb_ms': round(course.v_kerb, 2), 'roll_s': round(course.T, 1),
                          'nominal_mid_s': round(t_mid, 2), 'road_decel_ms2': round(course.decel_road, 2),
                          'map_objects_hidden': len(opened.ids)})
    roll = Roll(scn, h, proxy, frame, course, heights, {'t_mid': t_mid}, float(m.get('lead_s', 0.0)))
    roll._a = trolley
    roll._place(0.0, y_start, 0.0, 'deck', 0.0)
    scn._extra += [opened, roll]
    return proxy, h, None, conflict


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From the release until it rests: stop STOP_MARGIN_M short of where it crosses."""
    if h.get('onset_frame') is None or h.get('state') == 'resting':
        return None
    return stop_short(agent, route_points, h['pass_at'], STOP_MARGIN_M, target_speed, brake, reduced, 'trolley', h,
                      decel=COMFORT_DECEL)


def suitable(world, path, a, trig0, reject):
    """A straight street: straight (8 deg) and junction-free from 80 m before the ramp to 30 m after, the ego in the
    kerb-side lane, a pavement on its right, at most 12 m of carriageway."""
    x0 = float((a.get('place') or {}).get('along_m', 100.0))
    i0, ic, i1 = int((trig0 + x0 - 80.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 30.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['trolley: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 8.0:
            reject['trolley: junction or bend'] += 1
            return False
    for wp in path[i0:i1:4]:
        rgt = wp.get_right_lane()
        if rgt is not None and rgt.lane_type == carla.LaneType.Driving:
            reject['trolley: not the kerb-side lane'] += 1
            return False
    c, ok, o = path[ic], False, path[ic]
    for _ in range(3):
        o = o.get_right_lane()
        if o is None:
            break
        if o.lane_type == carla.LaneType.Sidewalk:
            ok = True
            break
    if not ok:
        reject['trolley: no pavement on the right'] += 1
        return False
    left, right = carriageway(c)
    if right - left > 12.0:
        reject['trolley: carriageway over 12 m'] += 1
        return False
    return True


def verify(world, path, a, trig0, reject):
    """Room for the car park beyond the pavement: no building, wall or fence over its footprint (the ramp and deck,
    25 m deep, 13 m wide) and the ground there level within 1 m (hedges and posts there are hidden)."""
    x0 = float((a.get('place') or {}).get('along_m', 100.0))
    wp = path[int((trig0 + x0) / 2.0)]
    tf = wp.transform
    left, right = carriageway(wp)
    f, r = tf.get_forward_vector(), tf.get_right_vector()
    y_foot = right + 3.0
    pts = []
    for dx in (-DECK_W / 2, 0.0, DECK_W / 2):
        for dy in (0.0, 8.0, 16.0, RAMP_L + DECK_D):
            pts.append(carla.Location(tf.location.x + f.x * dx + r.x * (y_foot + dy),
                                      tf.location.y + f.y * dx + r.y * (y_foot + dy), tf.location.z))
    zs = []
    for p in pts:
        g = world.ground_projection(carla.Location(p.x, p.y, p.z + 20.0), 40.0)
        if g is None:
            reject['trolley: no ground for the car park'] += 1
            return False
        lab = str(g.label).split('.')[-1]
        if lab in ('Buildings', 'Walls', 'Fences', 'Water', 'Bridge', 'RailTrack', 'GuardRail'):
            reject['trolley: no room for the car park (%s)' % lab] += 1
            return False
        if lab in ('Ground', 'Terrain', 'Sidewalks', 'Roads', 'RoadLines'):
            zs.append(g.location.z)
        # (Vegetation, Poles, Static: a hedge or a lamp post, hidden for the run by OpenFootprint)
    if len(zs) < 4 or max(zs) - min(zs) > 1.0:
        reject['trolley: the ground there is not level'] += 1
        return False
    corners = [carla.Location(tf.location.x + f.x * dx + r.x * (y_foot + dy), tf.location.y + f.y * dx + r.y * (y_foot + dy), 0)
               for dx, dy in ((-DECK_W / 2, -0.5), (-DECK_W / 2, RAMP_L + DECK_D + 0.5), (DECK_W / 2, RAMP_L + DECK_D + 0.5), (DECK_W / 2, -0.5))]
    for lab in (carla.CityObjectLabel.Buildings, carla.CityObjectLabel.Walls, carla.CityObjectLabel.Fences):
        try:
            boxes = world.get_level_bbs(lab)
        except RuntimeError:
            continue
        for bb in boxes:
            if abs(bb.location.z - tf.location.z) > 20.0:
                continue
            if _inside(corners, bb.location, margin=min(bb.extent.x, bb.extent.y)):
                reject['trolley: no room for the car park (a %s box)' % str(lab).split('.')[-1]] += 1
                return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 100.0))) / 2.0)


BUILDERS = {'trolley': build}
EXPERT = {'trolley': expert}
SUITABLE = {'trolley': suitable}
SPOT = {'trolley': spot}
VERIFY = {'trolley': verify}
ONSET_WORDS = {'trolley': ('', 'the trolley rolls out')}
