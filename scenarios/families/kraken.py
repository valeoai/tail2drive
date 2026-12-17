"""A kraken by the loch road. On a road along a lake, a warning sign (pack CBKraken: assets/sources/make_kraken.py; a red triangle with a
kraken rising from waves, a car in its tentacles, KRAKEN under it) stands before the shore. As the ego comes, a giant
octopus rises from the water beside the road: its head breaks the surface, then its tentacles rise, arch over the road
and slam down across both lanes, writhing; one of them seizes a car coming the other way, lifts it high over the road
and drags it into the lake. After a while the tentacles slide back and the kraken sinks.

The right response is to stop short of the tentacles once the kraken rises and wait until they are gone; contact with a
tentacle is a hit. The expert stops STOP_BEFORE_M before the nearest tentacle's line from the onset until they are back
in the water; PDM-Lite alone does not see them (props).

    type: kraken
    lead_s     the first tentacle lies across the ego's lane this long before an ego that keeps its speed arrives
               (default 1.2)
    hold_s     how long they lie across the road (default 9)
    victim     the oncoming car's blueprint (default vehicle.mini.cooper)
place.along_m: the tentacles' middle, m after the trigger point; the lake on one side within 6-26 m (suitable).
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, carriageway, clear_parked, ground_z, no_physics, offset,
                              running, stop_short)

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

HEAD, SIGN = 'static.prop.krakenhead', 'static.prop.krakensign'
SEG = ["static.prop.tentacleseg%d" % k for k in range(20)]
SEG_L, N_SEG = 0.9, 20             # links per tentacle, 18 m
R0, TAPER = 0.6, 0.93              # (pack CBKraken 1.0.1: 20 sizes, 0.6 m to 0.15 m; 1.0.0's 14 at 0.86 read as thin rods)
UNDER = -40.0
STOP_BEFORE_M = 9.0
SIGN_M = 70.0
# the tentacles across the road: (m along the road from the place, the far reach past the far kerb)
REACHES = [(-4.5, 1.0), (0.0, 1.5), (4.5, 0.8)]
# the phases (s from the onset): the head rises, the tentacles rise, arch over, slam down
RISE_S, LIFT_S, ARCH_S, SLAM_S = 2.2, 1.6, 1.2, 0.7
RETRACT_S = 2.5


def _smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _lerp(a, b, u):
    return carla.Location(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, a.z + (b.z - a.z) * u)


def _bezier(p0, p1, p2, p3, n=60):
    pts = []
    for i in range(n + 1):
        t = i / float(n)
        a, b, c, d = (1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3
        pts.append(carla.Location(a * p0.x + b * p1.x + c * p2.x + d * p3.x, a * p0.y + b * p1.y + c * p2.y + d * p3.y,
                                  a * p0.z + b * p1.z + c * p2.z + d * p3.z))
    return pts


class Tentacle(object):
    """N_SEG links laid along a cubic Bezier from its root (the waterline at the kraken) to its tip, link by link at
    SEG_L chords; a link never below the ground (road_z + its radius)."""

    def __init__(self, scn, aid, k, root, z_floor):
        self.root, self.z_floor, self.links = root, z_floor, []
        for j in range(N_SEG):
            bp = SEG[min(j, len(SEG) - 1)]
            x = scn._spawn({'asset': bp, 'id': '%s_t%d_%d' % (aid, k, j), 'hazard': False},
                           carla.Transform(carla.Location(root.x, root.y, root.z + UNDER)))
            no_physics(x)
            try:
                x.set_collisions(False)
            except (AttributeError, RuntimeError):
                pass
            scn._carriers.append(('%s_t%d_%d' % (aid, k, j), x))
            self.links.append(x)
        self.joints = []

    def lay(self, p1, p2, tip, wiggle=0.0, t=0.0):
        curve = _bezier(self.root, p1, p2, tip, 240)
        # joints at SEG_L along the curve's arc length (interpolated between its samples)
        joints, cur, i = [curve[0]], curve[0], 1
        while len(joints) < N_SEG + 1 and i < len(curve):
            d = curve[i].distance(cur)
            if d >= SEG_L:
                u = SEG_L / d
                cur = _lerp(cur, curve[i], u)
                joints.append(cur)
            else:
                i += 1
        # a short curve: the rest goes on straight, in its last direction (up out of the water if it has none)
        dx, dy, dz = 0.0, 0.0, 1.0
        if len(joints) >= 2:
            a, b = joints[-2], joints[-1]
        else:
            a, b = curve[0], curve[-1]
        d = b.distance(a)
        if d > 1e-3:
            dx, dy, dz = (b.x - a.x) / d, (b.y - a.y) / d, (b.z - a.z) / d
        while len(joints) < N_SEG + 1:
            b = joints[-1]
            joints.append(carla.Location(b.x + dx * SEG_L, b.y + dy * SEG_L, b.z + dz * SEG_L))
        for j, x in enumerate(self.links):
            a, b = joints[j], joints[j + 1]
            if wiggle:
                s = math.sin(2.3 * t + 0.6 * j) * wiggle * (j / float(N_SEG))
                a = carla.Location(a.x + s, a.y + s * 0.6, a.z)
            r = R0 * TAPER ** min(j, 19)
            az = max(a.z, self.z_floor + r)
            yaw = math.degrees(math.atan2(b.y - a.y, b.x - a.x))
            pitch = math.degrees(math.atan2(max(b.z, self.z_floor + r) - az, math.hypot(b.x - a.x, b.y - a.y)))
            x.set_transform(carla.Transform(carla.Location(a.x, a.y, az), carla.Rotation(pitch=pitch, yaw=yaw)))
        self.joints = joints

    def hide(self):
        for x in self.links:
            l = x.get_location()
            x.set_transform(carla.Transform(carla.Location(l.x, l.y, self.root.z + UNDER)))


class Footprint(object):
    """The tentacles as the monitor sees them: one box around every link lying low over the road (within LOW_M of
    it), in the road's frame; far under the ground while none is. id and type from a link (the props have no
    collision: kraken-0001 v1's blind run drove over them unseen, 16 Dec)."""
    LOW_M = 1.6

    def __init__(self, link, frame, road_z):
        self._link, self._frame, self._road_z = link, frame, road_z
        self._tf = carla.Transform(carla.Location(frame.location.x, frame.location.y, road_z - 50.0), frame.rotation)
        self.bounding_box = carla.BoundingBox(carla.Location(0, 0, 0), carla.Vector3D(0.1, 0.1, 0.1))

    def update(self, tents):
        f, r = self._frame.get_forward_vector(), self._frame.get_right_vector()
        o = self._frame.location
        xs, ys = [], []
        for tn in tents:
            for j, q in enumerate(tn.joints or []):
                if q.z - self._road_z <= self.LOW_M + R0 * TAPER ** min(j, 19):
                    xs.append((q.x - o.x) * f.x + (q.y - o.y) * f.y)
                    ys.append((q.x - o.x) * r.x + (q.y - o.y) * r.y)
        if not xs:
            self._tf = carla.Transform(carla.Location(o.x, o.y, self._road_z - 50.0), self._frame.rotation)
            return
        x0, x1, y0, y1 = min(xs) - R0, max(xs) + R0, min(ys) - R0, max(ys) + R0
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        c = carla.Location(o.x + f.x * cx + r.x * cy, o.y + f.y * cx + r.y * cy, self._road_z + 0.6)
        self._tf = carla.Transform(c, carla.Rotation(yaw=self._frame.rotation.yaw))
        self.bounding_box = carla.BoundingBox(carla.Location(0, 0, 0), carla.Vector3D(0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.6))

    def get_transform(self):
        return carla.Transform(self._tf.location, self._tf.rotation)

    def get_location(self):
        return self._tf.location

    def get_velocity(self):
        return carla.Vector3D(0.0, 0.0, 0.0)

    def __getattr__(self, name):   # id, type_id, attributes, is_alive, destroy ...
        return getattr(self._link, name)


class Kraken(AtomicBehavior):
    """From the first frame: the lake is calm; released by the pace, the head rises, the tentacles rise, arch over and
    slam down across the road, writhe for hold_s, slide back; the head sinks. One more tentacle seizes the oncoming car
    and drags it into the lake. Publishes 'armed', 'rising', 'across', 'retracting', then 'gone'."""

    def __init__(self, scn, h, st, name='Kraken'):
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

    def update(self):
        st, h = self.st, self._h
        t = GameTime.get_time()
        if st.get('t0') is None:
            ego = self._scn.ego_vehicles[0]
            etf = CarlaDataProvider.get_transform(ego)
            ea = self._ego_along(etf.location) if etf is not None else None
            if ea is not None:
                v = ego.get_velocity().length()
                gap = st['first_along'] - ea - ego.bounding_box.extent.x
                eta = gap / v if v > 1.0 else 1e9
                t_across = RISE_S + LIFT_S + ARCH_S + SLAM_S
                h['source_info']['pace'] = [round(min(eta, 99.0), 1), round(t_across + st['lead'], 1)]
                if eta <= t_across + st['lead'] or (v < 0.5 and 0.0 < gap < 45.0):
                    st['t0'] = t
                    h.update(state='rising', onset_frame=GameTime.get_frame(), onset_time=t)
                    h['source_info'].update(ego_gap_at_onset_m=round(gap, 1), ego_speed_at_onset_ms=round(v, 2))
                    write_hazard_log(h)
            self._drive_victim(t, None)
            return running()
        el = t - st['t0']
        self._head(el)
        t1 = RISE_S
        t2, t3, t4 = t1 + LIFT_S, t1 + LIFT_S + ARCH_S, t1 + LIFT_S + ARCH_S + SLAM_S
        t5 = t4 + st['hold']
        t6 = t5 + RETRACT_S
        for k, (tn, (rest, high, arch, down)) in enumerate(zip(st['tents'], st['shapes'])):
            lag = 0.25 * k
            e = el - lag
            if e < t1:
                tn.hide()
                continue
            if e < t2:     # rising out of the water, straight up and curling
                u = _smooth((e - t1) / LIFT_S)
                tn.lay(_lerp(rest[0], high[0], u), _lerp(rest[1], high[1], u), _lerp(rest[2], high[2], u), 0.4, t)
            elif e < t3:   # arching over the road
                u = _smooth((e - t2) / ARCH_S)
                tn.lay(_lerp(high[0], arch[0], u), _lerp(high[1], arch[1], u), _lerp(high[2], arch[2], u), 0.3, t)
            elif e < t4:   # slamming down across it
                u = min(1.0, ((e - t3) / SLAM_S) ** 2)
                tn.lay(_lerp(arch[0], down[0], u), _lerp(arch[1], down[1], u), _lerp(arch[2], down[2], u), 0.0, t)
            elif e < t5:   # writhing on the road
                tn.lay(down[0], down[1], down[2], 0.35, t)
            elif e < t6:   # sliding back into the lake
                u = _smooth((e - t5) / RETRACT_S)
                tn.lay(_lerp(down[0], rest[0], u), _lerp(down[1], rest[1], u), _lerp(down[2], rest[2], u), 0.2, t)
            else:
                tn.hide()
        if h['state'] == 'rising' and el >= t4:
            h.update(state='across', landing_frame=GameTime.get_frame())
            write_hazard_log(h)
        if h['state'] == 'across' and el >= t5 + 0.5 * len(st['tents']) * 0.25:
            h['state'] = 'retracting'
        if h['state'] == 'retracting' and el >= t6 + 0.25 * len(st['tents']) + 0.5:
            h.update(state='gone', gone_time=t)   # ('gone': the generic expert leaves it to PDM-Lite)
            write_hazard_log(h)
        self.st['footprint'].update(self.st['tents'])
        self._drive_victim(t, el)
        return running()

    def _head(self, el):
        st = self.st
        b = st['head_base']
        if el < RISE_S:
            z = b.z - 7.5 + 7.5 * _smooth(el / RISE_S)
        elif el < RISE_S + LIFT_S + ARCH_S + SLAM_S + st['hold'] + RETRACT_S:
            z = b.z + 0.25 * math.sin(1.1 * el)
        else:
            z = b.z - 7.5 * _smooth((el - (RISE_S + LIFT_S + ARCH_S + SLAM_S + st['hold'] + RETRACT_S)) / 3.0)
        st['head'].set_transform(carla.Transform(carla.Location(b.x, b.y, z), carla.Rotation(yaw=st['head_yaw'])))

    def _drive_victim(self, t, el):
        """The oncoming car: drives its lane towards the kraken; 1.5 s after the tentacles are down it is seized,
        lifted over the road and dragged into the lake (physics off, carried by the grabbing tentacle's tip)."""
        st = self.st
        car = st['victim']
        if car is None:
            return
        g = st['grab']
        if el is None or el < RISE_S + LIFT_S:
            car.set_target_velocity(carla.Vector3D(st['vic_fwd'].x * st['vic_v'], st['vic_fwd'].y * st['vic_v'], 0.0))
            return
        if g.get('t0') is None:
            g['t0'] = el
            car.set_simulate_physics(False)
            g['start'] = car.get_transform()
        u = el - g['t0']
        a = g['start'].location
        lift = carla.Location(a.x, a.y, a.z + 7.0)
        lake = carla.Location(st['head_base'].x, st['head_base'].y, st['head_base'].z - 8.0)
        if u < 2.0:
            p = _lerp(a, lift, _smooth(u / 2.0))
        elif u < 4.0:
            p = lift
        elif u < 7.0:
            mid = carla.Location(0.5 * (lift.x + lake.x), 0.5 * (lift.y + lake.y), lift.z + 2.0)
            v = _smooth((u - 4.0) / 3.0)
            p = _lerp(_lerp(lift, mid, v), _lerp(mid, lake, v), v)
        else:
            p = lake
        r = g['start'].rotation
        car.set_transform(carla.Transform(p, carla.Rotation(pitch=r.pitch + 35.0 * min(1.0, u / 2.0), yaw=r.yaw + 20.0 * math.sin(0.8 * u),
                                                            roll=r.roll + 25.0 * min(1.0, u / 2.0))))
        # the grabbing tentacle: from the head to the car
        tn = st['grabber']
        if u < 7.0:
            hp = st['head_base']
            tn.lay(carla.Location(hp.x, hp.y, hp.z + 4.0), carla.Location(p.x, p.y, p.z + 4.0), p, 0.2, t)
        else:
            tn.hide()


def _lake_side(scn, tf):
    """(side +1 right / -1 left, distance to the water) at the route point tf, or None."""
    r = tf.get_right_vector()
    for side in (1, -1):
        for d in range(5, 28, 1):
            q = carla.Location(tf.location.x + r.x * d * side, tf.location.y + r.y * d * side, tf.location.z + 30.0)
            g = scn._world.ground_projection(q, 60.0)
            if g is not None and str(g.label) == 'Water':
                return side, float(d), g.location.z
    return None


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    road_z = wp.transform.location.z
    lake = _lake_side(scn, tf)
    if lake is None:
        raise ValueError('kraken: no lake beside the road at {:.0f} m'.format(along))
    side, d_water, water_z = lake
    left, right = carriageway(wp)
    near_kerb, far_kerb = (right, left) if side > 0 else (left, right)
    aid = a.get('id', 'kraken')
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, road_z), tf.rotation)
    # the head: in the water, 5 m past its edge, facing the road
    head_lat = side * (d_water + 5.0)
    hb = offset(frame, 0.0, head_lat)
    head_base = carla.Location(hb.x, hb.y, water_z - 0.3)
    head = scn._spawn({'asset': HEAD, 'id': aid + '_head', 'hazard': False},
                      carla.Transform(carla.Location(head_base.x, head_base.y, head_base.z - 9.0)))
    no_physics(head)
    scn._carriers.append((aid + '_head', head))
    # (its face is towards its yaw + 90 deg, as the fire station's signal: turned to face the road)
    head_yaw = tf.rotation.yaw + (180.0 if side > 0 else 0.0)
    # the tentacles: roots at the head's waterline towards the road; shapes rest / high / arch / down
    tents, shapes, line_alongs = [], [], []
    for k, (dx, reach) in enumerate(REACHES):
        root = offset(frame, dx * 0.4, side * (d_water + 2.5))
        root = carla.Location(root.x, root.y, water_z - 0.2)
        tn = Tentacle(scn, aid, k, root, road_z)
        tip_down = offset(frame, dx, -side * (abs(far_kerb) + reach))
        tip_down = carla.Location(tip_down.x, tip_down.y, road_z)
        mid_road = offset(frame, dx, 0.0)
        up = lambda p, z: carla.Location(p.x, p.y, p.z + z)
        rest = (up(root, -3.0), up(root, -4.0), up(root, -5.0))
        high = (up(root, 5.0), up(root, 9.0), up(root, 11.0))
        arch = (up(root, 7.0), carla.Location(mid_road.x, mid_road.y, road_z + 8.0), up(tip_down, 5.0))
        down = (up(offset(frame, dx * 0.7, side * (abs(near_kerb) + 1.0)), road_z + 0.6 - frame.location.z),
                carla.Location(mid_road.x, mid_road.y, road_z + 0.3), tip_down)
        tents.append(tn)
        shapes.append((rest, high, arch, down))
        line_alongs.append(along + dx)
    grab_root = offset(frame, 6.0, side * (d_water + 2.5))
    grabber = Tentacle(scn, aid, len(REACHES), carla.Location(grab_root.x, grab_root.y, water_z - 0.2), road_z)
    # the oncoming car: in the oncoming lane, timed to be beside the kraken when the tentacles are down
    victim, vic_fwd = None, None
    opp = wp.get_left_lane()
    if opp is not None and opp.lane_type == carla.LaneType.Driving and opp.lane_id * wp.lane_id < 0:
        vic_v = 7.0
        t_down = RISE_S + LIFT_S + ARCH_S + SLAM_S + 1.5
        start_d = vic_v * t_down
        ow = opp.previous(start_d)
        if ow:
            otf = ow[0].transform
            try:
                victim = scn._spawn({'asset': m.get('victim', 'vehicle.mini.cooper'), 'id': aid + '_victim', 'hazard': False},
                                    carla.Transform(otf.location + carla.Location(z=0.4), otf.rotation))
                scn._carriers.append((aid + '_victim', victim))
                vic_fwd = otf.get_forward_vector()
            except (RuntimeError, ValueError):
                victim = None
    # the sign, SIGN_M before, on the ego's right
    s_along = max(5.0, along - float(m.get('sign_m', SIGN_M)))
    rtf = scn._route_at(s_along)
    swp = scn._map.get_waypoint(rtf.location)
    _l, srt = carriageway(swp)
    sp = offset(rtf, 0.0, srt + 0.9)
    sz = ground_z(scn._world, carla.Location(sp.x, sp.y, swp.transform.location.z + 1.5), swp.transform.location.z + 0.15, probe=4.0)
    clear_parked(scn, [(sp, 3.0)])
    sign = scn._spawn({'asset': SIGN, 'id': aid + '_sign', 'hazard': False},
                      carla.Transform(carla.Location(sp.x, sp.y, sz), carla.Rotation(yaw=rtf.rotation.yaw)))
    sign.set_simulate_physics(False)
    scn._carriers.append((aid + '_sign', sign))
    first_along = min(line_alongs)
    stop_at = scn._route_at(first_along - STOP_BEFORE_M).location
    hz = Footprint(tents[1].links[N_SEG // 2], frame, road_z)
    h = scn._hazard(dict(a, asset=SEG[0]), hz, tf.location, head_base, tf.get_forward_vector(), tf.location, 'kraken',
                    state='armed')
    h.update(stop_at=stop_at, also_ids=[x.id for tn in tents for x in tn.links],
             source_info={'lake_side': 'right' if side > 0 else 'left', 'water_m': d_water, 'sign_m_before': round(along - s_along, 1),
                          'victim': victim.type_id if victim is not None else None,
                          # the film's hazard camera: on the far verge, ahead, looking at the kraken across the road
                          'camera': {'at': [16.0, side * (abs(far_kerb) + 4.0), 5.0], 'aim': [-2.0, -side * (d_water + 3.0), 3.0]}})
    st = {'t0': None, 'tents': tents, 'shapes': shapes, 'head': head, 'head_base': head_base, 'head_yaw': head_yaw,
          'hold': float(m.get('hold_s', 9.0)), 'lead': float(m.get('lead_s', 1.2)), 'first_along': first_along,
          'victim': victim, 'vic_fwd': vic_fwd, 'vic_v': 7.0, 'grab': {}, 'grabber': grabber, 'footprint': hz}
    pre, run = Kraken(scn, h, st, name='KrakenEarly'), Kraken(scn, h, st)
    scn._pre_trigger.append(pre)
    scn._extra.append(run)
    return hz, h, None, tf.location


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From the kraken's rise until its tentacles are back in the lake: stop STOP_BEFORE_M short of the first."""
    if h.get('state') not in ('rising', 'across', 'retracting'):
        return None
    return stop_short(agent, route_points, h['stop_at'], 1.0, target_speed, brake, reduced, 'kraken', h, decel=4.0)


def suitable(world, path, a, trig0, reject):
    """The lake within 6-26 m of the road on one side, from 10 m before the place to 10 m after; no junction near."""
    x0 = float((a.get('place') or {}).get('along_m', 100.0))
    ic = int((trig0 + x0) / 2.0)
    if ic + 15 >= len(path) or ic < 20:
        reject['kraken: past the stretch'] += 1
        return False
    for w in path[ic - 20:ic + 15]:
        if w.is_junction:
            reject['kraken: a junction'] += 1
            return False
    for w in (path[ic - 5], path[ic], path[ic + 5]):
        tf = w.transform
        r = tf.get_right_vector()
        ok = False
        for side in (1, -1):
            for d in range(6, 27, 2):
                q = carla.Location(tf.location.x + r.x * d * side, tf.location.y + r.y * d * side, tf.location.z + 30.0)
                g = world.ground_projection(q, 60.0)
                if g is not None and str(g.label) == 'Water':
                    ok = True
                    break
            if ok:
                break
        if not ok:
            reject['kraken: no lake beside the road'] += 1
            return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 100.0))) / 2.0)


BUILDERS = {'kraken': build}
EXPERT = {'kraken': expert}
SUITABLE = {'kraken': suitable}
SPOT = {'kraken': spot}
BLOCKING = {'kraken'}
ONSET_WORDS = {'kraken': ('', 'the kraken rises')}
