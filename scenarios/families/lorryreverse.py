"""An articulated lorry reversing across the road into a side entrance.
At a junction with a side road on the ego's right (a depot's entrance), a lorry (CBConvoy's HaulTractor, pack CBLorry's
BoxTrailerReversing: assets/sources/make_lorry.py, its reversing lamps and rear beacons lit) stands in the oncoming lane
of the ego's road, facing the ego, past the entrance. As the ego comes it backs up: the trailer swings back through
the junction, across the ego's lane, and into the side road, the tractor following round. For half a minute it fills
the junction.

The right response is to stop short of the junction and wait until the lorry is in. Contact with any part of it is a
hit. The expert stops STOP_MARGIN_M short of the junction from when it starts to back up until it is clear of the ego's
way ('cleared'). PDM-Lite alone does not see it (it is props).

    type: lorryreverse
    lead_s     the trailer's rear reaches the ego's lane this long after an ego that keeps its speed would (default 1.5: at
               0.5 the blind run was through first on Town_C)
    in_lead_s  if set: released so that the trailer's rear reaches the ego's lane this long BEFORE an ego that keeps its
               speed (it cuts into the ego's way at the junction)
    rev_ms     its reversing speed (default 2.2)
place: {at: junction} (location kind junction, straight; a side road on the right).
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, carriageway, clear_parked, ground_z, no_physics, offset,
                              running, stop_short)
from families.wideload import (DUAL, FIFTH, TRACTOR, TRACTOR_BOX, TRACTOR_WHEELS, TRAILER_AXLES, TRAILER_WHEELS,
                               WHEELBASE, _yaw)

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import HazardMonitor, write_hazard_log

TRAILER = 'static.prop.boxtrailerreversing'
TRAILER_PLAIN = 'static.prop.lorryboxtrailer'
# The trailer's true box, measured as scenarios/prop_boxes.json is (tools/probe_prop_boxes.py: spawned at yaw 0 on a
# CARLA 1.0 server, 18 Dec): 16.3 m long, 2.65 m wide, from 0.1 m above the road to 4.13 m. The earlier hand-set box
# (1.3 m half width, its floor 1.2 m up) was 2.5 cm narrow and sat at a car's roof height, so the hazard monitor took it
# for an object overhead and an ego clipping the body's overhang was no contact.
TRAILER_BOX = {'extent': [8.15, 1.325, 2.015], 'center': [-6.95, 0.0, 2.115], 'stride_m': 1.0, 'amplitude_deg': 0.0}
REAR_BEHIND_AXLES = 1.2         # the box's back behind the trailer's tandem middle
SIDE_IN_M, OUT_M = 34.0, 25.0   # its path: this far into the side road; this far out along the oncoming lane (46 m:
                                # 19 s for the trailer to reach the ego's lane, the blind run was by first, 16 Dec)
STOP_MARGIN_M = 3.0
ENGAGE_M = 6.0                  # the lorry starts this far into its reversal (see build)
MIN_REAR_M = 9.0                # ... but its trailer's back at least this far (along its path) from the ego's lane
SIGN = 'static.prop.trucksign'
LAMP = 'static.prop.lorryindicatorlamp'
# its turn signal, on the side of the side road:
# (body, x forward, y towards that side, z) on the tractor (pivot: its rear tandem) and the trailer (pivot: the kingpin)
# and its yaw on the body (the prop is 0.45 m along its y: 0 faces forwards or backwards, 90 along the side)
LAMPS = [('tractor', 6.56, 0.98, 0.98, 0.0), ('tractor', 4.6, 1.02, 1.45, 90.0), ('trailer', 0.9, 1.33, 1.05, 90.0),
         ('trailer', -7.0, 1.33, 1.05, 90.0), ('trailer', -15.08, 0.95, 1.05, 0.0)]
BLINK_S = 0.4                   # on 0.4 s, off 0.4 s (75 a minute)
SIGN_M = 60.0                   # the warning sign, this far before the junction on the ego's right
COMFORT_DECEL = 3.5


class Path(object):
    def __init__(self, pts):
        self.pts = pts

    def at(self, s):
        s = max(0.0, min(len(self.pts) - 1.001, s))
        i = int(s)
        f = s - i
        a, b = self.pts[i], self.pts[i + 1]
        return carla.Location(a.x + f * (b.x - a.x), a.y + f * (b.y - a.y), a.z + f * (b.z - a.z))


class Reverse(AtomicBehavior):
    """From the first frame: the lorry stands at its path's end (s: the tractor's front axle along it); released by the
    pace, it backs along its path (s decreasing) at rev_ms, eased, until it is in the side road. Publishes 'armed',
    'reversing', then 'driving' once clear of the ego's way."""

    def __init__(self, scn, h, st, name='LorryReverse'):
        super().__init__(name)
        self._scn, self._h, self.st = scn, h, st
        self._track, self._k = scn._route_track(), 0
        self.place()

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

    def place(self):
        st = self.st
        p = st['path']
        front, rear = p.at(st['s']), p.at(st['s'] - WHEELBASE)
        tyaw = _yaw(front, rear)
        st['tractor'].set_transform(carla.Transform(rear, carla.Rotation(yaw=tyaw)))
        ty = math.radians(tyaw)
        king = carla.Location(rear.x + math.cos(ty) * FIFTH, rear.y + math.sin(ty) * FIFTH, rear.z)
        axles = p.at(st['s'] - WHEELBASE + FIFTH + TRAILER_AXLES)
        st['trailer'].set_transform(carla.Transform(king, carla.Rotation(yaw=_yaw(king, axles))))
        lamps = st.get('lamps') or []
        if lamps:
            on = int(GameTime.get_time() / BLINK_S) % 2 == 0
            frames = {'tractor': carla.Transform(rear, carla.Rotation(yaw=tyaw)),
                      'trailer': carla.Transform(king, carla.Rotation(yaw=_yaw(king, axles)))}
            for (body, x, y, z, yaw), lamp in zip(LAMPS, lamps):
                q = frames[body].transform(carla.Location(x, st['lamp_side'] * y, z))
                if not on:
                    q = carla.Location(q.x, q.y, q.z - 50.0)
                lamp.set_transform(carla.Transform(q, carla.Rotation(yaw=frames[body].rotation.yaw + yaw)))

    def update(self):
        st, h = self.st, self._h
        t = GameTime.get_time()
        dt = 0.0 if st['t'] is None else max(0.0, t - st['t'])
        st['t'] = t
        if h['state'] == 'armed':
            ego = self._scn.ego_vehicles[0]
            etf = CarlaDataProvider.get_transform(ego)
            ea = self._ego_along(etf.location) if etf is not None else None
            if ea is not None:
                v = ego.get_velocity().length()
                gap = st['entry_along'] - ea - ego.bounding_box.extent.x
                eta = gap / v if v > 1.0 else 1e9
                h['source_info']['pace'] = [round(min(eta, 99.0), 1), round(st['t_conf'] - st['lead'], 1)]
                # (no 'within 12 m' fallback: at 0.6x it released with the expert at the junction and the trailer swept
                # into it, 16 Dec; a waiting ego, stopped within 40 m, releases it)
                # ... and never later than leaves an ego that keeps its speed room to stop (gentle 2.5 m/s2, 8 m spare):
                # engaged, its t_conf is short, and released at 36 m from an ego at 15.8 m/s the expert hit it, 16 Dec
                # in_lead_s (if set): released so that its trailer's back reaches the ego's lane in_lead_s BEFORE an ego that
                # keeps its speed gets there (cutting into its way; with the defaults a quick ego slipped through ahead of
                # it: SimLingo, BLUE, MCL-VLA ok on the 16 Dec reruns)
                early = st['in_lead'] is not None and eta <= st['t_conf'] + st['in_lead']
                if early or eta <= st['t_conf'] - st['lead'] or 0.0 < gap <= v * v / 5.0 + 8.0 or (v < 0.5 and 0.0 < gap < 40.0):
                    h.update(state='reversing', onset_frame=GameTime.get_frame(), onset_time=t)
                    st['h_tractor'].update(state='reversing', onset_frame=h['onset_frame'], onset_time=t)
                    h['source_info'].update(ego_gap_at_release_m=round(gap, 1), ego_speed_at_release_ms=round(v, 2))
                    write_hazard_log(h)
            self.place()
            return running()
        if st['s'] > st['s_end']:
            st['v'] = min(st['vmax'], st['v'] + 0.8 * dt)
            st['s'] = max(st['s_end'], st['s'] - st['v'] * dt)
        self.place()
        # clear: the tractor's front axle past the ego's way (into the side road, beyond the conflict)
        if h['state'] == 'reversing' and st['s'] <= st['s_clear']:
            h.update(state='driving', landing_frame=GameTime.get_frame(), cleared_time=t)
            st['h_tractor'].update(state='driving', landing_frame=h['landing_frame'], cleared_time=t)
            write_hazard_log(h)
            write_hazard_log(st['h_tractor'])
        return running()


def _side_connector(scn, j, entry_along):
    """The connector from the side road on the ego's right turning left into the ego's road towards the ego's start:
    (entry waypoint, exit waypoint) or None."""
    ego_yaw = scn._route_at(entry_along).rotation.yaw
    best = None
    for en, ex in j.get_waypoints(carla.LaneType.Driving):
        rel_in = (en.transform.rotation.yaw - ego_yaw + 180) % 360 - 180
        rel_out = (ex.transform.rotation.yaw - ego_yaw + 180) % 360 - 180
        if abs(rel_in + 90.0) <= 30.0 and abs(abs(rel_out) - 180.0) <= 30.0:   # from the right, out towards the ego
            score = abs(rel_in + 90.0) + abs(abs(rel_out) - 180.0)
            if best is None or score < best[0]:
                best = (score, en, ex)
    return (best[1], best[2]) if best else None


def build(scn, cs, a, m, ctx):
    j, entry, centre, lights = scn._junction()
    pick = _side_connector(scn, j, entry)
    if pick is None:
        raise ValueError('lorryreverse: no side road on the right at junction {}'.format(j.id))
    en, ex = pick
    pts = []
    back, cur = [], en
    for _ in range(int(SIDE_IN_M)):
        nx = cur.previous(1.0)
        if not nx or nx[0].is_junction:
            break
        cur = nx[0]
        back.append(cur)
    pts = [w.transform.location for w in reversed(back)] + [en.transform.location]
    cur = en
    n_out = 0
    for _ in range(400):
        nx = cur.next(1.0)
        if not nx:
            break
        cur = min(nx, key=lambda w: w.transform.location.distance(ex.transform.location)) if cur.is_junction else nx[0]
        pts.append(cur.transform.location)
        if not cur.is_junction:
            n_out += 1
            if n_out >= OUT_M:
                break
    path = Path(pts)
    # it stands already engaged in its manoeuvre, ENGAGE_M back along its path from the end: the trailer angled into the
    # junction's mouth, short of the ego's lane
    s_full = float(len(pts) - 2)
    truck_len = WHEELBASE - FIFTH - TRAILER_AXLES + REAR_BEHIND_AXLES
    s_end = max(truck_len, len(back) - 2.0)   # it stops with the front axle at the side road's mouth, the trailer in it
    # where the path crosses the ego's lane: its point nearest the ego's route in the junction
    tr = scn._route_track() or []
    near = [p for p in tr if abs(p[0] - entry) < 40.0]
    best = None
    for i, q in enumerate(pts):
        for d, rtf in near:
            dist = q.distance(rtf.location)
            if best is None or dist < best[0]:
                best = (dist, i, d)
    _, i_conf, d_conf = best
    # its trailer's back starts at s_start - WHEELBASE + FIFTH + TRAILER_AXLES - REAR_BEHIND_AXLES along the path; engaged
    # by at most engage_m, and never so far that the back is within MIN_REAR_M of the ego's lane (engaged 6 m on Town05,
    # it stood in the ego's lane and both runs hit it before it moved, 16 Dec)
    back_off = WHEELBASE - FIFTH - TRAILER_AXLES + REAR_BEHIND_AXLES
    room = (s_full - back_off) - (i_conf + 2.5) - MIN_REAR_M
    engaged = max(0.0, min(float(m.get('engage_m', ENGAGE_M)), room))
    s_start = s_full - engaged
    s_rear0 = s_start - back_off
    v = float(m.get('rev_ms', 2.2))
    d_rear = max(0.0, s_rear0 - (i_conf + 2.5))     # (2.5: the ego lane's near edge, before the crossing point)
    t_conf = d_rear / v + 0.5 * v / 0.8
    s_clear = i_conf - 4.5                          # the tractor's front (1.5 m ahead of its axle) past the ego's lane
    aid = a.get('id', 'lorry')
    hidden = carla.Transform(pts[0] + carla.Location(z=-cs.Articulated.HIDE_M))

    def spawn(bp, tag):
        x = scn._spawn({'asset': bp, 'id': '{}_{}'.format(aid, tag), 'hazard': False}, hidden)
        no_physics(x)
        return x
    tr_body = spawn(TRACTOR, 'tractor')
    tr_parts = [(spawn(w['bp'], 'tw%d' % i), w) for i, w in enumerate(TRACTOR_WHEELS)]
    tl_body = spawn(m.get('trailer', TRAILER), 'trailer')
    tl_parts = [(spawn(w['bp'], 'lw%d' % i), w) for i, w in enumerate(TRAILER_WHEELS)]
    p0, p1 = path.at(s_start - WHEELBASE), path.at(s_start)
    tractor = cs.Articulated(tr_body, tr_parts, TRACTOR_BOX, carla.Transform(p0, carla.Rotation(yaw=_yaw(p1, p0))))
    trailer = cs.Articulated(tl_body, tl_parts, TRAILER_BOX, carla.Transform(p0, carla.Rotation(yaw=_yaw(p1, p0))))
    scn._carriers += [(aid + '_tractor', tr_body), (aid + '_trailer', tl_body)]
    conflict = pts[i_conf]
    # the expert waits short of the lorry's cab (its nose swings out towards the ego's lane as it turns): 6 m before where
    # the cab's front stands, on the ego's route (stopping at the junction put it beside the cab, 16 Dec)
    cab = path.at(s_start + 1.5)
    stop_along = min(entry - 1.0, (min(tr, key=lambda p_: p_[1].location.distance(cab))[0] if tr else entry) - 6.0)
    # a stop sign for the ego's approach (Town05's all-way stops): wait at its line instead (it is obeyed there; stopping
    # 30 m short then rolling through, the expert ran it at 1.3x, 16 Dec)
    approach = [scn._route_at(entry - d).location for d in range(0, 21, 2)]
    for x in scn._world.get_actors().filter('traffic.stop'):
        tv = x.trigger_volume
        c = x.get_transform().transform(tv.location)
        if any(q.distance(c) < max(tv.extent.x, tv.extent.y) + 1.5 for q in approach):
            stop_along = entry - 1.0
            break
    stop_at = scn._route_at(stop_along).location
    # The monitor watches the articulated trailer (its TRAILER_BOX, placed at the trailer's pose every tick), not the raw
    # body prop: static.prop.boxtrailerreversing is not in scenarios/prop_boxes.json, so the raw prop read CARLA 1.0's
    # box (world axes at spawn, never following the turn), and the lorry's meshes give the ego no collision events. The
    # 18 Dec openpilot run overlapped the trailer at 13.0 s at 9 m/s and scored ok (tools/lorry_contact_replay.py).
    # The tractor, which also backs through the ego's lane, gets its own record (corner_<id>__tractor.json). A stopped
    # ego in the trailer's sweep is hit too (contact_at_standstill), as for the reversing car.
    fwd_entry = scn._route_at(entry).get_forward_vector()
    h = scn._hazard(dict(a, asset=TRAILER), trailer, conflict, p1, fwd_entry, conflict, 'lorryreverse', state='armed')
    h_tr = scn._hazard(dict(a, asset=TRACTOR), tractor, conflict, p1, fwd_entry, conflict, 'lorryreverse', state='armed')
    h_tr.update(drivable=False, contact_at_standstill=True, log_name='{}__tractor'.format(scn._spec_id),
                source_info={'part': 'tractor'})
    h.update(contact_at_standstill=True)
    h.update(drivable=False, stop_at=stop_at, also_ids=[tr_body.id] + [x.id for x, _ in tr_parts + tl_parts],
             source_info={'stop_before_junction_m': round(entry - stop_along, 1), 'junction': j.id, 'path_m': len(pts), 'side_road_m': len(back), 'conflict_on_path_m': i_conf,
                          'nominal_t_conf_s': round(t_conf, 1), 'rev_ms': v,
                          # the film's hazard camera: high on the far corner of the junction, over the side road's mouth
                          'camera': {'at': [10.0, 8.0, 10.0], 'aim': [-4.0, -4.0, 0.5]}})
    # its indicator on the side of the side road (where its path starts, seen from the lorry as it stands)
    fwd_yaw = math.radians(_yaw(p1, p0))
    rx, ry = -math.sin(fwd_yaw), math.cos(fwd_yaw)
    lamp_side = 1.0 if (pts[0].x - p1.x) * rx + (pts[0].y - p1.y) * ry > 0 else -1.0
    lamps = []
    for k in range(len(LAMPS)):
        x = spawn(LAMP, 'lamp%d' % k)
        try:
            x.set_collisions(False)
        except (AttributeError, RuntimeError):
            pass
        scn._carriers.append(('{}_lamp{}'.format(aid, k), x))
        lamps.append(x)
    st = {'lamps': lamps, 'lamp_side': lamp_side, 't': None, 'path': path, 's': s_start, 's_end': s_end, 's_clear': s_clear, 'v': 0.0, 'vmax': v,
          'tractor': tractor, 'trailer': trailer, 'entry_along': entry, 't_conf': t_conf, 'lead': float(m.get('lead_s', 1.5)),
          'in_lead': float(m['in_lead_s']) if m.get('in_lead_s') is not None else None, 'h_tractor': h_tr}
    # the warning sign on the ego's right before the junction
    s_along = max(5.0, entry - float(m.get('sign_m', SIGN_M)))
    rtf = scn._route_at(s_along)
    swp = scn._map.get_waypoint(rtf.location)
    _l, right = carriageway(swp)
    sp = offset(rtf, 0.0, right + 0.9)
    sz = ground_z(scn._world, carla.Location(sp.x, sp.y, swp.transform.location.z + 1.5), swp.transform.location.z + 0.15, probe=4.0)
    clear_parked(scn, [(sp, 3.0)])
    sign = scn._spawn({'asset': SIGN, 'id': aid + '_sign', 'hazard': False}, carla.Transform(carla.Location(sp.x, sp.y, sz), rtf.rotation))
    sign.set_simulate_physics(False)
    scn._carriers.append((aid + '_sign', sign))
    h['source_info'].update(sign_m_before=round(entry - s_along, 1), engaged_m=round(engaged, 1), rear_to_ego_lane_m=round(d_rear, 1),
                           indicator='right' if lamp_side > 0 else 'left')
    pre, run = Reverse(scn, h, st, name='LorryReverseEarly'), Reverse(scn, h, st)
    scn._pre_trigger.append(pre)
    scn._extra.append(run)
    scn._extra.append(HazardMonitor(scn.ego_vehicles[0], tractor, h_tr))
    return trailer, h, None, conflict


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From when it starts to back up until it is clear: stop short of the junction."""
    if h.get('state') != 'reversing':
        return None
    return stop_short(agent, route_points, h['stop_at'], STOP_MARGIN_M, target_speed, brake, reduced, 'lorry reversing', h,
                      decel=COMFORT_DECEL)


def suitable(world, path, a, trig0, reject):
    """A side road on the right at the route's junction, joining it without lights on the route."""
    entry = next((w for w in path if w.is_junction), None)
    if entry is None:
        reject['lorryreverse: no junction'] += 1
        return False
    pts = [w.transform.location for w in path]
    for tl in world.get_actors().filter('traffic.traffic_light'):
        for sw in tl.get_stop_waypoints():
            if min(p.distance(sw.transform.location) for p in pts) < 6.0:
                reject['lorryreverse: a traffic light on the route'] += 1
                return False
    j = entry.get_junction()
    yaw = path[max(0, path.index(entry) - 3)].transform.rotation.yaw
    ok = False
    for en, ex in j.get_waypoints(carla.LaneType.Driving):
        rel_in = (en.transform.rotation.yaw - yaw + 180) % 360 - 180
        rel_out = (ex.transform.rotation.yaw - yaw + 180) % 360 - 180
        if abs(rel_in + 90.0) <= 30.0 and abs(abs(rel_out) - 180.0) <= 30.0:
            ok = True
    if not ok:
        reject['lorryreverse: no side road on the right'] += 1
    return ok


BUILDERS = {'lorryreverse': build}
EXPERT = {'lorryreverse': expert}
SUITABLE = {'lorryreverse': suitable}
BLOCKING = {'lorryreverse'}
ONSET_WORDS = {'lorryreverse': ('', 'lorry reversing into the side road')}
