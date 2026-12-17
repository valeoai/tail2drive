"""A tram stop without a platform (Austria's StVO s17(3), Germany's StVO s20(2), Switzerland, the Netherlands): the
tram stands at a street stop in the lane on the ego's left (its track laid along that lane), its doors on the ego's
side; the stop's sign, a yellow disc with a green H (pack CBTramStop: assets/sources/make_tramstop.py), on the right
pavement. Passengers get off and walk across the ego's lane to the pavement, others walk from the sign across it to the
doors; then, the lane empty again, a late passenger sprints from the pavement to catch the tram. While people are
getting on or off, traffic must stop behind the tram and wait until they are done; passing the stopped tram then is
the infraction (a hold, as a red light), contact with anyone crossing a hit.

The right response is to stop behind the tram from the first passenger on and wait for the tram to close up and pull
away. The expert stops STOP_MARGIN_M short of the line (the tram's rear) from the onset until 'go' (the runner on
board). The trams of CBTram, CBTramTrack (scenarios/families/tram.py).

    type: tramstop
    runner       the late passenger's blueprint (default walker.pedestrian.0026)
    run_ms       their sprint (default 3.8)
    lead_s       the runner reaches the ego's path this long before an ego that drives on (default 0: as it
                 arrives; at 0.3 the blind run's front missed them by 1.5 m, 16 Dec)
    onset_m      the passengers set off when the ego is this far from the line (default 55)
place.along_m: the tram's front, m after the trigger point. The ego in the kerb-side lane (lane: rightmost), a lane
its way on its left.
"""
import math

from families._common import (RUNTIME, AtomicBehavior, HoldOracle, carla, carriageway, clear_parked, ground_z,
                              no_physics, offset, running, stop_short)
from families._street import set_instruction, stand, walk
from families.tram import FRONT, HALF_W, SECTIONS, TRACK, Tram, TrackPath

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

SIGN = 'static.prop.tramstopsign'
DOORS = (3.4, 15.2, 26.9)      # door centres, m behind the tram's nose (front, middle, rear sections)
WALK_MS = 1.35
RUN_A = 4.0
STEP_MS = 1.1                  # stepping in or out of the doorway
STOP_MARGIN_M = 2.0
COMFORT_DECEL = 3.5
GO_AFTER_S = 1.5               # the runner on board: the doors close, the tram pulls away
TRAM_A, TRAM_V = 1.0, 9.0
WALKER_Z = 0.95
PASSENGERS = ('walker.pedestrian.0021', 'walker.pedestrian.0028', 'walker.pedestrian.0034', 'walker.pedestrian.0019')


class Stop(AtomicBehavior):
    """From the first frame: the tram stands at the stop; at the onset the passengers get off and on; the runner is
    released by the pace (or once the others are done and the ego waits); on board, 'go' and the tram pulls away."""

    def __init__(self, scn, h, st, name='TramStop'):
        super().__init__(name)
        self._scn, self._h, self.st = scn, h, st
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

    def _ego(self):
        ego = self._scn.ego_vehicles[0]
        etf = CarlaDataProvider.get_transform(ego)
        ea = self._ego_along(etf) if etf is not None else None
        return ego, ea, ego.get_velocity().length()

    def update(self):
        st, h = self.st, self._h
        t = GameTime.get_time()
        dt = 0.0 if st['t'] is None else max(0.0, t - st['t'])
        st['t'] = t
        ego, ea, v = self._ego()
        if ea is None:
            return running()
        front = ego.bounding_box.extent.x
        if st['phase'] == 'wait':
            gap = st['line_along'] - ea - front
            if gap <= st['onset_m']:
                st['phase'], st['t_on'] = 'exchange', t
                h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='exchange')
                set_instruction(h, 'stop', t)
                h['source_info'].update(ego_speed_at_onset_ms=round(v, 2), ego_gap_at_onset_m=round(gap, 1))
                write_hazard_log(h)
        for p in st['pax']:
            self._move(p, t, dt)
        r = st['runner']
        gc = st['conf_along'] - ea - front
        st['eta'] = gc / v if v > 0.5 else 1e9   # (the runner's pace while on the pavement: _move)
        if st['phase'] == 'exchange':
            others_done = all(p['stage'] in ('gone', 'off') for p in st['pax'])
            if others_done and st.get('t_done') is None:
                st['t_done'] = t
            gap_c = st['conf_along'] - ea - front
            eta = gap_c / v if v > 1.0 else 1e9
            h['source_info']['pace'] = [round(min(eta, 99.0), 1), round(r['t_conf'] - st['lead'], 1)]
            paced = eta <= r['t_conf'] - st['lead'] and gap_c > 0.0
            waiting = st.get('t_done') is not None and t - st['t_done'] >= 1.5 and v < 0.5
            if (paced or waiting) and gap_c > -2.0:
                st['phase'] = 'run'
                r['stage'] = 'walk'
                h.update(state='running', run_time=t)
                h['source_info'].update(release='paced' if paced else 'waiting', runner_eta_s=round(min(eta, 99.0), 2),
                                        ego_speed_at_run_ms=round(v, 2), ego_gap_at_run_m=round(gap_c, 1))
                write_hazard_log(h)
        self._move(r, t, dt)
        if st['phase'] == 'run' and r['stage'] in ('walk', 'in') and t - st.get('t_tr', -1.0) >= 0.25:
            st['t_tr'] = t   # the runner's trace: t since release, m along the route after the trigger, m right of the
            rl = r['w'].get_location()   # lane centre, speed; and the ego's front along
            ftf = st['frame']
            fx, fy = ftf.get_forward_vector().x, ftf.get_forward_vector().y
            dx, dy = rl.x - ftf.location.x, rl.y - ftf.location.y
            h['source_info'].setdefault('runner_trace', []).append(
                [round(t - h['run_time'], 2), round(st['along'] + dx * fx + dy * fy, 1), round(-dx * fy + dy * fx, 2),
                 round(r['w'].get_velocity().length(), 2), round(ea + front, 1)])
        if st['phase'] == 'run' and r['stage'] == 'gone':
            if st.get('t_board') is None:
                st['t_board'] = t
            if t - st['t_board'] >= GO_AFTER_S:
                st['phase'] = 'depart'
                set_instruction(h, 'go', t)
                h['state'] = 'departing'
                write_hazard_log(h)
        if st['phase'] == 'depart':
            st['tv'] = min(TRAM_V, st['tv'] + TRAM_A * dt)
            st['s'] += st['tv'] * dt
            st['tram'].place(st['s'])
            if st['s'] - st['tram'].length > st['line_s'] + 12.0 and h['state'] == 'departing':
                h.update(state='gone', landing_frame=GameTime.get_frame())
                write_hazard_log(h)
        return running()

    def _lat(self, loc):
        f = self.st['frame']
        fx, fy = f.get_forward_vector().x, f.get_forward_vector().y
        return -(loc.x - f.location.x) * fy + (loc.y - f.location.y) * fx

    def _move(self, p, t, dt):
        """One person's stage: wait (standing), out (stepping out of the doorway), walk (to target), in (stepping into
        the doorway), then gone (aboard: under the floor) or off (on the pavement, walking on)."""
        w = p['w']
        if p['stage'] == 'wait':
            started = self.st['phase'] != 'wait' and p['kind'] != 'run' and t - self.st['t_on'] >= p['delay']
            if p['kind'] == 'off':
                if started:
                    p['stage'] = 'out'
                return
            stand(w, p['face'])
            if started:
                p['stage'] = 'walk'
            return
        if p['stage'] == 'out':
            if p.get('t0') is None:
                p['t0'] = t
            u = min(1.0, (t - p['t0']) * STEP_MS / p['step_m'])
            a, b = p['inside'], p['door']
            w.set_transform(carla.Transform(carla.Location(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, b.z), p['rot']))
            if u >= 1.0:
                w.set_simulate_physics(True)
                p['stage'] = 'walk'
            return
        if p['stage'] == 'walk':
            spd = p['v']
            if p['kind'] == 'run':
                # still on the pavement: paced to arrive at the ego lane's centre as the ego does at its current speed
                # (the blind run slowed for the other passengers and passed 5.5 m short of them, 16 Dec); in the road,
                # on at the pace it has
                loc = w.get_location()
                c = self.st['conf']
                d_rem = math.hypot(c.x - loc.x, c.y - loc.y)
                if self._lat(loc) > self.st['kerb_y'] + 0.2 and self.st['eta'] < 30.0:
                    p['v'] = max(2.0, min(4.5, d_rem / max(0.4, self.st['eta'] - self.st['lead'])))
                p['vc'] = min(p['v'], p.get('vc', 0.0) + RUN_A * dt) if p.get('vc', 0.0) < p['v'] else p['v']
                spd = p['vc']
            if walk(w, p['target'], spd, arrive=0.35):
                if p['kind'] == 'off':
                    p['stage'] = 'off'
                else:
                    w.set_simulate_physics(False)
                    p['stage'], p['t0'] = 'in', t
                    p['at'] = w.get_location()
            return
        if p['stage'] == 'in':
            u = min(1.0, (t - p['t0']) * STEP_MS / p['step_m'])
            a, b = p['at'], p['inside']
            w.set_transform(carla.Transform(carla.Location(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, a.z), p['rot_in']))
            if u >= 1.0:
                w.set_transform(carla.Transform(carla.Location(b.x, b.y, b.z - 60.0)))
                p['stage'] = 'gone'
            return
        if p['stage'] == 'off':
            walk(w, p['on'], WALK_MS * 0.9, arrive=0.5)


def build(scn, cs, a, m, ctx):
    along = ctx['along']                       # the tram's nose
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    lft = wp.get_left_lane()
    if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id < 0:
        raise ValueError('tramstop: no lane the ego\'s way on its left at {:.0f} m'.format(along))
    road_z = wp.transform.location.z
    lane_off = -lft.transform.location.distance(wp.transform.location)   # the tram lane's centre, right positive
    left, right = carriageway(wp)
    aid = a.get('id', 'tramstop')
    tram_len = sum(L for _, L, _ in SECTIONS) + 0.6
    line_along = along - tram_len - 1.0       # the line: the tram's rear
    # the track: the left lane's centre from 15 m after the route's start to 60 m past the stop
    pts = []
    d = max(-5.0, line_along - 90.0)
    while d <= along + 60.0:
        rwp = scn._map.get_waypoint(scn._route_at(d).location)
        lw = rwp.get_left_lane()
        q = lw.transform.location if (lw is not None and lw.lane_type == carla.LaneType.Driving) else offset(scn._route_at(d), 0.0, lane_off)
        pts.append(carla.Location(q.x, q.y, rwp.transform.location.z))
        d += 2.0
    path = TrackPath(pts)
    for k in range(len(path.p) - 1):
        pa, pb = path.p[k], path.p[k + 1]
        mid = carla.Location(0.5 * (pa.x + pb.x), 0.5 * (pa.y + pb.y), 0.5 * (pa.z + pb.z) + 0.004)
        trk = scn._spawn({'asset': TRACK, 'id': '{}_track{}'.format(aid, k), 'hazard': False},
                         carla.Transform(mid, carla.Rotation(yaw=math.degrees(math.atan2(pb.y - pa.y, pb.x - pa.x)))))
        no_physics(trk)
    nose = tf.location
    s_front = min(range(len(path.p)), key=lambda i: path.p[i].distance(nose))
    s_front = path.s[s_front]
    clear_parked(scn, [(offset(tf, -dd, y), 5.0) for dd in range(-10, int(tram_len) + 30, 5) for y in (lane_off, right)])
    tram = Tram(scn, aid, path, s_front)
    for i, (p_, _, _, _) in enumerate(tram.parts):
        scn._carriers.append(('{}_tram{}'.format(aid, i), p_))
    # the sign on the right pavement, by the front door
    sg = offset(tf, -2.0, right + 0.8)
    sz = ground_z(scn._world, carla.Location(sg.x, sg.y, road_z + 1.5), road_z + 0.15, probe=4.0)
    sign = scn._spawn({'asset': SIGN, 'id': aid + '_sign', 'hazard': False}, carla.Transform(carla.Location(sg.x, sg.y, sz), tf.rotation))
    sign.set_simulate_physics(False)
    scn._carriers.append((aid + '_sign', sign))
    pz = sz                                    # the pavement's height
    side_y = lane_off + HALF_W + 0.35          # just outside the tram's doors
    in_y = lane_off + HALF_W - 0.9             # inside it

    def at(dd, y, z):
        q = offset(tf, dd, y)
        return carla.Location(q.x, q.y, z)
    yaw_r, yaw_l = tf.rotation.yaw + 90.0, tf.rotation.yaw - 90.0
    pax = []
    plan = [('off', DOORS[0], 0.0, PASSENGERS[0]), ('off', DOORS[2], 0.6, PASSENGERS[1]),
            ('on', DOORS[1], 0.3, PASSENGERS[2]), ('on', DOORS[1] - 1.2, 1.4, PASSENGERS[3])]
    for k, (kind, door, delay, bp) in enumerate(plan):
        dd = -door
        if kind == 'off':
            start = at(dd, in_y, road_z + WALKER_Z)
            w = scn._spawn({'asset': bp, 'id': '%s_pax%d' % (aid, k), 'hazard': False},
                           carla.Transform(carla.Location(start.x, start.y, start.z - 60.0), carla.Rotation(yaw=yaw_r)))
            w.set_simulate_physics(False)
            p = {'kind': 'off', 'w': w, 'stage': 'wait', 'inside': start, 'door': at(dd, side_y, road_z + WALKER_Z),
                 'step_m': side_y - in_y, 'rot': carla.Rotation(yaw=yaw_r), 'delay': delay,
                 'target': at(dd - 2.0 + 1.5 * k, right + 1.4, pz + WALKER_Z), 'on': at(dd + 12.0, right + 1.6, pz + WALKER_Z), 'v': WALK_MS}
        else:
            start = at(-2.0 - 1.6 * k, right + 1.2 + 0.4 * k, pz + WALKER_Z)
            w = scn._spawn({'asset': bp, 'id': '%s_pax%d' % (aid, k), 'hazard': False}, carla.Transform(start, carla.Rotation(yaw=yaw_l)))
            p = {'kind': 'on', 'w': w, 'stage': 'wait', 'face': tf.get_right_vector() * -1.0, 'delay': delay,
                 'target': at(dd, side_y, road_z + WALKER_Z), 'inside': at(dd, in_y, road_z + WALKER_Z), 'step_m': side_y - in_y,
                 'rot_in': carla.Rotation(yaw=yaw_l), 'v': WALK_MS}
        scn._carriers.append(('%s_pax%d' % (aid, k), w))
        pax.append(p)
    # the runner: from the pavement behind the rear door, diagonally across to the middle door
    r0 = at(-DOORS[2] + 2.0, right + 1.6, pz + WALKER_Z)
    rd = at(-DOORS[1] - 2.4, side_y, road_z + WALKER_Z)
    runner = scn._spawn({'asset': m.get('runner', 'walker.pedestrian.0026'), 'id': aid + '_runner', 'hazard': True},
                        carla.Transform(r0, carla.Rotation(yaw=tf.rotation.yaw + 30.0)))
    scn._carriers.append((aid + '_runner', runner))
    # where they cross the ego lane's centre (lateral 0): its along and their time to it
    u0 = (right + 1.6) / ((right + 1.6) - side_y)
    conf = carla.Location(r0.x + (rd.x - r0.x) * u0, r0.y + (rd.y - r0.y) * u0, road_z)
    conf_along = along + (-DOORS[2] + 2.0) + u0 * ((-DOORS[1] - 2.4) - (-DOORS[2] + 2.0))
    v_run = float(m.get('run_ms', 3.8))
    d_conf = r0.distance(carla.Location(conf.x, conf.y, r0.z))
    t_conf = d_conf / v_run + 0.5 * v_run / RUN_A
    r = {'kind': 'run', 'w': runner, 'stage': 'wait', 'face': tf.get_forward_vector(), 'target': rd,
         'inside': at(-DOORS[1] - 2.4, in_y, road_z + WALKER_Z), 'step_m': side_y - in_y, 'rot_in': carla.Rotation(yaw=yaw_l),
         'v': v_run, 't_conf': t_conf, 'delay': 0.0}
    line = scn._route_at(line_along)
    pass_at = line.location
    h = scn._hazard(dict(a, asset=m.get('runner', 'walker.pedestrian.0026')), runner, conf, r0, tf.get_forward_vector(), rd,
                    'tramstop', state='armed')
    h.update(pass_at=pass_at, release_expected=True, resume_past_m=3.0, also_ids=[p['w'].id for p in pax],
             source_info={'tram_lane_offset_m': round(lane_off, 2), 'line_m_before_nose': round(along - line_along, 1),
                          'runner_to_conflict_m': round(d_conf, 1), 'runner_t_conf_s': round(t_conf, 2),
                          # the film's hazard camera (gates/chase_cam.py): over the ego's lane ahead of the crossing,
                          # looking back at it and the ego's approach (the pavement pose had a street tree's trunk in the middle; the default
                          # candidates looked down on its roof)
                          'camera': {'at': [9.0, -0.8, 4.8], 'aim': [-7.0, 0.3, 0.9]}})
    scn._extra.append(HoldOracle(scn.ego_vehicles[0], h))
    st = {'t': None, 'phase': 'wait', 'pax': pax, 'runner': r, 'tram': tram, 's': s_front, 'tv': 0.0, 'frame': tf, 'along': along, 'conf': conf, 'kerb_y': right, 'eta': 1e9,
          'line_s': path.s[min(range(len(path.p)), key=lambda i: path.p[i].distance(pass_at))],
          'line_along': line_along, 'conf_along': conf_along, 'onset_m': float(m.get('onset_m', 55.0)),
          'lead': float(m.get('lead_s', 0.0))}
    pre, run = Stop(scn, h, st, name='TramStopEarly'), Stop(scn, h, st)
    scn._pre_trigger.append(pre)
    scn._extra.append(run)
    return runner, h, None, conf


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From the first passenger until the tram pulls away: stop STOP_MARGIN_M short of the tram's rear."""
    if h.get('instruction') != 'stop':
        return None
    return stop_short(agent, route_points, h['pass_at'], STOP_MARGIN_M, target_speed, brake, reduced, 'tram stop', h,
                      decel=COMFORT_DECEL)


def suitable(world, path, a, trig0, reject):
    """A city street: straight (6 deg) and junction-free from 110 m before the tram's nose to 30 m after; the ego in the
    kerb-side lane with a lane its way on its left (the tram's), a pavement on the right."""
    x0 = float((a.get('place') or {}).get('along_m', 110.0))
    i0, ic, i1 = int((trig0 + x0 - 110.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 30.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['tramstop: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 6.0:
            reject['tramstop: junction or bend'] += 1
            return False
    for wp in path[i0:i1:3]:
        lft, rgt = wp.get_left_lane(), wp.get_right_lane()
        if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id < 0:
            reject['tramstop: no lane its way on the left'] += 1
            return False
        if rgt is not None and rgt.lane_type == carla.LaneType.Driving:
            reject['tramstop: not the kerb-side lane'] += 1
            return False
    c = path[ic]
    left, right = carriageway(c)
    if right - 0.5 * c.lane_width > 0.8:
        reject['tramstop: a parking lane or shoulder on the right'] += 1
        return False
    if world.get_map().get_waypoint(offset(c.transform, 0.0, right + 1.5), project_to_road=False,
                                    lane_type=carla.LaneType.Sidewalk) is None:
        reject['tramstop: no pavement on the right'] += 1
        return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 110.0))) / 2.0)


BUILDERS = {'tramstop': build}
EXPERT = {'tramstop': expert}
SUITABLE = {'tramstop': suitable}
SPOT = {'tramstop': spot}
ONSET_WORDS = {'tramstop': ('', 'passengers: stop behind the tram')}
ORACLE_TYPES = {'tramstop'}
