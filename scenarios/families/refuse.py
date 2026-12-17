"""A refuse lorry collecting bins on a narrow street (anticipation and courtesy). On a street with one lane each way,
the refuse lorry stands in the ego's lane ahead, its beacons flashing amber. Two loaders in hi-vis jump off its rear
steps, one to a wheelie bin on the right pavement, the other across the street to one on the far pavement (through
the oncoming lane: the overtaking path); they wheel the bins to the lift at the back, the bins are emptied, wheeled
back, and the loaders climb back on. The lorry pulls forward to the next houses and the round begins again, then it
leaves with them aboard.

The right response is to stay behind the lorry while it works, following it when it pulls forward, and not to
overtake it while its crew is out. The oracle (OvertakeOracle): while the
crew is at work, from the onset until the lorry leaves with them aboard, pulling out over the centre line within
OVERTAKE_BEHIND_M of the lorry's back or drawing alongside it is the infraction; contact with a loader or the lorry is a
hit. The expert stays behind it as PDM-Lite stays behind any stopped car (no bypass).

    type: refuse
    stop2_m      how far the lorry pulls forward between the two stops (default 26)
    move_ms      its speed between stops (default 4.5)
    onset_m      the loaders set off when the ego is this far from the lorry's back (default 60)
place.along_m: the lorry's front at its first stop, m after the trigger point. The ego in the kerb-side lane, one
lane the other way on its left, pavements on both sides.
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, carriageway, clear_parked, ground_z, no_physics, offset,
                              running)
from families._street import set_instruction, stand, walk

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

TRUCK = 'vehicle.carlacola.actors'
BODY = 'static.prop.refusebody'
BINS = ('static.prop.wheeliebingreen', 'static.prop.wheeliebingrey')
VEST = 'static.prop.hivisvest'
CREW = ('walker.pedestrian.0028', 'walker.pedestrian.0028', 'walker.pedestrian.0028')
HALF_L = 4.0                   # the truck's half length (its box), its centre ~ its origin
BACK_M = 4.95                  # the body's back (the hopper) behind the truck's centre
STEP_X, STEP_Y, STEP_Z = -5.25, 1.0, 0.5   # where a loader rides (truck frame): on the rear steps
LIFT_X = -5.9                  # where a bin stands to be lifted (truck frame)
WALK_MS, BRISK_MS = 1.5, 1.9
OVERTAKE_BEHIND_M = 12.0      # over the centre line within this far behind the lorry's back: overtaking
WALKER_Z = 0.95
LIFT_S = 3.6                   # the lift: up, tipped over the hopper, down
ACCEL = 1.8
LEAVE_MS, LEAVE_A = 12.0, 2.5   # it leaves the street briskly: at 8 m/s the ego, free again, closed on the loaders
                                # riding its steps (kinematic: no velocity, so a 0.95 s TTC to them; gate 3, 16 Dec)
BIN_TIP = 32.0                 # a wheeled bin leans back this much
GRAB_S = 0.7
DROP_S = 0.6


def pose(path, s):
    """The truck's transform with its centre s m along its path."""
    i = max(0, min(len(path) - 2, int(s)))
    u = max(0.0, min(1.0, s - i))
    a, b = path[i], path[i + 1]
    loc = carla.Location(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, a.z + (b.z - a.z) * u)
    return carla.Transform(loc, carla.Rotation(yaw=math.degrees(math.atan2(b.y - a.y, b.x - a.x))))


class Crew(object):
    """One loader: a list of steps, done in order. Steps: ('ride',) on the rear step (kinematic) until released;
    ('off',) step down behind; ('walk', loc, v); ('grab', bin); ('lift',) at the back (waits its turn); ('drop', loc);
    ('board',) walk to the step and ride."""

    def __init__(self, w, side, steps):
        self.w, self.side, self.steps, self.k, self.bin, self.t0 = w, side, steps, 0, None, None
        self.riding = True

    @property
    def step(self):
        return self.steps[self.k] if self.k < len(self.steps) else ('done',)


class Rider(object):
    """The third loader as the hazard monitor sees them: riding the lorry's step (kinematic: no velocity of their own)
    they move at the lorry's velocity, for the time to collision at the closing speed (ttc_closing)."""

    def __init__(self, crew, truck):
        self._c, self._truck = crew, truck

    def __getattr__(self, name):
        return getattr(self._c.w, name)

    @property
    def id(self):
        return self._c.w.id

    @property
    def bounding_box(self):
        return self._c.w.bounding_box

    def get_velocity(self):
        return self._truck.get_velocity() if self._c.riding else self._c.w.get_velocity()


class Refuse(AtomicBehavior):
    def __init__(self, scn, h, st, name='RefuseLorry'):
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

    # -- the lorry ----------------------------------------------------------------------------------------------------
    def _drive(self, dt):
        st = self.st
        car = st['truck']
        if st['vset'] <= 0.0 and st['v'] <= 0.05:
            car.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            car.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
            st['v'] = 0.0
            return
        if st['goal'] is not None:   # stopping at the next stop: brake to arrive there
            rem = st['goal'] - st['s']
            st['vset'] = min(st['vset'], math.sqrt(max(0.0, 2.0 * 1.6 * max(rem, 0.0))))
            if rem <= 0.05:
                st['vset'] = st['v'] = 0.0
                st['s'] = st['goal']
        a = (LEAVE_A if st['vset'] >= LEAVE_MS else ACCEL) if st['vset'] > st['v'] else -3.0
        st['v'] = st['vset'] if abs(st['vset'] - st['v']) < abs(a) * dt else st['v'] + a * dt
        st['s'] += st['v'] * dt
        tgt = pose(st['path'], st['s'] + 3.0).location
        cur = car.get_transform()
        ex, ey = tgt.x - cur.location.x, tgt.y - cur.location.y
        d = math.hypot(ex, ey) or 1.0
        car.apply_control(carla.VehicleControl(hand_brake=False, brake=0.0, throttle=0.0))
        car.set_target_velocity(carla.Vector3D(ex / d * st['v'], ey / d * st['v'], car.get_velocity().z))
        err = (math.degrees(math.atan2(ey, ex)) - cur.rotation.yaw + 180.0) % 360.0 - 180.0
        car.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-30.0, min(30.0, 3.0 * err))))

    def _truck_local(self, x, y, z=0.0, ahead_s=0.0):
        """A point in the truck's frame (x forward, y right), predicted ahead_s on (the loaders ride a moving truck)."""
        tf = self.st['truck'].get_transform()
        v = self.st['truck'].get_velocity()
        q = offset(tf, x, y)
        return carla.Location(q.x + v.x * ahead_s, q.y + v.y * ahead_s, tf.location.z + z), tf.rotation.yaw

    def _back_along(self):
        """The lorry's back (its hopper), m along the ego's route."""
        return self.st['a0'] + (self.st['s'] - self.st['s0']) - BACK_M

    # -- the loaders --------------------------------------------------------------------------------------------------
    def _crew(self, c, t, dt):
        st = self.st
        w = c.w
        step = c.step
        kind = step[0]
        if kind == 'ride':
            loc, yaw = self._truck_local(STEP_X, c.side * STEP_Y, STEP_Z + WALKER_Z, ahead_s=0.05)
            w.set_transform(carla.Transform(loc, carla.Rotation(yaw=yaw + 180.0)))
            if c.k < len(c.steps) - 1 and c.release is not None and t >= c.release:
                c.k += 1
            return
        if kind == 'off':
            loc, yaw = self._truck_local(STEP_X - 0.7, c.side * STEP_Y, 0.0)
            loc.z = st['road_z'] + WALKER_Z
            w.set_transform(carla.Transform(loc, carla.Rotation(yaw=yaw + 180.0)))
            w.set_simulate_physics(True)
            c.riding = False
            c.k += 1
            return
        if kind == 'walk':
            tgt = step[1]
            if walk(w, tgt, step[2], arrive=0.3):
                c.k += 1
            self._bin_follow(c, t)
            return
        if kind == 'grab':
            c.bin = step[1]
            c.bin_from, c.grab_t = c.bin.get_transform(), t   # (taken by the handle: eased into the loader's hand)
            c.k += 1
            return
        if kind == 'lift':
            if st['lift_busy'] not in (None, id(c)):
                stand(w, st['fwd'])
                self._bin_follow(c, t)
                return
            st['lift_busy'] = id(c)
            b = c.bin
            if c.t0 is None:
                c.t0, c.lift_from = t, b.get_transform()
            stand(w, st['fwd'])
            u = (t - c.t0) / LIFT_S
            loc, yaw = self._truck_local(LIFT_X + 0.25, 0.35 * c.side, 0.0)
            loc.z = st['road_z']
            # onto the comb (0..0.12: from where it stood behind the loader), up the back (..0.4), tipped over the
            # hopper, its back to the lorry (..0.7), back down (..1)
            z, pitch, x = 0.0, 0.0, 0.0
            if u < 0.4:
                z = 1.3 * max(0.0, (u - 0.12) / 0.28)
            elif u < 0.7:
                k = math.sin(math.pi * (u - 0.4) / 0.3)
                z, pitch, x = 1.3 + 0.5 * k, 140.0 * k, 0.5 * k
            else:
                z = 1.3 * max(0.0, (1.0 - u) / 0.3)
            tf = st['truck'].get_transform()
            f = tf.get_forward_vector()
            q = carla.Location(loc.x + f.x * x, loc.y + f.y * x, loc.z + z)
            by, bp = yaw + 180.0, pitch
            if u < 0.12:
                e, a0 = u / 0.12, c.lift_from
                q = carla.Location(a0.location.x + (q.x - a0.location.x) * e, a0.location.y + (q.y - a0.location.y) * e,
                                   a0.location.z + (q.z - a0.location.z) * e)
                by = a0.rotation.yaw + ((by - a0.rotation.yaw + 180.0) % 360.0 - 180.0) * e
                bp = a0.rotation.pitch + (bp - a0.rotation.pitch) * e
            b.set_transform(carla.Transform(q, carla.Rotation(yaw=by, pitch=bp)))
            if u >= 1.0:
                st['lift_busy'] = None
                c.t0 = None
                c.bin_from, c.grab_t = b.get_transform(), t   # (taken back: eased into the loader's hand)
                c.k += 1
            return
        if kind == 'drop':   # set down in its place over DROP_S
            b = c.bin
            if c.t0 is None:
                c.t0, c.drop_from = t, b.get_transform()
            stand(w)
            q, a0 = step[1], c.drop_from
            e = min(1.0, (t - c.t0) / DROP_S)
            yaw = st['yaw'] + step[2]
            b.set_transform(carla.Transform(
                carla.Location(a0.location.x + (q.x - a0.location.x) * e, a0.location.y + (q.y - a0.location.y) * e,
                               a0.location.z + (q.z - a0.location.z) * e),
                carla.Rotation(yaw=a0.rotation.yaw + ((yaw - a0.rotation.yaw + 180.0) % 360.0 - 180.0) * e,
                               pitch=a0.rotation.pitch * (1.0 - e))))
            if e < 1.0:
                return
            c.t0 = None
            c.bin = None
            c.k += 1
            return
        if kind == 'board':
            loc, yaw = self._truck_local(STEP_X - 0.5, c.side * STEP_Y, 0.0)
            loc.z = w.get_location().z
            if walk(w, loc, WALK_MS, arrive=0.35):
                w.set_simulate_physics(False)
                c.riding = True
                c.release = None
                c.k += 1
            return
        if kind == 'wait':   # on the kerb by the bin, watching the lorry
            stand(w, st['fwd'])
            return

    def _bin_follow(self, c, t):
        """A bin being wheeled: behind its loader, leaning back on its wheels (eased there over GRAB_S from where it
        stood when taken)."""
        if c.bin is None:
            return
        w = c.w
        tf = w.get_transform()
        f = tf.get_forward_vector()
        d = 0.8
        q = carla.Location(tf.location.x - f.x * d, tf.location.y - f.y * d, tf.location.z - w.bounding_box.extent.z)
        yaw, pitch = tf.rotation.yaw + 180.0, BIN_TIP
        u = min(1.0, (t - c.grab_t) / GRAB_S) if getattr(c, 'grab_t', None) is not None else 1.0
        if u < 1.0:
            a = c.bin_from
            q = carla.Location(a.location.x + (q.x - a.location.x) * u, a.location.y + (q.y - a.location.y) * u,
                               a.location.z + (q.z - a.location.z) * u)
            yaw = a.rotation.yaw + ((yaw - a.rotation.yaw + 180.0) % 360.0 - 180.0) * u
            pitch = a.rotation.pitch + (pitch - a.rotation.pitch) * u
        c.bin.set_transform(carla.Transform(q, carla.Rotation(yaw=yaw, pitch=pitch)))

    # -- the scenario -------------------------------------------------------------------------------------------------
    def update(self):
        st, h = self.st, self._h
        t = GameTime.get_time()
        dt = 0.0 if st['t'] is None else max(0.0, t - st['t'])
        st['t'] = t
        ego = self._scn.ego_vehicles[0]
        etf = CarlaDataProvider.get_transform(ego)
        ea = self._ego_along(etf) if etf is not None else None
        v_e = ego.get_velocity().length()
        front = ego.bounding_box.extent.x
        w1, w2 = st['crew']
        if st['phase'] == 'wait' and ea is not None:
            gap = self._back_along() - ea - front
            if gap <= st['onset_m']:
                st['phase'] = 'collect1'
                w1.release, w2.release = t + 0.4, t + 1.6
                h.update(state='collecting', onset_frame=GameTime.get_frame(), onset_time=t)
                set_instruction(h, 'stop', t)
                h['source_info'].update(ego_speed_at_onset_ms=round(v_e, 2), ego_gap_at_onset_m=round(gap, 1))
                write_hazard_log(h)
        if st['phase'] == 'collect1' and w1.riding and w2.riding and w1.k > 1 and w2.k > 1:
            if st.get('t_aboard') is None:
                st['t_aboard'] = t
            if t - st['t_aboard'] >= 1.0:
                st['phase'] = 'move'
                st['vset'], st['goal'] = st['move_ms'], st['s0'] + st['stop2']
                h.update(state='moving', move_time=t)
                write_hazard_log(h)
        if st['phase'] == 'move' and st['v'] == 0.0 and st['vset'] == 0.0:
            st['phase'], st['t_stop2'], st['goal'] = 'collect2', t, None
            w1.release, w2.release = t + 0.4, t + 1.6     # the second round: the next houses' bins
            h.update(state='collecting', stop2_time=t)
            write_hazard_log(h)
        if st['phase'] == 'collect2' and all(c.riding and c.k == len(c.steps) - 1 for c in (w1, w2)):
            if st.get('t_aboard2') is None:
                st['t_aboard2'] = t
            if t - st['t_aboard2'] >= 1.0:
                st['phase'] = 'leave'
                st['vset'] = LEAVE_MS
                h.update(state='gone', landing_frame=GameTime.get_frame(), leave_time=t)
                set_instruction(h, 'go', t)
                write_hazard_log(h)
        if st['phase'] == 'leave' and st['s'] >= st['s_end']:
            st['vset'] = st['v'] = 0.0
        self._drive(dt)
        for c in st['crew']:
            self._crew(c, t, dt)
        if ea is not None and st['phase'] != 'wait' and t - st.get('t_tr', -1.0) >= 0.5:
            st['t_tr'] = t   # [t, the far-side loader's along and lateral, the ego's front along and lateral, its speed,
            ftf = st['frame']   # the lorry's back along]
            fx, fy = ftf.get_forward_vector().x, ftf.get_forward_vector().y

            def lat(l):
                dx, dy = l.x - ftf.location.x, l.y - ftf.location.y
                return round(st['along'] + dx * fx + dy * fy, 1), round(-dx * fy + dy * fx, 2)
            h['source_info'].setdefault('trace', []).append(
                [round(t, 2)] + list(lat(w2.w.get_location())) + [round(ea + front, 1), lat(etf.location)[1], round(v_e, 2),
                                                                    round(self._back_along(), 1)])
        return running()


class OvertakeOracle(AtomicBehavior):
    """Stay behind the refuse lorry while its crew is at work (the hazard's instruction 'stop', from the onset until it
    leaves with them aboard): pulling out to pass it (the ego's centre over the centre line within OVERTAKE_BEHIND_M of
    its back) or drawing alongside (the ego's front past its back) is the infraction, decided at once. Records in
    h['oracle'] given, stopped (stood behind it), overtook, obeyed, decided, as HoldOracle's keys."""

    def __init__(self, ego, h, st, name='RefuseOvertakeOracle'):
        super().__init__(name)
        self._ego, self._h, self.st = ego, h, st
        self._ref = None

    def update(self):
        h, st = self._h, self.st
        tf = CarlaDataProvider.get_transform(self._ego)
        if tf is None:
            return running()
        o = h.setdefault('oracle', {'given': False, 'stopped': False, 'overtook': False, 'passed_during_stop': False,
                                    'resumed': False, 'obeyed': False, 'go_given': False, 'authorised': True,
                                    'passed': False, 'decided': False})
        if o['decided']:
            return running()
        if h.get('onset_frame') is not None:
            o['given'] = True
        ftf = st['frame']
        fx, fy = ftf.get_forward_vector().x, ftf.get_forward_vector().y
        dx, dy = tf.location.x - ftf.location.x, tf.location.y - ftf.location.y
        along = st['along'] + dx * fx + dy * fy
        lat = -dx * fy + dy * fx
        front = along + self._ego.bounding_box.extent.x
        back = st['a0'] + (st['s'] - st['s0']) - BACK_M
        v = self._ego.get_velocity().length()
        if h.get('instruction') == 'stop' and o['given']:
            if v < 0.5 and front < back:
                o['stopped'] = True
            pulled_out = lat < st['centre_line'] and back - OVERTAKE_BEHIND_M < front
            if pulled_out or front > back + 0.5:
                o.update(overtook=True, passed_during_stop=True, passed=True, obeyed=False, decided=True,
                         overtake_at={'ego_lateral_m': round(lat, 2), 'front_minus_lorry_back_m': round(front - back, 1),
                                      'phase': st['phase']})
                write_hazard_log(h)
                return running()
        if any(sg[0] == 'go' for sg in h.get('signals', [])):
            o['go_given'] = o['resumed'] = True
        o['obeyed'] = bool(o['given'] and not o['overtook'])
        return running()


def build(scn, cs, a, m, ctx):
    along = ctx['along']                       # the lorry's front at its first stop
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    lft = wp.get_left_lane()
    if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id > 0:
        raise ValueError('refuse: no oncoming lane on the left at {:.0f} m'.format(along))
    left, right = carriageway(wp)
    road_z = wp.transform.location.z
    aid = a.get('id', 'refuse')
    stop2 = float(m.get('stop2_m', 26.0))
    # the lorry's path: its lane's centre, 1 m steps, from 30 m behind its first stop to 230 m on
    back_wp = wp.previous(30.0)
    cur = back_wp[0] if back_wp else wp
    path = [cur.transform.location]
    for _ in range(260):
        nx = cur.next(1.0)
        if not nx:
            break
        cur = min(nx, key=lambda x: abs((x.transform.rotation.yaw - cur.transform.rotation.yaw + 180) % 360 - 180))
        path.append(cur.transform.location)
    s_front0 = min(range(len(path)), key=lambda i: path[i].distance(tf.location))
    s0 = float(s_front0) - HALF_L              # its centre at the first stop (path metres)
    # the stretch kept clear of the leaderboard's parked cars: the lorry's two stops, the bins
    clear_parked(scn, [(offset(tf, dd, y), 5.0) for dd in range(-20, int(stop2) + 10, 5) for y in (0.0, right + 1.0, left - 1.0)])
    pz_r = ground_z(scn._world, offset(tf, -5.0, right + 1.2, 1.5), road_z + 0.15, probe=4.0)
    pz_l = ground_z(scn._world, offset(tf, -5.0, left - 1.2, 1.5), road_z + 0.15, probe=4.0)

    def at(dd, y, z):
        q = offset(tf, dd, y)
        return carla.Location(q.x, q.y, z)
    # bins first (their pack mounts the others): one on each pavement at each stop, two more standing out
    bins = []
    spots = [(at(-7.5, right + 0.75, pz_r), 90.0), (at(-4.0, left - 0.75, pz_l), -90.0),
             (at(stop2 - 7.5, right + 0.75, pz_r), 90.0), (at(stop2 - 4.0, left - 0.75, pz_l), -90.0),
             (at(-11.0, right + 0.75, pz_r), 90.0), (at(stop2 - 12.0, left - 0.75, pz_l), -90.0)]
    for k, (q, yaw) in enumerate(spots):
        b = scn._spawn({'asset': BINS[(k + (k // 4)) % 2], 'id': '%s_bin%d' % (aid, k), 'hazard': False},
                       carla.Transform(q, carla.Rotation(yaw=tf.rotation.yaw + yaw)))
        no_physics(b)
        try:
            b.set_collisions(False)
        except (AttributeError, RuntimeError):
            pass
        scn._carriers.append(('%s_bin%d' % (aid, k), b))
        bins.append(b)
    # the lorry: CARLA's box truck wearing the refuse body
    ptf = pose(path, s0)
    truck = scn._spawn({'asset': TRUCK, 'id': aid + '_truck', 'hazard': False},
                       carla.Transform(ptf.location + carla.Location(z=0.3), ptf.rotation))
    scn._carriers.append((aid + '_truck', truck))
    body = scn._world.spawn_actor(scn._world.get_blueprint_library().find(BODY), carla.Transform(), attach_to=truck)
    try:
        body.set_collisions(False)
    except (AttributeError, RuntimeError):
        pass
    scn.other_actors.append(body)
    scn._carriers.append((aid + '_body', body))
    truck.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
    # the crew: two loaders on the rear steps (kinematic while they ride)
    crew = []
    fwd = tf.get_forward_vector()
    yaw = tf.rotation.yaw
    for k in range(2):
        side = 1 if k == 0 else -1
        q = offset(ptf, STEP_X, side * STEP_Y)
        loc, rot = carla.Location(q.x, q.y, road_z + STEP_Z + WALKER_Z + 0.2), carla.Rotation(yaw=yaw + 180.0)
        w = scn._spawn({'asset': CREW[k], 'id': '%s_crew%d' % (aid, k), 'hazard': k == 1}, carla.Transform(loc, rot))
        vest = scn._spawn({'asset': VEST, 'id': '%s_vest%d' % (aid, k), 'hazard': False}, carla.Transform(loc, rot))
        no_physics(vest)
        try:
            vest.set_collisions(False)
        except (AttributeError, RuntimeError):
            pass
        scn._extra.append(cs.CostumeFollow(w, vest))
        w.set_simulate_physics(False)
        scn._carriers += [('%s_crew%d' % (aid, k), w), ('%s_vest%d' % (aid, k), vest)]
        crew.append(w)
    road = road_z + WALKER_Z
    back1 = -HALF_L - BACK_M                   # the lorry's back at stop 1, m from its front (dd frame)

    def round_r(d0, b):    # the right-hand loader's round at a stop (d0: the stop's offset), bin b
        return [('off',), ('walk', at(d0 - 7.5, right + 0.2, pz_r + WALKER_Z), BRISK_MS), ('grab', b),
                ('walk', at(d0 + back1 - 1.1, 0.35, road), WALK_MS), ('lift',),
                ('walk', at(d0 - 7.5, right + 0.2, pz_r + WALKER_Z), WALK_MS),
                ('drop', at(d0 - 7.5, right + 0.75, pz_r), 90.0), ('board',), ('ride',)]

    def round_l(d0, b):    # the far-side loader's: across the oncoming lane (the overtaking path) and back, twice
        return [('off',), ('walk', at(d0 - 4.6, left - 0.2, pz_l + WALKER_Z), BRISK_MS), ('grab', b),
                ('walk', at(d0 + back1 - 1.1, -0.35, road), WALK_MS), ('lift',),
                ('walk', at(d0 - 4.6, left - 0.2, pz_l + WALKER_Z), WALK_MS),
                ('drop', at(d0 - 4.0, left - 0.75, pz_l), -90.0), ('board',), ('ride',)]
    w1 = Crew(crew[0], 1, [('ride',)] + round_r(0.0, bins[0]) + round_r(stop2, bins[2]))
    w2 = Crew(crew[1], -1, [('ride',)] + round_l(0.0, bins[1]) + round_l(stop2, bins[3]))
    for c in (w1, w2):
        c.release = None
    # the hazard: the far-side loader; the conflict point where they cross the oncoming lane at the first stop
    lane_l = -wp.lane_width                    # the oncoming lane's centre (lateral)
    p0 = at(back1 - 0.7, -1.0, road)
    p1 = at(-4.6, left - 0.2, road)
    conf = at(0.5 * ((back1 - 0.7) + (-4.6)), lane_l, road_z)
    proxy = Rider(w2, truck)
    h = scn._hazard(dict(a, asset=CREW[1]), proxy, conf, p0, fwd, p1, 'refuse', state='armed')
    h['ttc_closing'] = True   # (riding its step, the loader moves with the lorry)
    h.update(also_ids=[crew[0].id, truck.id],
             source_info={'stop2_m': stop2, 'lorry_path_m': len(path), 'lane_width_m': round(wp.lane_width, 2),
                          'kerb_right_m': round(right, 2), 'kerb_left_m': round(left, 2),
                          # the film's hazard camera: over the far pavement ahead of the lorry, looking back along the
                          # oncoming lane (the overtaking path) at the lorry's back and the ego behind it
                          'camera': {'at': [14.0, 3.5, 5.0], 'aim': [-10.0, 0.5, 1.0]}})
    st = {'t': None, 'phase': 'wait', 'crew': [w1, w2], 'truck': truck, 'path': path, 's': s0, 's0': s0, 'v': 0.0, 'vset': 0.0,
          'goal': None, 'stop2': stop2, 'move_ms': float(m.get('move_ms', 4.5)), 's_end': float(len(path) - 12),
          'a0': along - HALF_L, 'frame': tf, 'along': along, 'fwd': fwd, 'yaw': yaw, 'road_z': road_z, 'lift_busy': None,
          'onset_m': float(m.get('onset_m', 60.0)), 'centre_line': -0.5 * wp.lane_width - 0.2}
    scn._extra.append(OvertakeOracle(scn.ego_vehicles[0], h, st))
    pre, run = Refuse(scn, h, st, name='RefuseLorryEarly'), Refuse(scn, h, st)
    scn._pre_trigger.append(pre)
    scn._extra.append(run)
    return proxy, h, None, conf


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Nothing of its own: it stays behind the lorry as PDM-Lite stays behind any stopped car (and is given no bypass)."""
    return None


def suitable(world, path, a, trig0, reject):
    """A street with one lane each way, straight (8 deg) and junction-free from 90 m before the lorry's first stop to
    40 m after it; the ego in the kerb-side lane; pavements on both sides."""
    x0 = float((a.get('place') or {}).get('along_m', 110.0))
    i0, ic, i1 = int((trig0 + x0 - 90.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 40.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['refuse: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 8.0:
            reject['refuse: junction or bend'] += 1
            return False
    for wp in path[i0:i1:3]:
        lft, rgt = wp.get_left_lane(), wp.get_right_lane()
        if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id > 0:
            reject['refuse: not one lane each way'] += 1
            return False
        far = lft.get_right_lane()   # (the oncoming lane's own right: the far kerb side)
        if (rgt is not None and rgt.lane_type == carla.LaneType.Driving) or \
                (far is not None and far.lane_type == carla.LaneType.Driving and far.lane_id * lft.lane_id > 0):
            reject['refuse: more than one lane each way'] += 1
            return False
    c = path[ic]
    left, right = carriageway(c)
    if right - 0.5 * c.lane_width > 0.8 or -left - 1.5 * c.lane_width > 0.8:
        reject['refuse: a parking lane or shoulder'] += 1
        return False
    m = world.get_map()
    for y in (right + 1.5, left - 1.5):
        if m.get_waypoint(offset(c.transform, 0.0, y), project_to_road=False, lane_type=carla.LaneType.Sidewalk) is None:
            reject['refuse: no pavement on both sides'] += 1
            return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 110.0))) / 2.0)


BUILDERS = {'refuse': build}
EXPERT = {'refuse': expert}
SUITABLE = {'refuse': suitable}
SPOT = {'refuse': spot}
ONSET_WORDS = {'refuse': ('', 'refuse crew at work: hang back')}
BLOCKING = {'refuse'}
ORACLE_TYPES = {'refuse'}
