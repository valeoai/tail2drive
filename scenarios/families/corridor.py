"""The emergency corridor (Rettungsgasse) at the tail of a jam on a road with two or more lanes each way.

The law in Germany (StVO 11(2)), Austria (StVO 46(6)), Switzerland, Slovenia, Czechia, Slovakia and France (since 2022,
Code de la route R. 412-9-1 for motorways): as soon as traffic is at a standstill or close to it, the cars in the
leftmost lane move to its left edge and every other lane's cars to its right edge, so that an emergency vehicle can come
through between the leftmost lane and the next, whether one is in sight or not. Since
(3 Dec: "not realistic: cars already know of the emergency while the ambulance is not here. There should just be the
jam, then the ambulance comes from behind, then all cars try to make the corridor and ego should do it too"; and the
second look: "better, but the order of events is not right"), in order: the jam stands normally, every car centred in
its lane, hazard lights at the tail, and the ego comes to a stop behind it; once the ego has stood STAND_S, an ambulance,
lights flashing, comes up from APPEAR_BEHIND_M behind it; as it comes the jam's cars make the corridor, tail first, one
after the other (the leftmost lane's to its left edge, the others to their right, each creeping a metre forward as it
steers over); the ego must make room too: in the leftmost lane (it moves left, against the usual pull to the right) or
in the second (it moves right). A centred ego blocks it: the ambulance stops 5 m behind it and waits. Once through, the
ambulance drives on up the road and the jam stays where it is. motion:

    type: corridor
    ego_lane: leftmost | second     the ego's lane (the corridor is on its right, resp. its left)
    cars: 4                          jam cars per lane
    gap_m: 7.5                       front-to-front spacing in the jam
    amb_ms: 10                       the ambulance's speed in the corridor
    assets: [vehicle blueprints]     the jam's cars
place.along_m: the ego lane's last jam car. The ambulance appears APPEAR_BEHIND_M behind the ego once the ego has
stood STAND_S within 40 m of the tail (or 25 s after the ego came within 90 m of it, if it never does).

Oracle (CorridorOracle in h['oracle']): given (the ambulance set off), held_s (how long it stood behind the ego),
passed (it got past the ego), ego_offset_m (the ego's lateral offset from its lane's centre towards its edge when it
stopped), obeyed = passed and held_s < 2; decided obeyed once it is past (the run ends there), disobeyed once it has
been held 8 s. The expert stops 12 m behind the jam's tail (room to steer over), and once the tail car has begun to
move over, creeps forward easing to its lane's edge (its route points moved over 6 m from where it is).
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, no_physics, running, stop_short)
from families._events import BoxProxy

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

AMB = 'vehicle.ambulance.ford'
CARS = ['vehicle.tesla.model3', 'vehicle.kia.niro', 'vehicle.mini.cooper', 'vehicle.nissan.patrol', 'vehicle.taxi.ford',
        'vehicle.dodge.charger', 'vehicle.ue4.audi.tt', 'vehicle.ue4.chevrolet.impala', 'vehicle.ue4.ford.crown',
        'vehicle.ue4.mercedes.ccc', 'vehicle.ue4.ford.mustang', 'vehicle.lincoln.mkz']   # (CARLA 1.0's)
# (no Sprinter: CARLA 1.0's lit a purple roof light on it in the jam, an emergency vehicle in sight before the ambulance
# came: corridor-0001's private film, 4 Dec)
AMB_HALF_W, CAR_HALF_W, EGO_HALF_W, EGO_HALF_L = 1.15, 1.0, 1.05, 2.45
CORRIDOR_HALF = AMB_HALF_W + 0.15     # what the ambulance needs either side of the corridor's line
HOLD_GAP = 5.0                        # it stops this far behind a car in its way
HELD_DECIDED_S = 8.0
STAND_S = 2.0                         # s the ego stands behind the jam before the ambulance comes
AMB_START_BEHIND_M = 200.0            # the ambulance waits there from the start, out of every camera's range, and
AMB_FAST_MS, AMB_SLOW_FROM_M = 25.0, 50.0   # comes up at 25 m/s until 50 m behind the ego (no pop-in: H's audit, 4 Dec)
APPEAR_BEHIND_M = 90.0                # where the ambulance appears, behind the ego (out of the picture; 150 m and a
                                      # still ego hit the leaderboard's 20 s blocked limit before it came: SimLingo)
HIDE = 500.0


def _lights(actor, *states):
    try:
        ls = 0
        for st in states:
            ls |= int(getattr(carla.VehicleLightState, st))
        actor.set_light_state(carla.VehicleLightState(ls))
    except (AttributeError, RuntimeError, TypeError):
        pass


class Corridor(object):
    """The road frame along the ego's route: along s (from the trigger point), lateral y (right positive, from the ego
    lane's centre). lanes: [(lane's centre y, its shift towards its edge)], the corridor's line at y_line."""

    def __init__(self, scn, wp0, m):
        self.scn = scn
        self.lane_w = wp0.lane_width
        self.ego_lane = m.get('ego_lane', 'leftmost')
        # the lanes of the ego's direction, as offsets from the ego lane's centre (right positive)
        lanes, x, y = [0.0], wp0, 0.0
        for _ in range(6):   # to the right
            n = x.get_right_lane()
            if n is None or n.lane_type != carla.LaneType.Driving or n.lane_id * wp0.lane_id < 0:
                break
            y += 0.5 * (x.lane_width + n.lane_width)
            lanes.append(y)
            x = n
        x, y = wp0, 0.0
        for _ in range(6):   # to the left (same direction only)
            n = x.get_left_lane()
            if n is None or n.lane_type != carla.LaneType.Driving or n.lane_id * wp0.lane_id < 0:
                break
            y -= 0.5 * (x.lane_width + n.lane_width)
            lanes.append(y)
            x = n
        self.lanes = sorted(lanes)                   # leftmost first
        lh = 0.5 * self.lane_w
        self.y_line = self.lanes[0] + lh             # between the leftmost lane and the next
        need = CORRIDOR_HALF + 0.15                  # a car's side this far from the line
        self.car_shift = max(0.6, need + CAR_HALF_W - lh)
        self.ego_shift = max(0.7, need + EGO_HALF_W - lh)
        self.ego_side = -1.0 if abs(self.lanes[0]) < 0.1 else 1.0   # the ego's edge: left in the leftmost lane

    def at(self, s, y, dz=0.0):
        """The point s along the route (straight on past its ends), y to the right."""
        track = self.scn._route_track() or []
        if track and s > track[-1][0]:
            tf, extra = track[-1][1], s - track[-1][0]
        elif track and s < track[0][0]:   # (the ambulance comes from behind the route's start)
            tf, extra = track[0][1], s - track[0][0]
        else:
            tf, extra = self.scn._route_at(s), 0.0
        f, r = tf.get_forward_vector(), tf.get_right_vector()
        return carla.Location(tf.location.x + f.x * extra + r.x * y, tf.location.y + f.y * extra + r.y * y,
                              tf.location.z + dz), tf.rotation.yaw

    def lateral(self, s_ref, loc):
        tf = self.scn._route_at(s_ref)
        r = tf.get_right_vector()
        return (loc.x - tf.location.x) * r.x + (loc.y - tf.location.y) * r.y

    def along_of(self, loc):
        track = self.scn._route_track() or []
        if not track:
            return 0.0
        return min(track, key=lambda p: p[1].location.distance(loc))[0]


class CorridorScene(AtomicBehavior):
    """From the start: watches the ego; once it has stood STAND_S behind the jam (or the start's latest time has come),
    the ambulance appears APPEAR_BEHIND_M behind it in the corridor and drives up it, stopping 5 m behind a car in its
    way; the jam's cars make room tail first as it comes, and stay once it has gone through. Scores the meeting in
    h['oracle']."""

    def __init__(self, ego, cor, amb, jam, h, tail_s, head_s, amb_ms, latest_s, name='CorridorScene'):
        super().__init__(name)
        self._ego, self._c, self._amb, self._jam, self._h = ego, cor, amb, jam, h
        self._tail, self._head, self._v, self._latest = tail_s, head_s, float(amb_ms), float(latest_s)
        self._t0 = self._still = self._t_amb = self._t_off = self._tp = self._t_near = None
        self._s_amb = tail_s - AMB_START_BEHIND_M
        self._aside = {}          # background car id -> [actor, its transform, lateral shift, eased so far]
        self._mine = set([amb.id] + [car._a.id for car in jam])

    def _oracle(self):
        return self._h.setdefault('oracle', {'given': False, 'held_s': 0.0, 'passed': False, 'ego_offset_m': None,
                                             'obeyed': False, 'decided': False, 'authorised': True})

    def update(self):
        t = GameTime.get_time()
        h, o, c = self._h, self._oracle(), self._c
        if self._t0 is None:
            self._t0 = self._tp = t
        dt, self._tp = max(0.0, t - self._tp), t
        etf = CarlaDataProvider.get_transform(self._ego)
        if etf is None:
            return running()
        s_ego = c.along_of(etf.location)
        v_ego = self._ego.get_velocity().length()
        if self._t_amb is None:   # waiting for the ego to stop behind the jam's tail (the jam stands normally)
            if s_ego > self._tail - 90.0 and self._t_near is None:
                self._t_near = t
            stood = s_ego > self._tail - 40.0 and v_ego < 0.3
            self._still = (self._still or t) if stood else None
            if (stood and t - self._still >= STAND_S) or (self._t_near is not None and t - self._t_near >= self._latest):
                self._t_amb = t   # lights on, coming up from far behind
                o['given'] = True
                h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving')
                write_hazard_log(h)
            return running()
        for car in self._jam:   # the jam makes the corridor as the ambulance comes (tail first)
            car.make_room(t - self._t_amb)
        if not h.get('room_cue') and any(car.moving() for car in self._jam):
            h['room_cue'] = True   # the tail has begun to move over: the expert follows ('cue' is the expert's anticipation cue)
        if o['ego_offset_m'] is None and self._s_amb > s_ego - EGO_HALF_L - HOLD_GAP - 4.0:
            # the ego's offset from its lane's centre towards its edge, as the ambulance reaches it
            o['ego_offset_m'] = round(c.ego_side * c.lateral(s_ego, etf.location), 2)
        # the other drivers stopped near the corridor move to their lane's edge too (background traffic that came up
        # beside or behind the ego stopped centred in its lane, and the ambulance drove through those cars:
        # corridor-0015's first film)
        self._move_aside(dt)
        # the ambulance up the corridor: held 5 m behind the ego when the ego's box reaches into the corridor, and
        # behind any other car still in it (it never drives through one)
        ego_in = self._ego_in_corridor(etf, s_ego)
        rear = s_ego - EGO_HALF_L
        limit = rear - HOLD_GAP - 2.9 if (ego_in and self._s_amb < rear) else None
        other = self._other_blocker()
        s_next = self._s_amb + (AMB_FAST_MS if s_ego - self._s_amb > AMB_SLOW_FROM_M else self._v) * dt
        if other is not None:
            s_next = max(self._s_amb, min(s_next, other))
        held = limit is not None and s_next >= limit
        if held:
            s_next = max(self._s_amb, min(s_next, limit))
            if s_next - self._s_amb < 0.02:
                o['held_s'] = round(o['held_s'] + dt, 2)
        self._s_amb = s_next
        loc, yaw = c.at(self._s_amb, c.y_line, 0.05)
        self._amb.set_transform(carla.Transform(loc, carla.Rotation(yaw=yaw)))
        if not o['passed'] and self._s_amb - 2.9 > s_ego + EGO_HALF_L:
            o['passed'] = True
            o['obeyed'] = o['held_s'] < 2.0
            o['decided'] = True
            o['outcome'] = 'let it through' if o['obeyed'] else 'let it through late'
            # past the ego the ambulance is no longer a hazard to it: the monitor stops measuring (state armed) once
            # the meeting is scored (on a bend it read the ambulance ahead as in the ego's path and timed it, 9.5 s in
            # one run and 10.4 in the repeat: corridor-0001 failed gate 1)
            h['state'] = 'armed'
            write_hazard_log(h)
        if not o['decided'] and o['held_s'] >= HELD_DECIDED_S:
            o.update(obeyed=False, decided=True, outcome='blocked the ambulance')
            write_hazard_log(h)
        # past the jam's head: it drives on up the road, the jam stays
        if self._t_off is None and self._s_amb > self._head + 5.0:
            self._t_off = t
            if not o['passed']:
                h['state'] = 'gone'
        # (gone up the road it drives on: never hidden in view)
        return running()

    def _intrusion(self, v):
        """(along, lateral of its centre from the corridor's line, half width) of a vehicle near the corridor, else None."""
        tf = v.get_transform()
        s = self._c.along_of(tf.location)
        if s < self._s_amb - 3.0 or s > self._head + 15.0:
            return None
        y = self._c.lateral(s, tf.location) - self._c.y_line
        hw = 1.0
        if abs(y) - hw >= CORRIDOR_HALF or abs(y) > 6.0:
            return None
        return s, y, hw

    def _background(self):
        for v in CarlaDataProvider.get_world().get_actors().filter('vehicle.*'):
            if v.id == self._ego.id or v.id in self._mine:
                continue
            yield v

    def _move_aside(self, dt):
        for v in self._background():
            if v.id in self._aside or v.get_velocity().length() > 1.0:
                continue
            it = self._intrusion(v)
            if it is None or it[0] - self._s_amb > 60.0:   # as the ambulance comes near
                continue
            s, y, hw = it
            need = (CORRIDOR_HALF + 0.15 + hw - abs(y)) * (1.0 if y > 0 else -1.0)   # away from the line
            try:
                v.set_autopilot(False, CarlaDataProvider.get_traffic_manager_port())
            except RuntimeError:
                pass
            v.set_simulate_physics(False)
            self._aside[v.id] = [v, v.get_transform(), need, 0.0]
        for v, tf0, need, u in self._aside.values():
            if u >= 1.0:   # held where it moved to: re-enabled by something else it jumped (H's audit: a model3 10 m, 4 Dec)
                try:
                    v.set_autopilot(False, CarlaDataProvider.get_traffic_manager_port())
                    r = tf0.get_right_vector()
                    v.set_transform(carla.Transform(carla.Location(tf0.location.x + r.x * need, tf0.location.y + r.y * need,
                                                                   tf0.location.z), tf0.rotation))
                except RuntimeError:
                    pass
                continue
            u2 = min(1.0, u + dt / 1.5)
            self._aside[v.id][3] = u2
            r = tf0.get_right_vector()
            k = need * (0.5 - 0.5 * math.cos(math.pi * u2))
            v.set_transform(carla.Transform(carla.Location(tf0.location.x + r.x * k, tf0.location.y + r.y * k,
                                                           tf0.location.z), tf0.rotation))

    def _other_blocker(self):
        """The farthest the ambulance may go behind another car still in the corridor ahead of it (None: none)."""
        best = None
        for v in self._background():
            it = self._intrusion(v)
            if it is None or it[0] < self._s_amb:
                continue
            lim = it[0] - 2.5 - HOLD_GAP - 2.9
            best = lim if best is None else min(best, lim)
        return best

    def _ego_in_corridor(self, etf, s_ego):
        f, r = etf.get_forward_vector(), etf.get_right_vector()
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                p = carla.Location(etf.location.x + f.x * sx * EGO_HALF_L + r.x * sy * EGO_HALF_W,
                                   etf.location.y + f.y * sx * EGO_HALF_L + r.y * sy * EGO_HALF_W, etf.location.z)
                if abs(self._c.lateral(s_ego, p) - self._c.y_line) < CORRIDOR_HALF:
                    return True
        return False


class JamCar(object):
    """A stopped car of the jam at (s, its lane's y + shift); drives off down its lane (back to its centre) on cue."""

    ROOM_S, CREEP_M, STEER_DEG = 3.0, 2.5, 14.0   # forward as it moves over

    def __init__(self, cor, actor, s, y_lane, shift, delay, room_delay=0.0):
        self._c, self._a, self._s0, self._y, self._shift, self._delay = cor, actor, s, y_lane, shift, delay
        self._s, self._v, self._hidden = s, 0.0, False
        self._room_delay, self._u = room_delay, 0.0
        self.place(s, y_lane)   # centred in its lane: the jam stands normally until the ambulance comes

    def place(self, s, y, dyaw=0.0):
        loc, yaw = self._c.at(s, y, 0.02)
        self._a.set_transform(carla.Transform(loc, carla.Rotation(yaw=yaw + dyaw)))

    def make_room(self, el):
        """Over ROOM_S from room_delay after the ambulance appeared: to its lane's edge, creeping CREEP_M forward and
        steering over (a car cannot slide sideways), then straight again."""
        if self._u >= 1.0 or el < self._room_delay:
            return
        u = min(1.0, (el - self._room_delay) / self.ROOM_S)
        f = u * u * (3.0 - 2.0 * u)
        self._u = u
        self._s = self._s0 + self.CREEP_M * f
        sgn = 1.0 if self._shift >= 0 else -1.0
        self.place(self._s, self._y + self._shift * f, sgn * self.STEER_DEG * math.sin(math.pi * u))

    def moving(self):
        return self._u > 0.5   # (half way over: the ego follows the cars, not alongside)

    def drive_off(self, el, dt):
        if self._hidden or el < self._delay:
            return
        if self._v == 0.0:
            _lights(self._a, 'Position')
        self._v = min(12.0, self._v + 2.2 * dt)
        self._s += self._v * dt
        u = min(1.0, (self._s - self._s0 - self.CREEP_M) / 25.0)       # back to the lane's centre over 25 m
        self.place(self._s, self._y + self._shift * self._u * (1.0 - max(0.0, u)))
        if self._s > self._s0 + 260.0:
            self._a.set_transform(carla.Transform(carla.Location(self._a.get_location().x + HIDE, self._a.get_location().y, -60.0)))
            self._hidden = True


def build(scn, cs, a, m, ctx):
    along = ctx['along']                          # the ego lane's last jam car
    tf0 = scn._route_at(along)
    wp0 = scn._map.get_waypoint(tf0.location)
    cor = Corridor(scn, wp0, m)
    aid = a.get('id', 'corridor')
    n, gap = int(m.get('cars', 4)), float(m.get('gap_m', 7.5))
    assets = list(m.get('assets') or CARS)
    jam, k = [], 0
    for li, y in enumerate(cor.lanes):
        shift = -cor.car_shift if li == 0 else cor.car_shift
        stagger = 0.0 if abs(y) < 0.1 else (2.5 if li % 2 else -3.0)
        # the other lanes queue two cars further back, the last level with the ego stopped behind the tail
        first = -2 if li > 0 else 0
        for j in range(first, n):
            s = along + stagger + j * gap
            loc, yaw = cor.at(s, y + shift, 0.3)
            bp = assets[(k * 7 + li) % len(assets)]
            car = scn._spawn({'asset': bp, 'id': '{}_jam{}_{}'.format(aid, li, j), 'hazard': False},
                             carla.Transform(loc, carla.Rotation(yaw=yaw)))
            no_physics(car)
            _lights(car, *(('Position', 'Brake', 'LeftBlinker', 'RightBlinker') if j == first else ('Position', 'Brake')))
            loc, yaw = cor.at(s, y, 0.3)   # (spawned centred: the corridor forms only once the ambulance comes)
            jam.append(JamCar(cor, car, s, y, shift, delay=max(0.0, (n - 1 - j)) * 0.5 + 0.2 * li,
                              room_delay=max(0.5, 1.5 + 1.0 * j + 0.4 * li)))   # the tail first, one after the other
            scn._carriers.append(('{}_jam{}_{}'.format(aid, li, j), car))
            k += 1
    head = along + (n - 1) * gap + 3.0
    # the ambulance, out of sight (500 m off and under the ground: the hazard monitor measures in plan) until it comes
    hloc, yaw = cor.at(along - AMB_START_BEHIND_M, cor.y_line, 0.05)
    amb = scn._spawn({'asset': AMB, 'id': aid + '_ambulance', 'hazard': False},
                     carla.Transform(hloc, carla.Rotation(yaw=yaw)))
    no_physics(amb)
    _lights(amb, 'Position', 'LowBeam', 'Special1', 'Special2')
    # its box for the hazard monitor (CARLA 1.0's are in world axes), a little narrower than its mirrors: once past the
    # ego, beside the jam, the monitor sometimes read it as in the ego's path and timed it (TTC 9.1 s in one run, none in
    # the repeat: corridor-0003 failed gate 1); a crash is still a collision event
    amb_px = BoxProxy(amb, (2.9, 0.95, 1.25), (0.0, 0.0, 1.25))
    tail_loc, _ = cor.at(along, 0.0)
    h = scn._hazard(dict(a, asset=AMB), amb_px, tail_loc, tail_loc, tf0.get_forward_vector(), tail_loc, 'corridor', state='armed')
    side = 'left' if cor.ego_side < 0 else 'right'
    h.update(drivable=True, also_ids=[], tail_at=tail_loc, shift_from=scn._route_at(along - 45.0).location,
             shift_to=scn._route_at(head + 30.0).location, ego_shift_m=cor.ego_shift * cor.ego_side,
             source_info={'ego_lane': cor.ego_lane, 'lanes': len(cor.lanes), 'ego_edge': side, 'cars': len(jam),
                          'car_shift_m': round(cor.car_shift, 2), 'ego_shift_m': round(cor.ego_shift, 2),
                          'lane_w': round(cor.lane_w, 2)})
    latest = 25.0
    scene = CorridorScene(scn.ego_vehicles[0], cor, amb, jam, h, along, head, float(m.get('amb_ms', 10.0)), latest)
    scn._extra.append(scene)
    # background traffic leaves the road clear in front of the ego past the jam
    scn._items.append(({'id': aid + '_far', 'place': {'along_m': head + 40.0}}, None, None, None, None))
    return amb_px, h, None, tail_loc


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Stop 12 m behind the jam's tail car (room to steer over later); once the tail has begun to make room for the
    ambulance (h['room_cue']), ease the route within the lane towards its edge over 6 m from where the ego is, to 30 m past
    the jam's head (once): PDM-Lite creeps forward behind the jam's car, steering over, and stops there."""
    if not h.get('room_cue'):
        return stop_short(agent, route_points, h['tail_at'], 12.0, target_speed, brake, reduced, 'jam ahead', h,
                          decel=getattr(agent, 'COMFORT_DECEL', None))
    if h.get('_shifted'):
        return None
    p = getattr(agent, '_waypoint_planner', None)
    if p is None or not hasattr(p, 'route_points'):
        return None
    import numpy as np
    n = len(p.route_points)
    i0 = int(p.route_index)
    i1 = min(n, p.get_closest_route_index(i0, h['shift_to']))
    ramp = max(1, int(6.0 * p.points_per_meter))
    # 0.3 m past what the corridor needs: from a standstill PDM-Lite got 0.68 of 0.75 m, its corner still in the
    # corridor, and the ambulance waited behind it (corridor-0001's private run, 4 Dec)
    d = float(h['ego_shift_m']) + 0.3 * (1.0 if float(h['ego_shift_m']) >= 0 else -1.0)
    for idx in range(i0, n):
        f = p._smooth_transition(min(1.0, (idx - i0) / ramp))
        if idx > i1:
            f = min(f, p._smooth_transition(max(0.0, 1.0 - (idx - i1) / ramp)))
        r = p.route_waypoints[idx].transform.get_right_vector()
        p.route_points[idx] = p.original_route_points[idx] + f * d * np.array([r.x, r.y, 0.0])
    h['_shifted'] = True
    agent.corner_log.append((getattr(agent, 'step', -1), h.get('spec_id'), 'corridor shift', i0, i1, d))
    return None


# ---- compile: two or more lanes the ego's way, the ego in the leftmost (or second), divided, straight
def suitable(world, path, a, trig0, reject):
    m = a.get('motion') or {}
    x0 = float((a.get('place') or {}).get('along_m', 140.0))
    n, gap = int(m.get('cars', 4)), float(m.get('gap_m', 7.5))
    i0, i1 = int((trig0 + x0 - 90.0) / 2.0), int((trig0 + x0 + n * gap + 45.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['corridor: past the stretch'] += 1
        return False
    y0 = path[i0].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 10.0:
            reject['corridor: junction or bend'] += 1
            return False
    want = m.get('ego_lane', 'leftmost')
    for wp in path[i0:i1:5]:
        left, right = wp.get_left_lane(), wp.get_right_lane()
        same_l = left is not None and left.lane_type == carla.LaneType.Driving and left.lane_id * wp.lane_id > 0
        same_r = right is not None and right.lane_type == carla.LaneType.Driving and right.lane_id * wp.lane_id > 0
        if want == 'leftmost':
            if same_l or not same_r:
                reject['corridor: the ego not in the leftmost of two or more lanes'] += 1
                return False
            outer = left
        else:
            l2 = left.get_left_lane() if same_l else None
            if not same_l or (l2 is not None and l2.lane_type == carla.LaneType.Driving and l2.lane_id * wp.lane_id > 0):
                reject['corridor: the ego not in the second lane'] += 1
                return False
            outer = l2
        if outer is not None and outer.lane_type == carla.LaneType.Driving:   # oncoming traffic right beside: undivided
            reject['corridor: undivided road'] += 1
            return False
        if wp.lane_width < 3.0:
            reject['corridor: lanes under 3 m'] += 1
            return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 140.0))) / 2.0)


BUILDERS = {'corridor': build}
EXPERT = {'corridor': expert}
SUITABLE = {'corridor': suitable}
SPOT = {'corridor': spot}
ORACLE_TYPES = {'corridor'}
ONSET_WORDS = {'corridor': ('before the ambulance', 'ambulance in the corridor')}
