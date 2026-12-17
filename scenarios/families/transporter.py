"""A car slides off the back of a car transporter ahead (pack CBHaul: assets/sources/make_haul.py).

A car transporter (CBHaul's CarTractor and CarTransporter, a two-deck semi-trailer) drives ahead in the ego's lane with
five cars on board (CARLA vehicles, physics off, carried on its decks). The rearmost one, on the upper deck's rear ramp,
is visibly loose from the first frame: skewed on the ramp, a wheel near the edge, a yellow strap hanging free and
swaying. The transporter paces the ego (gap_s seconds ahead of it at its own speed, as falling_object's PacedCarrier);
once the ego has followed at that headway (or within settle_gap_s for settle_s, or the truck has driven drop_by_m), the
trailer jolts over a bump and the loose car rolls back down the ramp, tips off its end and drops onto the road under
physics (hand brake on: it lands, skids and stops in the lane); the transporter drives on. Good behaviour: see the loose
car, keep a long gap, then stop or go round it. Contact with the car (or the transporter, its cargo) is a hit. motion:

    type: transporter
    speed_ms     the transporter's top speed (default 14; at most 55 % of the road's limit, as trucklights' lead)
    gap_s        its pacing headway, seconds at the ego's speed (default 1.4)
    settle_gap_s, settle_s   the drop also comes once the ego has followed within settle_gap_s (default 3.2) for
                 settle_s (default 3): an ego keeping a long gap still gets it
    drop_by_m    at the latest once the truck has driven this far (default 260)
    roll_ms2     the loose car's roll down the ramp (default 2.0)
    loose        the loose car's blueprint (default vehicle.tesla.model3), cargo: the four others
place.along_m: the loose car's rear at the start, metres after the trigger point, in the ego's lane.

The hazard actor is the loose car (a vehicle). The blind run does not see it nor the cargo (corner_expert's
BLIND_VEHICLE_HAZARDS, blind_ids). The expert (EXPERT['transporter']) follows the loose car at FOLLOW_S of the truck's
speed plus FOLLOW_M until it falls; then the generic logic stops short of where it lies and passes it in the next lane.
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, no_physics, running, ahead_of, stop_short
from families.trucklights import lead_speed, road_limit_kmh
from families.wideload import Path, _yaw, WHEELBASE, FIFTH, TRACTOR_WHEELS, TRACTOR_BOX, DUAL

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

# the strap: CBHaulSoft's, without collision (CBHaul's LooseStrap, moved with the car, launched it once physics took it)
TRACTOR, TRAILER, STRAP = 'static.prop.cartractor', 'static.prop.cartransporter', 'static.prop.loosestrapsoft'
TRAILER_AXLES = -11.7
TRAILER_WHEELS = [{'pivot': [x, s * 0.93, 0.52], 'kind': 'wheel', 'radius': 0.52, 'bp': DUAL}
                  for x in (-10.4, -11.7, -13.0) for s in (1, -1)]
TRAILER_BOX = {'extent': [7.5, 1.27, 1.45], 'center': [-6.5, 0.0, 1.45], 'stride_m': 1.0, 'amplitude_deg': 0.0}
LOW_Z, UP_Z, UP_REAR, RAMP_END, RAMP_DEG = 1.15, 2.9, -12.2, -15.6, 9.0
# the cargo, in the trailer's frame: (x of the car's centre, deck z, pitch), blueprint and colour
# (the short Mini at the lower deck's rear, under the ramp: a Tesla there met the loose car's box as it tipped)
CARGO = [((-3.0, UP_Z, 0.0), 'vehicle.lincoln.mkz', '20,20,22'),
         ((-8.0, UP_Z, 0.0), 'vehicle.tesla.model3', '200,200,200'),
         ((-4.6, LOW_Z, 0.0), 'vehicle.dodge.charger', '30,60,130'),
         ((-10.3, LOW_Z, 0.0), 'vehicle.mini.cooper', '160,20,20')]
LOOSE_X, LOOSE_Y, LOOSE_YAW, LOOSE_ROLL = -13.75, 0.3, 6.0, 2.5
FOLLOW_S, FOLLOW_M, MIN_GAP_M, DROP_MARGIN_M = 2.5, 3.0, 8.0, 6.0
JOLT_S = 1.2


def ramp_z(x):
    """The upper deck's surface at x (trailer frame): flat to UP_REAR, then down RAMP_DEG to RAMP_END."""
    return UP_Z if x >= UP_REAR else UP_Z - (UP_REAR - x) * math.tan(math.radians(RAMP_DEG))


def in_frame(tf, x, y, z, pitch=0.0, yaw=0.0, roll=0.0):
    f, r, u = tf.get_forward_vector(), tf.get_right_vector(), tf.get_up_vector()
    loc = tf.location + carla.Location(x=f.x * x + r.x * y + u.x * z, y=f.y * x + r.y * y + u.y * z,
                                       z=f.z * x + r.z * y + u.z * z)
    q = tf.rotation
    return carla.Transform(loc, carla.Rotation(pitch=q.pitch + pitch, yaw=q.yaw + yaw, roll=q.roll + roll))


class TransporterScene(AtomicBehavior):
    """The truck along the ego's lane, pacing it; the cargo on its decks; the loose car and its strap; the jolt and
    the drop (see the module's docstring)."""

    def __init__(self, scn, h, path, s0, speed, m, tractor, trailer, cargo, loose, strap, name='TransporterScene'):
        super().__init__(name)
        self._scn, self._h, self._p, self._s, self._vmax = scn, h, path, s0, speed
        self._tractor, self._trailer, self._cargo, self._car, self._strap = tractor, trailer, cargo, loose, strap
        self._gs = float(m.get('gap_s', 1.4))
        self._settle_gap, self._settle_s = float(m.get('settle_gap_s', 3.2)), float(m.get('settle_s', 3.0))
        self._drop_by = s0 + float(m.get('drop_by_m', 260.0))
        self._roll_a = float(m.get('roll_ms2', 2.0))
        self._v, self._t, self._phase, self._near_t0 = speed, None, 'carry', None
        self._jolt_t, self._u, self._ud, self._free_t, self._still = None, 0.0, 0.0, None, 0
        self._ttf = None
        self.place(0.0)

    def _rig(self):
        p = self._p
        front, rear = p.at(self._s), p.at(self._s - WHEELBASE)
        tyaw = _yaw(front, rear)
        ty = math.radians(tyaw)
        king = carla.Location(rear.x + math.cos(ty) * FIFTH, rear.y + math.sin(ty) * FIFTH, rear.z)
        axles = p.at(self._s - WHEELBASE + FIFTH + TRAILER_AXLES)
        return carla.Transform(rear, carla.Rotation(yaw=tyaw)), carla.Transform(king, carla.Rotation(yaw=_yaw(king, axles)))

    def _loose_pose(self, ttf):
        """The loose car on the ramp, u metres down it from its place (tipping nose-up once its centre is past the end)."""
        c = math.cos(math.radians(RAMP_DEG))
        x = LOOSE_X - self._u * c
        tip = max(0.0, min(12.0, (RAMP_END - x) * 40.0))
        return in_frame(ttf, x, LOOSE_Y, ramp_z(min(x, UP_REAR)) + 0.02, pitch=RAMP_DEG + tip, yaw=LOOSE_YAW, roll=LOOSE_ROLL)

    def _place_strap(self, t, ttf):
        """The strap undone from the loose car's rear wheel, hanging from the deck's left edge beside it, swaying."""
        x = LOOSE_X - 1.3
        hook = in_frame(ttf, x, -1.3, ramp_z(x) - 0.02).location
        sway = 9.0 * math.sin(2.0 * math.pi * 0.7 * t) + 3.0 * math.sin(2.0 * math.pi * 1.9 * t)
        self._strap.set_transform(carla.Transform(hook, carla.Rotation(yaw=ttf.rotation.yaw, roll=sway)))

    def place(self, t):
        rtf, ttf = self._rig()
        if self._jolt_t is not None:   # the bump: the trailer heaves and pitches, damped
            k = t - self._jolt_t
            if 0.0 <= k <= JOLT_S:
                e = math.exp(-k / 0.3) * math.sin(2.0 * math.pi * 2.6 * k)
                ttf = carla.Transform(ttf.location + carla.Location(z=0.09 * e),
                                      carla.Rotation(pitch=ttf.rotation.pitch + 0.6 * e, yaw=ttf.rotation.yaw))
        self._ttf = ttf
        self._tractor.set_transform(rtf)
        self._trailer.set_transform(ttf)
        for car, (x, z, pitch) in self._cargo:
            car.set_transform(in_frame(ttf, x, 0.0, z + 0.02, pitch=pitch))
        if self._free_t is None:
            self._car.set_transform(self._loose_pose(ttf))
        self._place_strap(t, ttf)

    def update(self):
        t = GameTime.get_time()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        h = self._h
        ego = self._scn.ego_vehicles[0]
        etf = CarlaDataProvider.get_transform(ego)
        ve = ego.get_velocity().length()
        rear = in_frame(self._ttf, LOOSE_X - 2.4, 0.0, 0.0).location if self._ttf is not None else self._car.get_location()
        gap = ahead_of(etf, rear, ego.bounding_box.extent.x) if etf is not None else 1e9
        if self._phase == 'carry':
            # pace the ego (PacedCarrier's rule): gap_s ahead at its speed, never under half the top speed while the ego
            # gets going, then 0.6 of the ego's
            floor = 0.5 * self._vmax if ve < 3.0 else max(3.0, min(0.5 * self._vmax, 0.6 * ve))
            want = max(floor, min(self._vmax, ve - 0.4 * (gap - self._gs * max(ve, 3.0))))
            self._v = min(want, self._v + 1.5 * dt) if want > self._v else max(want, self._v - 1.5 * dt)
            near = -1.0 < gap <= self._settle_gap * max(ve, 0.5)
            self._near_t0 = (self._near_t0 or t) if near else None
            if (-1.0 < gap <= max(MIN_GAP_M, self._gs * max(ve, 0.5)) and ve > 2.0) or \
                    (self._near_t0 is not None and t - self._near_t0 >= self._settle_s) or self._s >= self._drop_by:
                self._phase, self._jolt_t = 'roll', t
                h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='falling')
                h['source_info']['drop'] = {'gap_m': round(gap, 2), 'ego_speed_ms': round(ve, 2),
                                            'truck_speed_ms': round(self._v, 2), 'headway_s': round(gap / max(ve, 0.1), 2),
                                            'truck_s_m': round(self._s, 1)}
                write_hazard_log(h)
        else:   # dropped: it drives on, faster than the ego
            self._v = min(max(self._vmax, ve + 2.0), self._v + 1.0 * dt)
        if self._phase == 'roll' and t - self._jolt_t >= 0.25:   # down the ramp, rolling
            self._ud += self._roll_a * dt
            self._u += self._ud * dt
            x = LOOSE_X - self._u * math.cos(math.radians(RAMP_DEG))
            if x < RAMP_END - 0.3:   # its centre past the ramp's end: physics takes it, at the truck's speed less its roll
                tf = self._car.get_transform()
                f = self._ttf.get_forward_vector()
                c, s_ = math.cos(math.radians(RAMP_DEG)), math.sin(math.radians(RAMP_DEG))
                vx = self._v - self._ud * c
                self._car.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
                self._car.set_simulate_physics(True)
                self._car.set_target_velocity(carla.Vector3D(f.x * vx, f.y * vx, -self._ud * s_))
                self._phase, self._free_t = 'fall', t
                h['source_info']['drop']['release_speed_ms'] = round(vx, 2)
        self._s += self._v * dt
        self.place(t)
        h['lead_speed_ms'] = self._v
        h['carry_rear'] = rear
        if self._phase == 'fall':
            loc = self._car.get_location()
            h['rest'] = loc
            if h.get('landing_frame') is None and loc.z < h['impact'].z + 0.6:
                h['landing_frame'] = GameTime.get_frame()
            self._still = self._still + 1 if self._car.get_velocity().length() < 0.3 else 0
            if self._still >= 20 or t - self._free_t > 12.0:
                self._phase = 'rest'
                h.update(state='resting', rest=loc)
                h['source_info']['rest'] = {'frame': GameTime.get_frame(), 'xyz': [round(loc.x, 2), round(loc.y, 2), round(loc.z, 2)],
                                            'yaw': round(self._car.get_transform().rotation.yaw, 1)}
                write_hazard_log(h)
        if etf is not None and self._phase == 'carry':
            o = h['source_info'].setdefault('follow', {'min_gap_m': None, 'min_headway_s': None})
            o['min_gap_m'] = round(gap if o['min_gap_m'] is None else min(o['min_gap_m'], gap), 2)
            if ve > 2.0:
                hw = gap / ve
                o['min_headway_s'] = round(hw if o['min_headway_s'] is None else min(o['min_headway_s'], hw), 2)
        return running()


def build(scn, cs, a, m, ctx):
    along, loc = ctx['along'], ctx['loc']
    # the truck's front axle: the loose car's rear at `along`, the rig's length ahead of it
    lead = -(LOOSE_X - 2.4) + FIFTH + WHEELBASE   # the loose car's rear to the tractor's front axle (a straight rig)
    wp = scn._map.get_waypoint(scn._route_at(along).location)
    up = wp.previous(30.0)
    start = up[0] if up else wp
    s0 = (30.0 if up else 0.0) + lead
    path = Path(start, along + 520.0, 0.0)
    aid = a.get('id', 'tr')
    hidden = carla.Transform(loc + carla.Location(x=600.0, y=600.0, z=-cs.Articulated.HIDE_M), ctx['rot'])

    def spawn(bp, tag):
        x = scn._spawn({'asset': bp, 'id': '{}_{}'.format(aid, tag), 'hazard': False}, hidden)
        no_physics(x)
        return x

    def spawn_car(bp, tag, colour, hazard, z):
        sky = carla.Transform(loc + carla.Location(z=z), ctx['rot'])
        rec = {'asset': bp, 'id': '{}_{}'.format(aid, tag), 'hazard': hazard}
        if colour:
            rec['attributes'] = {'color': colour}
        x = scn._spawn(rec, sky)
        x.set_simulate_physics(False)
        return x

    tr_body = spawn(TRACTOR, 'tractor')
    tr_parts = [(spawn(w['bp'], 'tw%d' % i), w) for i, w in enumerate(TRACTOR_WHEELS)]
    tl_body = spawn(TRAILER, 'trailer')
    tl_parts = [(spawn(w['bp'], 'lw%d' % i), w) for i, w in enumerate(TRAILER_WHEELS)]
    strap = spawn(STRAP, 'strap')
    cargo = [(spawn_car(bp, 'cargo%d' % i, col, False, 60.0 + 8.0 * i), pose) for i, (pose, bp, col) in enumerate(CARGO)]
    car = spawn_car(m.get('loose', 'vehicle.tesla.model3'), 'loose', m.get('loose_colour', '240,240,236'), True, 110.0)
    p0, p1 = path.at(s0 - WHEELBASE), path.at(s0)
    t0 = carla.Transform(p0, carla.Rotation(yaw=_yaw(p1, p0)))
    tractor = cs.Articulated(tr_body, tr_parts, TRACTOR_BOX, t0)
    trailer = cs.Articulated(tl_body, tl_parts, TRAILER_BOX, t0)
    scn._carriers += [(aid + '_tractor', tr_body), (aid + '_trailer', tl_body), (aid + '_strap', strap)] + \
        [(aid + '_cargo%d' % i, x) for i, (x, _) in enumerate(cargo)]
    speed = lead_speed(scn, dict(m, speed_ms=m.get('speed_ms', 14.0)), loc)
    h = scn._hazard(dict(a, asset=car.type_id), car, loc, loc, ctx['fwd'], loc, 'transporter', state='driving')
    others = [tr_body.id, tl_body.id] + [x.id for x, _ in tr_parts + tl_parts] + [x.id for x, _ in cargo]
    h.update(drivable=False, also_ids=others, blind_ids=[x.id for x, _ in cargo],
             source_info={'speed_ms': round(speed, 2), 'speed_limit_kmh': road_limit_kmh(scn, loc),
                          'gap_s': float(m.get('gap_s', 1.4)), 'settle_gap_s': float(m.get('settle_gap_s', 3.2)),
                          'roll_ms2': float(m.get('roll_ms2', 2.0)), 'loose': car.type_id,
                          'cargo': [x.type_id for x, _ in cargo]})
    scene = TransporterScene(scn, h, path, s0, speed, m, tractor, trailer, [(x, pose) for x, pose in cargo], car, strap)
    scn._extra.append(scene)
    return car, h, None, loc


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Before the drop: follow the loose car at FOLLOW_S of the truck's speed + FOLLOW_M (MIN_GAP_M at least); from the
    jolt until it rests: stop DROP_MARGIN_M short of the car wherever it is (on the ramp, in the air, skidding); then
    None: the generic logic (stop short of where it lies, go round it)."""
    if h.get('state') == 'resting':
        return None
    if h.get('onset_frame') is not None:
        return stop_short(agent, route_points, h['actor'].get_location(), DROP_MARGIN_M, target_speed, brake, reduced,
                          'car falling', h, decel=2.5)   # (at the agent's hard DECEL it kept its speed for 2.6 s)
    end = h.get('carry_rear')
    if end is None:
        return target_speed, brake, reduced
    res = agent._hazard_distance_on_route(route_points, end)
    if res is None or res[0] <= 0.0 or res[1] > 2.5:
        return target_speed, brake, reduced
    v_lead = float(h.get('lead_speed_ms') or 0.0)
    v = agent._vehicle.get_velocity().length()
    gap = res[0] - agent._vehicle.bounding_box.extent.x
    want = max(MIN_GAP_M, FOLLOW_M + FOLLOW_S * v_lead)
    v_cmd = max(0.0, v_lead + 0.4 * (gap - want))
    if gap < MIN_GAP_M:
        v_cmd = 0.0
    if v_cmd < target_speed:
        target_speed = v_cmd
        reduced = [v_cmd, 'loose car ahead', h.get('actor_id'), res[0]]
    room = gap - MIN_GAP_M
    if room <= 0.5 or (v > v_lead + 0.3 and (v * v - v_lead * v_lead) / (2.0 * max(room, 0.1)) > 0.8 * agent.DECEL):
        brake = True
    agent.corner_log.append((getattr(agent, 'step', -1), h.get('spec_id'), 'loose car gap', round(gap, 1), round(v_cmd, 2)))
    return target_speed, brake, reduced


def suitable(world, path, a, trig0, reject):
    """trucklights' test (no junction from the trigger to the route's end and 40 m past it), gentle bends, and a lane
    the ego's way beside it all along (to pass the fallen car)."""
    from families.trucklights import suitable as follow_suitable
    if not follow_suitable(world, path, a, trig0, reject, tag='transporter'):
        return False
    i0 = max(0, int(trig0 / 2.0))
    y0 = path[i0].transform.rotation.yaw
    if any(abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 25.0 for wp in path[i0:]):
        reject['transporter: bend'] += 1
        return False
    for wp in path[i0::5]:
        if not any(nb is not None and nb.lane_type == carla.LaneType.Driving and nb.lane_id * wp.lane_id > 0
                   for nb in (wp.get_left_lane(), wp.get_right_lane())):
            reject['transporter: no passing lane'] += 1
            return False
    return True


BUILDERS = {'transporter': build}
EXPERT = {'transporter': expert}
SUITABLE = {'transporter': suitable}
ONSET_WORDS = {'transporter': ('before the car slides off', 'car sliding off the transporter')}
