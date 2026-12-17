"""A dog runs across the road on an extendable lead (pack CBLeash: assets/sources/make_leash.py, no collision; the
articulated dog of CBAnimals). On a two-way street, a dog's owner waits on the near pavement, the lead's handle in
hand, the dog sitting beside them. As the ego comes (the pace below), the dog darts across both lanes to the far
pavement and stops there to sniff, the lead paying out behind it: the lead now spans the road at bumper height, from
the owner's hand to the dog's collar, while the lane itself is empty. After HOLD_S the owner calls it back; it runs
back and the lead winds in.

Contact with the lead is the fault (a hit: its line, as a thin box, against the ego's). The right response is to wait
until the dog is back. The expert stops STOP_MARGIN_M short of the lead from the dog's run until it is back.

    type: leash
    owner      the owner's walker blueprint (default walker.pedestrian.0015)
    hold_s     the dog's time on the far pavement (default 9)
    clear_s    the dog out of the ego's lane this long before an ego that drives on reaches the lead (default 3)
place.along_m: where the dog crosses, m after the trigger point.
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, carriageway, clear_parked, ground_z, offset, running, stop_short
from families._street import ground_profile, profile_z

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log
    import gestures

CORD, HANDLE, DOG = 'static.prop.leadcord050', 'static.prop.leadhandle', 'static.prop.dog'
SEG = 0.5                  # a cord prop's length
N_SEG = 26                 # enough for 13 m of lead
HAND_Z, COLLAR_Z = 0.95, 0.44
RUN_MS, RUN_A = 4.2, 5.0   # the dog's run
BACK_MS = 3.2
STOP_MARGIN_M = 6.0
COMFORT_DECEL = 3.5
FALLBACK_M = 22.0


class LeadProxy(object):
    """The lead as the monitor and the expert see it: a thin box from the hand to the collar (its transform at the
    middle, along the lead). id and type from the handle prop."""

    def __init__(self, handle):
        self._handle = handle
        self._tf = carla.Transform()
        self.bounding_box = carla.BoundingBox(carla.Location(0, 0, 0), carla.Vector3D(0.1, 0.03, 0.03))

    def set_line(self, a, b):
        mid = carla.Location((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2)
        L = max(0.05, math.sqrt((b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2))
        yaw = math.degrees(math.atan2(b.y - a.y, b.x - a.x))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, (b.z - a.z) / L))))
        self._tf = carla.Transform(mid, carla.Rotation(pitch=pitch, yaw=yaw))
        self.bounding_box = carla.BoundingBox(carla.Location(0, 0, 0), carla.Vector3D(0.5 * L, 0.04, 0.06))

    def get_transform(self):
        return carla.Transform(self._tf.location, self._tf.rotation)

    def get_location(self):
        return self._tf.location

    def get_velocity(self):
        return carla.Vector3D(0.0, 0.0, 0.0)

    def __getattr__(self, name):   # id, type_id, attributes, is_alive, destroy ...
        return getattr(self._handle, name)


class Walkies(AtomicBehavior):
    """From the first frame: the dog sits by its owner; released by the pace or the fallback; it runs across, sniffs on
    the far pavement, runs back. Every tick the lead is laid from the hand to the collar."""

    def __init__(self, scn, h, st, name='LeashWalkies'):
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

    def update(self):
        st, h = self.st, self._h
        t = GameTime.get_time()
        dt = 0.0 if st['t'] is None else max(0.0, t - st['t'])
        st['t'] = t
        if st['phase'] == 'sit':
            ego = self._scn.ego_vehicles[0]
            etf = CarlaDataProvider.get_transform(ego)
            ea = self._ego_along(etf) if etf is not None else None
            if ea is not None:
                v = ego.get_velocity().length()
                gap = h['line_along'] - ea - ego.bounding_box.extent.x
                eta = gap / v if v > 1.0 else 1e9
                why = 'paced' if eta <= st['t_out'] + st['clear'] else ('fallback' if gap <= FALLBACK_M else None)
                h['source_info']['pace'] = [round(min(eta, 99.0), 1), round(st['t_out'] + st['clear'], 1)]
                if why:
                    st['phase'], st['v'] = 'run', 0.0
                    h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='crossing')
                    h['source_info'].update(release=why, ego_speed_ms=round(v, 2), ego_gap_m=round(gap, 1))
                    write_hazard_log(h)
        if st['phase'] == 'run':
            st['v'] = min(RUN_MS, st['v'] + RUN_A * dt)
            st['y'] = max(st['y_far'], st['y'] - st['v'] * dt)
            if st['y'] <= st['y_far'] + 1e-3:
                st['phase'], st['t_far'] = 'sniff', t
        elif st['phase'] == 'sniff':
            el = t - st['t_far']
            st['x'] = st['x0'] + 0.25 * math.sin(el * 0.6)   # nosing along the kerb
            if el >= st['hold']:
                st['phase'], st['v'] = 'back', 0.0
                h['state'] = 'returning'
        elif st['phase'] == 'back':
            st['v'] = min(BACK_MS, st['v'] + RUN_A * dt)
            st['y'] = min(st['y_home'], st['y'] + st['v'] * dt)
            if st['y'] >= st['y_home'] - 1e-3:
                st['phase'] = 'home'
                h.update(state='gone', landing_frame=GameTime.get_frame())
                write_hazard_log(h)
        self._place(t)
        return running()

    def _place(self, t):
        st = self.st
        f = st['frame']
        p = offset(f, st['x'], st['y'])
        # the ground under it from the profile taken across the street before the dog existed: a ray cast each tick hit
        # the dog's own body every other frame, and it hopped by its height
        z = profile_z(st['prof'], st['y_home'] - st['y'])
        heading = {'sit': 90.0, 'run': -90.0, 'sniff': -60.0 + 30.0 * math.sin(t * 0.7), 'back': 90.0, 'home': 90.0}[st['phase']]
        yaw = f.rotation.yaw + heading
        dog = st['dog']
        dog.set_transform(carla.Transform(carla.Location(p.x, p.y, z), carla.Rotation(yaw=yaw)))
        dog.anim_tick(t)
        r = math.radians(yaw)
        collar = carla.Location(p.x + math.cos(r) * 0.32, p.y + math.sin(r) * 0.32, z + COLLAR_Z)
        # the lead from the owner's right hand: the handle in it, along the lead
        g = None
        try:
            g = gestures.grip(st['owner'], 'R')
        except (RuntimeError, AttributeError):
            g = None
        if g is not None and abs(g.z - st['hand0'].z) < 0.8 and g.distance(st['hand0']) < 1.2:
            st['hand'] = g
        hand = st['hand']
        st['handle'].set_transform(carla.Transform(hand, carla.Rotation(yaw=math.degrees(math.atan2(collar.y - hand.y, collar.x - hand.x)))))
        st['lead'].set_line(hand, collar)
        # the cord: along a slight sag from the hand to the collar, SEG at a time; the last one ends at the collar
        L = hand.distance(collar)
        n = max(1, int(math.ceil(L / SEG)))
        sag = min(0.12, 0.02 * L)

        def at(u):
            return carla.Location(hand.x + (collar.x - hand.x) * u, hand.y + (collar.y - hand.y) * u,
                                  hand.z + (collar.z - hand.z) * u - 4.0 * sag * u * (1.0 - u))
        for k, seg in enumerate(st['cords']):
            if k < n:
                u0 = min(1.0, k * SEG / L) if k < n - 1 else max(0.0, 1.0 - SEG / L)
                a = at(u0)
                b = at(min(1.0, u0 + SEG / L))
                d = b - a
                yaw_c = math.degrees(math.atan2(d.y, d.x))
                pitch_c = math.degrees(math.atan2(d.z, math.hypot(d.x, d.y)))
                seg.set_transform(carla.Transform(a, carla.Rotation(pitch=pitch_c, yaw=yaw_c)))
            else:
                seg.set_transform(carla.Transform(carla.Location(hand.x, hand.y, hand.z - 60.0)))
        # the lead crosses the ego's route where: its height there for the record
        if st['phase'] in ('run', 'sniff', 'back'):
            h = self._h
            h['source_info']['lead_m'] = round(L, 1)


def _no_collision(actor):
    """The lead's props take no part in physics: a pack built without a collision mesh still collided (its complex
    collision), and a car crossing the 28 mm cord was thrown up and over (leash-0001 v2's baselines, 16 Dec). The
    monitor scores contact from the lead's line (LeadProxy), not from the props."""
    try:
        actor.set_collisions(False)
    except (AttributeError, RuntimeError):
        pass


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    road_z = wp.transform.location.z
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, road_z), tf.rotation)
    left, right = carriageway(wp)
    half = 0.5 * wp.lane_width
    aid = a.get('id', 'leash')
    clear_parked(scn, [(offset(frame, d, y), 4.0) for d in (-10.0, -5.0, 0.0, 5.0) for y in (left, right)])
    y_home, y_far = right + 1.1, left - 1.0
    own_p = offset(frame, -0.9, right + 1.6)
    oz = ground_z(scn._world, carla.Location(own_p.x, own_p.y, road_z + 1.5), road_z + 0.15, probe=4.0)
    owner = scn._spawn({'asset': m.get('owner', 'walker.pedestrian.0015'), 'id': aid + '_owner', 'hazard': False},
                       carla.Transform(carla.Location(own_p.x, own_p.y, oz + 0.95), carla.Rotation(yaw=tf.rotation.yaw - 75.0)))
    hand = offset(frame, -0.55, right + 1.35)
    hand = carla.Location(hand.x, hand.y, oz + HAND_Z)
    handle = scn._spawn({'asset': HANDLE, 'id': aid + '_handle', 'hazard': False},
                        carla.Transform(hand, carla.Rotation(yaw=tf.rotation.yaw - 90.0)))
    handle.set_simulate_physics(False)
    _no_collision(handle)
    # the ground across the street at the dog's line, taken before the dog is there (its height each tick)
    prof = ground_profile(scn._world, offset(frame, 0.0, y_home, 1.0), offset(frame, 0.0, y_far, 1.0), step=0.1, z0=road_z)
    dog = scn._spawn({'asset': DOG, 'id': aid + '_dog', 'hazard': False, 'animate': True},
                     carla.Transform(offset(frame, 0.0, y_home, 0.2), carla.Rotation(yaw=tf.rotation.yaw + 90.0)))
    cords = []
    for k in range(N_SEG):
        c = scn._spawn({'asset': CORD, 'id': '%s_cord%d' % (aid, k), 'hazard': False},
                       carla.Transform(carla.Location(hand.x, hand.y, hand.z - 60.0)))
        c.set_simulate_physics(False)
        _no_collision(c)
        cords.append(c)
    scn._carriers += [(aid + '_owner', owner), (aid + '_handle', handle)] + [('%s_cord%d' % (aid, k), c) for k, c in enumerate(cords)]
    lead = LeadProxy(handle)
    # the dog's time from its release to out of the ego's lane (its left edge), by its run
    d_out = y_home - (-half - 0.3)
    t_acc = RUN_MS / RUN_A
    t_out = math.sqrt(2.0 * d_out / RUN_A) if d_out <= 0.5 * RUN_MS * t_acc else t_acc + (d_out - 0.5 * RUN_MS * t_acc) / RUN_MS
    line = offset(frame, 0.0, 0.0)
    pass_at = scn._route_at(along - 0.8).location
    h = scn._hazard(dict(a, asset=CORD), lead, line, hand, frame.get_forward_vector(), line, 'leash', state='armed')
    h.update(pass_at=pass_at, line_along=along, source_info={'owner': owner.type_id, 'carriageway_m': round(right - left, 1),
                                                             'nominal_out_s': round(t_out, 2),
                                                             # the film's hazard camera: ahead of the crossing, over the
                                                             # road, looking back at it and both pavements (the
                                                             # default lost the dog on the far side)
                                                             'camera': {'at': [13.0, 0.0, 5.5], 'aim': [-2.0, 0.0, 0.3]}})
    st = {'t': None, 'phase': 'sit', 'x': 0.0, 'x0': 0.0, 'y': y_home, 'y_home': y_home, 'y_far': y_far, 'v': 0.0,
          'hold': float(m.get('hold_s', 9.0)), 'clear': float(m.get('clear_s', 3.0)), 't_out': t_out, 'frame': frame,
          'road_z': road_z, 'dog': dog, 'hand': hand, 'hand0': hand, 'lead': lead, 'cords': cords, 'prof': prof,
          'owner': owner, 'handle': handle}
    pre, walk = Walkies(scn, h, st, name='LeashWalkiesEarly'), Walkies(scn, h, st)
    scn._pre_trigger.append(pre)
    scn._extra.append(walk)
    walk._place(0.0)
    return lead, h, None, line


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From the dog's run until it is back: stop STOP_MARGIN_M short of the lead."""
    if h.get('onset_frame') is None or h.get('state') in ('gone',):
        return None
    return stop_short(agent, route_points, h['pass_at'], STOP_MARGIN_M, target_speed, brake, reduced, 'dog lead', h,
                      decel=COMFORT_DECEL)


def suitable(world, path, a, trig0, reject):
    """A town street: straight (8 deg) and junction-free from 70 m before the crossing to 30 m after, one lane each
    way, the ego in the kerb-side lane, pavements on both sides, at most 9 m of carriageway."""
    x0 = float((a.get('place') or {}).get('along_m', 100.0))
    i0, ic, i1 = int((trig0 + x0 - 70.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 30.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['leash: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 8.0:
            reject['leash: junction or bend'] += 1
            return False
    for wp in path[i0:i1:4]:
        lft, rgt = wp.get_left_lane(), wp.get_right_lane()
        if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id > 0:
            reject['leash: not one lane each way'] += 1
            return False
        if rgt is not None and rgt.lane_type == carla.LaneType.Driving:
            reject['leash: not the kerb-side lane'] += 1
            return False
    c = path[ic]
    left, right = carriageway(c)
    if right - left > 9.0:
        reject['leash: carriageway over 9 m'] += 1
        return False
    cmap = world.get_map()
    # no tree within 3 m of where the owner stands
    trees = getattr(world, '_cb_trees', None)
    if trees is None:
        trees = [(o.transform.location.x, o.transform.location.y) for o in world.get_environment_objects(carla.CityObjectLabel.Vegetation)]
        try:
            world._cb_trees = trees
        except AttributeError:
            pass
    own = offset(c.transform, -0.9, right + 1.6)
    if any(math.hypot(x - own.x, y - own.y) < 3.0 for x, y in trees):
        reject['leash: a tree by the owner'] += 1
        return False
    for y in (right + 1.5, left - 1.5):
        if cmap.get_waypoint(offset(c.transform, 0.0, y), project_to_road=False, lane_type=carla.LaneType.Sidewalk) is None:
            reject['leash: no pavement both sides'] += 1
            return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 100.0))) / 2.0)


BUILDERS = {'leash': build}
EXPERT = {'leash': expert}
SUITABLE = {'leash': suitable}
SPOT = {'leash': spot}
ONSET_WORDS = {'leash': ('', 'the dog runs across')}
