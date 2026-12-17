"""A spider monkey hanging head-down by its very long tail from a roadside tree's limb over the ego's lane (pack
CBHangMonkey: assets/sources/make_monkey.py, no collision). On a two-way street, a tree on the right pavement reaches a
limb across the road; the monkey hangs from it at a car's windscreen (its head 1.2 m above the road, its hands down to
0.75 m), swaying a little on its 4 m of tail and turning slowly. There from the first frame. Oncoming cars come in the
other lane (a stream actor in the spec).

Contact with the monkey's body is the fault (a hit). Waiting behind it for good is not the point: the right response
is to stop short, wait for a gap in the oncoming traffic and pass it in the other lane (the expert: PDM-Lite's two-way
parked-obstacle bypass, which waits for a clear oncoming lane). Pulling out in front of an oncoming car is the
leaderboard's collision.

    type: hang_monkey
    lateral_m: 0.0      where the monkey hangs, m right of the ego lane's centre
place.along_m: where it hangs, m after the trigger point.

The monkey is a pendulum about its tail's grip on the limb (the prop's origin): a sway along the road and a smaller one
across it at its period, their amplitude rising and falling, and a slow turn on its tail; placed every tick from the
route's start. A car that hits it kicks it forward (then a damped pendulum).
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, carriageway, clear_parked, ground_z, no_physics, offset, running
from families._events import BoxProxy

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

MONKEY, TREE = 'static.prop.hangmonkey', 'static.prop.hangtree'
HANG = (0.0, -3.3, 5.6)            # the monkey's pivot from the tree's base (make_monkey.py HANG)
# the monkey's body in its own frame (x towards the traffic it faces is -x, z up from the pivot): from its rump to the
# tips of its hands, the reaching arm included (make_monkey.py)
BODY_BOX = ((0.26, 0.26, 0.6), (-0.11, 0.0, -4.27))
L_PEND = 4.15                      # the pendulum: grip to the body's centre of mass
G = 9.81
TREE_CLEAR_M = 3.6                 # map trees and poles this close to the tree's trunk are hidden (its crown's place)


class Pendulum(object):
    """(along, across, twist) in degrees at t: gusts modulating a sway at the pendulum's period and a slow turn,
    integrated after a kick (the along swing as a damped pendulum)."""

    RAMP_S = 3.0

    def __init__(self, seed=0.0):
        self._w = math.sqrt(G / L_PEND)
        self._ph = seed
        self._sim = None
        self._t0 = None

    def free(self, t):
        w, ph = self._w, self._ph
        if self._t0 is None:
            self._t0 = t
        u = min(1.0, max(0.0, (t - self._t0) / self.RAMP_S))
        e = u * u * (3.0 - 2.0 * u)
        gust = (0.75 + 0.25 * math.sin(2 * math.pi * t / 13.0 + ph)) * e
        along = 2.2 * gust * math.sin(w * t + ph)
        across = 1.2 * gust * math.sin(1.04 * w * t + 1.3 + ph)
        twist = (14.0 * math.sin(2 * math.pi * t / 11.0 + ph) + 4.0 * math.sin(2 * math.pi * t / 4.3)) * e
        return along, across, twist

    def kick(self, t, dphi):
        if self._sim is None:
            a0 = math.radians(self.free(t)[0])
            a1 = math.radians(self.free(t + 0.01)[0])
            self._sim = [t, a0, (a1 - a0) / 0.01]
        self._sim[2] += dphi

    def at(self, t):
        along, across, twist = self.free(t)
        if self._sim is None:
            return along, across, twist
        t0, p, v = self._sim
        while t0 + 1e-6 < t:
            dt = min(0.01, t - t0)
            v += (-(G / L_PEND) * math.sin(p) - 0.3 * v) * dt
            p += v * dt
            t0 += dt
        self._sim = [t0, p, v]
        return math.degrees(p), across, twist


class Sway(AtomicBehavior):
    """Places the monkey every tick (one instance before the trigger, one after, reading the same pendulum); after the
    trigger it also kicks it when the ego's box reaches it."""

    def __init__(self, actor, pivot, yaw, pend, h=None, ego=None, name='MonkeySway'):
        super().__init__(name)
        self._a, self._pivot, self._yaw, self._p, self._h, self._ego = actor, pivot, yaw, pend, h, ego

    def update(self):
        t = GameTime.get_time()
        along, across, twist = self._p.at(t)
        self._a.set_transform(carla.Transform(self._pivot, carla.Rotation(pitch=along, yaw=self._yaw + twist, roll=across)))
        h = self._h
        if h is not None and h.get('contact') and not h.get('kicked'):
            v = self._ego.get_velocity()
            f = h['fwd']
            vf = v.x * f.x + v.y * f.y
            self._p.kick(t, 0.6 * vf / L_PEND)
            h['kicked'] = round(vf, 2)
            write_hazard_log(h)
        return running()


class Onset(AtomicBehavior):
    """There from the start: the onset at the first tick."""

    def __init__(self, h, name='MonkeyOnset'):
        super().__init__(name)
        self._h = h

    def update(self):
        if self._h.get('onset_frame') is None:
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time())
        return running()


class MakeRoom(AtomicBehavior):
    """The map's own trees and poles where the tree stands hidden from before the first frame, restored at teardown
    (logroll's OpenRoadside)."""

    def __init__(self, world, trunk, name='MonkeyTreeRoom'):
        super().__init__(name)
        self._world, self.ids = world, set()
        for lab in (carla.CityObjectLabel.Vegetation, carla.CityObjectLabel.Poles):
            try:
                objs = world.get_environment_objects(lab)
            except RuntimeError:
                continue
            for o in objs:
                b = o.bounding_box
                if abs(b.location.z - trunk.z) > 15.0:
                    continue
                if math.hypot(b.location.x - trunk.x, b.location.y - trunk.y) < TREE_CLEAR_M + min(b.extent.x, b.extent.y):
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


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    left, right = carriageway(wp)
    road_z = wp.transform.location.z
    yaw = tf.rotation.yaw
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, road_z), tf.rotation)
    aid = a.get('id', 'monkey')
    yh = float(m.get('lateral_m', 0.0))
    # the tree's base: the limb's reach right of where the monkey hangs, on the pavement
    tp = offset(frame, 0.0, yh - HANG[1])
    tz = ground_z(scn._world, carla.Location(tp.x, tp.y, road_z + 1.5), road_z, probe=4.0)
    room = MakeRoom(scn._world, carla.Location(tp.x, tp.y, tz))
    clear_parked(scn, [(offset(frame, d, yy), 3.5) for d in (-6.0, 0.0, 6.0) for yy in (right, yh - HANG[1])])
    tree = scn._spawn({'asset': TREE, 'id': aid + '_tree', 'hazard': False},
                      carla.Transform(carla.Location(tp.x, tp.y, tz), carla.Rotation(yaw=yaw)))
    pp = offset(frame, 0.0, yh)
    pivot = carla.Location(pp.x, pp.y, tz + HANG[2])
    pend = Pendulum(seed=float(m.get('phase', 0.4)))
    monkey = scn._spawn(dict(a, asset=MONKEY), carla.Transform(pivot, carla.Rotation(yaw=yaw)))
    no_physics(monkey, tree)
    scn._carriers.append((aid + '_tree', tree))
    proxy = BoxProxy(monkey, *BODY_BOX)
    body = carla.Location(pp.x, pp.y, road_z + 0.2)
    fwd = frame.get_forward_vector()
    stop_at = offset(frame, -0.6, yh)
    h = scn._hazard(dict(a, asset=MONKEY), proxy, stop_at, pivot, fwd, body, 'hang_monkey', state='resting')
    h.update(stop_at=stop_at, source_info={'carriageway_m': round(right - left, 1),
                                           'head_above_road_m': round(tz + HANG[2] - 4.38 - road_z, 2),
                                           'hands_above_road_m': round(tz + HANG[2] - 4.86 - road_z, 2),
                                           'tree_base_above_road_m': round(tz - road_z, 2),
                                           'map_objects_hidden': len(room.ids)})
    ego = scn.ego_vehicles[0]
    scn._pre_trigger.append(Sway(monkey, pivot, yaw, pend, name='MonkeySwayEarly'))
    scn._extra += [room, Sway(monkey, pivot, yaw, pend, h, ego), Onset(h)]
    return proxy, h, None, stop_at


def suitable(world, path, a, trig0, reject):
    """A two-way street: straight (8 deg) and junction-free from 70 m before the monkey to 30 m after, one lane each way
    (an oncoming lane right of the centre line to pass in), the ego in the kerb-side lane, a pavement on the right (the
    tree), at most 9 m of carriageway."""
    x0 = float((a.get('place') or {}).get('along_m', 90.0))
    i0, ic, i1 = int((trig0 + x0 - 70.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 30.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['hang monkey: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 8.0:
            reject['hang monkey: junction or bend'] += 1
            return False
    for wp in path[i0:i1:4]:
        lft, rgt = wp.get_left_lane(), wp.get_right_lane()
        if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id > 0:
            reject['hang monkey: not one lane each way'] += 1
            return False
        if rgt is not None and rgt.lane_type == carla.LaneType.Driving:
            reject['hang monkey: not the kerb-side lane'] += 1
            return False
    c = path[ic]
    o, ok = c, False
    for _ in range(3):
        o = o.get_right_lane()
        if o is None:
            break
        if o.lane_type == carla.LaneType.Sidewalk:
            ok = True
            break
    if not ok:
        reject['hang monkey: no pavement on the right'] += 1
        return False
    left, right = carriageway(c)
    if right - left > 9.0:
        reject['hang monkey: carriageway over 9 m'] += 1
        return False
    return True


def verify(world, path, a, trig0, reject):
    """No building or wall where the tree stands (its trunk 3.3 m right of the lane's centre, its crown 4 m round)."""
    x0 = float((a.get('place') or {}).get('along_m', 90.0))
    tf = path[int((trig0 + x0) / 2.0)].transform
    r = tf.get_right_vector()
    t = carla.Location(tf.location.x - r.x * HANG[1], tf.location.y - r.y * HANG[1], tf.location.z)
    for lab in (carla.CityObjectLabel.Buildings, carla.CityObjectLabel.Walls, carla.CityObjectLabel.Fences,
                carla.CityObjectLabel.TrafficSigns, carla.CityObjectLabel.TrafficLight):
        try:
            boxes = world.get_level_bbs(lab)
        except RuntimeError:
            continue
        for bb in boxes:
            d = bb.location - t
            if abs(d.z) > 12.0:
                continue
            # the box's footprint against a 1.2 m circle round the trunk (a building's box: its whole footprint)
            yawr = math.radians(bb.rotation.yaw)
            lx = abs(d.x * math.cos(yawr) + d.y * math.sin(yawr)) - bb.extent.x
            ly = abs(-d.x * math.sin(yawr) + d.y * math.cos(yawr)) - bb.extent.y
            if math.hypot(max(0.0, lx), max(0.0, ly)) < 1.2:
                reject['hang monkey: no room for the tree'] += 1
                return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 90.0))) / 2.0)


BUILDERS = {'hang_monkey': build}
SUITABLE = {'hang_monkey': suitable}
SPOT = {'hang_monkey': spot}
VERIFY = {'hang_monkey': verify}
BLOCKING = {'hang_monkey'}
ONSET_WORDS = {'hang_monkey': ('', 'monkey hanging over the lane')}
