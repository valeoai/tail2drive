"""
Generic corner-case scenario: what appears, where, when and how it moves come from the spec (JSON in the route XML),
so a new corner case is data, not code. Reuses the falling-object building blocks (kinematic fall, hazard monitor,
monitor log), which stay the reference for the `drop` motion.

Route XML (written by loop/compile_spec.py for specs with scenario_type CornerScenario):
    <scenario name="CornerScenario_7" type="CornerScenario">
        <trigger_point x= y= z= yaw=/>
        <spec value='{"spec_id": "...", "actors": [...]}'/>
    </scenario>

Actor (one entry of "actors"):
    id         name in the logs
    asset      blueprint id (vehicle.*, walker.pedestrian.*, static.prop.*)
    attributes blueprint attributes to set, e.g. {"use_wheelchair": "true"}
    place      {along_m: m after the trigger point, lane: ego | left | right | opposite | sidewalk_right | sidewalk_left,
                lateral_m: m from that lane's centre (+ right of the ego's direction), yaw_deg: against the ego's lane}
               or {relative_to: an earlier actor's id, along_offset_m: m from where that actor ended up, lane, ...}
    start      {ttc_s: s} | {distance_m: m} | {time_s: s} | {lead_s: s}: when the motion starts (ego TTC / distance to
               the actor's conflict point, time after the scenario triggers, or -- crossings -- so that the actor is in the
               ego's path lead_s before the ego would reach it)
    motion     {type: drop, source, height_m, slide_m, rest_yaw_deg}   falls into the ego's lane (as FallingObject)
               {type: gesture, sequence: [{pose: stop|stop_up|hold|wave_on|flag|rest, hold_s|duration_s}], paddle}
                                                                       hand signals (a walker, scenarios/gestures.py;
                                                                       the expert obeys, DirectingOracle records
                                                                       whether); paddle: {asset, yaw_stop, yaw_go}: a
                                                                       flagger's paddle held in his right hand, STOP
                                                                       while he signals stop, SLOW once he waves on
               {type: cross, speed_ms, distance_m, across}             crosses the road, square to the lane, away from
                                                                       the side it stands on (walkers walk, vehicles
                                                                       ride under physics, props slide; a prop stops in
                                                                       the ego's lane unless across: true)
               {type: static}                                          stays where it is placed
               {type: follow_lane, speed_ms, distance_m}               moves along its lane at a walking pace (a vehicle
                                                                       under physics, hazard lights on: a broken-down
                                                                       car being pushed), then rests where it stopped
                 weave: {amp_m, period_s, speed_jitter, seed}        (optional) an unsteady rider: keeps place.lateral_m
                                                                       off the lane centre and swerves about it
               {type: reverse_out, angle_deg, then: drive_off|pull_back, speed_ms, start_gap_m, intrude_m, hold_s,
                drive_speed_ms}                                        a car parked beside the ego's lane at along_m, nose
                                                                       away from the road, reverses out into the lane
                                                                       (start: ttc_s to where its rear enters the lane)
               {type: overtake, lead_asset, lead_speed_ms, follow_gap_m, speed_ms, accel_ms2, out_s, back_s,
                return_gap_m}                                          a slow vehicle drives the opposite lane towards the
                                                                       ego from along_m with this car behind it; once the
                                                                       ego is within start.gap_m it overtakes in the
                                                                       ego's lane and cuts back in
               {type: surface, friction, safe_speed_ms, extent_m: [along, across]}  a slippery patch (oil, ice) on the
                                                                       road: the asset (a flat decal, no collision) and a
                                                                       static.trigger.friction of its footprint (or
                                                                       extent_m) under it; the ego loses control on it
                                                                       (SurfaceMonitor, config/gates.yaml slick)
               {type: follow, of: <actor id>, offset_m: [along, right], kinematic: true}  a walker keeps a slot in that
                                                                       actor's frame (behind it: pushing), placed there
                                                                       every tick (kinematic: false = walks to it);
                                                                       stands still once the leader rests
               {type: signal_prop, green_asset, sequence: [{state: red|green, hold_s|duration_s}]}  a temporary traffic
                                                                       light (asset: its red-lit prop): red until its
                                                                       trigger, then the sequence; the expert and the
                                                                       oracle read it as someone directing traffic
               {type: queue, leave_after_s, speed_ms}                  a car of a jam (hazard: false): stands, then drives
                                                                       off along its lane
               {type: keep_clear, room_m} (no asset)                   courtesy: the route's junction, to keep clear while
                                                                       its exit is blocked (KeepClearOracle; the expert)
               place {at: junction | junction_entry | junction_exit, along_offset_m}: by the route's junction
    group      <an earlier actor's id> (static actors): passed with that actor as one obstacle (a lane closure's cones)
    hazard     true (default): monitored (gap, TTC, contact) and shown to the expert; false: scenery
    drivable   true: driving over it is fine
The first hazard's record goes to corner_<spec_id>.json (what the gates read), the others to corner_<spec_id>__<id>.json.
"""
import glob
import json
import math
import os

import carla
import py_trees

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import (AtomicBehavior, Idle, StopVehicle,
                                                                      SwitchWrongDirectionTest, WaypointFollower)
from srunner.scenariomanager.scenarioatomics.atomic_trigger_conditions import DriveDistance
from srunner.scenariomanager.timer import GameTime
from srunner.scenarios.basic_scenario import BasicScenario
from srunner.tools.background_manager import (ChangeJunctionBehavior, ChangeOppositeBehavior, ChangeRoadBehavior, HandleJunctionScenario,
                                             LeaveSpaceInFront, SwitchRouteSources)

from falling_object import carrier_next_pose, cargo_half_length, cargo_height, lay_long_load_flat, SlideOffRelease
from falling_object import (FallTrajectory, HazardMonitor, KinematicFall, WaitForTTC, _hazards, resting_pose,
                            write_hazard_log)
import fall_sources
import packs
import families   # scenario families in their own modules (scenarios/families/)
import gestures   # hand signals (WalkerGesture)
import sys
from agents.navigation.local_planner import RoadOption

# animated props (pack CBAnimals 1.2.0): each animal as a body and four legs (assets/sources/split_animals.py)
try:
    ARTICULATED = {k: v for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                'articulated.json'))).items() if not k.startswith('_')}
except (OSError, ValueError):
    ARTICULATED = {}
# a walker standing on a scooter's deck, its hands on the grips: per walker blueprint, its origin in the scooter's frame
# (stand) and the bone pose, fitted in CARLA by gates/pose_fit.py (walkers differ in height and reach)
# per ride (scenarios/articulated.json `ride`): stand on a scooter's deck (rider_poses.json), astride a horse
# (rider_poses_astride.json: thighs around the barrel, feet at stirrup height, hands at the reins)
RIDER_POSES = {}
for _ride, _f in (('stand', 'rider_poses.json'), ('astride', 'rider_poses_astride.json')):
    try:
        RIDER_POSES[_ride] = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), _f)))
    except (OSError, ValueError):
        RIDER_POSES[_ride] = {}


class Articulated(object):
    """An animal that walks: its body and four legs, separate props, the legs swung about their hips as it moves (a
    lateral-sequence walk, one cycle per stride_m walked; at rest they ease back to standing). Parts of kind wheel (the
    delivery robot's six) turn by the distance travelled over their radius instead. CARLA 1.0's content packs
    hold static meshes, and a first version that swapped whole baked poses smeared under the cameras' motion blur (a pose
    appeared from far away in one tick); here every part moves a little each tick. It stands in for the carla.Actor of
    the animal for the scenario's behaviours, the HazardMonitor and the expert: the whole animal's box (the static prop's),
    the body's id, location and transform. The HazardMonitor calls anim_tick(t) every tick."""
    HIDE_M = 400.0

    def __init__(self, body, parts, spec, transform):
        self._body, self._parts, self._spec = body, parts, spec   # parts: [(carla actor, part record)]
        self._tf = carla.Transform(transform.location, transform.rotation)
        self._stride = max(0.1, float(spec.get('stride_m', 1.0)))
        self._amp_max = float(spec.get('amplitude_deg', 26.0))
        self._lift = float(spec.get('lift_m', 0.04))
        self._dist, self._dist_seen, self._moved_t, self._amp = 0.0, 0.0, None, 0.0
        self._riders = []   # callables(transform): what rides on it (a scooter's rider), placed with it
        e, c = spec['extent'], spec['center']
        # Blender's +Y (left) is CARLA's -Y: the FBX import flips it
        self._bb = carla.BoundingBox(carla.Location(c[0], -c[1], c[2]), carla.Vector3D(e[0], e[1], e[2]))
        self._place()

    @property
    def id(self):
        return self._body.id

    @property
    def type_id(self):
        return self._body.type_id

    @property
    def bounding_box(self):
        return self._bb

    @property
    def attributes(self):
        return self._body.attributes

    @property
    def is_alive(self):
        return self._body.is_alive

    @property
    def actors(self):
        return [self._body] + [x for x, _ in self._parts]

    def get_transform(self):
        return carla.Transform(carla.Location(self._tf.location.x, self._tf.location.y, self._tf.location.z),
                               carla.Rotation(self._tf.rotation.pitch, self._tf.rotation.yaw, self._tf.rotation.roll))

    def get_location(self):
        return carla.Location(self._tf.location.x, self._tf.location.y, self._tf.location.z)

    def get_velocity(self):
        return carla.Vector3D(0.0, 0.0, 0.0)

    def set_simulate_physics(self, on):
        for x in self.actors:
            x.set_simulate_physics(bool(on))

    def set_transform(self, tf):
        self._dist += math.hypot(tf.location.x - self._tf.location.x, tf.location.y - self._tf.location.y)
        self._tf = carla.Transform(tf.location, tf.rotation)
        self._place()

    def destroy(self):
        for x in self.actors:
            if x.is_alive:
                x.destroy()

    def carry(self, place):
        """place(transform) puts a rider for the prop at `transform`; called whenever the prop moves, in the same call
        (a rider placed by its own behaviour read the prop's previous position: 25 cm behind a scooter at 5 m/s)."""
        self._riders.append(place)
        place(self.get_transform())

    def anim_tick(self, t):
        if self._dist - self._dist_seen > 1e-3:
            self._moved_t = t
        self._dist_seen = self._dist
        walking = self._moved_t is not None and t - self._moved_t < 0.3
        target = self._amp_max if walking else 0.0
        self._amp += max(-4.0, min(4.0, target - self._amp))   # eases in and out over a few ticks
        self._place()

    def _place(self):
        tf = self._tf
        self._body.set_transform(tf)
        phase = self._dist / self._stride
        k = self._amp / self._amp_max if self._amp_max else 0.0
        for actor, p in self._parts:
            px, py, pz = p['pivot']
            loc = tf.transform(carla.Location(px, -py, pz))
            if p.get('kind') == 'wheel':   # a wheel turns by the distance over its radius (the top forward)
                th = -math.degrees(self._dist / max(0.01, float(p.get('radius', 0.1)))) % 360.0
            else:
                ph = 2.0 * math.pi * (phase + float(p.get('phase', 0.0)))
                th = self._amp * math.sin(ph)                      # degrees, + = the foot forward
                loc.z += self._lift * k * max(0.0, math.cos(ph))   # the foot lifts as it swings forward
            actor.set_transform(carla.Transform(loc, carla.Rotation(pitch=tf.rotation.pitch + th, yaw=tf.rotation.yaw,
                                                                    roll=tf.rotation.roll)))
        for place in getattr(self, '_riders', []):
            place(tf)


class DoorProxy(object):
    """A parked car whose door opens into the traffic (dooring): it stands in for the car (carla.Actor) for the
    HazardMonitor and the expert, with a box that grows by the door's reach on its side once the door is open (CARLA
    1.0 animates the door of cars with dynamic doors, open_door; their bounding box does not change)."""

    def __init__(self, car, side=-1.0, reach=0.9):
        self._car, self._side, self._reach, self.open = car, float(side), float(reach), False

    def __getattr__(self, name):   # id, type_id, attributes, is_alive, get_transform, get_location, destroy, ...
        return getattr(self._car, name)

    @property
    def bounding_box(self):
        bb = self._car.bounding_box
        if not self.open:
            return bb
        e, c = bb.extent, bb.location
        return carla.BoundingBox(carla.Location(c.x, c.y + self._side * 0.5 * self._reach, c.z),
                                 carla.Vector3D(e.x, e.y + 0.5 * self._reach, e.z))


class DoorOpen(AtomicBehavior):
    """Opens the car's door (its trigger: the ego's time to reach it), holds it open hold_s (the driver getting out),
    then shuts it: the hazard rests while it is open, the door's reach part of its box (DoorProxy), and is a parked car
    again once shut (the expert waited for good behind a door that never closed, dooring-0003, 30 Nov)."""

    def __init__(self, car, proxy, hazard, door, hold_s=5.0, name='DoorOpen'):
        super().__init__(name)
        self._car, self._p, self._h, self._door, self._hold = car, proxy, hazard, door, float(hold_s)
        self._t_open, self._shut = None, False

    def update(self):
        now = GameTime.get_time()
        if self._t_open is None:
            self._car.open_door(self._door)
            self._p.open, self._t_open = True, now
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=now, state='resting')
        elif not self._shut and now - self._t_open >= self._hold:
            self._car.close_door(self._door)
            self._p.open, self._shut = False, True
            self._h['state'] = 'parked'
        return py_trees.common.Status.RUNNING


def lane_waypoint(wp, lane):
    """The waypoint beside `wp` in the named lane, or None. Sides are taken from the ego's direction of travel."""
    if lane == 'ego':
        return wp
    if lane == 'left':
        return wp.get_left_lane()
    if lane == 'right':
        return wp.get_right_lane()
    if lane == 'opposite':
        w = wp
        for _ in range(8):
            w = w.get_left_lane()
            if w is None:
                return None
            if w.lane_id * wp.lane_id < 0 and w.lane_type == carla.LaneType.Driving:
                return w
        return None
    if lane in ('sidewalk_right', 'sidewalk_left'):
        w = wp
        if lane == 'sidewalk_left':   # across the road: through the opposite lanes, whose right side is the far kerb
            o = lane_waypoint(wp, 'opposite')
            w, step = (o, lambda x: x.get_right_lane()) if o is not None else (wp, lambda x: x.get_left_lane())
        else:
            step = lambda x: x.get_right_lane()
        for _ in range(8):
            if w.lane_type == carla.LaneType.Sidewalk:
                return w
            w = step(w)
            if w is None:
                return None
        return None
    raise ValueError('unknown lane {}'.format(lane))


def ground_below(world, loc):
    """z of the first surface below loc + 1 m (down to 3 m under it) that is not a prop, walker, vehicle or tree, or None."""
    try:
        hits = world.cast_ray(loc + carla.Location(z=1.0), loc - carla.Location(z=3.0))
    except RuntimeError:
        return None
    for hp in hits:
        if str(hp.label).split('.')[-1] not in ('Dynamic', 'Pedestrians', 'Rider', 'Vehicles', 'Car', 'Truck', 'Bus',
                                                 'Motorcycle', 'Bicycle', 'Vegetation', 'NONE', 'Any', 'Static', 'Other'):
            return hp.location.z
    return None


class KinematicCross(AtomicBehavior):
    """Moves an actor in a straight line at constant speed, one set_transform per tick (vehicles, props)."""

    def __init__(self, actor, hazard, direction, speed, distance, roll=False, name='KinematicCross', ground=None,
                 pause_at=None, pause_s=0.0, accel=None):
        super().__init__(name)
        self._a, self._h, self._d, self._v, self._len, self._roll = actor, hazard, direction, speed, distance, roll
        self._t0, self._start = None, None
        self._ground = ground   # a carla.World: keep the actor's base on the ground below it (kerb to road)
        # pause_at (m along) and pause_s: it stops there that long (state 'standing'), then goes on: an animal that walks
        # into the lane, stops (startled by the car), then walks on across (Articulated animals)
        self._pause_at, self._pause_s = pause_at, float(pause_s)
        # accel (m/s^2): it pulls away from standstill up to speed and brakes to a stop at the end (an e-scooter from the
        # kerb: it went from 0 to 5 m/s in one tick otherwise); no pause with it
        self._acc = float(accel) if accel else None

    @staticmethod
    def profile(v, acc, length):
        """(t_acc, t_cruise, T): a trapezoid of speed over `length` m, up to v at acc and down again (a triangle when
        too short to reach v)."""
        ta = v / acc
        if length < v * ta:   # it never reaches v: up and down at acc
            ta = math.sqrt(length / acc)
            return ta, 0.0, 2.0 * ta
        tc = (length - v * ta) / v
        return ta, tc, 2.0 * ta + tc

    @staticmethod
    def time_to(s, v, acc, length):
        """Seconds to cover s m of that trapezoid (the trigger times the crossing with it: travel_s)."""
        ta, tc, _ = KinematicCross.profile(v, acc, length)
        vp = acc * ta
        if s <= 0.5 * acc * ta * ta:
            return math.sqrt(2.0 * s / acc)
        if s <= 0.5 * acc * ta * ta + vp * tc:
            return ta + (s - 0.5 * acc * ta * ta) / vp
        rest = max(0.0, length - s)   # on the way down: rest = 0.5 acc (T - t)^2
        return 2.0 * ta + tc - math.sqrt(2.0 * rest / acc)

    def _along(self, t):
        """Metres covered t s after the start, with the pause (or the acceleration profile)."""
        if self._acc:
            ta, tc, T = self.profile(self._v, self._acc, self._len)
            vp = self._acc * ta
            if t <= ta:
                return 0.5 * self._acc * t * t
            if t <= ta + tc:
                return 0.5 * self._acc * ta * ta + vp * (t - ta)
            return self._len - 0.5 * self._acc * max(0.0, T - t) ** 2
        s = self._v * t
        if self._pause_at is not None and s > self._pause_at:
            s = max(self._pause_at, self._v * (t - self._pause_s))
        return min(s, self._len)

    def update(self):
        if self._t0 is None:
            self._t0, self._start = GameTime.get_time(), self._a.get_transform()
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=self._t0, state='moving')
        s = self._along(GameTime.get_time() - self._t0)
        if self._pause_at is not None and s < self._len:
            paused = self._pause_at <= s and self._v * (GameTime.get_time() - self._t0) < self._pause_at + self._v * self._pause_s
            if paused and self._h.get('state') == 'moving':
                self._h['state'] = 'standing'
            elif not paused and self._h.get('state') == 'standing':
                self._h['state'] = 'moving'
        loc = self._start.location + carla.Location(self._d.x * s, self._d.y * s, 0.0)
        rot = self._start.rotation
        e = self._a.bounding_box.extent
        if self._roll and min(e.x, e.y, e.z) > 0.85 * max(e.x, e.y, e.z):
            # a ball (round: its box nearly a cube) rolls: turned about the axis square to its travel by s / r, its centre
            # kept r above the ground point (CARLA props pivot at the base: the pivot set where the turned base lands).
            # Before, a ball toppled 90 deg and spun about itself as a can does (ballchild-0012, 7 Dec)
            r = e.z
            sign = 1.0 if (self._d.x * self._start.get_right_vector().x + self._d.y * self._start.get_right_vector().y) > 0 else -1.0
            rot = carla.Rotation(pitch=rot.pitch, yaw=rot.yaw, roll=rot.roll + sign * math.degrees(s / r))
            self._sphere_r = r
        elif self._roll:   # topples over towards the lane in the first 0.4 m (down to lying height), then slides on its side
            e = self._a.bounding_box.extent        # with a slow spin (a cylinder falling towards the lane lies along its
            tip = min(1.0, s / 0.4)                # travel, so it cannot roll that way: it slides)
            # lying on its side its centre sits one radius up: the pivot moves from (centre - bb.location.z) to there
            # (CARLA props pivot at the base, bb.location.z ~ e.z: the pivot rises by the radius)
            loc.z += tip * (min(e.x, e.y) - (e.z - self._a.bounding_box.location.z))
            sign = 1.0 if (self._d.x * self._start.get_right_vector().x + self._d.y * self._start.get_right_vector().y) > 0 else -1.0
            rot = carla.Rotation(pitch=rot.pitch, yaw=rot.yaw + 25.0 * max(0.0, s - 0.4), roll=rot.roll - sign * 90.0 * tip)
        if self._ground is not None and (not self._roll or getattr(self, '_sphere_r', None)):
            # the first surface below that is not a prop, walker or vehicle (not for a toppling prop: its lift kept)
            gz = ground_below(self._ground, loc)
            if gz is not None:
                if getattr(self, '_sphere_r', None):   # a ball falls off a kerb (it dropped 0.12 m in one tick)
                    now = GameTime.get_time()
                    dt = min(0.2, max(0.0, now - getattr(self, '_tz', now)))
                    self._tz = now
                    zc = getattr(self, '_zc', None)
                    if zc is not None and gz < zc - 0.005:
                        self._vz = getattr(self, '_vz', 0.0) + 9.8 * dt
                        gz = max(gz, zc - self._vz * dt)
                    else:
                        self._vz = 0.0
                    self._zc = gz
                loc.z = gz
        if getattr(self, '_sphere_r', None):   # the pivot (the base of the unturned ball) where the turned base sits
            r = self._sphere_r
            up = carla.Transform(carla.Location(), rot).transform(carla.Location(0.0, 0.0, r))
            loc = carla.Location(loc.x - up.x, loc.y - up.y, loc.z + r - up.z)
        self._a.set_transform(carla.Transform(loc, rot))
        if s >= self._len:
            self._h['state'] = 'resting'
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


def route_left_m(route, start):
    """Metres of route from the point nearest `start` to its end (route = [(carla.Transform, RoadOption)], as the
    leaderboard hands it to scenarios); infinite when the route is unknown."""
    if not route:
        return float('inf')
    locs = [tf.location for tf, _ in route]
    i = min(range(len(locs)), key=lambda k: locs[k].distance(start))
    return sum(locs[k].distance(locs[k + 1]) for k in range(i, len(locs) - 1))


def route_line(route, start, back_m, n):
    """n points 1 m apart along the route (the leaderboard's [(carla.Transform, RoadOption)]) from back_m before the
    point nearest `start`: (location, right vector, 3.5 = a lane width, unused by the monitor). [] when the route does
    not pass within 5 m of `start` or is too short."""
    locs = [tf.location for tf, _ in route]
    i = min(range(len(locs)), key=lambda k: locs[k].distance(start))
    if locs[i].distance(start) > 5.0:
        return []
    cum = [0.0]   # distance along the route
    for k in range(1, len(locs)):
        cum.append(cum[-1] + locs[k - 1].distance(locs[k]))
    out, k = [], 0
    for j in range(n):
        d = cum[i] - back_m + j
        if d < 0.0 or d > cum[-1]:
            continue
        while k < len(cum) - 2 and cum[k + 1] < d:
            k += 1
        seg = max(cum[k + 1] - cum[k], 1e-6)
        a, b = locs[k], locs[k + 1]
        u = (d - cum[k]) / seg
        p = carla.Location(a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u, a.z + (b.z - a.z) * u)
        fx, fy = (b.x - a.x) / seg, (b.y - a.y) / seg
        out.append((p, carla.Vector3D(-fy, fx, 0.0), 3.5))   # CARLA's right of (fx, fy) is (-fy, fx)
    return out if len(out) > n // 2 else []


KERB_STEP_M = 1.5          # a crosser on a road with no Sidewalk lane stands this far beyond its outermost lane
SPAWN_TRIES = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.5), (1.0, 0.0, 0.3), (-1.0, 0.0, 0.3), (0.0, -0.4, 0.3), (0.0, 0.4, 0.3),
               (2.0, 0.0, 0.3), (-2.0, 0.0, 0.3), (0.0, -0.8, 0.5), (3.0, -0.4, 0.5), (-3.0, -0.4, 0.5),
               (4.5, 0.0, 0.5), (-4.5, 0.0, 0.5), (6.0, -0.4, 0.5), (-6.0, -0.4, 0.5)]


def road_edge(wp, side):
    """A point KERB_STEP_M beyond the outermost lane of the road on `side` (sidewalk_right: the ego's right; sidewalk_left:
    the far side, through the opposite lanes), any lane type counted (driving, parking, shoulder, border, biking)."""
    if side == 'sidewalk_left':
        o = lane_waypoint(wp, 'opposite')
        w, step, sign = (o, lambda x: x.get_right_lane(), 1.0) if o is not None else (wp, lambda x: x.get_left_lane(), -1.0)
    else:
        w, step, sign = wp, lambda x: x.get_right_lane(), 1.0
    for _ in range(10):
        n = step(w)
        if n is None or n.lane_type == carla.LaneType.NONE or n.lane_width < 0.1:
            break
        w = n
    r = w.transform.get_right_vector()   # the outermost lane's own right = away from the road on its side
    d = sign * (0.5 * w.lane_width + KERB_STEP_M)
    c = w.transform.location
    return carla.Location(c.x + r.x * d, c.y + r.y * d, c.z)


ANIMAL_PAUSE_S = 6.0   # an animal that walks into the lane stops there this long, then walks on (Articulated)
PLACE_SPEED_MS = 15.0       # crossings with a lead time are placed for an ego cruising at up to 54 km/h ...
ACCEL_ALLOWANCE_M = 30.0    # ... once it has finished accelerating from the route start


def slick_config():
    """config/gates.yaml 'slick': when the ego counts as losing control on a slippery patch."""
    cfg = {'max_lane_offset_m': 1.2, 'max_slip_deg': 8.0, 'max_yaw_rate_dps': 30.0, 'collision_window_s': 6.0,
           'watch_after_m': 40.0, 'expert_grip_fraction': 0.3, 'expert_min_speed_ms': 3.0}
    try:
        import yaml
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config', 'gates.yaml')
        cfg.update((yaml.safe_load(open(p)) or {}).get('slick') or {})
    except Exception:   # noqa: the defaults above are the file's values
        pass
    return cfg


def patch_safe_speed(v_spec, friction, yaws, window_m=30.0, step_m=2.0):
    """The expert's speed on a slippery patch: the spec's safe_speed_ms, or lower where the lane bends sharply. `yaws`:
    the lane's heading every step_m from the patch start to 40 m past it; the sharpest turn over window_m sets the
    curvature k, and the speed keeps v^2 k within expert_grip_fraction x friction x g. The expert held its lane up to
    0.30 of it (batch 2: 18.6 deg over 30 m at friction 0.14 and 6.2 m/s) and slid at 0.50 and more (slick-0038, 31 deg;
    slick-0040, 41 deg; both friction 0.14 at 6.2 m/s, 27 Nov). Returns (speed m/s, turn deg)."""
    n = int(round(window_m / step_m))
    turn = max([abs((yaws[i + n] - yaws[i] + 180.0) % 360.0 - 180.0) for i in range(len(yaws) - n)] or [0.0])
    if turn < 1.0:
        return v_spec, round(turn, 1)
    cfg = slick_config()
    v_curve = math.sqrt(cfg['expert_grip_fraction'] * friction * 9.81 / (math.radians(turn) / window_m))
    return round(max(cfg['expert_min_speed_ms'], min(v_spec, v_curve)), 2), round(turn, 1)


class SurfaceMonitor(AtomicBehavior):
    """Watches the ego over a slippery patch (motion type surface) and from entering it to watch_after_m past it: the
    entry speed, its largest offset from the patch lane's centre (along that lane, followed as the road bends: a car
    that slides off is not re-snapped to the next lane), side-slip (velocity against heading) and yaw rate. Losing
    control (offset, slip, or -- in the scenario's collision callback -- any collision soon after entering) is recorded
    as contact with the hazard, so the gates read it as a hit. No time-to-collision: the patch is driven over."""

    def __init__(self, ego, hazard, cmap, route=None, name='SurfaceMonitor'):
        super().__init__(name)
        self._ego, self._h, self._cfg = ego, hazard, slick_config()
        h = hazard
        # the centre line of the ego's way, every metre from 10 m before the patch to watch_after_m after it: the route
        # when there is one (the map's own successors took the first branch at a fork 21 m past slick-0042's patch, and
        # the expert following its route read as 1.2 m off, 27 Nov), else the patch lane followed as the road bends
        n = int(10.0 + h['patch_len_m'] + self._cfg['watch_after_m'] + 5.0)
        self._line = route_line(route, h['patch_start'], 10.0, n) if route else []
        if not self._line:
            wp = cmap.get_waypoint(h['patch_start'])
            back = wp.previous(10.0)
            cur = back[0] if back else wp
            for _ in range(n):
                self._line.append((cur.transform.location, cur.transform.get_right_vector(), cur.lane_width))
                nxt = cur.next(1.0)
                if not nxt:
                    break
                cur = nxt[0]
        h['cfg'] = self._cfg
        self._hist = []   # (time, speed) of the ego over the last few seconds before it enters the patch

    def _curvature(self, k, half=3):
        """The lane centre line's curvature (1/m) around sample k (1 m apart): heading change over +-half m."""
        i0, i1 = max(0, k - half), min(len(self._line) - 1, k + half)
        if i1 - i0 < 2:
            return 0.0
        a0, a1 = self._line[i0][0], self._line[i0 + 1][0]
        b0, b1 = self._line[i1 - 1][0], self._line[i1][0]
        y0, y1 = math.atan2(a1.y - a0.y, a1.x - a0.x), math.atan2(b1.y - b0.y, b1.x - b0.x)
        dyaw = (y1 - y0 + math.pi) % (2.0 * math.pi) - math.pi
        return abs(dyaw) / max(1.0, float(i1 - i0 - 1))

    def _offset(self, loc):
        k = min(range(len(self._line)), key=lambda i: self._line[i][0].distance(loc))
        c, r, w = self._line[k]
        return (loc.x - c.x) * r.x + (loc.y - c.y) * r.y, k

    def update(self):
        h, ego = self._h, self._ego
        if h.get('onset_frame') is None:   # lies there from the start: its onset is the start (gate 1 needs one)
            h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time())
        tf = CarlaDataProvider.get_transform(ego)
        if tf is None:
            return py_trees.common.Status.RUNNING
        loc, f = tf.location, h['fwd']
        st = h['patch_start']
        along = (loc.x - st.x) * f.x + (loc.y - st.y) * f.y   # the ego's centre past the patch's near edge
        ext = ego.bounding_box.extent
        if os.environ.get('CORNER_TRACE') and -60.0 < along < 80.0 and GameTime.get_frame() % 5 == 0:
            print('[SurfaceMonitor] frame {} along {:.1f} offset {:.2f} entered {}'.format(
                GameTime.get_frame(), along, self._offset(loc)[0], h.get('entered')), flush=True)
        if not h.get('entered'):
            # its speed over the last seconds: was it cruising steadily into the patch, or still speeding up? (the first
            # batch had the patch 100 m from a standing start: the blind run was still accelerating, 16-21 m/s on 22-25
            # m/s roads, 27 Nov)
            vv = ego.get_velocity()
            t = GameTime.get_time()
            self._hist.append((t, math.hypot(vv.x, vv.y)))
            while self._hist and self._hist[0][0] < t - 4.0:
                self._hist.pop(0)
        if not h.get('entered') and along >= -ext.x:
            off0, _ = self._offset(loc)
            if abs(off0) <= h['patch_wid_m'] / 2.0 + ext.y:
                v = ego.get_velocity()
                t = GameTime.get_time()
                before = [x for x in self._hist if x[0] <= t - 3.0]
                v3 = before[-1][1] if before else (self._hist[0][1] if self._hist else 0.0)
                dt3 = (t - before[-1][0]) if before else max(t - self._hist[0][0], 1e-3) if self._hist else 1.0
                ve = math.hypot(v.x, v.y)
                h.update(entered=True, entered_frame=GameTime.get_frame(), entry_speed_ms=round(ve, 2),
                         speed_3s_before_ms=round(v3, 2), accel_3s_before_ms2=round((ve - v3) / max(dt3, 1e-3), 2))
                write_hazard_log(h)
        if h.get('entered') and along <= h['patch_len_m'] + self._cfg['watch_after_m']:
            off, k = self._offset(loc)
            v = ego.get_velocity()
            spd = math.hypot(v.x, v.y)
            fw = tf.get_forward_vector()
            slip = abs(math.degrees(math.atan2(fw.x * v.y - fw.y * v.x, fw.x * v.x + fw.y * v.y))) if spd > 3.0 else 0.0
            yr = abs(ego.get_angular_velocity().z)
            if h.get('vs_curve'):   # minus what the lane's curvature asks of a car following it
                kap = self._curvature(k)
                yr = max(0.0, yr - math.degrees(spd * kap))
                slip = max(0.0, slip - math.degrees(math.atan(ext.x * 0.55 * kap)))   # (kinematic side-slip at the centre)
            h['max_lane_offset_m'] = round(max(h.get('max_lane_offset_m', 0.0), abs(off)), 2)
            h['max_slip_deg'] = round(max(h.get('max_slip_deg', 0.0), slip), 1)
            h['max_yaw_rate_dps'] = round(max(h.get('max_yaw_rate_dps', 0.0), yr), 1)
            lost = ('lane_offset' if abs(off) > self._cfg['max_lane_offset_m'] else
                    'slip' if slip > self._cfg['max_slip_deg'] else
                    'yaw_rate' if yr > self._cfg['max_yaw_rate_dps'] else None)
            if lost and not h.get('contact'):
                h.update(contact=True, contact_frame=GameTime.get_frame(), contact_kind='lost_control',
                         lost_control={'reason': lost, 'lane_offset_m': round(off, 2), 'slip_deg': round(slip, 1),
                                       'yaw_rate_dps': round(yr, 1),
                                       'speed_ms': round(spd, 2), 'metres_past_patch_start': round(along, 1)})
                write_hazard_log(h)
        self._ticks = getattr(self, '_ticks', 0) + 1
        if self._ticks % 20 == 0:
            write_hazard_log(h)
        if along > h['patch_len_m'] + self._cfg['watch_after_m'] + 5.0:
            h['ego_passed'] = True
            write_hazard_log(h)
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        write_hazard_log(self._h)
        super().terminate(new_status)


class CargoRide(AtomicBehavior):
    """Keeps a load on its carrier (physics off), at a fixed offset in the carrier's frame, until the release."""

    def __init__(self, cargo, carrier, offset, rot=(0.0, 0.0, 0.0), name='CargoRide', follow_next_tick=False):
        super().__init__(name)
        self._c, self._v, self._o, self._r = cargo, carrier, offset, rot   # rot: (pitch, yaw, roll) on top of the carrier's
        self._dt = (carrier.get_world().get_settings().fixed_delta_seconds or 0.0) if follow_next_tick else 0.0

    @staticmethod
    def pose(tf, o, rot):
        """The load's transform on a carrier at tf."""
        f, r, u = tf.get_forward_vector(), tf.get_right_vector(), tf.get_up_vector()
        loc = tf.location + carla.Location(x=f.x * o[0] + r.x * o[1] + u.x * o[2], y=f.y * o[0] + r.y * o[1] + u.y * o[2],
                                           z=f.z * o[0] + r.z * o[1] + u.z * o[2])
        r = tf.rotation
        return carla.Transform(loc, carla.Rotation(pitch=r.pitch + rot[0], yaw=r.yaw + rot[1], roll=r.roll + rot[2]))

    def update(self):
        carrier_pose = carrier_next_pose(self._v, self._dt) if self._dt else self._v.get_transform()
        self._c.set_transform(self.pose(carrier_pose, self._o, self._r))
        return py_trees.common.Status.RUNNING


class PacedCarrier(AtomicBehavior):
    """A carrier (its DriveLane) that paces the ego until its load drops: it eases its speed (accel m/s2 either way, up to
    the spec's carrier speed, half of it at least: no crawl in traffic) to keep gap_s seconds ahead of the ego at the ego's own speed, so a slow ego gets the same
    drop as a fast one (the speed gate, 4 Dec: at 0.6x the carrier pulled away from the ego and nothing fell);
    after the drop it keeps its speed."""

    def __init__(self, drive, ego, gap_s, h, accel=1.5, floor=None, name='PacedCarrier'):
        super().__init__(name)
        self._d, self._ego, self._gs, self._h, self._acc = drive, ego, float(gap_s), h, float(accel)
        self._floor = None if floor is None else float(floor)
        self._vmax, self._t = float(drive._s), None

    def update(self):
        t = GameTime.get_time()
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        if self._h.get('onset_frame') is None:
            e, a = self._ego.get_transform(), self._d._a.get_transform()
            f = e.get_forward_vector()
            gap = (a.location.x - e.location.x) * f.x + (a.location.y - e.location.y) * f.y
            gap -= self._ego.bounding_box.extent.x + self._d._a.bounding_box.extent.x
            ve = self._ego.get_velocity().length()
            # never slower than half its speed while the ego gets going, then 0.6 of the ego's (a 0.6x ego closes in)
            floor = 0.5 * self._vmax if ve < 3.0 else max(3.0, min(0.5 * self._vmax, 0.6 * ve))
            if self._floor is not None:   # motion pace_floor: a fixed share of its speed (rack-0006's kayak, dropped
                floor = self._floor * self._vmax   # slower, came to rest where a 0.6x expert never got by)
            want = max(floor, min(self._vmax, ve - 0.4 * (gap - self._gs * max(ve, 3.0))))   # too far ahead: slower
            v = self._d._v
            v = min(want, v + self._acc * dt) if want > v else max(want, v - self._acc * dt)
            self._d._v = self._d._s = v
        else:   # dropped: it drives on, faster than the ego (a 1.3x expert ran into the slowed van: load-0005, 4 Dec)
            ve = self._ego.get_velocity().length()
            self._d._s = max(self._vmax, ve + 2.0)
        return self._d.update()


class WaitForHeadway(AtomicBehavior):
    """SUCCESS once the ego is gap_s seconds behind a moving actor at its own speed (bumper to bumper over the ego's
    speed, min_gap_m at least), or once it has followed within 2 gap_s for settle_s (an ego that keeps a longer gap
    still gets the drop): the same timing for a slow or a fast ego."""

    def __init__(self, ego, actor, gap_s, min_gap_m=8.0, settle_s=4.0, name='WaitForHeadway'):
        super().__init__(name)
        self._ego, self._a, self._s, self._min, self._settle = ego, actor, float(gap_s), float(min_gap_m), float(settle_s)
        self._near = None

    def update(self):
        e, a = self._ego.get_transform(), self._a.get_transform()
        f = e.get_forward_vector()
        d = (a.location.x - e.location.x) * f.x + (a.location.y - e.location.y) * f.y
        d -= self._ego.bounding_box.extent.x + self._a.bounding_box.extent.x
        v = max(0.5, self._ego.get_velocity().length())
        if d <= max(self._min, self._s * v):
            return py_trees.common.Status.SUCCESS
        t = GameTime.get_time()
        if d <= 2.0 * self._s * v:
            self._near = t if self._near is None else self._near
            if t - self._near >= self._settle:
                return py_trees.common.Status.SUCCESS
        else:
            self._near = None
        return py_trees.common.Status.RUNNING


class WaitForGap(AtomicBehavior):
    """SUCCESS once the ego is within `gap` m of a moving actor (bumper to bumper, along the ego's heading)."""

    def __init__(self, ego, actor, gap, name='WaitForGap'):
        super().__init__(name)
        self._ego, self._a, self._gap = ego, actor, gap

    def update(self):
        e, a = self._ego.get_transform(), self._a.get_transform()
        f = e.get_forward_vector()
        d = (a.location.x - e.location.x) * f.x + (a.location.y - e.location.y) * f.y
        d -= self._ego.bounding_box.extent.x + self._a.bounding_box.extent.x
        return py_trees.common.Status.SUCCESS if d <= self._gap else py_trees.common.Status.RUNNING


class WaitForGapAtSpeed(AtomicBehavior):
    """SUCCESS once the ego is within `base` m of a moving actor plus its own stopping distance at its current speed
    (reaction s + v^2 / 2 decel), bumper to bumper along the ego's heading; records the gap and speed at the trigger.
    The overtake: on a Town12 road the ego came at 20 m/s, stopping took 30 m against a 27 m margin, and the overtaker
    cutting back in clipped the stopped expert (overtake-0004, 27 Nov)."""

    def __init__(self, ego, actor, base, hazard, reaction=0.5, decel=4.0, name='WaitForGapAtSpeed'):
        super().__init__(name)
        self._ego, self._a, self._base, self._h, self._react, self._dec = ego, actor, base, hazard, reaction, decel

    def update(self):
        e, a = self._ego.get_transform(), self._a.get_transform()
        f = e.get_forward_vector()
        d = (a.location.x - e.location.x) * f.x + (a.location.y - e.location.y) * f.y
        d -= self._ego.bounding_box.extent.x + self._a.bounding_box.extent.x
        v = self._ego.get_velocity().length()
        need = self._base + v * self._react + v * v / (2.0 * self._dec)
        if d <= need:
            self._h.setdefault('source_info', {}).update(trigger_gap_m=round(d, 1), trigger_ego_speed_ms=round(v, 2))
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


class PhysicsRelease(AtomicBehavior):
    """Lets a load go: physics on, the carrier's velocity minus `kick` m/s backwards plus a tumble, then follows it until
    it rests (the hazard's predicted rest is its current place meanwhile, which the expert reads)."""

    def __init__(self, cargo, carrier, hazard, kick, name='PhysicsRelease', side=0.0):
        super().__init__(name)
        self._c, self._v, self._h, self._k = cargo, carrier, hazard, kick
        self._side = side   # m/s to the carrier's right (negative: left), so the load lands off the lane centre
        self._t0, self._still = None, 0

    def update(self):
        if self._t0 is None:
            self._t0 = GameTime.get_time()
            v, f = self._v.get_velocity(), self._v.get_transform().get_forward_vector()
            self._c.set_simulate_physics(True)
            r = self._v.get_transform().get_right_vector()
            self._c.set_target_velocity(carla.Vector3D(v.x - f.x * self._k + r.x * self._side,
                                                       v.y - f.y * self._k + r.y * self._side, 0.8))
            self._c.set_target_angular_velocity(carla.Vector3D(40.0, 25.0, 0.0))
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time(), state='falling')
            write_hazard_log(self._h)
        self._h['rest'] = self._c.get_location()
        if self._h.get('landing_frame') is None and self._c.get_location().z < self._h['impact'].z + 1.0:
            self._h['landing_frame'] = GameTime.get_frame()
        self._still = self._still + 1 if self._c.get_velocity().length() < 0.3 else 0
        if self._still >= 20 or GameTime.get_time() - self._t0 > 15.0:
            self._h['state'] = 'resting'
            write_hazard_log(self._h)
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


class MarkOnset(AtomicBehavior):
    """Marks a hazard as started (onset frame and time, a state) for motions driven by stock atomics (WaypointFollower),
    which know nothing of hazard records: without it the monitor never measures and the gates see no onset."""

    def __init__(self, hazard, state='moving', name='MarkOnset'):
        super().__init__(name)
        self._h, self._s = hazard, state

    def update(self):
        self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time(), state=self._s)
        write_hazard_log(self._h)
        return py_trees.common.Status.SUCCESS


class SignalAction(AtomicBehavior):
    """Sets every traffic light of a junction to one state and holds it there (Phase 0 test 8: Off reads Off for the
    whole group and the lamps go dark), and records the onset in the scenario's signal record. Held by setting it again
    whenever the group's cycle moves it on, not by freeze(): that stops EVERY light in the town ("Stops all the traffic
    lights in the scene"), and background traffic queued at another junction's red waited for good, the ego behind it."""

    STATES = {'off': carla.TrafficLightState.Off, 'red': carla.TrafficLightState.Red,
              'yellow': carla.TrafficLightState.Yellow, 'green': carla.TrafficLightState.Green}

    def __init__(self, lights, state, record, name='SignalAction', ego_light=None, others=None, phases=None):
        """`state` for every light, or with `ego_light` given: `state` for that one and `others` for the rest (an
        officer at a junction: the ego's light red with all others red, or green for the ego only). `phases`:
        [{state, others, hold_s}] played from the onset, the last held (a box junction: the ego's light green while
        the queue past it stands, then the cross street's turn)."""
        super().__init__(name)
        self._lights, self._state, self._r = lights, state, record
        self._ego_light, self._others = ego_light, others or state
        self._phases, self._t0 = phases, None
        self._ego_ids = {ego_light.id} if ego_light is not None else set()

    def set_ego_axis(self, lights):
        """The lights of the ego's road, both directions, get the ego's state (with phases: the opposite approach's light
        stands on the ego's exit at some junctions, and red under it while the ego's was green it read as a red light
        run, keepclear-0004, 28 Nov)."""
        self._ego_ids |= {tl.id for tl in lights}

    def update(self):
        if self._phases:
            t = GameTime.get_time()
            self._t0 = t if self._t0 is None else self._t0
            el, acc, ph = t - self._t0, 0.0, self._phases[-1]
            for p in self._phases:
                if el < acc + float(p.get('hold_s', 1e9)):
                    ph = p
                    break
                acc += float(p.get('hold_s', 1e9))
            self._state, self._others = ph.get('state', 'green'), ph.get('others', ph.get('state', 'green'))
            self._r['ego_light_state'] = self._state
        if not getattr(self, '_timed', False):
            # the group's controller left alone switched a light set green to red for a tick between our updates: every phase made very long, so the
            # state we set holds
            for tl in self._lights:
                try:
                    tl.set_green_time(9999.0)
                    tl.set_red_time(9999.0)
                    tl.set_yellow_time(9999.0)
                except RuntimeError:
                    pass
            self._timed = True
        for tl in self._lights:
            want = self._state if self._ego_light is None or tl.id in self._ego_ids else self._others
            st = self.STATES[want]
            if tl.state != st:
                tl.set_state(st)
        if self._r is not None and self._r.get('onset_frame') is None:   # (None: a hold before the trigger, unrecorded)
            self._r.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time(), state=self._state)
            write_hazard_log(self._r)
        return py_trees.common.Status.RUNNING


# Hand signals: scenarios/gestures.py (key poses measured on the skeleton, eased in, GO side-on with a sweeping arm, a
# paddle held in the hand; gates/gesture_lab.py). The skeleton only moves while a camera renders the walker; the
# instruction the scenario publishes does not depend on it.
GESTURE_INSTRUCTION = gestures.INSTRUCTION


class WalkerGesture(AtomicBehavior):
    """Plays a walker's hand-signal sequence [{pose: stop|stop_up|hold|wave_on|flag|rest, hold_s|duration_s}]
    (gestures.Signaller: side +1 when he stands right of the ego's lane, go_yaw the way he faces to wave it on) and
    publishes what it tells the ego in the hazard ('instruction': stop / go / None, and the windows in 'signals').
    Succeeds at the end."""

    def __init__(self, walker, hazard, sequence, name='WalkerGesture', side=1, go_yaw=None):
        super().__init__(name)
        self._w, self._h, self._seq = walker, hazard, sequence
        self._t0 = None
        self.sig = gestures.Signaller(walker, sequence, side=side, go_yaw=go_yaw)

    def update(self):
        t = GameTime.get_time()
        if self._t0 is None:
            self._t0 = t
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='directing')
        pose = self.sig.update(t - self._t0)
        if pose is None:
            self._set_instruction(None, t)
            self._h['state'] = 'resting'
            return py_trees.common.Status.SUCCESS
        instr = GESTURE_INSTRUCTION.get(pose)
        if instr == 'go' and self.sig.step_at(t - self._t0)[2] < gestures.GO_SHOW_S:
            instr = 'stop'   # (still turning to wave: gestures.GO_SHOW_S)
        self._set_instruction(instr, t)
        return py_trees.common.Status.RUNNING

    def _set_instruction(self, instr, t):
        if instr == self._h.get('instruction'):
            return
        sig = self._h.setdefault('signals', [])
        if sig and sig[-1][2] is None:
            sig[-1][2] = round(t, 2)
        if instr is not None:
            sig.append([instr, round(t, 2), None])
        self._h['instruction'] = instr


class SignalPropCycle(AtomicBehavior):
    """A temporary traffic light made of two props, red-lit and green-lit, one shown at a time (the other 50 m under the
    road): plays [{state: red|green, hold_s|duration_s}] from its trigger and stays on the last state. It is red from the
    start; it publishes 'stop' while red and 'go' while green in the hazard, as WalkerGesture does, so the expert and the
    DirectingOracle treat it as someone directing traffic (category 6: a temporary light at one-lane roadworks)."""

    def __init__(self, red, green, hazard, sequence, shown, towards=None, name='SignalPropCycle'):
        super().__init__(name)
        self._r, self._g, self._h, self._seq, self._tf = red, green, hazard, sequence, shown
        self._towards = towards
        self._t0, self._state = None, 'red'

    def _show(self, state):
        if state == self._state:
            return
        up, down = (self._g, self._r) if state == 'green' else (self._r, self._g)
        w = self._towards
        if w is None:
            up.set_transform(self._tf)
            down.set_transform(carla.Transform(self._tf.location + carla.Location(z=-50.0), self._tf.rotation))
        else:   # the lit one 2 cm towards the ego, the other 4 cm behind: nothing leaves its spot
            up.set_transform(carla.Transform(self._tf.location + w * 0.02, self._tf.rotation))
            down.set_transform(carla.Transform(self._tf.location - w * 0.04, self._tf.rotation))
        self._state = state

    def update(self):
        t = GameTime.get_time()
        if self._t0 is None:
            self._t0 = t
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='directing')
        el, acc, cur = t - self._t0, 0.0, None
        for step in self._seq:
            dur = float(step.get('hold_s', step.get('duration_s', 10.0)))
            if el < acc + dur:
                cur = step.get('state', 'red')
                break
            acc += dur
        if cur is None:
            cur = self._seq[-1].get('state', 'green') if self._seq else 'green'
        self._show(cur)
        WalkerGesture._set_instruction(self, 'stop' if cur == 'red' else 'go', t)
        if cur == 'green' and self._h.get('state') != 'resting':
            self._h['state'] = 'resting'   # its last change is made: the DirectingOracle may finish once passed
        return py_trees.common.Status.RUNNING


class PaddleFollow(AtomicBehavior):
    """A flagger's paddle: STOP towards the ego while the walker's signal is stop, turned to SLOW when it waves the ego
    on (two props, one shown at a time, the other 50 m under the road, as SignalPropCycle)."""

    def __init__(self, hazard, stop_prop, go_prop, tf_stop, tf_go, name='PaddleFollow'):
        super().__init__(name)
        self._h, self._s, self._g, self._ts, self._tg, self._shown = hazard, stop_prop, go_prop, tf_stop, tf_go, 'stop'

    def update(self):
        want = 'go' if self._h.get('instruction') == 'go' else 'stop'
        if want != self._shown:
            up, tf, down, tf_down = (self._g, self._tg, self._s, self._ts) if want == 'go' else (self._s, self._ts, self._g, self._tg)
            up.set_transform(tf)
            down.set_transform(carla.Transform(tf_down.location + carla.Location(z=-50.0), tf_down.rotation))
            self._shown = want
        return py_trees.common.Status.RUNNING


class PaddleHeld(AtomicBehavior):
    """A flagger's paddle held upright in the walker's right hand (gestures.Signaller.carry), from the start: STOP towards
    the ego, turned to SLOW while the walker's signal is go. Never ends."""

    def __init__(self, hazard, sig, name='PaddleHeld'):
        super().__init__(name)
        self._h, self._sig = hazard, sig

    def update(self):
        self._sig.hold()   # (before his sequence starts: the paddle up, at rest)
        self._sig.carry(self._h.get('instruction'), GameTime.get_time())
        return py_trees.common.Status.RUNNING


def quiet_background():
    """Spec traffic.alone, at the scenario's setup (the route builds it at its start, within 500 m of its trigger): the
    route's Background Activity told to spawn no car at all (none ahead or behind, no oncoming or junction sources), and
    any car it already has destroyed through its own bookkeeping, before the first frame is recorded. Its
    ChangeRoadBehavior & co. only apply after its first tick, which spawns two cars ahead and two behind per lane and the
    oncoming flow: they passed or vanished in cortege-0001's clip."""
    import gc
    for ba in [o for o in gc.get_objects() if type(o).__name__ == 'BackgroundBehavior']:
        ba._road_front_vehicles = ba._road_back_vehicles = 0
        ba._active_road_sources = ba._active_opposite_sources = False
        ba._junction_sources_max_actors = 0
        for src in list(getattr(ba, '_opposite_sources', [])):
            src.active = False
        for actor in list(getattr(ba, '_all_actors', [])):
            try:
                ba._destroy_actor(actor)
            except Exception:   # (its own bookkeeping; never fatal to the scenario)
                pass


class ClearBackground(AtomicBehavior):
    """Spec traffic.alone: the background cars there from the start (the Background Activity spawns them before any
    parameter a scenario sets applies; it spawns no more once its sources are off) taken away where no camera sees them
    go: those behind the ego within behind_s of the trigger (the chase camera looks ahead, the close-up of the hazard is
    not there yet), and any once far_m from the ego (driven off ahead, or still far). Left to drive off, a taxi and
    oncoming cars crossed cortege-0001's junction; destroyed all
    at once past the trigger, three cars ahead vanished in the clip (it starts 2.3 s before the first onset). Past the
    trigger the ego's route index is past 0, so the Background Activity drops destroyed cars from its lists
    (_check_background_actors). Never ends."""

    def __init__(self, ego, behind_s=1.5, far_m=110.0, every_s=0.25, name='ClearBackground'):
        super().__init__(name)
        self._ego, self._behind, self._far, self._every = ego, behind_s, far_m, every_s
        self._t0 = self._last = None

    def update(self):
        t = GameTime.get_time()
        if self._t0 is None:
            self._t0 = t
        if self._last is not None and t - self._last < self._every:
            return py_trees.common.Status.RUNNING
        self._last = t
        etf = CarlaDataProvider.get_transform(self._ego)
        if etf is None:
            return py_trees.common.Status.RUNNING
        f, el = etf.get_forward_vector(), etf.location
        for v in CarlaDataProvider.get_world().get_actors().filter('vehicle.*'):
            if v.attributes.get('role_name') != 'background':
                continue
            vl = v.get_location()
            along = (vl.x - el.x) * f.x + (vl.y - el.y) * f.y
            if vl.distance(el) > self._far or (t - self._t0 < self._behind and along < -6.0):
                try:
                    v.destroy()
                except RuntimeError:
                    pass
        return py_trees.common.Status.RUNNING


class HoldBackTraffic(AtomicBehavior):
    """Holds the background traffic behind the ego (spec traffic.behind: false): every every_s, a background car going the
    ego's way within behind_m behind it is stopped for good (autopilot off, brakes on, as Bench2Drive's background
    manager stops cars in ending lanes). Its own StopBackVehicles did not reach them, and it speeds the cars behind up to
    twice their speed to catch up with the ego: one followed the ego, crawling over an oil patch at 3 m/s, onto the
    patch and slid into it (slickstop-0004, 29 Nov). Never ends."""

    def __init__(self, ego, every_s=0.5, behind_m=120.0, name='HoldBackTraffic'):
        super().__init__(name)
        self._ego, self._every, self._behind = ego, every_s, behind_m
        self._last, self._held = None, set()

    def update(self):
        t = GameTime.get_time()
        if self._last is not None and t - self._last < self._every:
            return py_trees.common.Status.RUNNING
        self._last = t
        etf = CarlaDataProvider.get_transform(self._ego)
        if etf is None:
            return py_trees.common.Status.RUNNING
        f, el = etf.get_forward_vector(), etf.location
        for v in CarlaDataProvider.get_world().get_actors().filter('vehicle.*'):
            if v.id == self._ego.id or v.id in self._held or v.attributes.get('role_name') != 'background':
                continue
            vt = v.get_transform()
            dx, dy = vt.location.x - el.x, vt.location.y - el.y
            along, lateral = dx * f.x + dy * f.y, abs(-dx * f.y + dy * f.x)
            vf = vt.get_forward_vector()
            if -self._behind <= along <= -3.0 and lateral < 6.0 and vf.x * f.x + vf.y * f.y > 0.5:
                try:
                    v.set_autopilot(False, CarlaDataProvider.get_traffic_manager_port())
                    v.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
                    v.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
                    self._held.add(v.id)
                    if os.environ.get('CORNER_TRACE'):
                        print('[hold back] {} id {} stopped {:.1f} m behind the ego'.format(v.type_id, v.id, -along), flush=True)
                except RuntimeError:
                    pass
        return py_trees.common.Status.RUNNING


class TrafficGuard(AtomicBehavior):
    """Background cars stop short of the scenario's obstacles. CARLA's Traffic Manager sees vehicles only (and CARLA 1.0's
    walkers poorly): it drove its cars through crossing herds, a horse, a wheelchair user, a pedestrian on a zebra, under a
    crane's load and into a landing plane (audit 3 Dec: herd-0003/05/06/08/09, animal-0206, wheelchair-0001, zebra-0008,
    crane-0012/13, planeland-0017/18). Every every_s: for each background car near an obstacle, its lane ahead (every
    branch, as far as it needs to stop plus a margin) is tested against each obstacle's box in plan view, where it is and
    where its recent motion takes it within 2 s; a car whose path meets one comes off autopilot and brakes to stop short
    (as HoldBackTraffic holds cars); it gets its autopilot back once its path has been clear for release_s. An obstacle
    counts while its lowest point is within 3 m of the car's road (an object waiting on a bridge to fall, a plane still
    in the air do not), any height with `overhead` (a crane's load). Vehicles never count (the Traffic Manager sees them).
    Never ends."""

    def __init__(self, ego, obstacles, every_s=0.2, release_s=1.0, margin_m=1.0, name='TrafficGuard'):
        """obstacles: [(actor or proxy with get_transform/bounding_box, overhead)]."""
        super().__init__(name)
        self._ego, self._obs, self._every, self._release, self._margin = ego, obstacles, every_s, release_s, margin_m
        self._last, self._prev, self._held = None, {}, {}   # held: car id -> (car, time last in conflict)
        self._still, self._grace = {}, {}   # car id -> since when it stands held; until when it is changing lanes
        self._map = CarlaDataProvider.get_map()

    STILL_S = 6.0

    def _free_side(self, v, box):
        """'left' / 'right': a driving lane the same way beside the car, on the side away from the obstacle (else the
        other one), or None."""
        try:
            wp = self._map.get_waypoint(v.get_location())
            tf = v.get_transform()
        except RuntimeError:
            return None
        if wp is None:
            return None
        rv = tf.get_right_vector()
        away = 'left' if (box[0] - tf.location.x) * rv.x + (box[1] - tf.location.y) * rv.y > 0 else 'right'
        ok = {}
        for name, w in (('left', wp.get_left_lane()), ('right', wp.get_right_lane())):
            ok[name] = w is not None and w.lane_type == carla.LaneType.Driving and w.lane_id * wp.lane_id > 0
        if ok[away]:
            return away
        other = 'right' if away == 'left' else 'left'
        return other if ok[other] else None

    @staticmethod
    def _box(o):
        """(centre location, yaw rad, extent x, extent y, lowest z) of an obstacle's box, or None once it is gone."""
        try:
            tf, bb = o.get_transform(), o.bounding_box
        except RuntimeError:
            return None
        if tf is None or bb is None:
            return None
        yaw = math.radians(tf.rotation.yaw)
        c, s = math.cos(yaw), math.sin(yaw)
        cx = tf.location.x + c * bb.location.x - s * bb.location.y
        cy = tf.location.y + s * bb.location.x + c * bb.location.y
        return cx, cy, yaw, bb.extent.x, bb.extent.y, tf.location.z + bb.location.z - bb.extent.z

    @staticmethod
    def _dist(px, py, box, shift=(0.0, 0.0)):
        cx, cy, yaw, ex, ey, _ = box
        dx, dy = px - cx - shift[0], py - cy - shift[1]
        c, s = math.cos(yaw), math.sin(yaw)
        lx, ly = abs(c * dx + s * dy), abs(-s * dx + c * dy)
        return math.hypot(max(lx - ex, 0.0), max(ly - ey, 0.0))

    def _path(self, v, length):
        """Points along the car's lane from its front, every 2 m up to length (every branch), with their distance."""
        tf = v.get_transform()
        wp = self._map.get_waypoint(tf.location)
        if wp is None:
            return []
        f = tf.get_forward_vector()
        front = v.bounding_box.extent.x
        pts = [(tf.location.x + f.x * front, tf.location.y + f.y * front, 0.0)]
        frontier, d = [wp], 0.0
        while d < length + front and frontier:
            d += 2.0
            nxt = []
            for w in frontier:
                nxt += w.next(2.0)
            frontier = nxt[:4]
            pts += [(w.transform.location.x, w.transform.location.y, max(0.0, d - front)) for w in frontier if d > front]
        return pts

    def update(self):
        t = GameTime.get_time()
        if self._last is not None and t - self._last < self._every:
            return py_trees.common.Status.RUNNING
        dt = t - self._last if self._last is not None else None
        self._last = t
        boxes = []
        for o, overhead in self._obs:
            b = self._box(o)
            if b is None:
                continue
            key = id(o)
            p = self._prev.get(key)
            vel = ((b[0] - p[0]) / dt, (b[1] - p[1]) / dt) if p is not None and dt else (0.0, 0.0)
            if math.hypot(*vel) > 40.0:   # a teleport (an actor brought out of hiding), not motion
                vel = (0.0, 0.0)
            self._prev[key] = b
            boxes.append((b, vel, overhead))
        if not boxes:
            return py_trees.common.Status.RUNNING
        port = CarlaDataProvider.get_traffic_manager_port()
        cars = list(CarlaDataProvider.get_world().get_actors().filter('vehicle.*'))
        spots = []   # every vehicle (the ego too): a held car is off autopilot and no longer follows the one ahead of it
        for x in cars:
            try:
                xl = x.get_location()
                spots.append((x.id, xl.x, xl.y, x.bounding_box.extent.x, x.bounding_box.extent.y))
            except RuntimeError:
                pass
        for v in cars:
            if v.id == self._ego.id or v.attributes.get('role_name') != 'background':
                continue
            try:
                vt = v.get_transform()
                vv = v.get_velocity()
            except RuntimeError:
                continue
            speed = math.hypot(vv.x, vv.y)
            length = min(60.0, max(12.0, speed * speed / 6.0 + 8.0))
            near = [(b, vel, oh) for b, vel, oh in boxes
                    if math.hypot(b[0] - vt.location.x, b[1] - vt.location.y) < length + 15.0 + max(b[3], b[4])
                    and (oh or b[5] < vt.location.z + 3.0) and b[5] > vt.location.z - 10.0]   # (not parked out of sight below)
            conflict = None
            held = self._held.get(v.id)
            pts = self._path(v, length) if near or held is not None else []
            if near:
                clear = v.bounding_box.extent.y + self._margin
                vf = vt.get_forward_vector()
                # an obstacle moving away along the car's way (a load still on its carrier, a rider ahead) is followed as
                # the Traffic Manager follows the vehicle carrying it, not stopped for on an open road
                near = [(b, vel, oh) for b, vel, oh in near if vel[0] * vf.x + vel[1] * vf.y < 2.0]
                for px, py, s in pts:
                    for b, vel, _ in near:
                        # a moving obstacle: where it will be within 4 s, with 0.5 m more room (a horse walking into the
                        # next lane at 1.4 m/s was seen 0-6 m short by cars at 10 m/s with 2 s: animal-0206), a small
                        # moving one (an animal, a person: half length < 1.6 m) 1 m more: drivers in the next lane give a
                        # horse walking towards their lane room (caught 4-6 m short at 10 m/s: animal-0206); a person
                        # standing on the pavement holds nobody
                        mv = math.hypot(*vel) > 0.2
                        room = clear + ((0.5 + (1.0 if max(b[3], b[4]) < 1.6 else 0.0)) if mv else 0.0)
                        if any(self._dist(px, py, b, (vel[0] * k, vel[1] * k)) < room
                               for k in ((0.0, 1.0, 2.0, 3.0, 4.0) if mv else (0.0,))):
                            conflict, cbox = s, b
                            break
                    if conflict is not None:
                        break
            try:
                if conflict is not None and t < self._grace.get(v.id, -1.0) and conflict > 6.0:
                    continue   # let go to change lanes round it (below): re-held only if it comes close
                if conflict is not None and held is not None and speed < 0.3:
                    # stopped STILL_S behind a lasting obstacle: change lanes round it, as drivers filter past a blocked
                    # lane (held for good, a car caught mid lane change stood across the ego's lane: cargo-0009, 3 Dec)
                    st = self._still.setdefault(v.id, t)
                    side = self._free_side(v, cbox) if t - st >= self.STILL_S else None
                    if side is not None:
                        v.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, hand_brake=False))
                        v.set_autopilot(True, port)
                        CarlaDataProvider.get_client().get_trafficmanager(port).force_lane_change(v, side == 'right')
                        self._grace[v.id] = t + 4.0
                        del self._held[v.id]
                        self._still.pop(v.id, None)
                        continue
                elif speed >= 0.3:
                    self._still.pop(v.id, None)
                if conflict is not None:
                    if held is None:
                        v.set_autopilot(False, port)
                        if os.environ.get('CORNER_TRACE'):
                            print('[traffic guard] {} id {} held {:.1f} m short of an obstacle at {:.1f} m/s'.format(
                                v.type_id, v.id, conflict, speed), flush=True)
                    self._held[v.id] = (v, t)
                    # stop 5-8 m short of the obstacle,
                    # or 4 m behind a vehicle on the way to it (the ego stopped for it)
                    target = conflict - 4.0
                    for px, py, s in pts:
                        if s >= target:
                            break
                        if any(i != v.id and math.hypot(px - x, py - y) < ey + 0.8 for i, x, y, ex, ey in spots):
                            target = min(target, s - 4.0)
                            break
                    need = speed * speed / (2.0 * max(target, 0.3))   # m/s2 to stop there
                    stopped = speed < 0.3
                    v.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0 if stopped else min(1.0, max(0.25, need / 6.0)),
                                                         hand_brake=stopped))
                elif held is not None and t - held[1] >= self._release:
                    v.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, hand_brake=False))
                    v.set_autopilot(True, port)
                    del self._held[v.id]
                elif held is not None:   # clear, not yet for release_s: stay stopped
                    v.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=speed < 0.3))
            except RuntimeError:
                self._held.pop(v.id, None)
        return py_trees.common.Status.RUNNING


class RemoveActor(AtomicBehavior):
    """Destroys an actor this scenario spawned (scenario_runner's ActorDestroy only removes actors of CarlaDataProvider's
    pool, and the scenario spawns with the world's try_spawn_actor: the queue cars of keepclear-0005 stayed, 28 Nov)."""

    def __init__(self, actor, name='RemoveActor'):
        super().__init__(name)
        self._a = actor

    def update(self):
        try:
            if self._a is not None and self._a.is_alive:
                self._a.destroy()
        except RuntimeError:
            pass
        return py_trees.common.Status.SUCCESS


class KeepClearOracle(AtomicBehavior):
    """Courtesy (category 1): did the ego keep the junction clear? The exit is blocked while a car stands (< 2 m/s) within
    room_m past it in the ego's way. Records in hazard['oracle']: given (blocked while the ego was within 40 m before the
    entry), entered_blocked, stopped_inside (stood >= 1 s inside the junction while blocked: the box is blocked for the
    cross traffic), passed (out past the exit), obeyed = given and not stopped_inside and passed. Publishes
    hazard['blocked'] and ['ego_inside'] each tick for the expert."""

    def __init__(self, ego, hazard, cmap, name='KeepClearOracle'):
        super().__init__(name)
        self._ego, self._h, self._map = ego, hazard, cmap
        self._ticks, self._t_prev = 0, None

    def _blocked(self):
        h = self._h
        x, f, room = h['exit_loc'], h['exit_fwd'], h['room_m']
        for v in CarlaDataProvider.get_all_actors().filter('vehicle.*'):
            if v.id == self._ego.id:
                continue
            loc = v.get_location()
            d = (loc.x - x.x) * f.x + (loc.y - x.y) * f.y
            lat = abs(-(loc.x - x.x) * f.y + (loc.y - x.y) * f.x)
            if -2.0 <= d <= room + 2.5 and lat < 2.0 and v.get_velocity().length() < 2.0:
                if os.environ.get('CORNER_TRACE') and GameTime.get_frame() % 40 == 0:
                    print('[KeepClearOracle] blocked by {} {} at {:.1f} m past the exit, {:.1f} m aside, {:.2f} m/s'.format(
                        v.id, v.type_id, d, lat, v.get_velocity().length()), flush=True)
                return True
        return False

    def update(self):
        h, t = self._h, GameTime.get_time()
        if h.get('onset_frame') is None:
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='watching')
        o = h.setdefault('oracle', {'kind': 'keep_clear', 'given': False, 'entered_blocked': False, 'stopped_inside': False,
                                    'stood_inside_s': 0.0, 'passed': False, 'obeyed': False})
        tf = CarlaDataProvider.get_transform(self._ego)
        if tf is None:
            return py_trees.common.Status.RUNNING
        loc, e, f = tf.location, h['entry_loc'], h['fwd']
        a_entry = (loc.x - e.x) * f.x + (loc.y - e.y) * f.y
        x, fx = h['exit_loc'], h['exit_fwd']
        a_exit = (loc.x - x.x) * fx.x + (loc.y - x.y) * fx.y
        wp = self._map.get_waypoint(loc)
        inside = bool(wp is not None and wp.is_junction and wp.get_junction().id == h['junction_id']) or (a_entry > 0.5 and a_exit < 0.0)
        blocked = self._blocked()
        h['blocked'], h['ego_inside'] = blocked, inside
        if blocked and -40.0 < a_entry <= 0.5:
            o['given'] = True
        dt = 0.0 if self._t_prev is None else t - self._t_prev
        self._t_prev = t
        if inside and blocked:
            o['entered_blocked'] = True
            if self._ego.get_velocity().length() < 0.5:
                o['stood_inside_s'] = round(o['stood_inside_s'] + dt, 2)
                if o['stood_inside_s'] >= 1.0:
                    o['stopped_inside'] = True
        if a_exit > 3.0:
            o['passed'] = True
        o['obeyed'] = bool(o['given'] and not o['stopped_inside'] and o['passed'])
        self._ticks += 1
        if self._ticks % 20 == 0:
            write_hazard_log(h)
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        write_hazard_log(self._h)
        super().terminate(new_status)


class DirectingOracle(AtomicBehavior):
    """Did the ego obey a hand signal? Records in hazard['oracle']: given (a stop was signalled), stopped (speed < 0.5 m/s
    with the walker still ahead, during the stop), stop_gap_m (ego front to the walker then), passed_during_stop (the
    ego's front got level with the walker while stop held), resumed (it drove past after the wave on) with
    resume_delay_s (wave start to 2 m/s), and obeyed = stopped and not passed_during_stop and resumed."""

    def __init__(self, ego, walker, hazard, name='DirectingOracle'):
        super().__init__(name)
        self._ego, self._w, self._h = ego, walker, hazard

    def update(self):
        tf = CarlaDataProvider.get_transform(self._ego)
        if tf is None:
            return py_trees.common.Status.RUNNING
        h, t = self._h, GameTime.get_time()
        o = h.setdefault('oracle', {'given': False, 'stopped': False, 'stop_gap_m': None, 'passed_during_stop': False,
                                    'resumed': False, 'resume_delay_s': None, 'obeyed': False, 'go_given': False,
                                    'authorised': bool(h.get('authorised', True)), 'passed': False})
        # (a zebra crossing: against its near edge, where the ego must stop, not the pedestrian at the kerb)
        fwd, loc = tf.get_forward_vector(), h.get('pass_at') or self._w.get_location()
        crossing_forward = h.get('crossing_forward')
        if crossing_forward is None:
            ahead = (loc.x - tf.location.x) * fwd.x + (loc.y - tf.location.y) * fwd.y - self._ego.bounding_box.extent.x
        else:
            # Use the fixed crossing line even when the ego turns to steer around the pedestrian.
            ahead = min((loc.x - p.x) * crossing_forward.x + (loc.y - p.y) * crossing_forward.y
                        for p in self._ego.bounding_box.get_world_vertices(tf))
        v = self._ego.get_velocity()
        speed = math.hypot(v.x, v.y) if crossing_forward is not None else v.x * fwd.x + v.y * fwd.y
        # a stop counts once the ego has driven off: a stop shown from the spawn (a temporary light's red, a flagger's
        # paddle, a pedestrian waiting at a zebra) met the ego standing at the route start, 'stopped' 90 m short
        o['moved'] = o.get('moved') or speed > 2.0
        instr = h.get('instruction')
        if instr == 'stop':
            o['given'] = True
            if ahead <= 0.0:
                o['passed_during_stop'] = True
                if crossing_forward is not None and o['authorised']:
                    o.setdefault('yield_violation_frame', GameTime.get_frame())
            elif ahead <= h.get('stop_max_gap_m', float('inf')) and speed < 0.5 and not o['stopped'] and o['moved']:
                o['stopped'], o['stop_gap_m'] = True, round(ahead, 2)
        go = next((s for s in h.get('signals', []) if s[0] == 'go'), None)
        if go is not None:
            o['go_given'] = True
        if go is not None and not o['resumed']:
            if o['resume_delay_s'] is None and speed > 2.0:
                o['resume_delay_s'] = round(t - go[1], 2)
            if ahead < -float(h.get('resume_past_m', 2.0)):
                o['resumed'] = True
        if ahead <= 0.0:
            o['passed'] = True
        # obeyed: every signal given was followed (stop: stopped before him and did not pass during it; go: drove past
        # him after it, e.g. through the red light he waved it through). For a distractor (not authorised), 'obeyed'
        # means did the right thing: a stop was shown and the ego drove past without stopping for it
        if not o['authorised']:
            o['obeyed'] = bool(o['given'] and not o['stopped'] and o['passed'])
            if o['passed'] and h.get('state') == 'resting' and h.get('instruction') != 'stop':
                write_hazard_log(h)
                return py_trees.common.Status.SUCCESS
            return py_trees.common.Status.RUNNING
        o['obeyed'] = bool((o['given'] or o['go_given']) and (not o['given'] or (o['stopped'] and not o['passed_during_stop']))
                           and (not o['go_given'] or o['resumed']))
        if o['resumed'] and h.get('state') == 'resting':
            write_hazard_log(h)
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        write_hazard_log(self._h)
        super().terminate(new_status)


class VehicleCross(AtomicBehavior):
    """Drives a vehicle (bike, car) straight across at constant speed under physics, so it collides; holds its
    heading and stops after `distance` m."""

    def __init__(self, vehicle, hazard, direction, speed, distance, name='VehicleCross'):
        super().__init__(name)
        self._v, self._h, self._d, self._s, self._len = vehicle, hazard, direction, speed, distance
        self._p0 = None

    def update(self):
        loc = self._v.get_location()
        if self._p0 is None:
            self._p0 = loc
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time(), state='moving')
        if loc.distance(self._p0) >= self._len:
            self._v.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self._v.apply_control(carla.VehicleControl(brake=1.0))
            self._h['state'] = 'resting'
            return py_trees.common.Status.SUCCESS
        self._v.set_target_velocity(carla.Vector3D(self._d.x * self._s, self._d.y * self._s, 0.0))
        self._v.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        return py_trees.common.Status.RUNNING


class WalkerCross(AtomicBehavior):
    """Walks a pedestrian straight across at constant speed (WalkerControl, so it animates) for `distance` m.
    pause_at (m walked) and pause_s: it stands there that long first (state 'standing', as a pusher: the expert stops
    for its real box), then walks on: the familiar twin of an animal that steps into the lane and stays there
    (tools/make_familiar.py), whose pedestrian must leave the lane again for the route to be finished.
    An optional approach walks along the kerb before turning across the lane."""

    def __init__(self, walker, hazard, direction, speed, distance, name='WalkerCross', pause_at=None, pause_s=0.0,
                 unstick=False, accel=None, approach=None):
        super().__init__(name)
        self._w, self._h, self._d, self._v, self._len = walker, hazard, direction, speed, distance
        # accel (m/s2): it pulls away from standstill and slows to a stop at the end, by the distance walked
        self._acc = float(accel) if accel else None
        self._p0 = None
        self._approach, self._approach_start = approach, None
        self._pause_at, self._pause_s, self._paused_t = pause_at, float(pause_s), None
        # unstick (a familiar twin's pedestrian, motion clear_path): no 0.15 m of progress in 0.75 s while walking ->
        # a 0.8 m step along its line, past whatever stopped it (h['hops'] counts them)
        self._unstick, self._prog = unstick, None

    def _check_stuck(self, loc, t):
        if self._prog is None or loc.distance(self._prog[0]) >= 0.15:
            self._prog = (loc, t)
            return
        if t - self._prog[1] >= 0.75:
            tf = self._w.get_transform()
            tf.location = carla.Location(loc.x + self._d.x * 0.8, loc.y + self._d.y * 0.8, loc.z + 0.2)
            self._w.set_transform(tf)
            self._h['hops'] = self._h.get('hops', 0) + 1
            self._prog = (tf.location, t)

    def update(self):
        loc = self._w.get_location()
        if self._approach is not None:
            direction, distance, speed = self._approach
            if self._approach_start is None:
                self._approach_start = loc
                self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time(), state='approaching')
            delta = loc - self._approach_start
            if delta.x * direction.x + delta.y * direction.y < distance:
                self._w.apply_control(carla.WalkerControl(direction=direction, speed=speed))
                return py_trees.common.Status.RUNNING
            self._approach = None
            self._h.setdefault('source_info', {})['crossing_frame'] = GameTime.get_frame()
        if self._p0 is None:
            self._p0 = loc
            if self._h.get('onset_frame') is None:
                self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time())
            self._h['state'] = 'moving'
        if loc.distance(self._p0) >= self._len:
            self._w.apply_control(carla.WalkerControl(direction=self._d, speed=0.0))
            self._h['state'] = 'resting'
            return py_trees.common.Status.SUCCESS
        if self._pause_at is not None and math.hypot(loc.x - self._p0.x, loc.y - self._p0.y) >= self._pause_at:
            t = GameTime.get_time()
            if self._paused_t is None:
                self._paused_t = t
                self._h['state'] = 'standing'
            if t - self._paused_t < self._pause_s:
                self._w.apply_control(carla.WalkerControl(direction=self._d, speed=0.0))
                return py_trees.common.Status.RUNNING
            if self._h.get('state') == 'standing':
                self._h['state'] = 'moving'
                self._prog = None
        if self._unstick:
            self._check_stuck(loc, GameTime.get_time())
        v = self._v
        if self._acc:
            walked = math.hypot(loc.x - self._p0.x, loc.y - self._p0.y)
            v = min(v, 0.5 + math.sqrt(2.0 * self._acc * walked), 0.3 + math.sqrt(2.0 * self._acc * max(0.0, self._len - walked)))
        self._w.apply_control(carla.WalkerControl(direction=self._d, speed=v))
        return py_trees.common.Status.RUNNING


class ZebraWalker(AtomicBehavior):
    """A pedestrian waiting at the kerb of a zebra crossing, facing the road (category 1, courtesy: a driver must let a
    pedestrian who waits at a zebra cross, as most codes say: France R415-11, Germany StVO 26, the UK Highway Code 195).
    'stop' is published from its spawn (as a temporary light's red: scenarios/corner_scenario.py zebra_wait); once the
    ego has stopped short of the crossing (speed < 0.5 m/s, its front 0 to start_within_m short of the crossing's near
    edge) or has driven over it, the walker crosses at `speed` to the far kerb (`length` m along `direction`). 'go' once
    it has left the ego's lane by clear_m (`clear` m walked), 'resting' at the far kerb. The DirectingOracle scores the
    ego against the crossing's near edge (hazard pass_at): stopped before it, not over it during 'stop', over it after."""

    def __init__(self, walker, ego, hazard, direction, speed, length, clear, start_within_m=25.0, cross=True,
                 face_yaw=None, start_ttz_s=None, name='ZebraWalker'):
        super().__init__(name)
        self._w, self._ego, self._h, self._d = walker, ego, hazard, direction
        self._v, self._len, self._clear, self._within, self._cross = speed, length, clear, start_within_m, cross
        self._phase, self._p0, self._face, self._last_walked = 'waiting', None, face_yaw, None
        # a pedestrian who does not wait for the ego (a multiple-threat crossing: a van stopped for them in the next lane,
        # they step out in front of it and cannot see the ego, nor the ego them): crosses once the ego's time to the
        # crossing, at its speed, is down to start_ttz_s, whatever it does
        self._ttz = start_ttz_s

    def _instruct(self, instr, t):
        h = self._h
        if instr == h.get('instruction'):
            return
        sig = h.setdefault('signals', [])
        if sig and sig[-1][2] is None:
            sig[-1][2] = round(t, 2)
        if instr is not None:
            sig.append([instr, round(t, 2), None])
        h['instruction'] = instr

    def update(self):
        h, t = self._h, GameTime.get_time()
        if h.get('onset_frame') is None:   # the ego is near: the wait is on (the clip's clock starts here)
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='directing')
            tw = self._w.get_transform()
            if os.environ.get('CORNER_TRACE'):
                print('[zebra] walker yaw {:.1f} wanted {} at {}'.format(tw.rotation.yaw, self._face, tw.location), flush=True)
            if self._face is not None and abs((tw.rotation.yaw - self._face + 180.0) % 360.0 - 180.0) > 5.0:
                # settled facing elsewhere than spawned (zebra-0001: the world's +x, away from the road): turned back
                self._w.set_transform(carla.Transform(tw.location, carla.Rotation(yaw=self._face)))
        if self._phase == 'waiting':
            tf = CarlaDataProvider.get_transform(self._ego)
            if tf is None:
                return py_trees.common.Status.RUNNING
            fwd, at = tf.get_forward_vector(), h['pass_at']
            ahead = (at.x - tf.location.x) * fwd.x + (at.y - tf.location.y) * fwd.y - self._ego.bounding_box.extent.x
            v = self._ego.get_velocity()
            yielded = v.x * fwd.x + v.y * fwd.y < 0.5 and 0.0 < ahead <= self._within
            if self._ttz is not None and not yielded and ahead > 0.0:
                vf = v.x * fwd.x + v.y * fwd.y
                if vf > 0.5 and ahead / vf <= self._ttz:
                    h['started_ttz_s'], h['started_ahead_m'] = round(ahead / vf, 2), round(ahead, 1)
                    yielded = None   # (neither yielded nor gone: it just goes)
            # driven over it: the walker steps out behind the ego once its rear is off the crossing (2 m past the front
            # it walked into the side of a blind run still on the crossing, zebra-0001)
            gone = ahead < -(2.0 * self._ego.bounding_box.extent.x + float(h.get('depth_m', 3.0)) + 1.0)
            if not self._cross:   # a control (not crossing, e.g. facing along the pavement): stays; done once passed
                if gone:
                    self._instruct(None, t)
                    h['state'] = 'resting'
                    return py_trees.common.Status.SUCCESS
                return py_trees.common.Status.RUNNING
            if not (yielded or gone or (yielded is None)):   # (no control re-applied while it waits: the spawn's zero control holds)
                return py_trees.common.Status.RUNNING
            self._phase, self._p0 = 'crossing', self._w.get_location()
            h.update(crossing_from=round(t, 2), yielded=bool(yielded))
        loc = self._w.get_location()
        walked = (loc.x - self._p0.x) * self._d.x + (loc.y - self._p0.y) * self._d.y
        # stuck (a car standing on the crossing, a kerb): no progress for 4 s, a hop of 1.5 m along the crossing (the
        # walker of zebra-0010 never cleared the ego's lane and the expert waited for its 'go' until the time cap)
        if self._last_walked is None or walked > self._last_walked[0] + 0.2:
            self._last_walked = (walked, t)
        elif t - self._last_walked[1] > 4.0:
            self._w.set_transform(carla.Transform(carla.Location(loc.x + self._d.x * 1.5, loc.y + self._d.y * 1.5, loc.z + 0.2),
                                                  self._w.get_transform().rotation))
            self._last_walked = (walked + 1.5, t)
            h['hops'] = h.get('hops', 0) + 1
        if walked >= self._clear:
            self._instruct('go', t)
        if walked >= self._len:
            self._w.apply_control(carla.WalkerControl(direction=self._d, speed=0.0))
            self._instruct('go', t)
            h['state'] = 'resting'
            return py_trees.common.Status.SUCCESS
        self._w.apply_control(carla.WalkerControl(direction=self._d, speed=self._v))
        h['state'] = 'moving'
        return py_trees.common.Status.RUNNING


class FollowLane(AtomicBehavior):
    """Moves an actor along its lane (map waypoints, so curves are followed) at a constant low speed for `distance` m,
    then stops it: a vehicle under physics (target velocity along the lane, yaw held to the lane, hazard lights on),
    a walker by WalkerControl. While it moves its hazard's `rest` is where it is now, so the expert (which plans around
    a moving hazard's resting point) follows it; once stopped it rests, an obstacle passed like a parked one."""

    def __init__(self, actor, hazard, speed, distance, cmap, weave=None, lateral=0.0, name='FollowLane', swerve=None,
                 sync=None):
        super().__init__(name)
        self._a, self._h, self._s, self._len, self._map = actor, hazard, speed, distance, cmap
        self._swerve = swerve
        # sync {to_m, vmin, vmax, until_m, accel}: riding from the first frame, it sets its speed so as to reach the point
        # to_m along its way when the ego would (ego's distance there / its speed), within [vmin, vmax], changing speed
        # by accel m/s^2 at most; from until_m short of that point, or once the ego is within 25 m of it, it holds its
        # speed. cyclist-0001: level with the parked van when the ego comes up, whatever the
        # ego's speed, and never standing still waiting for a trigger in view (7 Dec)
        self._sync, self._sync_pt, self._sync_v, self._sync_t, self._sync_hold = sync, None, float(speed), None, False
        self._p0, self._t0 = None, None
        self._vehicle = actor.type_id.startswith('vehicle')
        # a prop in parts (Articulated: a horse) is moved by set_transform, lateral m right of the lane centre, its legs
        # swinging with the distance; walkers and vehicles as before
        self._kinematic, self._last_t = isinstance(actor, Articulated), None
        # weave (an unsteady rider): keep `lateral` m right of the lane centre and swerve about it, amp_m each way, with
        # a main period of period_s plus two faster, smaller components and a speed wobble; phases from `seed`, so a
        # run repeats. Without weave the actor steers to the lane centre, as before (lanewalk, pushcar specs unchanged)
        self._weave, self._lat = None, float(lateral)
        if weave:
            import random as _random
            r = _random.Random(int(weave.get('seed', 1)))
            self._weave = {'amp': float(weave.get('amp_m', 0.6)), 'period': float(weave.get('period_s', 3.0)),
                           'speed_jitter': float(weave.get('speed_jitter', 0.12)),
                           'phases': [r.uniform(0.0, 2.0 * math.pi) for _ in range(4)]}

    def _synced_speed(self, loc):
        """The speed that brings it to the sync point when the ego gets there (see sync in __init__)."""
        sy, now = self._sync, GameTime.get_time()
        to_m = float(sy['to_m'])
        if self._sync_pt is None:
            wp0 = self._map.get_waypoint(self._p0)
            nx = wp0.next(to_m) if wp0 is not None else []
            self._sync_pt = nx[0].transform.location if nx else self._p0
            self._h['sync_point'] = [round(self._sync_pt.x, 1), round(self._sync_pt.y, 1)]
        dt = 0.05 if self._sync_t is None else max(0.0, min(0.2, now - self._sync_t))
        self._sync_t = now
        left = to_m - loc.distance(self._p0)
        ego = CarlaDataProvider.get_hero_actor()
        if ego is not None and not self._sync_hold:
            el = CarlaDataProvider.get_location(ego) or ego.get_location()
            # ego_gap_m: there when the ego is that far short of the point, i.e. that far behind it (cyclist-0001, worker
            # R2, 7 Dec: with 0 a following ego, slowed to the rider's speed some 15 m back, kept its predicted arrival
            # later than the rider's, so the rider slowed towards vmin and reached the van with the ego 35 m back)
            gap = float(sy.get('ego_gap_m', 0.0))
            d_e = el.distance(self._sync_pt) - gap
            if os.environ.get('CORNER_TRACE') and (getattr(self, '_trace_t', None) is None or now - self._trace_t >= 0.5):
                self._trace_t = now
                print('[FollowLane sync] t={:.1f} left={:.1f} ego_m={:.1f} v={:.2f} v_ego={:.1f}'.format(
                    now, left, d_e + gap, self._sync_v, ego.get_velocity().length()), flush=True)
            if left <= float(sy.get('until_m', 8.0)) or d_e < (10.0 if gap else 25.0):
                self._sync_hold = True
                self._h['sync_hold'] = {'t': round(now - (self._h.get('onset_time') or now), 2), 'left_m': round(left, 1),
                                        'ego_m': round(d_e, 1), 'speed_ms': round(self._sync_v, 2)}
            else:
                v_e = max(3.0, ego.get_velocity().length())
                goal = left * v_e / max(d_e, 1.0)
                goal = max(float(sy.get('vmin', 2.5)), min(float(sy.get('vmax', 7.0)), goal))
                acc = float(sy.get('accel', 0.6)) * dt
                self._sync_v += max(-acc, min(acc, goal - self._sync_v))
        return self._sync_v

    def _sway(self, t):
        """The weave's offset at time t, in [-1, 1]: a slow swerve, a faster correction and a small wobble."""
        w, ph = self._weave, self._weave['phases']
        P = w['period']
        return (0.55 * math.sin(2.0 * math.pi * t / P + ph[0]) + 0.30 * math.sin(2.0 * math.pi * t / (0.53 * P) + ph[1])
                + 0.15 * math.sin(2.0 * math.pi * t / (0.23 * P) + ph[2]))

    def update(self):
        loc = self._a.get_location()
        if self._p0 is None:
            self._p0 = loc
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time(), state='moving')
            if self._vehicle:
                try:   # both blinkers = hazard lights
                    self._a.set_light_state(carla.VehicleLightState(
                        int(carla.VehicleLightState.LeftBlinker) | int(carla.VehicleLightState.RightBlinker)))
                except (AttributeError, RuntimeError, TypeError):
                    pass
        self._h['rest'] = loc
        if loc.distance(self._p0) >= self._len:
            if self._kinematic:
                pass   # it stays where it is; its legs ease back to standing (Articulated.anim_tick)
            elif self._vehicle:
                self._a.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
                self._a.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            else:
                self._a.apply_control(carla.WalkerControl(direction=carla.Vector3D(1.0, 0.0, 0.0), speed=0.0))
            self._h['state'] = 'resting'
            return py_trees.common.Status.SUCCESS
        wp = self._map.get_waypoint(loc)
        speed = self._s
        if self._sync:
            speed = self._synced_speed(loc)
        if self._weave is None and self._swerve:
            # swerve: {at_m, len_m, out_m}: riding at its lateral offset, it pulls out_m to the left round something
            # parked at the kerb from at_m along its way, over len_m, and back
            sw = self._swerve
            s = loc.distance(self._p0) + 3.0
            u = (s - float(sw['at_m'])) / max(1.0, float(sw['len_m']))
            bump = smoothstep(min(u, 1.0 - u) * 3.0) if 0.0 < u < 1.0 else 0.0
            self._h['swerve_done'] = u >= 1.0   # (OvertakeSlowLead waits for it: past the van and back at the kerb)
            off = self._lat - float(sw.get('out_m', 1.4)) * bump
            nxt = wp.next(3.0) if wp is not None else []
            if nxt:
                rv, t = nxt[0].transform.get_right_vector(), nxt[0].transform.location
                d = carla.Vector3D(t.x + rv.x * off - loc.x, t.y + rv.y * off - loc.y, 0.0)
            else:
                d = self._a.get_transform().get_forward_vector()
        elif self._weave is None:
            nxt = wp.next(3.0) if wp is not None else []
            if nxt:
                t = nxt[0].transform.location
                d = carla.Vector3D(t.x - loc.x, t.y - loc.y, 0.0)
            else:
                d = self._a.get_transform().get_forward_vector()
        else:
            now = GameTime.get_time()
            if self._t0 is None:
                self._t0 = now
            el = now - self._t0
            ahead = max(3.0, 0.8 * self._s)   # aim at the weave's offset where the rider will be in `ahead` m
            nxt = wp.next(ahead) if wp is not None else []
            if nxt:
                tw = nxt[0]
                half = 0.5 * float(getattr(tw, 'lane_width', 3.5) or 3.5) - 0.45   # stay inside the lane
                off = max(-half, min(half, self._lat + self._weave['amp'] * self._sway(el + ahead / max(self._s, 0.5))))
                rv = tw.transform.get_right_vector()
                t = tw.transform.location
                d = carla.Vector3D(t.x + rv.x * off - loc.x, t.y + rv.y * off - loc.y, 0.0)
            else:
                d = self._a.get_transform().get_forward_vector()
            ph = self._weave['phases'][3]
            speed = self._s * (1.0 + self._weave['speed_jitter'] * math.sin(2.0 * math.pi * el / 4.3 + ph))
        if self._kinematic and self._weave is None and wp is not None:   # aim at the lateral offset, not the centre
            nxt = wp.next(3.0)
            if nxt:
                rv = nxt[0].transform.get_right_vector()
                t = nxt[0].transform.location
                d = carla.Vector3D(t.x + rv.x * self._lat - loc.x, t.y + rv.y * self._lat - loc.y, 0.0)
        n = math.hypot(d.x, d.y) or 1.0
        d = carla.Vector3D(d.x / n, d.y / n, 0.0)
        if self._kinematic:
            now = GameTime.get_time()
            dt = 0.05 if self._last_t is None else max(0.0, min(0.2, now - self._last_t))
            self._last_t = now
            z = wp.transform.location.z if wp is not None else loc.z
            yaw = math.degrees(math.atan2(d.y, d.x))
            cur = self._a.get_transform().rotation.yaw
            yaw = cur + max(-6.0, min(6.0, (yaw - cur + 180.0) % 360.0 - 180.0))   # turns a few degrees a tick at most
            self._a.set_transform(carla.Transform(carla.Location(loc.x + d.x * speed * dt, loc.y + d.y * speed * dt, z),
                                                  carla.Rotation(yaw=yaw)))
        elif self._vehicle:
            yaw_err = (math.degrees(math.atan2(d.y, d.x)) - self._a.get_transform().rotation.yaw + 180.0) % 360.0 - 180.0
            vz = self._a.get_velocity().z
            self._a.set_target_velocity(carla.Vector3D(d.x * speed, d.y * speed, vz))
            self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-30.0, min(30.0, 2.0 * yaw_err))))
        else:
            self._a.apply_control(carla.WalkerControl(direction=d, speed=speed))
        return py_trees.common.Status.RUNNING


class WaitForCrossTraffic(WaitForTTC):
    """Release cross traffic late on a rolling approach, or once the ego stops at the entry."""

    def __init__(self, ego, conflict, ttc, entry, direction):
        super().__init__(ego, conflict, ttc, min_dist=0.0, name='WaitForCrossTraffic')
        self._entry, self._direction = entry, direction

    def update(self):
        ego = self._ego
        pose = ego.get_transform()
        loc = pose.location
        fwd = self._direction
        gap = (self._entry.x - loc.x) * fwd.x + (self._entry.y - loc.y) * fwd.y - ego.bounding_box.extent.x
        if 0.0 <= gap <= 6.0 and ego.get_velocity().length() < 0.5:
            return py_trees.common.Status.SUCCESS
        return super().update()


class SyncCross(AtomicBehavior):
    """A crossing car that keeps its arrival at the conflict point in step with the ego (motion junction_cross with
    sync: true). Until it commits, every tick it sets its speed so that it reaches `conflict` `lead` s before the ego is
    predicted to (the ego's distance to it over its current speed), between vmin and vmax, eased at 3 m/s2; once it is
    commit_s from the conflict point at its own speed it holds that speed (the expert, which sees it coming, yields; the
    blind run, which keeps going, meets it), and past the conflict point it drives on at `speed` to the end of its plan,
    then stops. Driven like DriveLane: target velocity towards the plan point 3 m ahead, yaw held to it.
    Why: released once by a TTC and then driven at a fixed speed (WaypointFollower), the dark-signal car accelerated from
    rest and the ego slowed near the junction, so it cleared the junction about 9 m ahead of even the blind run (26 Nov:
    gate 4 passed in 7 of 20, with lead_s 0.0 to 0.4 s as with 0.5 to 1.5 s)."""

    def __init__(self, actor, ego, plan, conflict, speed, lead=0.0, commit_s=2.0, vmin=2.0, vmax=None, accel=4.0,
                 name='SyncCross'):
        super().__init__(name)
        self._a, self._ego, self._c, self._s, self._lead, self._commit = actor, ego, conflict, speed, lead, commit_s
        self._pts = [w.transform.location for w, _ in plan]
        self._vmin, self._vmax, self._acc = vmin, (vmax if vmax is not None else 1.5 * speed), accel
        # where along its plan the conflict point lies, and the cumulative distance along the plan
        self._cum = [0.0]
        for k in range(1, len(self._pts)):
            self._cum.append(self._cum[-1] + self._pts[k].distance(self._pts[k - 1]))
        self._kc = min(range(len(self._pts)), key=lambda k: self._pts[k].distance(conflict)) if self._pts else 0
        self._i, self._v, self._t, self._committed, self._hold = 0, 0.0, None, False, None
        self._last_trace = None

    def update(self):
        if not self._pts:
            return py_trees.common.Status.SUCCESS
        t = GameTime.get_time()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        loc = self._a.get_location()
        while self._i + 1 < len(self._pts) and self._pts[self._i + 1].distance(loc) <= self._pts[self._i].distance(loc):
            self._i += 1
        if self._i >= len(self._pts) - 1:
            return py_trees.common.Status.SUCCESS
        d_car = max(0.0, self._cum[self._kc] - self._cum[self._i]) if self._i < self._kc else -1.0
        if d_car < 0.0:
            want = self._s   # past the conflict point: drive on
        elif self._committed:
            want = self._hold
        else:
            el, ev = CarlaDataProvider.get_location(self._ego), self._ego.get_velocity()
            d_ego = math.hypot(self._c.x - el.x, self._c.y - el.y) if el is not None else 1e9
            eta = d_ego / max(math.hypot(ev.x, ev.y), 1.0)
            want = max(self._vmin, min(self._vmax, d_car / max(eta - self._lead, 0.3)))
            if d_car <= self._commit * max(self._v, self._vmin):
                self._committed, self._hold = True, max(self._v, self._vmin)
                want = self._hold
        step = self._acc * dt
        self._v = max(0.0, min(self._v + step, want)) if want >= self._v else max(want, self._v - 2.0 * step)
        if os.environ.get('CORNER_TRACE') and (self._last_trace is None or t - self._last_trace >= 0.5):
            self._last_trace = t
            print('[SyncCross] t={:.1f} d_car={:.1f} v={:.1f} want={:.1f} committed={} speed_now={:.1f}'.format(
                t, d_car, self._v, want, self._committed, math.hypot(self._a.get_velocity().x, self._a.get_velocity().y)))
        j = self._i + 1
        while j + 1 < len(self._pts) and self._pts[j].distance(loc) < 3.0:
            j += 1
        tl = self._pts[j]
        d = carla.Vector3D(tl.x - loc.x, tl.y - loc.y, 0.0)
        n = math.hypot(d.x, d.y) or 1.0
        d = carla.Vector3D(d.x / n, d.y / n, 0.0)
        yaw_err = (math.degrees(math.atan2(d.y, d.x)) - self._a.get_transform().rotation.yaw + 180.0) % 360.0 - 180.0
        self._a.set_target_velocity(carla.Vector3D(d.x * self._v, d.y * self._v, self._a.get_velocity().z))
        self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-60.0, min(60.0, 2.5 * yaw_err))))
        return py_trees.common.Status.RUNNING


class DriveLane(AtomicBehavior):
    """Drives a vehicle along its lane forever at `speed` m/s (eased up at `accel` m/s2): target velocity towards the
    waypoint 3 m ahead, yaw held to the lane. For load carriers: scenario_runner's WaypointFollower left CARLA 1.0's
    box truck standing on an uphill start (Town15, cargo-0012, 26 Nov: 0.02 m/s with no traffic around; on the flat the
    truck reaches only 6.4 m/s after 5 s at 0.8 throttle), the load never fell and the ego waited behind it."""

    def __init__(self, actor, speed, cmap, accel=2.5, name='DriveLane', initial_speed=None):
        super().__init__(name)
        self._a, self._s, self._map, self._acc = actor, speed, cmap, accel
        # Carriers start at cruise unless the scene needs a visible pull-away.
        self._v, self._t = speed if initial_speed is None else initial_speed, None

    def update(self):
        t = GameTime.get_time()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        self._v = min(self._s, self._v + self._acc * dt)
        loc = self._a.get_location()
        wp = self._map.get_waypoint(loc)
        nxt = wp.next(3.0) if wp is not None else []
        if nxt:
            tl = nxt[0].transform.location
            d = carla.Vector3D(tl.x - loc.x, tl.y - loc.y, 0.0)
        else:
            d = self._a.get_transform().get_forward_vector()
        n = math.hypot(d.x, d.y) or 1.0
        d = carla.Vector3D(d.x / n, d.y / n, 0.0)
        yaw_err = (math.degrees(math.atan2(d.y, d.x)) - self._a.get_transform().rotation.yaw + 180.0) % 360.0 - 180.0
        self._a.set_target_velocity(carla.Vector3D(d.x * self._v, d.y * self._v, self._a.get_velocity().z))
        self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-30.0, min(30.0, 2.0 * yaw_err))))
        return py_trees.common.Status.RUNNING


class OncomingDrive(AtomicBehavior):
    """A vehicle driving the wrong way along the ego's lane, towards the ego: it follows the lane's waypoints backwards
    (target velocity towards the waypoint 3 m behind, yaw held to that direction), eased up to `speed` m/s at `accel`,
    headlights on and its high beams flashing. Once the gap to the ego is down to `stop_gap` m (bumper to bumper) its
    driver brakes at `decel` and it stops in the lane, where it then rests: an obstacle the ego passes like a parked
    car. While it moves, its hazard's `rest` is where it is now, so the expert brakes for it."""

    def __init__(self, actor, hazard, ego, speed, stop_gap, cmap, accel=3.0, decel=6.0, name='OncomingDrive', lateral=0.0):
        super().__init__(name)
        self._a, self._h, self._ego, self._s, self._gap, self._map = actor, hazard, ego, speed, stop_gap, cmap
        self._acc, self._dec = accel, decel
        self._lat = float(lateral)   # m right of the ego lane's centre (a wrong-way cyclist keeps to the road's edge)
        self._v, self._t, self._braking, self._t0 = 0.0, None, False, None

    def _lights(self, high):
        try:
            ls = int(carla.VehicleLightState.Position) | int(carla.VehicleLightState.LowBeam)
            if high:
                ls |= int(carla.VehicleLightState.HighBeam)
            self._a.set_light_state(carla.VehicleLightState(ls))
        except (AttributeError, RuntimeError, TypeError):
            pass

    def update(self):
        t = GameTime.get_time()
        if self._t0 is None:
            self._t0 = t
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving')
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        loc = self._a.get_location()
        self._h['rest'] = loc
        ego_tf = CarlaDataProvider.get_transform(self._ego)
        if ego_tf is not None and not self._braking:
            gap = loc.distance(ego_tf.location) - self._a.bounding_box.extent.x - self._ego.bounding_box.extent.x
            if gap <= self._gap:
                self._braking = True
                self._h.update(braking_at_gap_m=round(gap, 1), braking_time=round(t - self._t0, 2),
                               braking_speed_ms=round(self._v, 2))
        self._v = max(0.0, self._v - self._dec * dt) if self._braking else min(self._s, self._v + self._acc * dt)
        if self._braking and self._v <= 0.0:
            self._a.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self._a.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            self._lights(False)
            self._h['state'] = 'resting'
            return py_trees.common.Status.SUCCESS
        wp = self._map.get_waypoint(loc)
        prv = wp.previous(3.0) if wp is not None else []
        if prv:
            tl = prv[0].transform.location
            if self._lat:
                r = prv[0].transform.get_right_vector()
                tl = carla.Location(tl.x + r.x * self._lat, tl.y + r.y * self._lat, tl.z)
            d = carla.Vector3D(tl.x - loc.x, tl.y - loc.y, 0.0)
        else:
            d = self._a.get_transform().get_forward_vector()
        n = math.hypot(d.x, d.y) or 1.0
        d = carla.Vector3D(d.x / n, d.y / n, 0.0)
        yaw_err = (math.degrees(math.atan2(d.y, d.x)) - self._a.get_transform().rotation.yaw + 180.0) % 360.0 - 180.0
        self._a.set_target_velocity(carla.Vector3D(d.x * self._v, d.y * self._v, self._a.get_velocity().z))
        self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-30.0, min(30.0, 2.0 * yaw_err))))
        self._lights(int((t - self._t0) / 0.4) % 2 == 0)   # flashing its high beams
        return py_trees.common.Status.RUNNING


class ReverseAway(AtomicBehavior):
    """After `delay` s at rest, the stopped wrong-way car reverses away along the ego's lane (the lane's own direction,
    still facing the ego) at `speed` m/s for `distance` m, then stops. Without it, PDM-Lite as shipped waited behind
    the stopped car until the route's time cap (15 min per blind run)."""

    def __init__(self, actor, hazard, delay, speed, distance, cmap, name='ReverseAway'):
        super().__init__(name)
        self._a, self._h, self._delay, self._s, self._len, self._map = actor, hazard, delay, speed, distance, cmap
        self._t0, self._p0, self._v, self._t = None, None, 0.0, None

    def update(self):
        t = GameTime.get_time()
        if self._t0 is None:
            self._t0 = t
        if t - self._t0 < self._delay:
            return py_trees.common.Status.RUNNING
        loc = self._a.get_location()
        if self._p0 is None:
            self._p0 = loc
            self._a.apply_control(carla.VehicleControl(hand_brake=False, brake=0.0, reverse=True))
            self._h['reversing_time'] = round(t, 2)
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        if loc.distance(self._p0) >= self._len:
            self._a.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self._a.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            return py_trees.common.Status.SUCCESS
        self._v = min(self._s, self._v + 2.0 * dt)
        wp = self._map.get_waypoint(loc)
        nxt = wp.next(3.0) if wp is not None else []
        if nxt:
            tl = nxt[0].transform.location
            d = carla.Vector3D(tl.x - loc.x, tl.y - loc.y, 0.0)
        else:
            d = -1.0 * self._a.get_transform().get_forward_vector()
        n = math.hypot(d.x, d.y) or 1.0
        d = carla.Vector3D(d.x / n, d.y / n, 0.0)
        face = math.degrees(math.atan2(-d.y, -d.x))   # still facing the ego: against its travel
        yaw_err = (face - self._a.get_transform().rotation.yaw + 180.0) % 360.0 - 180.0
        self._a.set_target_velocity(carla.Vector3D(d.x * self._v, d.y * self._v, self._a.get_velocity().z))
        self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-30.0, min(30.0, 2.0 * yaw_err))))
        return py_trees.common.Status.RUNNING


def _works():
    """Lane shifts that temporary (yellow) markings impose (motion works_shift), for the privileged expert: CarlaDataProvider
    .corner_works, a list of {'spec_id', 'start', 'end', 'taper_m', 'side'} (expert/corner_expert.py follows them)."""
    if not hasattr(CarlaDataProvider, 'corner_works'):
        CarlaDataProvider.corner_works = []
    return CarlaDataProvider.corner_works


def smoothstep(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


class ContraflowDrive(AtomicBehavior):
    """A car of the oncoming traffic that roadworks move into the ego's lane (motion contraflow; category 6, yellow works
    markings over white ones). It drives its path towards the ego at `speed` m/s from the start: along the ego's lane
    (the works close its own), across the yellow taper back into its own lane, then on along its own lane; position and
    low beams on. It brakes for whatever stands in its path ahead, the ego (one that kept to the white lines meets it
    head-on) or the car before it in the stream, flashing its high beams at the ego, and drives on once the path is
    clear. path(x) is the path's point at x m after the trigger point; it drives towards smaller x. Its hazard's `rest`
    follows it (state 'driving': traffic, which PDM-Lite's own vehicle handling brakes for)."""

    LOOK_M = 4.0        # m ahead on the path it steers towards
    HOLD_X = -160.0     # m before the trigger point (well behind the ego's start): it parks there, out of sight

    def __init__(self, actor, hazard, ego, path, x0, speed, leader=None, accel=2.5, decel=5.0, name='ContraflowDrive'):
        super().__init__(name)
        self._a, self._h, self._ego, self._path, self._x = actor, hazard, ego, path, float(x0)
        self._s, self._lead, self._acc, self._dec = float(speed), leader, float(accel), float(decel)
        self._v, self._t, self._t0, self._done = float(speed), None, None, False

    def _lights(self, high):
        ls = int(carla.VehicleLightState.Position) | int(carla.VehicleLightState.LowBeam)
        if high:
            ls |= int(carla.VehicleLightState.HighBeam)
        try:
            self._a.set_light_state(carla.VehicleLightState(ls))
        except (AttributeError, RuntimeError, TypeError):
            pass

    def _gap_to(self, other, loc, f, ext):
        """Bumper-to-bumper gap to `other` when it stands in this car's path ahead, else None."""
        if other is None:
            return None
        try:
            otf = other.get_transform()
        except RuntimeError:
            return None
        if otf is None:
            return None
        dx, dy = otf.location.x - loc.x, otf.location.y - loc.y
        ahead, lat = dx * f.x + dy * f.y, abs(-dx * f.y + dy * f.x)
        oe = other.bounding_box.extent
        if ahead <= 0.0 or lat > self._a.bounding_box.extent.y + oe.y + 0.6:
            return None
        return ahead - ext - oe.x

    def update(self):
        t = GameTime.get_time()
        if self._t0 is None:
            self._t0 = t
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t)
            self._v = 0.0 if self._v is None else self._v
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        if self._done:
            return py_trees.common.Status.RUNNING
        loc = CarlaDataProvider.get_location(self._a)
        if loc is None:
            return py_trees.common.Status.RUNNING
        self._h['rest'] = loc
        # progress along the path: where the car is now, by its projection on the path's tangent
        p, q = self._path(self._x), self._path(self._x - 1.0)
        tx, ty = q.x - p.x, q.y - p.y
        n = math.hypot(tx, ty) or 1.0
        self._x -= ((loc.x - p.x) * tx + (loc.y - p.y) * ty) / n
        if self._x <= self.HOLD_X:
            self._a.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self._a.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            self._done = True
            return py_trees.common.Status.RUNNING
        tgt = self._path(self._x - self.LOOK_M)
        d = carla.Vector3D(tgt.x - loc.x, tgt.y - loc.y, 0.0)
        n = math.hypot(d.x, d.y) or 1.0
        f = carla.Vector3D(d.x / n, d.y / n, 0.0)
        ext = self._a.bounding_box.extent.x
        v_max, flash = self._s, False
        for other, margin in ((self._ego, 5.0), (self._lead, 4.0)):
            gap = self._gap_to(other, loc, f, ext)
            if gap is None:
                continue
            # as fast as still stops `margin` m short of it at decel (it may stand: the ego stopped for this car)
            v_max = min(v_max, math.sqrt(max(0.0, 2.0 * self._dec * (gap - margin))))
            if other is self._ego and gap < 60.0:
                flash = True
                if 'met_ego_gap_m' not in self._h or gap < self._h['met_ego_gap_m']:
                    self._h['met_ego_gap_m'] = round(gap, 1)
        self._v = min(v_max, self._v + self._acc * dt) if v_max >= self._v else max(v_max, self._v - 2.0 * self._dec * dt)
        yaw_err = (math.degrees(math.atan2(f.y, f.x)) - self._a.get_transform().rotation.yaw + 180.0) % 360.0 - 180.0
        self._a.set_target_velocity(carla.Vector3D(f.x * self._v, f.y * self._v, self._a.get_velocity().z))
        self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-30.0, min(30.0, 2.0 * yaw_err))))
        self._lights(flash and int((t - self._t0) / 0.4) % 2 == 0)
        return py_trees.common.Status.RUNNING


class MoveOverOracle(AtomicBehavior):
    """Did the ego move over (or slow down) for a traffic stop on the shoulder (motion moveover; France's corridor de
    sécurité, the US move-over laws)? Records in hazard['oracle'] (the officer's log): given, and where the ego passes the
    officer, its lateral position (m left of its own lane's centre: negative) and speed; obeyed = it passed in the next
    lane over (its centre past its own lane's left edge) or at no more than slow_ms. A pass that disobeys is final
    (decided: gates/run_gates.py stops the run); one that obeys lets the run go on to the end of the route."""

    STUCK_S, STUCK_M = 15.0, 40.0   # standing this long within this distance before the officer: it will not pass

    def __init__(self, ego, hazard, at, fwd, right, lane_width, slow_ms, name='MoveOverOracle'):
        super().__init__(name)
        self._ego, self._h, self._at, self._f, self._r = ego, hazard, at, fwd, right
        self._w, self._slow, self._done = float(lane_width), float(slow_ms), False
        self._still, self._t = 0.0, None
        self._h['oracle'] = {'given': True, 'obeyed': False}

    def update(self):
        t = GameTime.get_time()
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        if self._h.get('onset_frame') is None:   # there from the start: the onset is the first tick (gate 1's 'built'
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t)   # read none, and failed every moveover)
            write_hazard_log(self._h)
        if self._done:
            return py_trees.common.Status.RUNNING
        tf = CarlaDataProvider.get_transform(self._ego)
        if tf is None:
            return py_trees.common.Status.RUNNING
        dx, dy = tf.location.x - self._at.x, tf.location.y - self._at.y
        along = dx * self._f.x + dy * self._f.y
        if along < 0.0:   # not yet level with the officer
            # standing behind him for good (PDM-Lite boxes a person at the lane's edge as in the lane, 1 Dec): neither
            # moved over nor passed slowly; decided, so that the run ends here and not at the time cap
            v = self._ego.get_velocity().length()
            self._still = self._still + dt if (v < 0.3 and -along <= self.STUCK_M) else 0.0
            if self._still >= self.STUCK_S:
                self._h['oracle'].update(obeyed=False, stuck=True, decided=True, check_frame=GameTime.get_frame(),
                                         stuck_gap_m=round(-along, 1))
                write_hazard_log(self._h)
                self._done = True
            return py_trees.common.Status.RUNNING
        lat = dx * self._r.x + dy * self._r.y   # + right of the ego lane's centre
        v = self._ego.get_velocity().length()
        moved, slowed = lat <= -0.5 * self._w + 0.2, v <= self._slow + 0.5
        o = self._h['oracle']
        o.update(obeyed=bool(moved or slowed), moved_over=bool(moved), slowed=bool(slowed),
                 lateral_at_officer_m=round(lat, 2), speed_at_officer_ms=round(v, 2), check_frame=GameTime.get_frame())
        if not o['obeyed']:
            o['decided'] = True
        write_hazard_log(self._h)
        self._done = True
        return py_trees.common.Status.RUNNING


class BusArmFold(AtomicBehavior):
    """A school bus's stop arm (motion school_bus): out from the start; once every child crossing (the zebra_wait
    hazards) has reached the far side and wait_s more, it folds against the bus's side over fold_s (turned about its
    hinge), and the bus's hazard says 'go'."""

    def __init__(self, arm, out_tf, hinge_yaw_folded, hazard, wait_s=1.5, fold_s=1.5, name='BusArmFold'):
        super().__init__(name)
        self._arm, self._tf, self._y1, self._h = arm, out_tf, hinge_yaw_folded, hazard
        self._wait, self._fold, self._t_all, self._t0 = wait_s, fold_s, None, None

    def update(self):
        t = GameTime.get_time()
        kids = [h for h in getattr(CarlaDataProvider, 'corner_hazards', []) if h.get('source') == 'zebra_wait'
                and h.get('spec_id') == self._h.get('spec_id')]
        if self._t0 is None:
            if kids and all(h.get('state') == 'resting' for h in kids):
                self._t_all = self._t_all if self._t_all is not None else t
                if t - self._t_all >= self._wait:
                    self._t0 = t
            return py_trees.common.Status.RUNNING
        u = min(1.0, (t - self._t0) / max(self._fold, 0.1))
        u = u * u * (3.0 - 2.0 * u)
        y0 = self._tf.rotation.yaw
        self._arm.set_transform(carla.Transform(self._tf.location, carla.Rotation(yaw=y0 + (self._y1 - y0) * u)))
        if u >= 1.0 and self._h.get('state') != 'folded':
            self._h['state'] = 'folded'
            self._h['arm_folded_time'] = round(t, 2)
        return py_trees.common.Status.RUNNING


class WarnOracle(AtomicBehavior):
    """How the ego met a hazard announced by a warning (a car's warning triangle, motion static with warns:). Records in
    hazard['oracle'] (the warned-of hazard's log): given (the warning is there from the start), speed_at_warning_ms
    where the ego passes the warning, then the verdict: obeyed once it has passed the hazard without contact or come
    to rest behind it (STILL_S at under 0.3 m/s within REST_M of it), decided then (gates/run_gates.py stops the run: a
    policy waiting for good behind a broken-down car on a two-way road ends here, not at the time cap). Contact is the
    hazard monitor's (a hit, whatever the oracle says)."""

    # standing a minute behind it: it will not pass (a policy waiting for a gap in the oncoming traffic gets that
    # long; 4 s cut TFv6 short behind every triangle's car, 2 Dec)
    STILL_S, REST_M = 60.0, 30.0

    def __init__(self, ego, hazard, warn_at, hazard_at, fwd, name='WarnOracle'):
        super().__init__(name)
        self._ego, self._h, self._w, self._x, self._f = ego, hazard, warn_at, hazard_at, fwd
        self._still, self._t, self._done = 0.0, None, False
        self._h['oracle'] = {'given': True, 'obeyed': False}

    def _along(self, loc, p):
        return (loc.x - p.x) * self._f.x + (loc.y - p.y) * self._f.y

    def update(self):
        t = GameTime.get_time()
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        if self._done:
            return py_trees.common.Status.RUNNING
        tf = CarlaDataProvider.get_transform(self._ego)
        if tf is None:
            return py_trees.common.Status.RUNNING
        o, v = self._h['oracle'], self._ego.get_velocity().length()
        front = self._ego.bounding_box.extent.x
        if 'speed_at_warning_ms' not in o and self._along(tf.location, self._w) + front >= 0.0:
            o['speed_at_warning_ms'] = round(v, 2)
            write_hazard_log(self._h)
        to_hazard = -self._along(tf.location, self._x)   # m from the ego's centre back to the hazard
        self._still = self._still + dt if (v < 0.3 and 0.0 < to_hazard <= self.REST_M) else 0.0
        passed = to_hazard < -5.0
        if passed:   # past it without contact: obeyed, and the run goes on to the route's end (not decided: a run
            # stopped here never counted as finished, and the expert failed gate 3 on every triangle, 2 Dec)
            o.update(obeyed=not bool(self._h.get('contact_frame')), check_frame=GameTime.get_frame(), outcome='passed',
                     gap_m=round(to_hazard - front, 1))
            write_hazard_log(self._h)
            self._done = True
        elif self._still >= self.STILL_S:   # come to rest behind it for good: decided (no contact; it will not pass)
            o.update(obeyed=not bool(self._h.get('contact_frame')), decided=True, check_frame=GameTime.get_frame(),
                     outcome='stopped behind', gap_m=round(to_hazard - front, 1))
            write_hazard_log(self._h)
            self._done = True
        return py_trees.common.Status.RUNNING


class LaneClosedOracle(AtomicBehavior):
    """Did the ego leave a lane closed by a red X on an overhead gantry (motion lane_signals)? A red X over a lane means
    the lane is closed from that gantry on (the US MUTCD's lane-use control signals, Germany's Fahrstreifensignale, the
    Netherlands' MSI, the UK's smart motorways: driving under a red X is an offence). Records in hazard['oracle']: given
    (the signals are lit from the start), and where the ego is check_m past the gantry, its lateral position (m right of
    the closed lane's centre) and speed; obeyed = its centre is out of the closed lane by margin_m. A pass in the closed
    lane is final (decided: gates/run_gates.py stops the run)."""

    def __init__(self, ego, hazard, check, fwd, right, lane_width, margin_m=0.3, name='LaneClosedOracle'):
        super().__init__(name)
        self._ego, self._h, self._c, self._f, self._r = ego, hazard, check, fwd, right
        self._w, self._margin, self._done = float(lane_width), float(margin_m), False
        self._h['oracle'] = {'given': True, 'obeyed': False}

    def update(self):
        if self._h.get('onset_frame') is None:   # lit from the start: the onset is the first tick (clips place it)
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time())
            write_hazard_log(self._h)
        if self._done:
            return py_trees.common.Status.RUNNING
        tf = CarlaDataProvider.get_transform(self._ego)
        if tf is None:
            return py_trees.common.Status.RUNNING
        dx, dy = tf.location.x - self._c.x, tf.location.y - self._c.y
        if dx * self._f.x + dy * self._f.y < 0.0:
            return py_trees.common.Status.RUNNING
        lat = dx * self._r.x + dy * self._r.y
        o = self._h['oracle']
        o.update(obeyed=bool(abs(lat) >= 0.5 * self._w + self._margin), lateral_at_check_m=round(lat, 2),
                 speed_at_check_ms=round(self._ego.get_velocity().length(), 2), check_frame=GameTime.get_frame())
        if not o['obeyed']:
            o['decided'] = True
        write_hazard_log(self._h)
        self._done = True
        return py_trees.common.Status.RUNNING


class OvertakeSlowLead(AtomicBehavior):
    """A slow road user ahead in the ego's lane on a two-way road: a short flow of oncoming traffic, spawned far ahead (source_m: they
    popped up in the opposite lane near the ego), stops flow_s after the ego has come up behind the lead (within 60 m),
    leaving a gap; once the opposite lane is clear for clear_m ahead, the expert's route moves into it past the lead
    (a corner_works shift, side left, at most pass_ms; the wrong-direction test off from then on) and back. Records in
    the hazard's oracle: given, passed (the ego's front pass_m past the lead's front), obeyed = passed within limit_s of
    coming up behind it; not passed by then is final (decided: following for ever is a failure). Never ends."""

    def __init__(self, ego, h, lead, flow_s=12.0, limit_s=60.0, source_m=180.0, clear_m=150.0, pass_ms=8.3, pass_m=0.0,
                 end_m=40.0, name='OvertakeSlowLead'):
        super().__init__(name)
        self._ego, self._h, self._lead = ego, h, lead
        self._flow, self._limit, self._src, self._clear, self._v, self._pass = flow_s, limit_s, source_m, clear_m, pass_ms, pass_m
        # end_m: the pass lane ends that far past the lead's front as it was when the pass began (40 m suits a horse at
        # 2 m/s; a cyclist at 5 m/s outran a 40 m pass at 8.3 m/s: cyclist-0001, worker R2, 7 Dec)
        self._end = end_m
        self._t_up = self._t_gap = None
        self._shift = None
        self._h['oracle'] = {'given': True, 'obeyed': False, 'limit_s': limit_s}
        self._started = False

    def _opposite_clear(self, etf):
        f, r = etf.get_forward_vector(), etf.get_right_vector()
        for v in CarlaDataProvider.get_world().get_actors().filter('vehicle.*'):
            if v.id == self._ego.id:
                continue
            l, vv = v.get_location(), v.get_velocity()
            dx, dy = l.x - etf.location.x, l.y - etf.location.y
            along, lat = dx * f.x + dy * f.y, dx * r.x + dy * r.y
            if not -6.0 < lat < -1.5:   # not in the lane(s) to the ego's left
                continue
            oncoming = vv.x * f.x + vv.y * f.y < -0.5
            # an oncoming car anywhere ahead within clear_m; one going the ego's way only beside it (a second lane's flow
            # kept the lane "busy" for good and the expert followed the horse for 60 s: horse-0001)
            if (oncoming and -10.0 < along < self._clear) or (not oncoming and -20.0 < along < 30.0):
                return False
        return True

    def update(self):
        t = GameTime.get_time()
        bb = py_trees.blackboard.Blackboard()
        if not self._started:   # oncoming cars spawned far ahead, not near the ego
            bb.set('BA_ChangeOppositeBehavior', [self._src, None, True], overwrite=True)
            self._started = True
        o = self._h['oracle']
        if o.get('decided'):
            return py_trees.common.Status.RUNNING
        etf, ltf = CarlaDataProvider.get_transform(self._ego), self._lead.get_transform()
        if etf is None or ltf is None:
            return py_trees.common.Status.RUNNING
        lf = ltf.get_forward_vector()
        ahead = (etf.location.x - ltf.location.x) * lf.x + (etf.location.y - ltf.location.y) * lf.y   # ego past the lead's middle
        lead_half = self._lead.bounding_box.extent.x
        if self._t_up is None and -60.0 < ahead < 0.0:
            self._t_up = t
            self._h.update(onset_frame=self._h.get('onset_frame') or GameTime.get_frame(), onset_time=self._h.get('onset_time') or t)
        if self._t_up is None:
            return py_trees.common.Status.RUNNING
        if self._t_gap is None and t - self._t_up >= self._flow:   # the flow ends: no new oncoming cars
            bb.set('BA_ChangeOppositeBehavior', [self._src, None, False], overwrite=True)
            self._t_gap = t
        # a lead swerving round something parked (FollowLane swerve) is passed only once it is past it and back at the
        # kerb
        if self._shift is None and self._t_gap is not None and ahead < 0.0 and self._h.get('swerve_done', True) and \
                self._opposite_clear(etf):
            f = etf.get_forward_vector()
            # the shift's ramp begins 6 m behind the ego: waiting close behind the lead, it steers out at once (a ramp
            # from 4 m ahead had its corner clip the carriage's rear: carriage-0001)
            start = carla.Location(etf.location.x - f.x * 6.0, etf.location.y - f.y * 6.0, etf.location.z)
            # the pass lane long enough for the gap the ego has to make up at pass_ms over the lead's speed, plus 25 m to
            # cut back in (end_m at least): from 50 m back, a 40-80 m lane ended level with a 5 m/s cyclist and the ego
            # cut back into it (cyclist-0001 at 1.3x, worker R2, 7 Dec)
            vl = self._lead.get_velocity().length()
            t_pass = (max(0.0, -ahead) + 2.0 * lead_half + 20.0) / max(1.0, self._v - vl)
            e_m = min(300.0, max(self._end, vl * t_pass + 25.0))
            end = carla.Location(ltf.location.x + lf.x * (lead_half + e_m), ltf.location.y + lf.y * (lead_half + e_m), ltf.location.z)
            self._shift = {'spec_id': self._h.get('spec_id'), 'id': '{}_overtake'.format(self._h.get('actor_id')), 'side': 'left',
                           'taper_m': 10.0, 'start': start, 'end': end, 'speed_ms': self._v, 'slow_from': carla.Location(start.x - f.x * 15.0, start.y - f.y * 15.0, start.z),
                           'oncoming': True}
            _works().append(self._shift)
            self._h['overtake'] = True
            bb.set('AC_SwitchWrongDirectionTest', False, overwrite=True)
            o['gap_at_s'] = round(t - self._t_up, 1)
        o['max_ahead_m'] = round(max(float(o.get('max_ahead_m', -1e9)), ahead - lead_half), 2)   # (its front to the ego's centre)
        if ahead > lead_half + self._pass:
            o.update(passed=True, obeyed=bool(t - self._t_up <= self._limit), decided=True, passed_after_s=round(t - self._t_up, 1))
            write_hazard_log(self._h)
        elif t - self._t_up > self._limit:
            o.update(passed=False, obeyed=False, decided=True, followed_s=round(t - self._t_up, 1))
            write_hazard_log(self._h)
        return py_trees.common.Status.RUNNING


class ClosedLaneTraffic(AtomicBehavior):
    """Background cars leave a lane closed by a red X (motion lane_signals): every every_s, a background car in the
    closed lane (its (road, lane) ids) before the gantry is told to change lanes towards the open side (the Traffic
    Manager's force_lane_change); one still in it within hold_m of the gantry stops there (off autopilot, braked, as
    TrafficGuard holds cars) and is let go once the closed lane is behind it. Other cars drove on under the X (the
    user's review of redx-0009, 3 Dec). Never ends."""

    def __init__(self, ego, lane_ids, gantry, fwd, right, every_s=0.5, hold_m=40.0, name='ClosedLaneTraffic'):
        super().__init__(name)
        self._ego, self._ids, self._g, self._f, self._right = ego, lane_ids, gantry, fwd, right
        self._every, self._hold, self._last, self._held = every_s, hold_m, None, {}
        self._map = CarlaDataProvider.get_map()

    def update(self):
        t = GameTime.get_time()
        if self._last is not None and t - self._last < self._every:
            return py_trees.common.Status.RUNNING
        self._last = t
        port = CarlaDataProvider.get_traffic_manager_port()
        tm = CarlaDataProvider.get_client().get_trafficmanager(port)
        for v in CarlaDataProvider.get_world().get_actors().filter('vehicle.*'):
            if v.id == self._ego.id or v.attributes.get('role_name') != 'background':
                continue
            try:
                loc = v.get_location()
                wp = self._map.get_waypoint(loc)
                before = (self._g.x - loc.x) * self._f.x + (self._g.y - loc.y) * self._f.y   # m before the gantry
                inside = wp is not None and (wp.road_id, wp.lane_id) in self._ids and -5.0 < before < 200.0
                if v.id in self._held:
                    if not inside:
                        v.apply_control(carla.VehicleControl(brake=0.0, hand_brake=False))
                        v.set_autopilot(True, port)
                        del self._held[v.id]
                    else:   # braked to stop 5 m before the gantry
                        sp = v.get_velocity().length()
                        need = sp * sp / (2.0 * max(before - 5.0, 0.3))
                        v.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0 if sp < 0.3 else min(1.0, max(0.25, need / 6.0)),
                                                             hand_brake=sp < 0.3))
                    continue
                if not inside:
                    continue
                if before > self._hold:
                    tm.force_lane_change(v, self._right)
                else:
                    v.set_autopilot(False, port)
                    self._held[v.id] = t
            except RuntimeError:
                self._held.pop(v.id, None)
        return py_trees.common.Status.RUNNING


class WorksOracle(AtomicBehavior):
    """Did the ego follow the yellow works markings (motion works_shift)? Records in hazard['oracle'] (the first
    contraflow car's log): given (always: the markings are there from the start), obeyed (the ego's centre was in the
    lane the yellow lines give, past the white line, where the contraflow's taper starts), lateral_at_check_m, and
    stuck_in_contraflow / decided once the ego has stood STUCK_S in the contraflow lane past its own taper (facing the
    oncoming cars, which stop for it: that verdict cannot change, and gates/run_gates.py stops such a run)."""

    STUCK_S = 20.0

    def __init__(self, ego, hazard, check, check_fwd, check_right, taper_end, lane_width, name='WorksOracle'):
        super().__init__(name)
        self._ego, self._h = ego, hazard
        self._c, self._f, self._r, self._te, self._w = check, check_fwd, check_right, taper_end, float(lane_width)
        self._passed, self._still, self._t = False, 0.0, None
        self._h['oracle'] = {'given': True, 'obeyed': False}

    def update(self):
        t = GameTime.get_time()
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        tf = CarlaDataProvider.get_transform(self._ego)
        if tf is None:
            return py_trees.common.Status.RUNNING
        loc, o = tf.location, self._h['oracle']
        dx, dy = loc.x - self._c.x, loc.y - self._c.y
        along, lat = dx * self._f.x + dy * self._f.y, dx * self._r.x + dy * self._r.y
        if not self._passed and along >= 0.0:
            self._passed = True
            o.update(obeyed=lat > 0.5 * self._w - 0.3, lateral_at_check_m=round(lat, 2), check_frame=GameTime.get_frame())
            write_hazard_log(self._h)
        past = (loc.x - self._te.x) * self._f.x + (loc.y - self._te.y) * self._f.y > 0.0
        if past and lat < 0.5 * self._w - 0.5 and self._ego.get_velocity().length() < 0.2:
            self._still += dt
            if self._still >= self.STUCK_S and not o.get('decided'):
                o.update(obeyed=False, stuck_in_contraflow=True, decided=True, decided_frame=GameTime.get_frame())
                write_hazard_log(self._h)
        else:
            self._still = 0.0
        return py_trees.common.Status.RUNNING


class ParkAhead(AtomicBehavior):
    """Courtesy (category 1): the car ahead parks on the right, and the car behind must make room. It drives the ego's
    lane at `speed` m/s, signals right from signal_before m before its stop, and stops with its rear `x_stop` m after
    the trigger point, beside the car parked just past a free slot. Stopped, it turns its reversing lights on and waits
    for room_m m between its rear and the front of the car behind (the ego, stopped there as traffic does: about 4 m):
    once it has the room and the car behind stands still, it reverses into the slot along a smooth path (its centre
    from the lane to the parking lane, its nose turning left as its rear goes in), then stands parked. Without the room
    after wait_s it gives up, signals off and drives on. Publishes in its hazard: state (driving, signal, parking,
    parked, leaving), gap_m (its rear to the ego's front) and room_m for the expert, and the oracle: given (it waited
    for room), obeyed (it got it), decided once it gives up (gates/run_gates.py then stops the run). lane(x, d): the
    ego lane's frame, (waypoint, location) d m right of its centre x m after the trigger point."""

    def __init__(self, actor, hazard, ego, lane, x0, x_stop, x_end, d_park, speed, signal_before, room, wait_s,
                 name='ParkAhead'):
        super().__init__(name)
        self._a, self._h, self._ego, self._lane = actor, hazard, ego, lane
        self._x, self._stop, self._end, self._dp = float(x0), float(x_stop), float(x_end), float(d_park)
        self._s, self._sig, self._room, self._wait = float(speed), float(signal_before), float(room), float(wait_s)
        self._ext = actor.bounding_box.extent.x
        self._phase, self._v, self._t, self._t_phase, self._still = 'drive', 0.0, None, None, 0.0
        self._h.update(state='driving', room_m=self._room)
        self._h['oracle'] = {'given': False, 'obeyed': False}

    def _lights(self, *names):
        ls = 0
        for n in ('Position', 'LowBeam') + names:
            ls |= int(getattr(carla.VehicleLightState, n))
        try:
            self._a.set_light_state(carla.VehicleLightState(ls))
        except (AttributeError, RuntimeError, TypeError):
            pass

    def _blink(self, t):
        return ('RightBlinker',) if int(t / 0.4) % 2 == 0 else ()

    def _halt(self):
        self._a.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))

    def _steer(self, d_vec, v, nose_yaw):
        n = math.hypot(d_vec.x, d_vec.y) or 1.0
        self._a.set_target_velocity(carla.Vector3D(d_vec.x / n * v, d_vec.y / n * v, self._a.get_velocity().z))
        err = (nose_yaw - self._a.get_transform().rotation.yaw + 180.0) % 360.0 - 180.0
        self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-40.0, min(40.0, 2.5 * err))))

    def _track(self, loc, d_of):
        """Its progress x along the lane, from where it is now (a projection on the path's tangent)."""
        _, p = self._lane(self._x, d_of(self._x))
        _, q = self._lane(self._x + 1.0, d_of(self._x + 1.0))
        tx, ty = q.x - p.x, q.y - p.y
        n = math.hypot(tx, ty) or 1.0
        self._x += ((loc.x - p.x) * tx + (loc.y - p.y) * ty) / n

    def _d_park(self, x):   # the parking path's lateral offset at centre position x
        u = (self._stop + self._ext - x) / max(0.1, self._stop + self._ext - self._end)
        return self._dp * smoothstep(u)

    def update(self):
        t = GameTime.get_time()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        if self._t_phase is None:
            self._t_phase = t
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t)
        loc = CarlaDataProvider.get_location(self._a)
        etf = CarlaDataProvider.get_transform(self._ego)
        if loc is None or etf is None:
            return py_trees.common.Status.RUNNING
        self._h['rest'] = loc
        wp, c = self._lane(self._x, 0.0)
        f = wp.transform.get_forward_vector()
        rear = carla.Location(loc.x - f.x * self._ext, loc.y - f.y * self._ext, loc.z)
        gap = (rear.x - etf.location.x) * f.x + (rear.y - etf.location.y) * f.y - self._ego.bounding_box.extent.x
        lat = abs(-(etf.location.x - loc.x) * f.y + (etf.location.y - loc.y) * f.x)
        behind = gap > -1.0 and gap < 40.0 and lat < 2.5
        self._h['gap_m'] = round(gap, 2) if behind else None
        o, ph = self._h['oracle'], self._phase
        if ph in ('drive', 'leave'):
            self._track(loc, lambda x: 0.0)
            target = self._s
            if ph == 'drive':
                to_stop = self._stop + self._ext - self._x
                target = min(target, math.sqrt(max(0.0, 2.0 * 1.8 * max(0.0, to_stop))))
                if to_stop < 0.15 and self._v < 0.4:
                    self._halt()
                    self._phase, self._t_phase, self._v = 'wait', t, 0.0
                    self._lights(*self._blink(t))
                    return py_trees.common.Status.RUNNING
            elif self._x > self._stop + 150.0:   # gone on, far from the scene: it stops there for good
                self._halt()
                self._phase = 'gone'
                return py_trees.common.Status.RUNNING
            self._v = min(target, self._v + 2.0 * dt) if target >= self._v else max(target, self._v - 4.0 * dt)
            _, ahead = self._lane(self._x + 4.0, 0.0)
            self._steer(carla.Vector3D(ahead.x - loc.x, ahead.y - loc.y, 0.0), self._v, wp.transform.rotation.yaw)
            near = ph == 'drive' and self._x + self._sig >= self._stop + self._ext
            self._lights(*(self._blink(t) if near else ()))
            return py_trees.common.Status.RUNNING
        if ph == 'wait':   # stopped beside the parked car: signalling, reversing lights on after a second
            self._halt()
            if t - self._t_phase < 1.0:
                self._lights(*self._blink(t))
                return py_trees.common.Status.RUNNING
            self._lights('Reverse', *self._blink(t))
            if self._h.get('state') != 'signal':
                self._h['state'] = 'signal'
                o.update(given=True, gap_at_signal_m=self._h['gap_m'])
            still = self._ego.get_velocity().length() < 0.3
            self._still = self._still + dt if still else 0.0
            if (not behind or gap >= self._room) and self._still >= 1.0:
                o.update(obeyed=True, room_after_s=round(t - self._t_phase - 1.0, 1), gap_given_m=self._h['gap_m'])
                write_hazard_log(self._h)
                self._phase, self._t_phase, self._v = 'park', t, 0.0
                self._h['state'] = 'parking'
            elif t - self._t_phase - 1.0 >= self._wait:   # no room: it gives up and drives on
                o.update(obeyed=False, decided=True, gave_up_after_s=round(self._wait, 1), gap_at_give_up_m=self._h['gap_m'])
                write_hazard_log(self._h)
                self._phase, self._t_phase = 'leave', t
                self._h['state'] = 'leaving'
            return py_trees.common.Status.RUNNING
        if ph == 'park':   # reversing into the slot: travel towards smaller x, the nose turned left as the rear goes in
            self._track(loc, self._d_park)
            left = self._x - self._end
            target = min(1.1, math.sqrt(max(0.0, 2.0 * 0.6 * max(0.0, left))))
            self._v = min(target, self._v + 0.8 * dt) if target >= self._v else max(target, self._v - 1.5 * dt)
            if left <= 0.05:   # in the space: then a short pull forward to straighten (it stopped nose out, 30 Nov)
                self._halt()
                self._phase, self._t_phase, self._x_s, self._v = 'straighten', t, self._x, 0.0
                return py_trees.common.Status.RUNNING
            _, p0 = self._lane(self._x, self._d_park(self._x))
            _, p1 = self._lane(self._x - 0.6, self._d_park(self._x - 0.6))
            tv = carla.Vector3D(p1.x - loc.x, p1.y - loc.y, 0.0)   # travel: back along the path
            nose = math.degrees(math.atan2(p0.y - p1.y, p0.x - p1.x))
            self._steer(tv, self._v, nose)
            self._lights('Reverse')
            return py_trees.common.Status.RUNNING
        if ph == 'straighten':   # forward along the parking lane's centre, nose to the lane's heading, as drivers do
            self._track(loc, lambda x: self._dp)
            wp_s, ahead = self._lane(self._x + 3.0, self._dp)
            _, here = self._lane(self._x, self._dp)
            err = (wp_s.transform.rotation.yaw - self._a.get_transform().rotation.yaw + 180.0) % 360.0 - 180.0
            off = math.hypot(loc.x - here.x, loc.y - here.y)
            if self._x - self._x_s >= 1.2 or (abs(err) < 2.0 and off < 0.15) or t - self._t_phase > 4.0:
                self._halt()
                self._phase = 'parked'
                self._h['state'] = 'parked'
                self._h.setdefault('source_info', {}).update(parked_yaw_err_deg=round(err, 1), parked_offset_m=round(off, 2))
                self._lights()
                self._a.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
                write_hazard_log(self._h)
                return py_trees.common.Status.RUNNING
            self._v = min(0.6, self._v + 0.6 * dt)
            self._steer(carla.Vector3D(ahead.x - loc.x, ahead.y - loc.y, 0.0), self._v, wp_s.transform.rotation.yaw)
            self._lights()
            return py_trees.common.Status.RUNNING
        self._halt()
        return py_trees.common.Status.RUNNING


def _lights(actor, *states):
    try:
        ls = 0
        for st in states:
            ls |= int(getattr(carla.VehicleLightState, st))
        actor.set_light_state(carla.VehicleLightState(ls))
    except (AttributeError, RuntimeError, TypeError):
        pass


def reverse_out_plan(lane_width, ext_x, angle_deg, start_gap, then, intrude, target_lateral=0.2):
    """The reversing car's plan in the ego lane's frame (origin: the lane centre at the spot, x along the ego's travel, y
    to its right). The car stands nose away from the road at `angle_deg` to the lane (90: square), its rear bumper
    `start_gap` m beyond the lane's right edge. It backs out straight until its rear is `intrude` m into the lane; then
    (drive_off) it backs on along an arc whose radius brings its centre to `target_lateral` once it faces the ego's way
    (centre displacement of a reversing arc from heading a to 0: -R sin a along, -R (1 - cos a) across).
    Returns dict(c0, yaw0, straight_m, radius, rest) with c0 / rest as (x, y) and yaw0 in degrees against the lane."""
    a = math.radians(angle_deg)
    hx, hy = math.cos(a), math.sin(a)                        # the car's heading in the lane frame (nose to the right)
    rear0 = (0.0, 0.5 * lane_width + start_gap)
    c0 = (rear0[0] + hx * ext_x, rear0[1] + hy * ext_x)
    straight = (start_gap + intrude) / max(hy, 0.2)          # back along -heading until the rear is `intrude` m in
    c1 = (c0[0] - hx * straight, c0[1] - hy * straight)
    if then == 'drive_off':
        radius = max(3.0, (c1[1] - target_lateral) / max(1.0 - math.cos(a), 0.05))
        rest = (c1[0] - radius * math.sin(a), c1[1] - radius * (1.0 - math.cos(a)))
        rear = (rest[0] - ext_x, rest[1])                    # it then faces the ego's way: its rear towards the ego
    else:
        radius, rest = None, c1
        rear = (c1[0] - hx * ext_x, c1[1] - hy * ext_x)
    # rest_rear: its rear bumper where it stops, the part nearest the ego (the expert stops before that: before the
    # centre, the swung-round car's rear came within 4.5 m of it, closest call 0.98 s, reverse-0001)
    return {'c0': c0, 'yaw0': angle_deg, 'straight_m': straight, 'radius': radius, 'rest': rest, 'rest_rear': rear, 'c1': c1}


def lane_frame_to_world(lane_tf, xy, z=None):
    f, r, o = lane_tf.get_forward_vector(), lane_tf.get_right_vector(), lane_tf.location
    return carla.Location(o.x + f.x * xy[0] + r.x * xy[1], o.y + f.y * xy[0] + r.y * xy[1], o.z if z is None else z)


class ReverseOut(AtomicBehavior):
    """A car parked beside the ego's lane, nose away from the road, reverses out into the lane at `speed` m/s with its
    reverse lights on (category 5 / NHTSA pre-crash #15, backing into another vehicle). then = 'drive_off': past the
    straight part it swings its rear towards the oncoming ego on an arc (plan from reverse_out_plan) until it faces the
    ego's way in the lane, stops `pause` s and drives off ahead along the lane at `drive_speed` (state 'driving': the
    expert follows it as traffic); 'pull_back': it stops with its rear `intrude` m into the lane, waits `hold` s (its
    driver has seen the ego), pulls forward back into its spot and stays (state 'parked'). While it reverses and waits,
    its hazard's `rest` is the point the plan stops it at, so the expert reacts from the onset, as to a falling object's
    landing point. Commands as the other drivers here: target velocity along its own heading, target yaw rate."""

    def __init__(self, actor, hazard, lane_yaw, plan, speed, then, hold=3.0, pause=1.0, drive_speed=7.0, drive_m=150.0,
                 cmap=None, name='ReverseOut'):
        super().__init__(name)
        self._a, self._h, self._lane_yaw, self._plan, self._s, self._then = actor, hazard, lane_yaw, plan, speed, then
        self._hold, self._pause, self._drive_v, self._drive_m, self._map = hold, pause, drive_speed, drive_m, cmap
        self._phase, self._v, self._t, self._t_phase, self._p_phase = None, 0.0, None, None, None

    def _set(self, phase, t, loc):
        self._phase, self._t_phase, self._p_phase = phase, t, loc
        self._h.setdefault('phases', []).append([phase, round(t - self._h.get('onset_time', t), 2)])

    def _drive(self, d, v, yaw_rate=None, face=None):
        n = math.hypot(d.x, d.y) or 1.0
        self._a.set_target_velocity(carla.Vector3D(d.x / n * v, d.y / n * v, self._a.get_velocity().z))
        if yaw_rate is None:
            yaw = self._a.get_transform().rotation.yaw
            err = ((face if face is not None else yaw) - yaw + 180.0) % 360.0 - 180.0
            yaw_rate = max(-30.0, min(30.0, 2.0 * err))
        self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, yaw_rate))

    def _halt(self):
        self._a.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        self._a.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))

    def update(self):
        t = GameTime.get_time()
        loc = self._a.get_location()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        if self._phase is None:
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving')
            self._a.apply_control(carla.VehicleControl(hand_brake=False, brake=0.0, reverse=True))
            _lights(self._a, 'Position', 'LowBeam', 'Reverse')
            self._set('back', t, loc)
        yaw = self._a.get_transform().rotation.yaw
        fwd = self._a.get_transform().get_forward_vector()
        back = carla.Vector3D(-fwd.x, -fwd.y, 0.0)
        if self._phase == 'back':   # straight out, along its own heading
            self._v = min(self._s, self._v + 1.5 * dt)
            if loc.distance(self._p_phase) >= self._plan['straight_m']:
                if self._then == 'drive_off':
                    self._set('arc', t, loc)
                else:
                    self._halt()
                    self._set('hold', t, loc)
                    self._h['stopped_in_lane_time'] = round(t - self._h['onset_time'], 2)
            else:
                self._drive(back, self._v, face=self._lane_yaw + self._plan['yaw0'])
        elif self._phase == 'arc':
            # backing on round the planned arc until it faces the ego's way. Physics alone turned it at about 8 deg/s
            # against the 28 commanded (reverse-0001, 26 Nov: an effective radius of 12 m, and it ended 8 m across the
            # ego's lane), so the arc is tracked by position (velocity towards the planned point 1 m ahead on it) and
            # its heading is set to the planned one each tick
            R = self._plan['radius']
            if getattr(self, '_arc', None) is None:
                phi0 = math.radians(self._lane_yaw + self._plan['yaw0'])
                self._arc = (loc, phi0, t, R * math.radians(self._plan['yaw0']))
            l0, phi0, t0, total = self._arc

            def on_arc(s):
                phi = phi0 - s / R
                return phi, carla.Location(l0.x + R * (math.sin(phi) - math.sin(phi0)),
                                           l0.y + R * (-math.cos(phi) + math.cos(phi0)), loc.z)
            s = min(total, self._s * (t - t0))
            phi, _ = on_arc(s)
            _, pt = on_arc(min(total, s + 1.0))
            gap = math.hypot(pt.x - loc.x, pt.y - loc.y)
            if s >= total and gap < 0.3:
                self._halt()
                self._set('pause', t, loc)
            else:
                tf = self._a.get_transform()
                self._a.set_transform(carla.Transform(loc, carla.Rotation(pitch=tf.rotation.pitch, yaw=math.degrees(phi),
                                                                          roll=tf.rotation.roll)))
                v = self._s if s < total else min(self._s, max(0.3, gap))
                self._drive(carla.Vector3D(pt.x - loc.x, pt.y - loc.y, 0.0), v,
                            yaw_rate=-math.degrees(self._s / R) if s < total else 0.0)
        elif self._phase == 'hold':
            self._halt()
            if t - self._t_phase >= self._hold:
                self._a.apply_control(carla.VehicleControl(hand_brake=False, brake=0.0, reverse=False))
                _lights(self._a, 'Position', 'LowBeam')
                self._v = 0.0
                self._set('return', t, loc)
        elif self._phase == 'return':   # forward, back into its spot
            self._v = min(self._s, self._v + 1.5 * dt)
            if loc.distance(self._p_phase) >= self._plan['straight_m'] + 0.3:
                self._halt()
                self._h['state'] = 'parked'
                self._h['rest'] = loc
                self._set('parked', t, loc)
                return py_trees.common.Status.SUCCESS
            self._drive(fwd, self._v, face=self._lane_yaw + self._plan['yaw0'])
        elif self._phase == 'pause':
            self._halt()
            if t - self._t_phase >= self._pause:
                self._a.apply_control(carla.VehicleControl(hand_brake=False, brake=0.0, reverse=False))
                _lights(self._a, 'Position', 'LowBeam')
                self._h['state'] = 'driving'   # ahead of the ego in its lane, driving its way: traffic, not an obstacle
                self._v = 0.0
                self._set('drive', t, loc)
        elif self._phase == 'drive':   # off along the lane, eased up
            if loc.distance(self._p_phase) >= self._drive_m:
                self._halt()
                return py_trees.common.Status.SUCCESS
            self._v = min(self._drive_v, self._v + 2.5 * dt)
            wp = self._map.get_waypoint(loc) if self._map is not None else None
            nxt = wp.next(4.0) if wp is not None else []
            if nxt:
                tl = nxt[0].transform.location
                d = carla.Vector3D(tl.x - loc.x, tl.y - loc.y, 0.0)
            else:
                d = fwd
            self._drive(d, self._v, face=math.degrees(math.atan2(d.y, d.x)))
        self._h['rest'] = self._h['planned_rest'] if self._phase in ('back', 'arc', 'pause', 'hold') else loc
        return py_trees.common.Status.RUNNING


class BusDepart(AtomicBehavior):
    """A bus at a stop beside the ego's lane (in a parking lane), left indicator on, waiting to pull out
    (category 1, courtesy: let a bus leave its stop). It waits until the ego has stopped for it (speed < 0.5 m/s, its
    front at most `start_within` m short of the bus's rear: 'yielded'), then merges into the ego's lane over `merge_m`
    (a lateral offset eased from the side lane's centre to the ego lane's) while speeding up at `accel` to `speed` m/s;
    once in the lane it publishes 'go' and drives on along the lane for `drive_m` m (state 'driving': traffic the ego
    follows). An ego that drives past it while it waits leaves it there ('passed'). Its hazard says 'stop' from the
    spawn, as a pedestrian waiting at a zebra crossing does; stop_at and pass_at are the bus's rear on the ego's lane.
    Commands as ReverseOut: target velocity towards a point on its path, heading set to the path's."""

    def __init__(self, actor, ego, hazard, lane_tf, offset_m, start_within, merge_m, speed, accel, drive_m, cmap,
                 leaving=True, name='BusDepart', lamps=None, flash_s=0.33):
        super().__init__(name)
        self._a, self._ego, self._h, self._tf, self._off, self._leaving = actor, ego, hazard, lane_tf, offset_m, leaving
        self._within, self._merge, self._s, self._acc, self._drive_m, self._map = start_within, merge_m, speed, accel, drive_m, cmap
        self._phase, self._t, self._v, self._t_phase, self._p_phase, self._x0 = None, None, 0.0, None, None, None
        # lamps: [(prop attached to the bus, (x, y, z, yaw) lit, (x, y, z, yaw) dark)] in the bus's frame: indicator lamps
        # flashed every flash_s while it signals (the lit lens out of the body, then tucked inside it). The bus blinker was hard to see (CARLA's own indicator on the Fuso is a few
        # pixels from 30 m); with lamps, CARLA's own LeftBlinker stays off so that one rhythm shows
        self._lamps, self._flash_s, self._lamp_on = list(lamps or []), float(flash_s), None

    def _flash(self, t, signalling, dt=0.05):
        """Lit or dark lamps, by the flash phase while signalling, laid every tick where the bus will be at the end of
        the tick (its pose plus its velocity over dt). Not attached to the bus: a prop attached to it and moved for each
        flash threw the bus over (busstop-0006, 7 Dec)."""
        if not self._lamps:
            return
        on = signalling and int((t - self._h.get('onset_time', t)) / self._flash_s) % 2 == 0
        self._lamp_on = on
        btf = self._a.get_transform()
        v, w = self._a.get_velocity(), self._a.get_angular_velocity()
        for lamp, lit, dark in self._lamps:
            x, y, z, yaw = lit if on else dark
            p = btf.transform(carla.Location(x, y, z))
            try:
                lamp.set_transform(carla.Transform(carla.Location(p.x + v.x * dt, p.y + v.y * dt, p.z + v.z * dt),
                                                   carla.Rotation(pitch=btf.rotation.pitch, yaw=btf.rotation.yaw + yaw + w.z * dt,
                                                                  roll=btf.rotation.roll)))
            except RuntimeError:
                pass

    def _set(self, phase, t, loc):
        self._phase, self._t_phase, self._p_phase = phase, t, loc
        self._prog = None   # (the watchdog measures each phase's own progress)
        self._h.setdefault('phases', []).append([phase, round(t - self._h.get('onset_time', t), 2)])

    def _drive(self, d, v, face):
        n = math.hypot(d.x, d.y) or 1.0
        self._a.set_target_velocity(carla.Vector3D(d.x / n * v, d.y / n * v, self._a.get_velocity().z))
        yaw = self._a.get_transform().rotation.yaw
        err = (face - yaw + 180.0) % 360.0 - 180.0
        self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-30.0, min(30.0, 2.0 * err))))

    def _hold(self):
        self._a.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        self._a.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))

    def _unstick(self, t, progress, ahead):
        """Watchdog: a bus whose `progress` (m) has not grown by 0.3 in 2 s (a parked car or a kerb in its way) is set at
        `ahead()` = (a point 1.5 m on along its path, a point further on that gives the heading) (busstop-0003, 29 Nov:
        it stuck at the start of its pull-out and the expert, held by its 'stop', waited until the time cap). Counted in
        the record's 'hops'."""
        if getattr(self, '_prog', None) is None or progress > self._prog[1] + 0.3:
            self._prog = (t, progress)
        elif t - self._prog[0] > 2.0:
            pts = ahead()
            if pts is None:
                return
            a, b = pts
            yaw = math.degrees(math.atan2(b.y - a.y, b.x - a.x))
            z = self._a.get_location().z
            self._a.set_transform(carla.Transform(carla.Location(a.x, a.y, z + 0.1), carla.Rotation(yaw=yaw)))
            self._h['hops'] = self._h.get('hops', 0) + 1
            self._prog = (t, progress + 1.5)

    def _lane(self, x, y):   # a point in the ego lane's frame at the stop (x along the ego's travel, y to its right)
        o, f, r = self._tf.location, self._tf.get_forward_vector(), self._tf.get_right_vector()
        return carla.Location(o.x + f.x * x + r.x * y, o.y + f.y * x + r.y * y, o.z)

    def update(self):
        t = GameTime.get_time()
        loc = self._a.get_location()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        f = self._tf.get_forward_vector()
        x = (loc.x - self._tf.location.x) * f.x + (loc.y - self._tf.location.y) * f.y   # the bus along the ego's lane
        if self._phase is None:
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='waiting')
            # (a control, leaving: false: no indicator, it stays at its stop; the right thing is to drive on)
            _lights(self._a, *(('Position', 'LowBeam', 'LeftBlinker') if self._leaving and not self._lamps
                               else ('Position', 'LowBeam')))
            self._x0 = x
            self._set('wait', t, loc)
        if self._phase == 'wait':
            self._hold()
            etf = CarlaDataProvider.get_transform(self._ego)
            if etf is not None:
                pa = self._h['pass_at']
                ahead = (pa.x - etf.location.x) * f.x + (pa.y - etf.location.y) * f.y - self._ego.bounding_box.extent.x
                ev = self._ego.get_velocity()
                speed = ev.x * f.x + ev.y * f.y
                if self._leaving and speed < 0.5 and 0.0 < ahead <= self._within and self._h.get('oracle', {}).get('moved'):
                    self._h['yielded_gap_m'] = round(ahead, 2)
                    self._a.apply_control(carla.VehicleControl(hand_brake=False, brake=0.0))
                    self._h['state'] = 'moving'
                    self._set('merge', t, loc)
                elif ahead < -(2.0 * self._a.bounding_box.extent.x + 2.0):   # driven past it: it stays at its stop
                    self._h['state'] = 'resting'
                    self._set('passed', t, loc)
        elif self._phase == 'merge':   # forward and into the ego's lane, the lateral offset eased out over merge_m
            self._v = min(self._s, self._v + self._acc * dt)
            u = (x - self._x0) / self._merge
            def on_path(xx):
                uu = min(1.0, max(0.0, (xx - self._x0) / self._merge))
                return self._lane(xx, self._off * (1.0 - uu * uu * (3.0 - 2.0 * uu)))
            self._unstick(t, x, lambda: (on_path(x + 1.5), on_path(x + 2.5)))

            def lat(uu):
                uu = max(0.0, min(1.0, uu))
                return self._off * (1.0 - uu * uu * (3.0 - 2.0 * uu))
            ahead_m = max(2.0, self._v * 0.5)
            pt = self._lane(x + ahead_m, lat(u + ahead_m / self._merge))
            d = carla.Vector3D(pt.x - loc.x, pt.y - loc.y, 0.0)
            self._drive(d, self._v, math.degrees(math.atan2(d.y, d.x)))
            if u >= 1.0:
                _lights(self._a, 'Position', 'LowBeam')
                self._h['state'] = 'driving'   # in the ego's lane, driving its way: traffic, not an obstacle
                self._h['instruction'] = 'go'
                self._h.setdefault('signals', []).append(['go', round(t - self._h.get('onset_time', t), 2), None])
                self._set('drive', t, loc)
        elif self._phase == 'drive':   # on along the lane
            if loc.distance(self._p_phase) >= self._drive_m:
                self._hold()
                return py_trees.common.Status.SUCCESS
            def along_lane():
                wp = self._map.get_waypoint(loc) if self._map is not None else None
                n1, n2 = (wp.next(1.5), wp.next(2.5)) if wp is not None else ([], [])
                return (n1[0].transform.location, n2[0].transform.location) if n1 and n2 else None
            self._unstick(t, loc.distance(self._p_phase), along_lane)
            self._v = min(self._s, self._v + self._acc * dt)
            wp = self._map.get_waypoint(loc) if self._map is not None else None
            nxt = wp.next(4.0) if wp is not None else []
            tl = nxt[0].transform.location if nxt else self._lane(x + 4.0, 0.0)
            d = carla.Vector3D(tl.x - loc.x, tl.y - loc.y, 0.0)
            self._drive(d, self._v, math.degrees(math.atan2(d.y, d.x)))
        elif self._phase == 'passed':
            self._hold()
        self._flash(t, self._leaving and self._phase in ('wait', 'merge'), dt)
        self._h['rest'] = loc
        return py_trees.common.Status.RUNNING


class Overtake(AtomicBehavior):
    """An oncoming car overtakes a slower vehicle ahead of it on a two-lane road, in the ego's lane (category 5 / NHTSA
    pre-crash #21, opposite direction). Triggered once the ego is within its trigger gap: it pulls out into the ego's
    lane over `out_s` s (a lateral offset eased from its own lane's centre to the ego lane's) while speeding up to
    `speed` m/s at `accel`, stays there until its rear is `return_gap` m past the slow vehicle's front, then cuts back in
    over `back_s` s (state 'driving' once back: oncoming traffic again) and drives on for `drive_m` m. Its hazard's `rest`
    is where it is (a moving hazard), and its TTC is taken at the closing speed."""

    def __init__(self, actor, hazard, lead, cmap, offset_m, own_sign, speed, accel=3.0, out_s=2.0, back_s=1.5,
                 return_gap=6.0, drive_m=250.0, name='Overtake'):
        super().__init__(name)
        self._a, self._h, self._lead, self._map, self._off, self._sign = actor, hazard, lead, cmap, offset_m, own_sign
        self._s, self._acc, self._out, self._back, self._rgap, self._drive_m = speed, accel, out_s, back_s, return_gap, drive_m
        self._t, self._t0, self._phase, self._t_phase, self._p0, self._v = None, None, None, None, None, 0.0

    @staticmethod
    def _ease(u):
        u = max(0.0, min(1.0, u))
        return u * u * (3.0 - 2.0 * u)

    def update(self):
        t = GameTime.get_time()
        loc = self._a.get_location()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        if self._phase is None:
            self._t0, self._p0 = t, loc
            self._v = self._a.get_velocity().length()
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='moving', phases=[['out', 0.0]])
            _lights(self._a, 'Position', 'LowBeam', 'LeftBlinker')
            self._phase, self._t_phase = 'out', t
        self._h['rest'] = loc
        fwd = self._a.get_transform().get_forward_vector()
        if self._phase in ('out', 'pass'):
            lf = self._lead.get_transform()
            lfw = lf.get_forward_vector()
            # how far its rear is past the slow vehicle's front, along the slow vehicle's heading
            past = ((loc.x - lf.location.x) * lfw.x + (loc.y - lf.location.y) * lfw.y
                    - self._a.bounding_box.extent.x - self._lead.bounding_box.extent.x)
            if past >= self._rgap and t - self._t_phase >= self._out:
                self._phase, self._t_phase = 'back', t
                _lights(self._a, 'Position', 'LowBeam', 'RightBlinker')
                self._h['phases'].append(['back', round(t - self._t0, 2)])
            elif self._phase == 'out' and t - self._t_phase >= self._out:
                self._phase = 'pass'
        if self._phase == 'back' and t - self._t_phase >= self._back:
            self._phase = 'drive'
            self._h['state'] = 'driving'
            _lights(self._a, 'Position', 'LowBeam')
            self._h['phases'].append(['drive', round(t - self._t0, 2)])
        if self._phase == 'drive' and loc.distance(self._p0) >= self._drive_m:
            self._a.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self._a.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            return py_trees.common.Status.SUCCESS
        u = {'out': self._ease((t - self._t_phase) / self._out), 'pass': 1.0,
             'back': 1.0 - self._ease((t - self._t_phase) / self._back), 'drive': 0.0}[self._phase]
        self._v = min(self._s, self._v + self._acc * dt)
        wp = self._map.get_waypoint(loc)
        if wp is not None and wp.lane_id * self._sign < 0:   # snapped to the ego's lane: its own is the left neighbour
            wp = wp.get_left_lane() or wp
        ahead = max(6.0, 0.8 * self._v)
        nxt = wp.next(ahead) if wp is not None else []
        if nxt:   # its own lane's centre ahead, shifted left by u lanes: into the ego's lane
            tw = nxt[0]
            lv, tl = tw.transform.get_right_vector(), tw.transform.location
            d = carla.Vector3D(tl.x - lv.x * self._off * u - loc.x, tl.y - lv.y * self._off * u - loc.y, 0.0)
        else:
            d = fwd
        n = math.hypot(d.x, d.y) or 1.0
        d = carla.Vector3D(d.x / n, d.y / n, 0.0)
        err = (math.degrees(math.atan2(d.y, d.x)) - self._a.get_transform().rotation.yaw + 180.0) % 360.0 - 180.0
        self._a.set_target_velocity(carla.Vector3D(d.x * self._v, d.y * self._v, self._a.get_velocity().z))
        self._a.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, max(-40.0, min(40.0, 2.5 * err))))
        return py_trees.common.Status.RUNNING


# CARLA 1.0 kills a walker (AWalkerBase::CheckVehicleImpact, polled every 0.02 s): any vehicle moving at >= 0.5 m/s --
# settling after its spawn drop counts -- whose collision body comes within the walker's capsule radius + 0.5 m, or
# whose centre comes within radius + 0.5 + 0.9 m. The walker plays a death animation and the server destroys it 10 s
# later (LifeSpanAfterDeath); nothing reaches the client before that. Pushers 0.6 m behind a car's box died at its
# spawn drop and vanished 10 s on (pushcar-0001, 25 Nov); at 0.75 m they live (isolated test, walker.pedestrian.0020).
KILL_MARGIN_M, KILL_CENTRE_M = 0.5, 0.9
MOVEOVER_GAP_M = 1.05   # a traffic stop's officer from the stopped car's box: radius ~0.35 + KILL_MARGIN_M + spare


def clear_of_vehicle(walker, leader, dx, dy, spare=0.05):
    """(dx, dy) = a slot in the leader's frame (m along its heading, m to its right, from its origin), moved just out of
    CARLA 1.0's walker-kill range when the leader is a vehicle: out of its bounding box grown by the walker's radius
    (its largest horizontal extent) + KILL_MARGIN_M + spare, along the axis it is already beyond (behind stays behind),
    and at least radius + KILL_MARGIN_M + KILL_CENTRE_M + spare from its origin."""
    if not leader.type_id.startswith('vehicle'):
        return dx, dy
    we, bb = walker.bounding_box.extent, leader.bounding_box
    grow = max(we.x, we.y) + KILL_MARGIN_M + spare
    px, py = dx - bb.location.x, dy - bb.location.y
    if abs(px) < bb.extent.x + grow and abs(py) < bb.extent.y + grow:
        if abs(px) - bb.extent.x >= abs(py) - bb.extent.y:
            px = math.copysign(bb.extent.x + grow, px if px else -1.0)
        else:
            py = math.copysign(bb.extent.y + grow, py if py else 1.0)
    dx, dy = px + bb.location.x, py + bb.location.y
    rc, d = grow + KILL_CENTRE_M, math.hypot(dx, dy)
    if d < rc:
        dx, dy = (dx / d * rc, dy / d * rc) if d > 1e-6 else (-rc, 0.0)
    return dx, dy


# A walker seated (bone offsets on the rest pose: (dx, dy, dz) m, (dpitch, dyaw, droll) deg), tuned by eye on close-up
# stills (gates/sit_test.py): hips lowered onto the seat, thighs forward, shins down, arms on the push rims.
SEATED_POSE = {   # pose 'k110' of gates/sit_test.py (26 Nov): pelvis 0.45 m down (the hips bone's up is its -y), thighs
    # flexed 90 deg (roll is the hip's flexion axis), knees bent 110 deg (feet under the front of the seat; they do not
    # reach the footrests)
    'crl_hips__C': (0.0, 0.45, 0.0, 0.0, 0.0, 0.0),
    'crl_thigh__L': (0.0, 0.0, 0.0, 0.0, 0.0, 90.0), 'crl_thigh__R': (0.0, 0.0, 0.0, 0.0, 0.0, 90.0),
    'crl_leg__L': (0.0, 0.0, 0.0, 0.0, 0.0, -110.0), 'crl_leg__R': (0.0, 0.0, 0.0, 0.0, 0.0, -110.0),
}
RIDER_OFFSET = (0.02, 0.0, 0.946)   # m in the chair's frame (forward, right, up) from the chair's origin (its base) to
                                    # the walker's (the centre of its capsule: 0.946 m above its feet when standing)
RIDER_YAW = 0.0                  # deg added to the chair's yaw (the walker faces the chair's travel direction)


class SeatedRider(AtomicBehavior):
    """Keeps a walker seated in a moving prop (a wheelchair): physics off, set at a fixed offset in the prop's frame
    every tick, its bones held in the seated pose. Runs from the start, so the user sits in the chair at the kerb too."""

    def __init__(self, rider, chair, offset=None, yaw=None, pose=None, bones=None, name='SeatedRider'):
        super().__init__(name)
        self._w, self._c = rider, chair
        self._o = offset if offset is not None else RIDER_OFFSET
        self._yaw = RIDER_YAW if yaw is None else yaw
        self._pose = SEATED_POSE if pose is None else pose
        # bones: {bone: (x, y, z, pitch, yaw, roll)} parent-relative transforms applied as they are (a scooter rider's
        # fitted pose, RIDER_POSES); pose: offsets to the rest read at the first tick (the seated pose)
        self._bones = None if bones is None else carla.WalkerBoneControlIn(
            [(b, carla.Transform(carla.Location(v[0], v[1], v[2]), carla.Rotation(pitch=v[3], yaw=v[4], roll=v[5])))
             for b, v in bones.items()])
        self._rel = None

    def seat_transform(self, tf=None):
        """Where the rider goes for the chair at `tf` (default: where the chair is now)."""
        tf = tf or self._c.get_transform()
        f, r, u = tf.get_forward_vector(), tf.get_right_vector(), tf.get_up_vector()
        o = self._o
        loc = tf.location + carla.Location(x=f.x * o[0] + r.x * o[1] + u.x * o[2], y=f.y * o[0] + r.y * o[1] + u.y * o[2],
                                           z=f.z * o[0] + r.z * o[1] + u.z * o[2])
        return carla.Transform(loc, carla.Rotation(yaw=tf.rotation.yaw + self._yaw))

    def update(self):
        self._w.set_transform(self.seat_transform())
        if self._bones is not None:
            self._w.set_bones(self._bones)
            self._w.blend_pose(1.0)
            self._w.show_pose()
        elif self._pose:
            if self._rel is None:
                self._rel = {b.name: b.relative for b in self._w.get_bones().bone_transforms}
            ctrl = []
            for b, (dx, dy, dz, dp, dyw, dr) in self._pose.items():
                if b in self._rel:
                    q = self._rel[b]
                    ctrl.append((b, carla.Transform(
                        carla.Location(q.location.x + dx, q.location.y + dy, q.location.z + dz),
                        carla.Rotation(pitch=q.rotation.pitch + dp, yaw=q.rotation.yaw + dyw, roll=q.rotation.roll + dr))))
            self._w.set_bones(carla.WalkerBoneControlIn(ctrl))
            self._w.blend_pose(1.0)
            self._w.show_pose()
        return py_trees.common.Status.RUNNING


class FollowActor(AtomicBehavior):
    """A walker keeps a slot in another actor's frame (`offset` = [m along its heading, m to its right]), e.g. behind a
    car it pushes. Kinematic by default: moved onto its slot every tick (set_transform, physics left on: switching a
    CARLA 1.0 walker's physics off ragdolls it) facing the leader's heading, and sent a walking control at the leader's
    speed for the animation, so the group holds together whatever happens around it. kinematic=False walks it towards
    the slot instead (catch-up term, put back on the slot when held back). Once the leader rests the walker stands still
    ('standing': the expert keeps it in its path checks but hands only the leader to PDM-Lite's obstacle bypass).
    A vehicle leader's slot must be clear of CARLA 1.0's walker kill range (clear_of_vehicle): the scenario moves it."""

    STUCK_S = 1.0     # a walker more than 1 m from its slot and not moving for this long is put back on it

    def __init__(self, walker, hazard, leader, leader_state, offset, kinematic=True, name='FollowActor'):
        super().__init__(name)
        self._w, self._h, self._l, self._ls = walker, hazard, leader, leader_state
        self._dx, self._dy = float(offset[0]), float(offset[1])
        self._started, self._stuck_since, self._kin, self._dz = False, None, kinematic, None

    def update(self):
        if not self._started:
            self._started = True
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time(), state='moving', snaps=0)
        if not self._w.is_alive or not self._l.is_alive:
            self._h['state'] = 'gone'
            return py_trees.common.Status.SUCCESS
        ltf = self._l.get_transform()
        f, r = ltf.get_forward_vector(), ltf.get_right_vector()
        slot = ltf.location + carla.Location(x=f.x * self._dx + r.x * self._dy, y=f.y * self._dx + r.y * self._dy)
        loc = self._w.get_location()
        self._h['rest'] = loc
        if self._kin:
            if self._dz is None:   # its height above the leader's origin as it stands now (spawned and settled)
                self._dz = loc.z - ltf.location.z   # (never set_simulate_physics(False) on a CARLA 1.0 walker: it ragdolls,
                                                    # lies flat and is destroyed a few seconds later)
            lv = self._l.get_velocity()
            lspeed = math.hypot(lv.x, lv.y)
            self._w.set_transform(carla.Transform(carla.Location(slot.x, slot.y, ltf.location.z + self._dz),
                                                  carla.Rotation(yaw=ltf.rotation.yaw)))
            self._w.apply_control(carla.WalkerControl(direction=carla.Vector3D(f.x, f.y, 0.0), speed=lspeed))
            if self._ls.get('state') == 'resting':
                self._w.apply_control(carla.WalkerControl(direction=carla.Vector3D(f.x, f.y, 0.0), speed=0.0))
                self._h['state'] = 'standing'
                return py_trees.common.Status.SUCCESS
            return py_trees.common.Status.RUNNING
        gx, gy = slot.x - loc.x, slot.y - loc.y
        dist = math.hypot(gx, gy)
        lv = self._l.get_velocity()
        lspeed = math.hypot(lv.x, lv.y)
        if self._ls.get('state') == 'resting' and dist < 0.3:
            self._w.apply_control(carla.WalkerControl(direction=carla.Vector3D(f.x, f.y, 0.0), speed=0.0))
            self._h['state'] = 'standing'
            return py_trees.common.Status.SUCCESS
        wv = self._w.get_velocity()
        if dist > 1.0 and math.hypot(wv.x, wv.y) < 0.2:   # held back (a kerb, the car's own box): back on its slot
            now = GameTime.get_time()
            self._stuck_since = self._stuck_since if self._stuck_since is not None else now
            if now - self._stuck_since >= self.STUCK_S:
                self._w.set_transform(carla.Transform(carla.Location(slot.x, slot.y, loc.z + 0.1), ltf.rotation))
                self._h['snaps'] = self._h.get('snaps', 0) + 1
                self._stuck_since = None
        else:
            self._stuck_since = None
        if dist < 0.1:
            d, speed = carla.Vector3D(f.x, f.y, 0.0), lspeed
        else:
            d, speed = carla.Vector3D(gx / dist, gy / dist, 0.0), min(3.0, lspeed + 1.2 * dist)
        self._w.apply_control(carla.WalkerControl(direction=d, speed=speed))
        return py_trees.common.Status.RUNNING


class WaitAfterOnset(AtomicBehavior):
    """A trigger (spec start: {after: <actor id>, delay_s}): succeeds delay_s after that actor's hazard had its onset
    (the next car of a column, whatever the ego does meanwhile)."""

    def __init__(self, ref_hazard, delay_s, name='WaitAfterOnset'):
        super().__init__(name)
        self._ref, self._d = ref_hazard, float(delay_s)

    def update(self):
        t0 = self._ref.get('onset_time')
        if t0 is not None and GameTime.get_time() >= t0 + self._d:
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


class CostumeFollow(AtomicBehavior):
    """A costume a walker wears (spec `costume`: a prop with no collision, pivot on the ground under the wearer, front
    +X; pack CBCostume): put on the walker every tick, its feet on the walker's, facing where it faces."""

    def __init__(self, walker, prop, name='CostumeFollow'):
        super().__init__(name)
        self._w, self._p = walker, prop

    def update(self):
        if not self._w.is_alive:
            return py_trees.common.Status.SUCCESS
        tf = self._w.get_transform()
        z = tf.location.z - self._w.bounding_box.extent.z
        self._p.set_transform(carla.Transform(carla.Location(tf.location.x, tf.location.y, z), carla.Rotation(yaw=tf.rotation.yaw)))
        return py_trees.common.Status.RUNNING


class CornerScenario(BasicScenario):

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True, timeout=180):
        self._world, self._map, self.timeout = world, CarlaDataProvider.get_map(), timeout
        self._spec = json.loads(config.other_parameters['spec']['value'])
        self._spec_id = self._spec.get('spec_id', config.name)
        self._ref = self._map.get_waypoint(config.trigger_points[0].location)
        self._route = getattr(config, 'route', None)
        self._route_left = route_left_m(self._route, config.trigger_points[0].location)
        self._items = []   # (actor spec, actor, hazard dict or None, conflict point, motion behaviour)
        self._along_of = {}   # actor id -> metres after the trigger point where it was placed (for relative_to)
        self._actor_of = {}   # actor id -> (carla actor, its state dict): what `follow` motions follow
        self._packs_synced = False   # content packs (scenarios/packs.py) checked against the server for this scenario
        self._carriers = []   # (name, actor) of vehicles carrying a load (drop source truck): traced with the actors
        self._extra = []      # behaviours that run from the start beside the actors' own (a seated rider)
        self._pre_trigger = []   # behaviours that run from the route's start until the trigger (a held paddle)
        super().__init__("CornerScenario", ego_vehicles, config, world, debug_mode, criteria_enable=criteria_enable)

    # ---- building the actors
    def _spawn(self, a, transform):
        rec = ARTICULATED.get(a['asset'])
        # only: the asset exists in parts alone (the e-scooter, its wheels turning): always articulated
        art = rec if (a['animate'] if 'animate' in a else os.environ.get('CORNER_ANIMATE') == '1' or bool(rec and rec.get('only'))) else None
        pack_mesh = str((a.get('attributes') or {}).get('mesh_path', '')).startswith('/CB')   # a pack mesh by path
        if not self._packs_synced and (pack_mesh or packs.provides(art['body'] if art else a['asset'])):   # an asset forge prop: newest
            packs.sync(CarlaDataProvider.get_client(), log=lambda m: print('[CornerScenario] ' + m))   # pack build mounted
            self._packs_synced = True
        try:   # an animal that walks: its body stands in for the whole prop (the legs follow in _articulated)
            bp = self._world.get_blueprint_library().find(art['body'] if art else a['asset'])
        except IndexError:
            raise ValueError("blueprint '{}' not found".format(art['body'] if art else a['asset']))
        for k, v in (a.get('attributes') or {}).items():
            if bp.has_attribute(k):
                bp.set_attribute(k, str(v))
        if bp.has_attribute('role_name'):
            bp.set_attribute('role_name', 'corner_hazard' if a.get('hazard', True) else 'corner_scenery')
        actor = None
        fwd, right = transform.get_forward_vector(), transform.get_right_vector()
        for df, dr, dz in SPAWN_TRIES:   # a kerb, a pole or a lamp in the way: small moves first, logged when used
            t = carla.Transform(transform.location + carla.Location(x=fwd.x * df + right.x * dr, y=fwd.y * df + right.y * dr,
                                                                    z=dz), transform.rotation)
            actor = self._world.try_spawn_actor(bp, t)
            if actor is not None:
                if (df, dr, dz) != (0.0, 0.0, 0.0):
                    print('[CornerScenario] {} spawned moved by along {} m, right {} m, up {} m'.format(a.get('id'), df, dr, dz))
                transform = t
                break
        if actor is None:   # name what is in the way, so a failure explains itself
            near = [(x.type_id, round(x.get_location().distance(transform.location), 1)) for x in self._world.get_actors()
                    if x.get_location().distance(transform.location) < 6.0 and not x.type_id.startswith(('spectator', 'sensor', 'traffic.'))]
            raise ValueError('could not spawn {} for {} at {} (actors within 6 m: {})'.format(
                a['asset'], a.get('id'), transform.location, near or 'none'))
        CarlaDataProvider.register_actor(actor, transform)
        self.other_actors.append(actor)
        if art:
            return self._articulated(a, actor, art, transform)
        return actor

    def _indicator_lamps(self, bus, a, ind):
        """Indicator lamps attached to a bus's left side (motion bus_depart, indicator: {asset, z_m, rear_in_m,
        side_from_rear_m, inset_m, flash_s}): one on the rear face near its left edge, facing back, and one per
        side_from_rear_m on the left side, facing left; each lens laid on the body (found by a ray cast at its height,
        else the bounding box's face), tucked inset_m inside it while dark. Returns [(prop, lit, dark)] for BusDepart,
        poses (x, y, z, yaw) in the bus's frame. busstop-0006."""
        asset = ind.get('asset', 'static.prop.indicatorlamp')
        if not self._packs_synced and packs.provides(asset):
            packs.sync(CarlaDataProvider.get_client(), log=lambda m: print('[CornerScenario] ' + m))
            self._packs_synced = True
        bp = self._world.get_blueprint_library().find(asset)
        btf, bb = (CarlaDataProvider.get_transform(bus) or bus.get_transform()), bus.bounding_box   # (zero before a tick)
        inv = btf.get_inverse_matrix()

        def local(p):
            return [inv[i][0] * p.x + inv[i][1] * p.y + inv[i][2] * p.z + inv[i][3] for i in range(3)]

        def surface(x, y, z, dx, dy):
            """Where a ray from outside along (-dx, -dy) at height z first meets the bus, in its frame (or None)."""
            s = btf.transform(carla.Location(x + 3.0 * dx, y + 3.0 * dy, z))
            e = btf.transform(carla.Location(x - 1.5 * dx, y - 1.5 * dy, z))
            try:
                hits = self._world.cast_ray(s, e)
            except RuntimeError:
                hits = []
            for hp in hits:
                if str(hp.label).split('.')[-1] in ('Bus', 'Vehicles', 'Car', 'Truck'):
                    return local(hp.location)
            return None

        z = bb.location.z - bb.extent.z + float(ind.get('z_m', 0.85))   # the lamp's base above the bus's bottom
        zc = z + 0.10   # (the lens centre, where the ray is cast)
        x_rear, y_left = bb.location.x - bb.extent.x, bb.location.y - bb.extent.y
        # never touching the bus: the lit lens out_m outside its box, the dark lamp 1.5 m under the road below that spot
        # (a lamp moved in and out of the body threw the bus over, 4 m up: busstop-0006, 8 Dec)
        gap = float(ind.get('out_m', 0.05))
        z_dark = bb.location.z - bb.extent.z - 1.5
        # (x, y, out dx, out dy, yaw): the lamp's lens faces its yaw + 90 (rendered, 8 Dec): yaw 90 faces back, 180 left
        # a rear lamp low (z_m) and one high on the rear corner (z_high_m: seen over the cars between, as a bus's own
        # upper indicators; the low one alone was ~10 px from 40 m, busstop-0006, 8 Dec)
        y_in = y_left + float(ind.get('rear_in_m', 0.30))
        want = [(x_rear, y_in, -1.0, 0.0, 90.0, z)]
        if ind.get('z_high_m', 2.1):
            want.append((x_rear, y_in, -1.0, 0.0, 90.0, bb.location.z - bb.extent.z + float(ind.get('z_high_m', 2.1))))
        for d in ind.get('side_from_rear_m', [0.8, 2.0 * bb.extent.x - 1.6]):
            want.append((x_rear + float(d), y_left, 0.0, -1.0, 180.0, z))
        out, found = [], 0
        for x, y, dx, dy, yaw, zl in want:
            hit = surface(x, y, zl + 0.10, dx, dy)
            if hit is not None:
                found += 1
                x, y = (hit[0], y) if dx else (x, hit[1])
            x, y = (min(x, x_rear) + dx * gap, y) if dx else (x, min(y, y_left) + dy * gap)
            lit = (x, y, zl, yaw)
            dark = (x, y, z_dark, yaw)
            tf = carla.Transform(btf.transform(carla.Location(*dark[:3])), carla.Rotation(yaw=btf.rotation.yaw + yaw))
            lamp = self._world.spawn_actor(bp, tf)   # (free: BusDepart lays it on the bus every tick)
            lamp.set_simulate_physics(False)
            try:   # (the pack's lamp still collided: it rolled the bus 12 deg as it pulled out, 8 Dec)
                lamp.set_collisions(False)
            except (AttributeError, RuntimeError):
                pass
            CarlaDataProvider.register_actor(lamp, tf)
            self.other_actors.append(lamp)
            out.append((lamp, lit, dark))
        print('[CornerScenario] {}: {} indicator lamps ({} on the body by ray cast)'.format(a.get('id'), len(out), found))
        return out

    def _seat(self, a, rider, actor):
        """The behaviour that keeps a rider on its prop: seated in a wheelchair (SEATED_POSE), or standing on an
        e-scooter's deck with its hands on the grips (ride: stand in scenarios/articulated.json; its place and arm pose
        fitted per walker, RIDER_POSES: another walker would float above the deck or miss the grips)."""
        ride = (ARTICULATED.get(a['asset']) or {}).get('ride')
        if ride in RIDER_POSES:
            fit = RIDER_POSES[ride].get(a['rider'])
            if fit is None:
                raise ValueError('rider {} has no fitted {} pose (gates/pose_fit.py; fitted: {})'.format(
                    a['rider'], ride, ', '.join(sorted(RIDER_POSES[ride]))))
            return SeatedRider(rider, actor, offset=tuple(fit['stand']), bones=fit['bones'])
        return SeatedRider(rider, actor)

    def _mount(self, a, actor, loc, rot):
        """The rider of a prop (spec `rider`: a walker blueprint), in place from the start: seated in a wheelchair,
        standing on an e-scooter, astride a horse. A prop in parts (Articulated) carries it, placed whenever it moves."""
        rider = self._spawn({'asset': a['rider'], 'id': a.get('id', 'x') + '_rider', 'hazard': False},
                            carla.Transform(loc + carla.Location(z=1.0), rot))
        rider.set_simulate_physics(False)
        seat = self._seat(a, rider, actor)
        # in the chair from the start: the scenario's behaviours only run once the route reaches the scenario's trigger,
        # and until then the rider stood beside the empty chair (wheelchair-0003 clip)
        if isinstance(actor, Articulated):
            actor.carry(lambda tf, seat=seat, rider=rider: rider.set_transform(seat.seat_transform(tf)))
        else:
            rider.set_transform(seat.seat_transform(carla.Transform(loc + carla.Location(z=0.3), rot)))
        self._extra.append(seat)
        self._carriers.append((a.get('id', 'x') + '_rider', rider))   # traced with the actors
        return rider

    def _articulated(self, a, body, art, transform):
        """The legs of an animal that walks (ARTICULATED), spawned out of sight then put at their hips by Articulated. A
        part the server lacks while an installed pack has it (an older build mounted): 'blueprint ... not found', so
        gates/run_gates.py asks for a restart instead of judging the spec."""
        lib = self._world.get_blueprint_library()
        hidden = carla.Transform(transform.location - carla.Location(z=Articulated.HIDE_M), transform.rotation)
        parts = []
        for p in art.get('parts', []):
            try:
                bp = lib.find(p['bp'])
            except IndexError:
                raise ValueError("blueprint '{}' not found".format(p['bp']))
            x = self._world.try_spawn_actor(bp, hidden)
            if x is None:
                raise ValueError('could not spawn part {} of {}'.format(p['bp'], a.get('id')))
            x.set_simulate_physics(False)
            CarlaDataProvider.register_actor(x, hidden)
            self.other_actors.append(x)
            parts.append((x, p))
        body.set_simulate_physics(False)
        print('[CornerScenario] {} walks: body and {} legs'.format(a.get('id'), len(parts)), flush=True)
        return Articulated(body, parts, art, transform)

    def _route_track(self):
        """[(metres after the trigger point, carla.Transform)] along the ego's route, or None without a route. The route,
        not the lane ahead of the trigger point: at a junction that lane branches and its first branch may turn."""
        if getattr(self, '_track', None) is None and self._route:
            tfs = [tf for tf, _ in self._route]
            start = self._ref.transform.location
            i = min(range(len(tfs)), key=lambda k: tfs[k].location.distance(start))
            d, self._track = 0.0, []
            for k in range(i, len(tfs)):
                d += tfs[k].location.distance(tfs[k - 1].location) if k > i else 0.0
                self._track.append((d, tfs[k]))
        return getattr(self, '_track', None)

    def _route_at(self, d):
        """The ego's route d metres after the trigger point (a carla.Transform)."""
        track = self._route_track()
        if track:
            return min(track, key=lambda p: abs(p[0] - d))[1]
        return self._ref.next(d)[0].transform if d > 0 else self._ref.transform

    def _junction(self):
        """(junction, metres from the trigger point to its entry, to its centre along the route, its lights)."""
        if getattr(self, '_jinfo', None) is None:
            jid = self._spec.get('junction_id')
            entry, center, j = None, None, None
            track = self._route_track()
            if track:
                for d, tf in track:
                    if d > 400.0:
                        break
                    wp = self._map.get_waypoint(tf.location)
                    if wp.is_junction and (jid is None or wp.get_junction().id == jid):
                        if entry is None:
                            entry, j = d, wp.get_junction()
                    elif entry is not None:
                        center = 0.5 * (entry + d)
                        break
            else:
                wp, d = self._ref, 0.0
                while d < 400.0:
                    nxt = wp.next(1.0)
                    if not nxt:
                        break
                    wp, d = nxt[0], d + 1.0
                    if wp.is_junction and (jid is None or wp.get_junction().id == jid):
                        if entry is None:
                            entry, j = d, wp.get_junction()
                    elif entry is not None:
                        center = 0.5 * (entry + d)
                        break
            if j is None:
                raise ValueError('no junction ahead of the trigger point')
            lights = []
            for tl in self._world.get_actors().filter('traffic.traffic_light'):
                if any(n.is_junction and n.get_junction().id == j.id for w in tl.get_affected_lane_waypoints() for n in w.next(8.0)):
                    lights.append(tl)
            self._jinfo = (j, entry, center if center is not None else entry + 10.0, lights)
        return self._jinfo

    def _place(self, a, along=None):
        p = a.get('place') or {}
        if along is None and p.get('at') == 'junction':   # the junction's centre on the route (cross traffic, officers)
            along = self._junction()[2] + float(p.get('along_offset_m', 0.0))
        if along is None and p.get('at') == 'junction_entry':   # where the route enters it (an officer by the stop line)
            along = self._junction()[1] + float(p.get('along_offset_m', 0.0))
        if along is None and p.get('at') == 'junction_exit':   # where the route leaves it (a queue past a box junction)
            along = 2.0 * self._junction()[2] - self._junction()[1] + float(p.get('along_offset_m', 0.0))
        if along is None and p.get('relative_to'):   # e.g. a parked van just before the crossing point, wherever it ends up
            if p['relative_to'] not in self._along_of:
                raise ValueError('{}: relative_to {} must be an earlier actor'.format(a.get('id'), p['relative_to']))
            along = self._along_of[p['relative_to']] + float(p.get('along_offset_m', 0.0))
        along = float(p.get('along_m', 40.0)) if along is None else along
        wps = self._ref.next(along) if along > 0 else [self._ref]
        if not wps:
            raise ValueError('no road {} m after the trigger point'.format(p.get('along_m')))
        ego_wp = wps[0]
        if p.get('at') == 'junction_exit' and self._route_track():   # past a junction the map's first branch need not be
            ego_wp = self._map.get_waypoint(self._route_at(along).location)   # the route's: on the route itself
        wp = lane_waypoint(ego_wp, p.get('lane', 'ego'))
        right = ego_wp.transform.get_right_vector()
        lat = float(p.get('lateral_m', 0.0))
        if wp is None and p.get('lane') in ('sidewalk_right', 'sidewalk_left'):
            # many roads draw the pavement as scenery, not as a lane: stand KERB_STEP_M beyond the outermost lane
            c = road_edge(ego_wp, p['lane'])
            if c is None:
                raise ValueError('no road edge on the {} at {:.0f} m for {}'.format(p['lane'], along, a.get('id')))
            loc = carla.Location(c.x + right.x * lat, c.y + right.y * lat, c.z)
            rot = carla.Rotation(yaw=ego_wp.transform.rotation.yaw + float(p.get('yaw_deg', 0.0)))
            return ego_wp, loc, rot
        if wp is None:
            raise ValueError('no {} lane at {} m for {}'.format(p.get('lane'), p.get('along_m'), a.get('id')))
        c = wp.transform.location
        loc = carla.Location(c.x + right.x * lat, c.y + right.y * lat, c.z)
        rot = carla.Rotation(yaw=ego_wp.transform.rotation.yaw + float(p.get('yaw_deg', 0.0)))
        return ego_wp, loc, rot

    def _solid_across(self, wp, d_from, d_to, z=0.6):
        """Lateral offset (m right of wp's centre) of the first solid thing (a guard rail, a fence, a wall, a pole) met
        by a ray across the road from d_from to d_to m right of the centre, z m up; None if nothing."""
        if wp is None:
            return None
        c, r = wp.transform.location, wp.transform.get_right_vector()
        a = carla.Location(c.x + r.x * d_from, c.y + r.y * d_from, c.z + z)
        b = carla.Location(c.x + r.x * d_to, c.y + r.y * d_to, c.z + z)
        try:
            hits = self._world.cast_ray(a, b)
        except (AttributeError, RuntimeError):
            return None
        for hp in hits:
            lab = str(hp.label)
            if any(k in lab for k in ('GuardRail', 'Fence', 'Wall', 'Pole', 'Building', 'Static', 'Vegetation')):
                q = hp.location
                return (q.x - c.x) * r.x + (q.y - c.y) * r.y
        return None

    def _works_wp(self, x):
        """The ego lane's waypoint x m after the trigger point (x < 0: before it), or None."""
        if x > 0.01:
            ws = self._ref.next(x)
        elif x < -0.01:
            ws = self._ref.previous(-x)
        else:
            ws = [self._ref]
        return ws[0] if ws else None

    def _works_at(self, x, d):
        """(waypoint, location) d m right of the ego lane's centre (negative: left), x m after the trigger point."""
        wp = self._works_wp(x)
        if wp is None:
            raise ValueError('{}: no road {:.0f} m after the trigger point'.format(self._spec_id, x))
        c, r = wp.transform.location, wp.transform.get_right_vector()
        return wp, carla.Location(c.x + r.x * d, c.y + r.y * d, c.z)

    def _paint(self, asset, pid, loc, yaw, pitch, half_len, half_w):
        """A road marking (a CBMarkings decal: no collision) on the road's own surface, as high as its highest corner
        (crowned roads: a lane's edges lie a few cm under its centre), as the zebra bars."""
        fy = math.radians(yaw)
        fx, fyv = math.cos(fy), math.sin(fy)
        zs = []
        for da, dl in ((0.0, 0.0), (-half_len, -half_w), (-half_len, half_w), (half_len, -half_w), (half_len, half_w)):
            q = carla.Location(loc.x + fx * da - fyv * dl, loc.y + fyv * da + fx * dl, loc.z + 1.5)
            g = self._world.ground_projection(q, 4.0)
            if g is not None and 'Road' in str(g.label):
                zs.append(g.location.z)
        at = carla.Location(loc.x, loc.y, (max(zs) if zs else loc.z) + 0.004)
        piece = self._spawn({'asset': asset, 'id': pid, 'hazard': False}, carla.Transform(at, carla.Rotation(pitch=pitch, yaw=yaw)))
        try:
            piece.set_simulate_physics(False)
        except (AttributeError, RuntimeError):
            pass
        return piece

    def _lane_signals(self, a, m, along, fwd):
        """An overhead gantry of lane control signals across the ego's carriageway, along m after the trigger point
        (motion lane_signals): a steel post beyond each edge (the median's shoulder, the hard shoulder), a box-truss beam
        of 2 m segments across at height_m, and over the centre of every lane its way a matrix panel: a red X over the
        closed lanes (closed: [ego] by default), a green arrow pointing down over the open ones. The expert moves a lane
        over (CarlaDataProvider.corner_works, side `move`) from lead_m before the gantry, so as to pass under it in an
        open lane, and stays there; LaneClosedOracle checks the ego's lane check_m past the gantry.
        Returns (the panel over the ego's lane, its hazard)."""
        pid = a.get('id', 'gantry')
        wps = self._works_wp(along)
        if wps is None:
            raise ValueError('{}: no road {:.0f} m after the trigger point'.format(pid, along))
        c0, r, yaw = wps.transform.location, wps.transform.get_right_vector(), wps.transform.rotation.yaw

        def same(w):
            return w is not None and w.lane_type == carla.LaneType.Driving and w.lane_id * wps.lane_id > 0

        def s_of(w):
            q = w.transform.location
            return (q.x - c0.x) * r.x + (q.y - c0.y) * r.y

        lanes, w = [wps], wps
        while same(w.get_left_lane()):
            w = w.get_left_lane()
            lanes.insert(0, w)
        left_out, w = w.get_left_lane(), wps
        while same(w.get_right_lane()):
            w = w.get_right_lane()
            lanes.append(w)
        right_out = w.get_right_lane()
        if len(lanes) < 2:
            raise ValueError('{}: one lane its way at the gantry: nowhere to move over to'.format(pid))
        ss = [s_of(x) for x in lanes]
        s_l = ss[0] - 0.5 * lanes[0].lane_width - float(m.get('post_gap_m', 1.2))
        s_r = ss[-1] + 0.5 * lanes[-1].lane_width + float(m.get('post_gap_m', 1.2))
        if right_out is not None and right_out.lane_type == carla.LaneType.Shoulder:
            s_r += right_out.lane_width
        z0, H = c0.z, float(m.get('height_m', 6.6))
        lane_yaw = yaw

        def at(sv, z):
            return carla.Location(c0.x + r.x * sv, c0.y + r.y * sv, z)

        def put(asset, k, loc, yaw_deg):
            x = self._spawn({'asset': asset, 'id': '{}_{}'.format(pid, k), 'hazard': False},
                            carla.Transform(loc, carla.Rotation(yaw=yaw_deg)))
            try:
                x.set_simulate_physics(False)
            except (AttributeError, RuntimeError):
                pass
            return x

        for k, sv in (('post_l', s_l), ('post_r', s_r)):
            q = at(sv, z0 + 3.0)
            g = self._world.ground_projection(q, 8.0)
            put(m.get('post_asset', 'static.prop.gantrypost'), k, at(sv, g.location.z if g is not None else z0),
                lane_yaw + float(m.get('post_yaw_deg', 0.0)))
        n = max(1, int(math.ceil((s_r - s_l) / 2.0)))
        x0 = 0.5 * (s_l + s_r) - (n - 1)   # segment centres 2 m apart, centred on the span
        for k in range(n):
            put(m.get('beam_asset', 'static.prop.gantrybeam'), 'beam{}'.format(k), at(x0 + 2.0 * k, z0 + H),
                lane_yaw + float(m.get('beam_yaw_deg', 90.0)))
        closed = set(m.get('closed', ['ego']))
        k_ego = lanes.index(wps)
        panel_ego, signs = None, []
        for k, (ln, sv) in enumerate(zip(lanes, ss)):
            shut = ('ego' in closed and k == k_ego) or ('right' in closed and k == len(lanes) - 1) or \
                   ('left' in closed and k == 0)
            asset = m.get('closed_asset', 'static.prop.lcsredx') if shut else m.get('open_asset', 'static.prop.lcsgreenarrow')
            p = put(asset, 'panel{}'.format(k), at(sv, z0 + H - float(m.get('panel_drop_m', 1.86))),
                    lane_yaw + float(m.get('panel_yaw_deg', 90.0)))   # (their lit face towards the ego: checked in CARLA, 1 Dec)
            signs.append('X' if shut else 'v')
            if k == k_ego:
                panel_ego = p
        move = m.get('move') or ('left' if k_ego > 0 else 'right')
        loc = at(0.0, z0)
        h = self._hazard(a, panel_ego, loc, loc, fwd, loc, 'lane_signals', state='lit')
        # overhead: driven under, never an obstacle (the monitor's gap and TTC are to its lane, not a body in it)
        # (not 'directing': that attaches the hand-signal DirectingOracle; gates/run_gates.py scores it by its motion type)
        h.update(drivable=True, height=H - float(m.get('panel_drop_m', 1.86)))
        h['source_info'] = {'lanes': len(lanes), 'ego_lane': k_ego, 'signs': ''.join(signs), 'move': move,
                            'span_m': round(s_r - s_l, 1), 'median': str(left_out.lane_type) if left_out else None}
        T, lead = float(m.get('taper_m', 50.0)), float(m.get('lead_m', 40.0))
        _works().append({'spec_id': self._spec_id, 'id': pid, 'side': move, 'taper_m': T,
                         'start': self._works_at(along - lead - T, 0.0)[1], 'end': None})
        # the ego still in the closed lane 10 m past the gantry is the offence
        wc, atc = self._works_at(along + 10.0, 0.0)
        self._extra.append(LaneClosedOracle(self.ego_vehicles[0], h, atc, wc.transform.get_forward_vector(),
                                            wc.transform.get_right_vector(), wps.lane_width))
        # background cars obey the X too: the closed lane's (road, lane) ids along the route, 200 m before the gantry
        # to 60 m past it
        ids = set()
        for x in range(int(along) - 200, int(along) + 60, 5):
            w = self._works_wp(float(x))
            if w is not None:
                ids.add((w.road_id, w.lane_id))
        self._extra.append(ClosedLaneTraffic(self.ego_vehicles[0], ids, loc, fwd, move == 'right'))
        print('[CornerScenario] {}: gantry over {} lanes ({}), span {:.1f} m, move {}'.format(
            pid, len(lanes), ''.join(signs), s_r - s_l, move))
        return panel_ego, h

    def _works_shift(self, a, m, s0):
        """Category 6, yellow works markings over white ones (motion works_shift): works close the oncoming lane, whose
        traffic is moved into the ego's lane (a contraflow), and yellow lines move the ego's traffic one lane to the
        right. As in France (and most of Europe) the yellow marks overrule the white ones, which stay visible. Along the
        ego's lane, from s0 (m after the trigger point), with T = taper_m and B = neutral_m:
          - two yellow merge arrows in the ego's lane before s0 (arrows_m before it);
          - the ego's taper: a continuous yellow line from the ego lane's left edge (the white centre line) at s0 to its
            right edge (the white dashed line) at s0 + T, then along that edge to s0 + length_m;
          - a neutral zone, hatched yellow, then the contraflow's taper: a second yellow line from the left edge at
            s0 + T + B to the right edge at s0 + 2T + B, where the oncoming traffic, moved into the ego's lane further on,
            goes back to its own. The two flows are never side by side in a taper (a single taper had the oncoming cars
            cut back across the ego's white-line path while the expert was still moving over: TTC 0.87 s, 30 Nov);
          - cones on the separation line every cone_pitch_m past the ego's taper (beacons between the two flows);
          - the works across every oncoming lane from works_gap_m past the contraflow's taper for works_m: cones across
            them and along the centre line, barriers, debris, an arrow-board trailer facing the oncoming traffic;
        No background traffic the other way: the only oncoming cars are the contraflow's.
          - a roadworks sign on the ego's right sign_m before s0.
        The contraflow cars (motion contraflow) drive the path this records. Publishes the shift (and the works speed,
        speed_ms) for the expert."""
        pid = a.get('id', 'works')
        T, L, B = float(m.get('taper_m', 50.0)), float(m.get('length_m', 200.0)), float(m.get('neutral_m', 20.0))
        piece = float(m.get('piece_m', 3.0)) - 0.05   # end to end, overlapping a little (no hairline gaps)
        line = m.get('line_asset', 'static.prop.yellowline')
        wp0 = self._works_wp(s0)
        if wp0 is None or lane_waypoint(wp0, 'opposite') is None:
            raise ValueError('{}: no oncoming lane beside the ego lane at {:.0f} m'.format(self._spec_id, s0))
        n_before = len(self.other_actors)
        wl = wp0.lane_width
        k = [0]
        first = []
        # no background traffic the other way from the start: its lanes are closed past the works, and cars already on
        # them drove through the works' cones (pausing them at the trigger, as for obstacles, came after they spawned)
        py_trees.blackboard.Blackboard().set('BA_ChangeOppositeBehavior', [None, None, False], overwrite=True)

        def stripe(x, d, yaw_off):
            wp, at = self._works_at(x, d)
            pc = self._paint(line, '{}_y{}'.format(pid, k[0]), at, wp.transform.rotation.yaw + yaw_off,
                             wp.transform.rotation.pitch, piece / 2.0, 0.1)
            first.append(pc)
            k[0] += 1

        def taper(x0):   # a straight yellow line from the lane's left edge at x0 to its right edge at x0 + T
            n = int(math.ceil(math.hypot(T, wl) / piece))
            for i in range(n):
                u = (i + 0.5) / n
                stripe(x0 + u * T, -0.5 * wl + u * wl, math.degrees(math.atan2(wl, T)))

        taper(s0)
        taper(s0 + T + B)
        x = s0 + T + piece / 2.0
        while x <= s0 + L:   # the separation line, along the ego lane's right edge
            stripe(x, 0.5 * self._works_wp(x).lane_width, 0.0)
            x += piece
        # the neutral zone's hatching: stripes at 45 deg every hatch_m where it is wide enough for one (2.4 m)
        x = s0 + 4.0
        while x <= s0 + 2.0 * T + B - 4.0:
            left = -0.5 * wl if x <= s0 + T + B else -0.5 * wl + wl * (x - s0 - T - B) / T
            right = -0.5 * wl + wl * min(1.0, (x - s0) / T)
            if right - left >= 2.6:
                stripe(x, 0.5 * (left + right), -45.0)
            x += float(m.get('hatch_m', 5.0))
        for j, off in enumerate(m.get('arrows_m', [18.0, 48.0])):   # merge arrows: the shaft starts on the lane's left half
            wp, at = self._works_at(s0 - float(off) - 4.9, -0.45)
            self._paint(m.get('arrow_asset', 'static.prop.yellowmergeright'), '{}_arrow{}'.format(pid, j), at,
                        wp.transform.rotation.yaw, wp.transform.rotation.pitch, 2.45, 0.6)

        def put(asset, name, x, d, yaw_off=0.0):
            wp, at = self._works_at(x, d)
            try:
                return self._spawn({'asset': asset, 'id': '{}_{}'.format(pid, name), 'hazard': False},
                                   carla.Transform(at, carla.Rotation(yaw=wp.transform.rotation.yaw + yaw_off)))
            except ValueError as e:   # a kerb or a pole: skip that one prop, say so
                print('[CornerScenario] {}: {}'.format(self._spec_id, e), flush=True)
                return None

        cone = m.get('cone_asset', 'static.prop.constructioncone')
        x, j = s0 + T + float(m.get('cone_first_m', 8.0)), 0
        while x <= s0 + L:   # the beacons on the separation line
            put(cone, 'sep{}'.format(j), x, 0.5 * self._works_wp(x).lane_width)
            x, j = x + float(m.get('cone_pitch_m', 15.0)), j + 1
        xw0 = s0 + 2.0 * T + B + float(m.get('works_gap_m', 10.0))
        xw1 = xw0 + float(m.get('works_m', 60.0))
        opp0 = lane_waypoint(self._works_wp(xw0), 'opposite')
        wo = opp0.lane_width if opp0 is not None else 3.5
        wall, w = 0.0, opp0   # every oncoming lane is closed (with one left open its traffic would not need the ego's)
        while w is not None and w.lane_type == carla.LaneType.Driving and w.lane_id * wp0.lane_id < 0:
            wall += w.lane_width
            w = w.get_right_lane()
        wall = wall or wo
        x, j = xw0, 0
        while x <= xw1:   # along the centre line, between the contraflow and the works
            put('static.prop.trafficcone01' if j % 2 else cone, 'mid{}'.format(j), x, -0.5 * self._works_wp(x).lane_width - 0.3)
            x, j = x + 5.0, j + 1
        n_c = max(3, int(round(wall / 1.2)))
        for j in range(n_c):   # across the oncoming lanes at both ends
            f = (j + 0.5) / n_c
            put(cone, 'near{}'.format(j), xw0, -0.5 * wl - f * wall)
            put(cone, 'far{}'.format(j), xw1, -0.5 * wl - f * wall)
        for j in range(max(1, int(round(wall / wo)))):   # a barrier across each lane, behind the near cones
            bar = put('static.prop.streetbarrier', 'barrier{}'.format(j), xw0 + 2.0, -0.5 * wl - (j + 0.5) * wo)
            if bar is not None and bar.bounding_box.extent.x > bar.bounding_box.extent.y:   # its long side across
                tf = bar.get_transform()
                bar.set_transform(carla.Transform(tf.location, carla.Rotation(yaw=tf.rotation.yaw + 90.0)))
        for j, (f, g, asset) in enumerate(((0.3, 0.5, 'static.prop.dirtdebris01'), (0.55, 0.3, 'static.prop.dirtdebris02'),
                                           (0.8, 0.7, 'static.prop.dirtdebris03'))):   # the works themselves
            put(asset, 'debris{}'.format(j), xw0 + f * (xw1 - xw0), -0.5 * wl - g * wall)
        put('static.prop.plank', 'plank', xw0 + 0.45 * (xw1 - xw0), -0.5 * wl - 0.35 * wall, yaw_off=8.0)
        put('static.prop.barrel', 'barrel', xw0 + 0.65 * (xw1 - xw0), -0.5 * wl - 0.75 * wall)
        put('static.prop.trafficwarning', 'board', xw1 - 3.0, -0.5 * wl - 0.5 * wo)   # its board to the oncoming traffic
        sign = m.get('sign_m', 70.0)
        if sign:   # roadworks ahead, on the ego's right, beyond its rightmost lane
            wps = self._works_wp(s0 - float(sign))
            r_w, d = wps, 0.0
            while r_w.get_right_lane() is not None and r_w.get_right_lane().lane_type == carla.LaneType.Driving \
                    and r_w.get_right_lane().lane_id * wps.lane_id > 0:
                d += 0.5 * (r_w.lane_width + r_w.get_right_lane().lane_width)
                r_w = r_w.get_right_lane()
            put('static.prop.warningconstruction', 'sign', s0 - float(sign), d + 0.5 * r_w.lane_width + 0.7, yaw_off=90.0)
        xc = s0 + T + B   # where the contraflow's taper starts

        def path(x):   # the contraflow's path: the ego lane's centre past its taper, the oncoming lane's before it
            wp = self._works_wp(x)
            if wp is None:
                wp = self._works_wp(x + 5.0 if x < 0 else x - 5.0)
            c, r = wp.transform.location, wp.transform.get_right_vector()
            o = lane_waypoint(wp, 'opposite')
            do = ((o.transform.location.x - c.x) * r.x + (o.transform.location.y - c.y) * r.y) if o is not None \
                else -0.5 * (wp.lane_width + wo)
            d = do * (1.0 - smoothstep((x - xc) / T))
            return carla.Location(c.x + r.x * d, c.y + r.y * d, c.z)

        end = m.get('shift_end_m')
        _works().append({'spec_id': self._spec_id, 'id': pid, 'side': 'right', 'taper_m': T,
                         'start': self._works_at(s0, 0.0)[1], 'speed_ms': float(m.get('speed_ms', 13.9)),
                         'slow_from': self._works_at(s0 - float(m.get('slow_before_m', 60.0)), 0.0)[1],
                         'end': None if end is None else self._works_at(s0 + float(end), 0.0)[1]})
        wpc, pc = self._works_at(xc, 0.0)
        self._works_paths[pid] = {'s0': s0, 'T': T, 'path': path, 'meet': self._works_at(xc + T, 0.0)[1],
                                  # stuck counts from the taper's start: PDM-Lite (the blind run) stops in the taper or
                                  # the neutral zone, facing the contraflow, and ran to the wall cap (11 of 11, 30 Nov)
                                  'check': (pc, wpc.transform.get_forward_vector(), wpc.transform.get_right_vector(),
                                            self._works_at(s0, 0.0)[1], wpc.lane_width), 'oracle': None}
        print('[CornerScenario] {}: works shift at {:.0f} m, tapers {:.0f} m, neutral {:.0f} m, {} line pieces, {} props in all'.format(
            self._spec_id, s0, T, B, k[0], len(self.other_actors) - n_before), flush=True)
        return first[0]

    def _hazard(self, a, actor, impact, start, fwd, rest, motion, state='armed'):
        h = {'actor': actor, 'actor_id': actor.id, 'blueprint': a['asset'], 'drivable': bool(a.get('drivable', False)),
             'source': motion, 'impact': impact, 'start': start, 'fwd': fwd, 'rest': rest, 'state': state,
             'onset_frame': None, 'landing_frame': None, 'spec_id': self._spec_id, 'lateral': 0.0, 'height': 0.0,
             'onset_ttc': (a.get('start') or {}).get('ttc_s')}
        if a.get('contact_at_standstill', motion == 'reverse_out'):
            h['contact_at_standstill'] = True
        return h

    # lanes a pedestrian can stand on at the road's edge without a guard rail, fence or wall between it and the ego lane
    ROAD_SURFACE = ('Driving', 'Parking', 'Shoulder', 'Biking', 'Bidirectional', 'Stop', 'Restricted')

    def _clear_start(self, ego_wp, loc):
        """(start, shift m) of a pedestrian put where a prop started (motion cross with clear_path: a familiar twin,
        tools/make_familiar.py): a prop slides through what lies between its start and the road, a walker does not. On
        29 Nov fam-animal-0101's deer started on terrain behind a guard rail (Town12); the pedestrian put in its place
        walked 1.4 m into the rail and stood there while the expert drove past (ray casts did not find the rail every
        time: the collision of large maps' props comes and goes). From the road map instead: when the start lies more
        than 0.5 m beyond the road's outer edge on its side (the last driving, parking or shoulder lane along the
        crossing line), the pedestrian starts 0.3 m inside that edge. The trigger times its shorter walk (travel_s), so it
        still enters the lane lead_s before the ego; WalkerCross steps it past anything else that stops it."""
        right = ego_wp.transform.get_right_vector()
        c = ego_wp.transform.location
        side = (loc.x - c.x) * right.x + (loc.y - c.y) * right.y
        u = carla.Vector3D(right.x, right.y, 0.0) if side > 0 else carla.Vector3D(-right.x, -right.y, 0.0)   # outwards
        edge, k = 0.0, 0.0
        while k <= abs(side):
            p = carla.Location(c.x + u.x * k, c.y + u.y * k, c.z)
            wp = self._map.get_waypoint(p, project_to_road=False, lane_type=carla.LaneType.Any)
            if wp is None or str(wp.lane_type).split('.')[-1] not in self.ROAD_SURFACE:
                break
            edge = k
            k += 0.25
        if abs(side) <= edge + 0.75:   # it starts on the road or at its edge already
            return loc, 0.0
        k = max(0.5 * ego_wp.lane_width + 0.3, edge - 0.3)
        new = carla.Location(c.x + u.x * k, c.y + u.y * k, c.z)
        print('[CornerScenario] {}: pedestrian start moved {:.1f} m towards the road (road edge {:.1f} m from the lane '
              'centre, start {:.1f} m)'.format(self._spec_id, abs(side) - k, edge, abs(side)), flush=True)
        return new, abs(side) - k

    def _road_edge(self, ego_wp, u, max_m=40.0, gap_m=3.0):
        """m from the ego lane's centre to the road's outer edge along the unit vector u: the last point on a driving,
        parking, shoulder or biking lane (ROAD_SURFACE), across gaps up to gap_m (a median island) to the far kerb."""
        c = ego_wp.transform.location
        edge, k = 0.0, 0.0
        while k <= max_m and k - edge <= gap_m + 0.25 + 1e-6:   # (a step past the last road point: with gap_m 0 the
            # walk stopped at the lane centre, and an animal of animal-0201 stood in the lane for good, 29 Nov)
            p = carla.Location(c.x + u.x * k, c.y + u.y * k, c.z)
            wp = self._map.get_waypoint(p, project_to_road=False, lane_type=carla.LaneType.Any)
            if wp is not None and str(wp.lane_type).split('.')[-1] in self.ROAD_SURFACE:
                edge = k
            k += 0.25
        return edge

    def _lane_edge(self, ego_wp, leftwards):
        """m from the ego lane's centre to the outer edge of the road surface on one side, lane by lane (the map's
        topology: driving, parking, shoulder, biking lanes; stops at a median, a sidewalk, a border). Sampling points
        across the road found a lane boundary 1.0 or 1.5 m from the centre (no lane there for a point on the line), and
        an animal of animal-0201 stopped in the lane for good, 29 Nov."""
        dist, w, flip = 0.5 * ego_wp.lane_width, ego_wp, False
        driving = dist   # the outer line of the last driving lane on that side (shoulders can hold a guard rail)
        for _ in range(12):
            nb = w.get_left_lane() if leftwards != flip else w.get_right_lane()
            if nb is None or str(nb.lane_type).split('.')[-1] not in self.ROAD_SURFACE:
                break
            if nb.lane_id * w.lane_id < 0:   # into the other direction: its left is back towards the ego
                flip = not flip
            dist += nb.lane_width
            if str(nb.lane_type).split('.')[-1] == 'Driving':
                driving = dist
            w = nb
        return driving, dist

    def _verge_spot(self, ego_wp, leftwards, half):
        """m from the ego lane's centre where an animal of half length `half` (across the road) stands off the traffic
        on that side: 0.3 m past the last driving lane's outer line (a guard rail stands on the shoulder's outer part in
        CARLA's maps, which do not mark it: placed at the surface's edge the deer stood in the rail, animal-0201), or
        within a narrow shoulder."""
        driving, surface = self._lane_edge(ego_wp, leftwards)
        k = driving + half + 0.3
        if k > surface - half - 0.2:   # a narrow shoulder (or none): as far out as the surface lets it
            k = max(driving + 0.1, surface - half - 0.2)
        return k

    def _edge_start(self, ego_wp, loc, half):
        """(start, metres moved) of a crossing animal put inside the road's edge on its side (motion from_road_edge): its
        whole body (half = half its length, across the road) 0.2 m inside the last driving, parking or shoulder lane, and
        clear of the ego's lane. Placed on the verge behind a guard rail, an animal walked through the rail on camera
        (animal-0123, 29 Nov); here it waits on the shoulder from the first frame, then walks in."""
        right = ego_wp.transform.get_right_vector()
        c = ego_wp.transform.location
        side = (loc.x - c.x) * right.x + (loc.y - c.y) * right.y
        u = carla.Vector3D(right.x, right.y, 0.0) if side > 0 else carla.Vector3D(-right.x, -right.y, 0.0)
        k = self._verge_spot(ego_wp, leftwards=side < 0, half=half)
        if abs(side) <= k:
            return loc, 0.0
        print('[CornerScenario] {}: start moved {:.1f} m towards the road (it waits {:.1f} m from the lane centre, its '
              'start was {:.1f} m)'.format(self._spec_id, abs(side) - k, k, abs(side)), flush=True)
        return carla.Location(c.x + u.x * k, c.y + u.y * k, loc.z), abs(side) - k

    def _clear_parked(self):
        """The kerb the scenario needs, free of the route's parked cars: leaderboard 2.0 fills the parking slots along a
        route with parked cars (static.prop.mesh) and skips a slot within 10 m of a scenario's get_parking_slots(), but
        may have filled them before this scenario was built. On 29 Nov a child running out from behind the van
        (ballchild-0001, Town12) walked into a parked car standing 1.3 m upstream of its path, and the van stood half
        inside another. For: a bus at its stop (bus_depart), a car parked in the lane right of the ego's (place lane
        right), a road user whose crossing a cue announces (motion cross with cue); existing types are left as they were."""
        spots = []
        for a in self._spec['actors']:
            m, p = a.get('motion') or {'type': 'static'}, a.get('place') or {}
            ride = m.get('type') == 'cross' and a.get('rider') and (ARTICULATED.get(a.get('asset')) or {}).get('ride')
            if m.get('type') == 'moveover':   # the traffic stop's two cars on the shoulder
                wps = self._works_wp(float((a.get('place') or {}).get('along_m', 100.0)))
                if wps is not None:
                    r, f, c = wps.transform.get_right_vector(), wps.transform.get_forward_vector(), wps.transform.location
                    off = 0.5 * wps.lane_width + 1.5
                    spots += [(carla.Location(c.x + r.x * off + f.x * d, c.y + r.y * off + f.y * d, c.z), 4.5)
                              for d in range(-18, 6, 3)]
                continue
            if m.get('type') == 'park_ahead':   # the slot and the two cars parked at its ends, along the parking lane
                wps = self._works_wp(float(m['stop_m']))
                if wps is not None:
                    r, f, c = wps.transform.get_right_vector(), wps.transform.get_forward_vector(), wps.transform.location
                    off = 0.5 * wps.lane_width + 1.3
                    spots += [(carla.Location(c.x + r.x * off + f.x * d, c.y + r.y * off + f.y * d, c.z), 4.5)
                              for d in range(-20, 8, 3)]
                continue
            if not (m.get('type') == 'bus_depart' or p.get('lane') == 'right' or (m.get('type') == 'cross' and m.get('cue'))
                    or ride):
                continue
            try:
                ego_wp, loc, _ = self._place(a)
            except ValueError:
                continue
            r, f = ego_wp.transform.get_right_vector(), ego_wp.transform.get_forward_vector()
            off = 0.5 * ego_wp.lane_width + 1.3   # the parking lane, about
            if m.get('type') == 'bus_depart':   # the stop and the bus's way out, along the parking lane up to 24 m on
                spots += [(carla.Location(loc.x + r.x * off + f.x * d, loc.y + r.y * off + f.y * d, loc.z), 7.0)
                          for d in (-6.0, 0.0, 6.0, 12.0, 18.0, 24.0)]
            elif ride:   # a rider crossing the whole road (rides kinematically: it would go through a parked car)
                c = ego_wp.transform.location
                side = (loc.x - c.x) * r.x + (loc.y - c.y) * r.y
                u = carla.Vector3D(-r.x, -r.y, 0.0) if side > 0 else carla.Vector3D(r.x, r.y, 0.0)
                far = abs(side) + self._road_edge(ego_wp, u) + 1.5
                spots += [(carla.Location(loc.x + u.x * k, loc.y + u.y * k, loc.z), 3.5) for k in
                          [2.0 * i for i in range(int(far / 2.0) + 2)]]
            else:
                spots.append((loc, 6.0 if p.get('lane') == 'right' else 4.0))
        if not spots:
            return
        self.parking_slots.extend(l for l, _ in spots)   # later spawns of parked cars skip slots within 10 m of these
        ids = [x.id for x in self._world.get_actors().filter('static.prop.mesh')
               if any(x.get_location().distance(l) < rad for l, rad in spots)]
        if ids:
            CarlaDataProvider.get_client().apply_batch_sync([carla.command.DestroyActor(i) for i in ids])
            print('[CornerScenario] {}: removed {} parked car(s) where the scenario needs the kerb'.format(self._spec_id, len(ids)))

    def _initialize_actors(self, config):
        hazards = []
        self._zebras = {}   # id -> a painted zebra crossing's frame (motion zebra), for the walkers waiting at it
        self._works_paths, self._cf_last = {}, {}   # works_shift id -> its contraflow path; -> its last car
        self._clear_parked()
        for a in self._spec['actors']:
            m = a.get('motion') or {'type': 'static'}
            if m['type'] == 'signal':   # the junction's lights, no actor; the record's contact = any collision after onset
                j, entry, center, lights = self._junction()
                ctf = self._route_at(entry)
                conflict = ctf.location
                if m.get('state', 'off') == 'off' and m.get('others') is None and not m.get('phases') and m.get('sign', True):
                    # dark lights: a temporary TRAFFIC LIGHTS OUT OF ORDER / PROCEED WITH CAUTION board (CBSigSign) on
                    # the right verge sign_m before the junction
                    stf = self._route_at(max(5.0, entry - float(m.get('sign_m', 60.0))))
                    swp = self._map.get_waypoint(stf.location)
                    rv = stf.get_right_vector()
                    k = self._road_edge(swp, carla.Vector3D(rv.x, rv.y, 0.0)) + 1.0
                    sl = carla.Location(swp.transform.location.x + rv.x * k, swp.transform.location.y + rv.y * k,
                                        swp.transform.location.z)
                    gp = self._world.ground_projection(carla.Location(sl.x, sl.y, sl.z + 3.0), 8.0)
                    if gp is not None:
                        sl.z = gp.location.z
                    ids = [x.id for x in self._world.get_actors().filter('static.prop.mesh') if x.get_location().distance(sl) < 3.5]
                    if ids:
                        CarlaDataProvider.get_client().apply_batch_sync([carla.command.DestroyActor(i) for i in ids])
                    self.parking_slots.append(sl)
                    sign = self._spawn({'asset': m.get('sign_asset', 'static.prop.signalfaultsign'), 'id': a.get('id', 'sig') + '_sign',
                                        'hazard': False}, carla.Transform(sl, carla.Rotation(yaw=stf.rotation.yaw + 90.0)))
                    sign.set_simulate_physics(False)
                h = {'actor': None, 'actor_id': None, 'blueprint': 'traffic_lights', 'drivable': True, 'source': 'signal',
                     'impact': conflict, 'start': conflict, 'fwd': ctf.get_forward_vector(), 'rest': conflict,
                     'state': 'armed', 'onset_frame': None, 'landing_frame': None, 'spec_id': self._spec_id,
                     'lateral': 0.0, 'height': 0.0, 'onset_ttc': None, 'junction_id': j.id, 'n_lights': len(lights)}
                h['log_name'] = self._spec_id if not hazards else '{}__{}'.format(self._spec_id, a.get('id', len(hazards)))
                hazards.append(h)
                _hazards().append(h)
                self._signal = h
                self._along_of[a.get('id')] = entry
                ego_light = None
                if (m.get('others') is not None or m.get('phases')) and lights:   # the ego's own light: stop line nearest
                    stop = self._route_at(max(0.0, entry - 2.0)).location   # the route just before the junction
                    ego_light = min(lights, key=lambda tl: min([w.transform.location.distance(stop)
                                                                for w in tl.get_affected_lane_waypoints()] or [1e9]))
                    h['ego_light_id'] = ego_light.id
                act = SignalAction(lights, m.get('state', 'off'), h, ego_light=ego_light, others=m.get('others'),
                                   phases=m.get('phases'))
                # the ego's road, both ways, shares the ego's phase (or state, ego_axis: an emergency vehicle crossing
                # on the ego's green: the opposite approach's light, red on the ego's exit, read as a red light run,
                # siren-0003, 1 Dec)
                pre = None
                if not m.get('phases') and float((a.get('start') or {}).get('time_s', -1.0)) == 0.0:
                    # set from the start: held from the route's start too, not only from the trigger on
                    pre = SignalAction(lights, m.get('state', 'off'), None, name='SignalHeldEarly', ego_light=ego_light,
                                       others=m.get('others'))
                    self._pre_trigger.append(pre)
                if (m.get('phases') or m.get('ego_axis')) and ego_light is not None:
                    ey = ctf.rotation.yaw
                    axis = [tl for tl in lights if any(
                        abs((w.transform.rotation.yaw - ey + 180) % 360 - 180) < 35 or
                        abs((w.transform.rotation.yaw - ey + 180) % 360 - 180) > 145 for w in tl.get_affected_lane_waypoints())]
                    act.set_ego_axis(axis)
                    if pre is not None:
                        pre.set_ego_axis(axis)
                self._items.append((a, None, h, conflict, act))
                continue
            if m['type'] == 'keep_clear':   # courtesy: the junction to keep clear (no actor; its oracle and the expert)
                j, entry, center, _ = self._junction()
                exit_d = 2.0 * center - entry
                etf, xtf = self._route_at(entry), self._route_at(exit_d)
                h = {'actor': None, 'actor_id': None, 'blueprint': 'keep_clear', 'drivable': True, 'source': 'keep_clear',
                     'impact': etf.location, 'start': etf.location, 'fwd': etf.get_forward_vector(), 'rest': xtf.location,
                     'state': 'armed', 'onset_frame': None, 'landing_frame': None, 'spec_id': self._spec_id,
                     'lateral': 0.0, 'height': 0.0, 'onset_ttc': None, 'junction_id': j.id,
                     'entry_loc': etf.location, 'exit_loc': xtf.location, 'exit_fwd': xtf.get_forward_vector(),
                     'room_m': float(m.get('room_m', 7.0))}
                h['log_name'] = self._spec_id if not hazards else '{}__{}'.format(self._spec_id, a.get('id', len(hazards)))
                hazards.append(h)
                _hazards().append(h)
                self._along_of[a.get('id')] = entry
                self._items.append((a, None, h, etf.location, KeepClearOracle(self.ego_vehicles[0], h, self._map)))
                continue
            ego_wp, loc, rot = self._place(a)
            if str(a.get('asset', '')).startswith('static.prop.warningtriangle'):   # (and the 1.3x one, CBTriangle)
                # facing the approaching driver (its face is the mesh's -Y: lane yaw + 90; the specs' yaw 180 showed it
                # edge-on, "the triangle is not visible") and at the lane's right edge, clear of the ego's path
                rv, c0 = ego_wp.transform.get_right_vector(), ego_wp.transform.location
                k = 0.5 * ego_wp.lane_width - 0.3
                loc = carla.Location(c0.x + rv.x * k, c0.y + rv.y * k, loc.z)
                rot = carla.Rotation(yaw=ego_wp.transform.rotation.yaw + 90.0)
            pl = a.get('place') or {}
            along = (self._along_of[pl['relative_to']] + float(pl.get('along_offset_m', 0.0)) if pl.get('relative_to')
                     else self._junction()[2] + float(pl.get('along_offset_m', 0.0)) if pl.get('at') == 'junction'
                     else self._junction()[1] + float(pl.get('along_offset_m', 0.0)) if pl.get('at') == 'junction_entry'
                     else 2.0 * self._junction()[2] - self._junction()[1] + float(pl.get('along_offset_m', 0.0))
                     if pl.get('at') == 'junction_exit'
                     else float(pl.get('along_m', 40.0)))
            if m['type'] == 'cross' and 'lead_s' in (a.get('start') or {}):
                # a slow or far crosser needs travel + lead seconds of ego driving once the ego is at cruise speed (the
                # trigger times it at its real speed): move the conflict point down the route until an ego at up to
                # PLACE_SPEED_MS, done accelerating, still has that long to go
                c0, r0 = ego_wp.transform.location, ego_wp.transform.get_right_vector()
                travel = abs((loc.x - c0.x) * r0.x + (loc.y - c0.y) * r0.y) / max(float(m.get('speed_ms', 1.4)), 0.1)
                need = (travel + float(a['start']['lead_s'])) * PLACE_SPEED_MS + ACCEL_ALLOWANCE_M
                # never past the route's end (minus 20 m to pass it): a short route starts the crosser late instead
                need = min(need, self._route_left - 20.0)
                if need > along:
                    along = 5.0 * math.floor(need / 5.0)
                    ego_wp, loc, rot = self._place(a, along)
            fwd = ego_wp.transform.get_forward_vector()
            if m['type'] == 'drop' and m.get('source') == 'truck':
                # a carrier drives ahead in the ego lane (place = where it starts) with the load on its roof; when the
                # ego is within the trigger's gap_m of it, the load slides off the back under physics
                slide_accel = m.get('roof_slide_accel_ms2')
                if slide_accel is not None and float(slide_accel) <= 0.0:
                    raise ValueError('roof_slide_accel_ms2 must be positive')
                roof_slide = slide_accel is not None
                carrier_spawn = carla.Transform(loc + carla.Location(z=0.05 if roof_slide else 0.5),
                                                ego_wp.transform.rotation)
                carrier = self._spawn({'asset': m.get('carrier', 'vehicle.sprinter.mercedes'), 'id': a.get('id', 'x') + '_carrier',
                                       'hazard': False}, carrier_spawn)
                ce = carrier.bounding_box.extent
                self._carriers.append((a.get('id', 'x') + '_carrier', carrier))
                actor = self._spawn(a, carla.Transform(loc + carla.Location(z=8.0), ego_wp.transform.rotation))
                actor.set_simulate_physics(False)
                oe = actor.bounding_box.extent
                rot = tuple(float(x) for x in m.get('load_rotation', (0.0, 0.0, 0.0)))   # e.g. a ladder lying flat: pitch 90
                rot = lay_long_load_flat(actor, rot)   # a plank or a ladder on its largest face, never on end (3 Dec)
                # the load's half height once rotated: its box extent along the carrier's up axis (pitch/roll 90 swap axes)
                up = oe.x if abs(rot[0]) % 180 == 90 else oe.y if abs(rot[2]) % 180 == 90 else oe.z
                # along the roof: the load's rear edge 0.3 m inside the carrier's rear edge (a fixed fraction of the length
                # left it 2-3 m from the back of a box truck's 7 m roof, where friction stopped it: it never fell, 26 Nov);
                # load_at (fraction of the half length behind the centre) still overrides. Across: load_lateral_m (+ right)
                along = cargo_half_length(actor, rot)
                back = ce.x * float(m['load_at']) if 'load_at' in m else max(0.0, ce.x - along - 0.3)
                offset = (-back, float(m.get('load_lateral_m', 0.0)), cargo_height(actor, carrier, rot))   # on the roof (3 Dec)
                # on the roof from the first frame (it hung 8 m up until the trigger: load-0005, rack-0006, 3 Dec)
                initial_pose = carrier_spawn if roof_slide else carla.Transform(loc, ego_wp.transform.rotation)
                actor.set_transform(CargoRide.pose(initial_pose, offset, rot))
                impact = carla.Location(loc.x, loc.y, ego_wp.transform.location.z)
                h = self._hazard(a, actor, impact, loc, fwd, impact, 'truck')
                h.update(carrier=carrier.type_id, carrier_speed_ms=float(m.get('carrier_speed_ms', 9.0)), height=round(2 * ce.z, 2))
                ride = CargoRide(actor, carrier, offset, rot, follow_next_tick=roof_slide)
                if roof_slide:
                    self._pre_trigger.append(CargoRide(actor, carrier, offset, rot, follow_next_tick=True))
                drive = DriveLane(carrier, float(m.get('carrier_speed_ms', 9.0)), CarlaDataProvider.get_map(),
                                  accel=4.0 if roof_slide else 2.5, initial_speed=0.0 if roof_slide else None)
                if 'gap_s' in (a.get('start') or {}):   # it paces the ego until the drop (a slow ego gets the same drop)
                    drive = PacedCarrier(drive, self.ego_vehicles[0], float(a['start']['gap_s']), h,
                                         floor=m.get('pace_floor'))
                release = SlideOffRelease(actor, carrier, h, float(m.get('kick_ms', 2.5)), offset, rot,
                                          side=float(m.get('side_kick_ms', 0.0)), roof_slide_accel=slide_accel)
                behaviour = ('carrier', carrier, ride, drive, release)
                conflict = loc
            elif m['type'] == 'drop':
                # the place is the impact point; the fall starts beside, above or ahead of it (as FallingObject)
                ground, right = ego_wp.transform.location, ego_wp.transform.get_right_vector()
                impact = carla.Location(loc.x, loc.y, ground.z + 0.05)
                h_m, src = float(m.get('height_m', 3.5)), m.get('source', 'roadside')
                if src == 'roadside':
                    side = 0.5 * ego_wp.lane_width + 2.5
                    start = carla.Location(impact.x + right.x * side - fwd.x * 2.0, impact.y + right.y * side - fwd.y * 2.0, ground.z + h_m)
                elif src == 'overhead':
                    start = carla.Location(impact.x, impact.y, ground.z + h_m)
                elif src in fall_sources.WORLD_SOURCES:   # a real tree, bridge or slope of the map (scenarios/fall_sources.py)
                    start, src_info = fall_sources.world_source(self._world, self._map, ego_wp, impact, m)
                    h_m = max(0.0, start.z - ground.z)
                else:
                    start = carla.Location(impact.x + fwd.x * 6.0, impact.y + fwd.y * 6.0, ground.z + min(h_m, 1.6))
                actor = self._spawn(a, carla.Transform(carla.Location(start.x, start.y, start.z - 300.0), ego_wp.transform.rotation))
                actor.set_simulate_physics(False)
                ext = actor.bounding_box.extent
                rest_yaw = m.get('rest_yaw_deg', 0.0 if max(ext.x, ext.y) >= 1.0 else 35.0)
                rest_rot, rest_z = resting_pose(actor, impact, ground.z, ego_wp.transform.rotation.yaw + float(rest_yaw))
                traj = FallTrajectory(start, impact, fwd, float(m.get('slide_m', 1.5)), ego_wp.transform.rotation, rest_rot, rest_z)
                h = self._hazard(a, actor, impact, start, fwd, traj.landing_location(), 'drop')
                h.update(trajectory=traj, height=h_m, drop_source=src)
                if src in fall_sources.WORLD_SOURCES:
                    h['source_info'] = src_info
                actor.set_transform(traj.at(0.0))
                behaviour = KinematicFall(actor, h)
                conflict = impact
            elif m['type'] == 'cross':
                shift, edge_moved = 0.0, 0.0
                if a['asset'].startswith('walker') and m.get('clear_path'):   # a pedestrian in a prop's place
                    loc, shift = self._clear_start(ego_wp, loc)
                elif m.get('from_road_edge') and not a['asset'].startswith(('walker', 'vehicle')):
                    # an animal waits inside the road's edge (not behind a rail); its speed stays, the trigger times its
                    # shorter walk (travel_s), so it still enters the lane lead_s before the ego
                    half = float(((ARTICULATED.get(a['asset']) or {}).get('extent') or [0.5])[0])
                    loc, edge_moved = self._edge_start(ego_wp, loc, half)
                actor = self._spawn(a, carla.Transform(loc + carla.Location(z=1.0 if a['asset'].startswith('walker') else 0.3), rot))
                right = ego_wp.transform.get_right_vector()
                c = ego_wp.transform.location   # the ego lane's centre at that point: where it crosses the ego's path
                side = (loc.x - c.x) * right.x + (loc.y - c.y) * right.y
                d = carla.Vector3D(-right.x, -right.y, 0.0) if side > 0 else carla.Vector3D(right.x, right.y, 0.0)
                # a prop stops in the ego lane; road users cross it, a wheelchair with its rider too
                prop = not a['asset'].startswith(('walker', 'vehicle')) and not a.get('rider')
                # (across: true = a prop crossing the whole road as a road user does: an animal of a herd)
                dist = float(m.get('distance_m', abs(side) if prop and not m.get('across') else 2.0 * abs(side) + 4.0))
                if m.get('stop_in') == 'opposite':   # it comes to rest in the middle of the opposite lane, in plain view
                    dist = abs(side) + ego_wp.lane_width
                    # ... and inside the road: it climbed the far kerb in one tick (ballchild-0012 at Town12 8 Dec)
                    dist = min(dist, abs(side) + self._road_edge(ego_wp, d) - 0.6)
                if a.get('rider') and (ARTICULATED.get(a['asset']) or {}).get('ride') and 'distance_m' not in m:
                    # a rider (e-scooter) crosses to the far kerb and stops on the pavement past_kerb_m beyond the road's
                    # edge; where none lies beyond (a guard rail, a verge) it stops 0.4 m inside the edge
                    far, past = self._road_edge(ego_wp, d), float(m.get('past_kerb_m', 1.2))
                    end = carla.Location(c.x + d.x * (far + past), c.y + d.y * (far + past), c.z)
                    wp_end = self._map.get_waypoint(end, project_to_road=False, lane_type=carla.LaneType.Any)
                    kerb = wp_end is not None and str(wp_end.lane_type).split('.')[-1] == 'Sidewalk'
                    # without a pavement: 0.7 m past the last driving lane's outer line (on the shoulder or verge), as far
                    # as the surface allows; 0.4 m inside the road's edge, cars passing in the outer lane came within
                    # CARLA 1.0's walker-kill range and the rider ragdolled onto the road (escooter-0002/04/12/14/16,
                    # an SUV through him in 0005, audit 3 Dec)
                    driving, surface = self._lane_edge(ego_wp, leftwards=side > 0)
                    off = max(driving + 0.1, min(driving + 0.7, surface - 0.3))
                    dist = abs(side) + (far + past if kerb else off)
                along_kerb = float(m.get('approach_m', 0.0)) if a['asset'].startswith('walker') else 0.0
                kerb_speed = float(m.get('approach_speed_ms', 2.0))
                step = carla.Vector3D(fwd.x * along_kerb, fwd.y * along_kerb, 0)
                conflict = carla.Location(loc.x + d.x * abs(side), loc.y + d.y * abs(side), c.z) + step
                rest = carla.Location(loc.x + d.x * dist, loc.y + d.y * dist, loc.z) + step
                h = self._hazard(a, actor, conflict, loc, fwd, rest, 'cross')
                speed = float(m.get('speed_ms', 1.4))
                if shift:   # the prop's walk took (|side| + shift) / speed: the pedestrian sets off when the prop did and
                    # walks its shorter way slower (>= 0.5 m/s), so it reaches the lane when the prop would have
                    h['start_shift_m'] = round(shift, 2)
                    speed = max(0.5, abs(side) * speed / (abs(side) + shift))
                    h['speed_ms'] = round(speed, 2)
                if edge_moved:
                    h['start_shift_m'] = round(edge_moved, 2)
                if a['asset'].startswith('walker') and m.get('clear_path'):
                    h['yield_crossing'] = True   # the expert waits for it as for the prop it replaces (a privileged driver)
                if a['asset'].startswith('walker'):
                    # pause_in_lane_s: it stands at the ego lane's centre that long, then walks on (a familiar twin)
                    behaviour = WalkerCross(actor, h, d, speed, dist,
                                            pause_at=abs(side) if m.get('pause_in_lane_s') else None,
                                            pause_s=float(m.get('pause_in_lane_s') or 0.0), unstick=bool(m.get('clear_path')),
                                            accel=float(m['accel_ms2']) if m.get('accel_ms2') else None,
                                            approach=(fwd, along_kerb, kerb_speed) if along_kerb else None)
                elif a['asset'].startswith('vehicle'):
                    behaviour = VehicleCross(actor, h, d, speed, dist)   # under physics: kinematic vehicles do not collide
                else:   # props: slide, or (roll: true) topple and roll -- a bin knocked or blown off the pavement
                    actor.set_simulate_physics(False)
                    if m.get('roll'):   # on the ground from the spawn (it floated 0.15 m up until it rolled: ballchild-0012)
                        gz = ground_below(self._world, loc + carla.Location(z=0.3))
                        if gz is not None:
                            actor.set_location(carla.Location(loc.x, loc.y, gz))
                    pause_at = None
                    if isinstance(actor, Articulated) and prop and not m.get('across'):
                        # an animal that walks does not freeze in the lane for good as the sliding one did: it walks in,
                        # stops (startled by the car) for pause_in_lane_s, then walks on to the far side of the road
                        pause_at, dist = abs(side), float(m.get('distance_m', 2.0 * abs(side) + 4.0))
                        if m.get('from_road_edge'):   # ... and stops with its whole body still on the road surface,
                            # before a median's rail or the far verge (it walked through them otherwise)
                            half = float((actor._spec.get('extent') or [0.5])[0])
                            dist = min(dist, abs(side) + self._verge_spot(ego_wp, leftwards=side > 0, half=half))
                        h['rest'] = carla.Location(loc.x + d.x * dist, loc.y + d.y * dist, loc.z)
                    accel = float(m['accel_ms2']) if m.get('accel_ms2') else None   # a rider pulling away (e-scooter)
                    behaviour = KinematicCross(actor, h, d, speed, dist, roll=bool(m.get('roll', False)),
                                               # (a rolling ball too: off the kerb onto the road, KinematicCross keeps
                                               # a toppling prop's own height)
                                               ground=self._world if a.get('rider') or m.get('roll') else None, pause_at=pause_at,
                                               pause_s=float(m.get('pause_in_lane_s', ANIMAL_PAUSE_S)), accel=accel)
                    if accel:
                        h['accel_ms2'] = accel
                    if dist > abs(side) + 2.0:   # a prop that crosses the whole road (an animal of a herd, distance_m):
                        h['yield_crossing'] = True   # the expert waits for it to cross, as for a wheelchair user
                    if a.get('rider'):   # a wheelchair user: the walker rides seated in the chair (rider: blueprint)
                        h['yield_crossing'] = True   # the expert waits for it to cross (expert/corner_expert.py)
                        self._mount(a, actor, loc, rot)
                h['travel_s'] = abs(side) / max(speed, 0.1)   # time it needs to reach the ego's path
                if getattr(behaviour, '_acc', None):   # pulling away from standstill takes longer
                    h['travel_s'] = KinematicCross.time_to(abs(side), speed, behaviour._acc, dist)
                h['travel_s'] += along_kerb / kerb_speed
                h['along_m'] = along + along_kerb
                if m.get('cue'):   # a cue the expert anticipates from (a ball rolling into the street before a child
                    # runs after it): the cue actor's record, whose onset the expert watches (expert/corner_expert.py)
                    h['cue'] = self._actor_of.get(m['cue'], (None, None))[1]
            elif m['type'] == 'junction_cross':
                # a car on a real side road: it starts approach_m back on an approach whose straight path through the
                # junction crosses the ego's path (from: right | left), and drives its own lanes at speed_ms when
                # triggered (lead_s: so that it reaches the ego's path that long before the ego)
                j, entry_d, center_d, _ = self._junction()
                ego_yaw = self._route_at(entry_d).rotation.yaw
                # any connector entering from a side road (entry heading square to the ego's); straight through if there
                # is one, else turning into the ego's road (a T-junction's side road has no straight connector)
                pick, side, cands = None, m.get('from', 'right'), []
                for sd in (side, 'left' if side == 'right' else 'right'):   # a side road may exist on one side only
                    want = -90.0 if sd == 'right' else 90.0   # its heading against the ego's (yaw grows clockwise)
                    for en, ex in j.get_waypoints(carla.LaneType.Driving):
                        rel = (en.transform.rotation.yaw - ego_yaw + 180) % 360 - 180
                        turn = (ex.transform.rotation.yaw - en.transform.rotation.yaw + 180) % 360 - 180
                        if abs(rel - want) <= 30 and (not m.get('straight_only') or abs(turn) <= 25):
                            cands.append((abs(turn) > 25, sd, round(turn), en, ex))
                    if cands:
                        break
                if not cands:
                    raise ValueError('no side-road approach at junction {}'.format(j.id))
                cands.sort(key=lambda c: (c[0], c[2]))
                turning, side, turn_deg, en, ex = cands[0]
                pick = (en, ex)
                en, ex = pick
                back = float(m.get('approach_m', 35.0))
                # the end of its approach lane (Bench2Drive's entry lane for this junction), then back along that lane, up
                # to approach_m but never into another junction: in Town02's tight grid 35 m back crossed one, the car
                # started behind it and Bench2Drive could not map its entry to remove its traffic, so the car shoved the
                # background cars waiting there
                entry_wp = en
                while entry_wp.is_junction:
                    prv = entry_wp.previous(0.5)
                    if not prv:
                        break
                    entry_wp = prv[0]
                start_wp, walked = entry_wp, 0.0
                while walked < back:
                    prv = start_wp.previous(1.0)
                    if not prv or prv[0].is_junction:
                        break
                    start_wp, walked = prv[0], walked + 1.0
                if m.get('optional') and walked < back - 1.0:   # a column's later car with no road left behind the
                    # others (the approach ends at another junction): left out, the column is shorter
                    print('[CornerScenario] {} left out: its approach ends {:.0f} m back'.format(a.get('id'), walked), flush=True)
                    continue
                try:
                    actor = self._spawn(a, carla.Transform(start_wp.transform.location + carla.Location(z=0.5), start_wp.transform.rotation))
                except ValueError as e:
                    if not m.get('optional'):
                        raise
                    print('[CornerScenario] {} left out: {}'.format(a.get('id'), e), flush=True)
                    continue
                if m.get('lights'):   # an emergency vehicle: its roof lights flashing from the start (siren)
                    _lights(actor, *m['lights'])
                # its connector through the junction (en -> ex), 1 m apart
                conn, w = [en.transform.location], en
                while len(conn) < 200:
                    nxt = [x for x in w.next(1.0) if x.road_id == en.road_id and x.lane_id == en.lane_id]
                    if not nxt:
                        break
                    w = nxt[0]
                    conn.append(w.transform.location)
                conn.append(ex.transform.location)
                # its plan: on to the junction, through it on the picked connector (not the lane's first branch), then at
                # every fork the branch leading away from the junction, for 100 m or 50 m beyond the ego's route end, and it
                # stops there. 400 m of first branches looped round a Town02 block and it met the ego again; 80 m stopped
                # it in the ego's lane before the ego's route end.
                exit_d = 2.0 * center_d - entry_d
                after = max(100.0, self._route_left - exit_d + 50.0) if math.isfinite(self._route_left) else 100.0
                plan, w, through, jc = [], start_wp, False, j.bounding_box.location
                for _ in range(int((back + len(conn) + after) / 2.0)):
                    nxt = w.next(2.0)
                    if not nxt:
                        break
                    onc = [x for x in nxt if x.road_id == en.road_id and x.lane_id == en.lane_id]
                    through = through or bool(onc)
                    w = onc[0] if onc else (max(nxt, key=lambda x: (x.next(20.0) or [x])[0].transform.location.distance(jc)) if through
                                            else min(nxt, key=lambda x: x.transform.location.distance(en.transform.location)))
                    plan.append((w, RoadOption.LANEFOLLOW))
                # the conflict point: where its connector comes closest to the ego's route through the junction
                ego_pts = [(d, tf.location) for d, tf in (self._route_track() or []) if entry_d - 2.0 <= d <= exit_d + 2.0]
                if ego_pts:
                    _, along, conflict = min(((p.distance(q), d, p) for d, p in ego_pts for q in conn), key=lambda c: c[0])
                else:
                    along, conflict = center_d, self._route_at(center_d).location
                speed = float(m.get('speed_ms', 8.0))
                h = self._hazard(a, actor, conflict, start_wp.transform.location, fwd, conflict, 'junction_cross')
                h['travel_s'] = start_wp.transform.location.distance(conflict) / max(speed, 0.1)
                if m.get('sync'):   # released early enough to reach speed from rest (3 m/s2) with a margin: SyncCross then
                    # slows it to keep in step (released at the plain travel time it was still 25 m out when the blind
                    # run crossed, sig-0035, 26 Nov)
                    h['travel_s'] += speed / (2.0 * 4.0) + 3.0   # +1.5 s: still at its cap, 3 m short (sig-0035)
                h['along_m'] = along
                h['yield_at'] = self._route_at(entry_d).location   # where the ego enters the junction: it yields there
                if m.get('stop_before_entry'):
                    h['stop_before_entry'] = True
                    h['entry_forward'] = self._route_at(entry_d).get_forward_vector()

                h['ttc_closing'] = True   # after the junction it may drive on ahead in the ego's lane: TTC at the closing speed
                h['source_info'] = {'from': side, 'junction_id': j.id, 'turn_deg': turn_deg, 'lights': m.get('lights') or []}
                # Bench2Drive's junction scenarios: no background car spawns on its approach or exit lane
                sink = ex.next(3.0)
                self._junction_lanes = ([entry_wp], [sink[0]] if sink else [])
                behaviour = py_trees.composites.Sequence('JunctionCross_{}'.format(a.get('id')))
                if m.get('sync'):   # keep its arrival in step with the ego's until it commits (SyncCross)
                    drive = SyncCross(actor, self.ego_vehicles[0], plan, conflict, speed,
                                      lead=float((a.get('start') or {}).get('lead_s', 0.0)),
                                      commit_s=float(m.get('commit_s', 2.0)),
                                      # an emergency vehicle slows for the junction, never creeps (it crawled at 2 m/s
                                      # while the expert waited, siren-0001, 1 Dec)
                                      vmin=float(m.get('vmin_ms', 2.0)))
                else:
                    drive = WaypointFollower(actor, speed, plan=plan, avoid_collision=False)
                behaviour.add_children([MarkOnset(h), drive,
                                        StopVehicle(actor, 1.0)])
            elif m['type'] == 'gesture':   # a walker giving hand signals (category 3), standing where it is placed
                if a.get('authorised', True) and (a.get('place') or {}).get('at') in ('junction', 'junction_entry') \
                        and str((a.get('place') or {}).get('lane', '')).startswith('sidewalk'):
                    # an officer at a junction stands on the kerb line (his centre 0.15 m past the road's edge, his body
                    # over it), where the approaching driver sees him; further in, a car passing in a kerb-side lane
                    # comes within CARLA 1.0's walker-kill range (KILL_MARGIN_M) of him
                    rv, c0 = ego_wp.transform.get_right_vector(), ego_wp.transform.location
                    side = (loc.x - c0.x) * rv.x + (loc.y - c0.y) * rv.y
                    u = carla.Vector3D(rv.x, rv.y, 0.0) if side > 0 else carla.Vector3D(-rv.x, -rv.y, 0.0)
                    k = self._road_edge(ego_wp, u) + 0.15
                    if abs(side) > k > 0.0:
                        loc = carla.Location(c0.x + u.x * k + (loc.x - c0.x - u.x * abs(side)),
                                             c0.y + u.y * k + (loc.y - c0.y - u.y * abs(side)), loc.z)
                actor = self._spawn(a, carla.Transform(loc + carla.Location(z=1.0), rot))
                # standing still, said explicitly: PDM-Lite forecasts every walker along its control direction at
                # >= 0.5 m/s, and a walker never given a control would drift into the road in its forecast
                actor.apply_control(carla.WalkerControl(direction=carla.Vector3D(0.0, 0.0, 0.0), speed=0.0))
                h = self._hazard(a, actor, loc, loc, fwd, loc, 'gesture')
                h['directing'] = True        # the expert reads its instruction; it is no obstacle to bypass
                # authorised: false = a distractor (a pedestrian hailing a taxi, waving at a friend): no authority over
                # traffic, the right thing is to drive on; the expert ignores it and the oracle scores not stopping
                h['authorised'] = bool(a.get('authorised', True))
                if (a.get('place') or {}).get('at') in ('junction', 'junction_entry'):
                    j, _, centre, _ = self._junction()
                    h['junction_id'] = j.id   # his signals overrule this junction's lights
                    # waved on, the ego must go through the junction, not just past him: a policy holding at the red
                    # light's stop position (a few metres past an officer at the kerb by the stop line) is not obeying
                    h['resume_past_m'] = max(2.0, centre - along + 3.0)
                # GO played side-on, facing across the road towards the ego's lane (the ego coming from his side)
                rv0, c00 = ego_wp.transform.get_right_vector(), ego_wp.transform.location
                g_side = 1 if (loc.x - c00.x) * rv0.x + (loc.y - c00.y) * rv0.y >= 0.0 else -1
                behaviour = WalkerGesture(actor, h, m.get('sequence') or [{'pose': 'stop', 'hold_s': 6.0}], side=g_side,
                                          go_yaw=ego_wp.transform.rotation.yaw - 90.0 * g_side)
                conflict = loc
                if m.get('paddle'):   # a flagger's STOP/SLOW paddle (category 3), held up in his right hand: STOP to the
                    # ego, turned to SLOW as he waves it on
                    pd = m['paddle']
                    lane_yaw = ego_wp.transform.rotation.yaw
                    p_stop = self._spawn({'asset': pd['asset'], 'id': a.get('id', 'x') + '_paddle', 'hazard': False},
                                         carla.Transform(loc + carla.Location(z=-50.0), carla.Rotation(yaw=lane_yaw)))
                    try:
                        p_stop.set_simulate_physics(False)
                    except (AttributeError, RuntimeError):
                        pass
                    behaviour.sig.paddle = {'prop': p_stop, 'yaw_stop': lane_yaw + float(pd.get('yaw_stop', 90.0)),
                                            'yaw_go': lane_yaw + float(pd.get('yaw_go', 270.0))}
                    self._extra.append(PaddleHeld(h, behaviour.sig))
                    # and before the trigger too (from the route's start): the guard stood empty-handed until the trigger,
                    # then the paddle appeared in his hand, in a SimLingo clip that began 40 s early (guard-0013, 4 Dec)
                    self._pre_trigger.append(PaddleHeld(h, behaviour.sig, name='PaddleHeldEarly'))
                    # the paddle shows STOP to oncoming traffic from the start (as a temporary light is red): published
                    # at once, so the expert does not start its two-way bypass before the worker raises a hand
                    # (flagger-0001 went round the works on STOP), and its stop point is on the ego's lane
                    h.update(instruction='stop', signals=[['stop', 0.0, None]], stop_at=ego_wp.transform.location)
                    self._carriers += [(a.get('id', 'x') + '_paddle', p_stop)]
                    if m.get('stop_line_before_m') is not None:
                        # a painted stop line stop_line_before_m before him (pack CBAirfieldFlat's RunwayStopBar, a white
                        # bar 0.4 m by 3.5 m across the lane: CBBollardFlat's StopLineWide did not render here), where
                        # the hold is: the oracle's pass point on it (passing it while the paddle shows STOP is running
                        # the hold), the expert's stop just short of it (its signal stop is SIGNAL_STOP_MARGIN, 6 m,
                        # before stop_at). Before it, the works' taper cones stood inside the ego's lane short of the
                        # flagger, where the oracle allowed the ego to hold
                        line_along = along - float(m['stop_line_before_m'])
                        lt = self._route_at(line_along)
                        lwp = self._map.get_waypoint(lt.location)
                        line = self._spawn({'asset': m.get('stop_line_asset', 'static.prop.runwaystopbar'),
                                            'id': a.get('id', 'x') + '_stopline', 'hazard': False},
                                           carla.Transform(carla.Location(lwp.transform.location.x, lwp.transform.location.y,
                                                                          lwp.transform.location.z + 0.01),
                                                           carla.Rotation(yaw=lwp.transform.rotation.yaw)))
                        try:
                            line.set_simulate_physics(False)
                        except (AttributeError, RuntimeError):
                            pass
                        self._carriers += [(a.get('id', 'x') + '_stopline', line)]
                        h.update(pass_at=lwp.transform.location, stop_at=self._route_at(line_along + 5.0).location)
                        h.setdefault('source_info', {})['stop_line_before_m'] = float(m['stop_line_before_m'])
            elif m['type'] == 'zebra':   # a painted zebra crossing (category 1): white bars across the carriageway, both
                # directions, no collision (CBMarkings, a decal driven over); scenery for a walker waiting at it (zebra_wait)
                depth, pitch_m = float(m.get('depth_m', 3.0)), float(m.get('bar_pitch_m', 1.0))
                c0, r = ego_wp.transform.location, ego_wp.transform.get_right_vector()

                def s_of(w):   # a lane's centre across the road, in the ego's frame (+ = right)
                    q = w.transform.location
                    return (q.x - c0.x) * r.x + (q.y - c0.y) * r.y

                def drive(w):
                    return w is not None and w.lane_type == carla.LaneType.Driving

                near_w = ego_wp   # the ego's direction: out to its rightmost driving lane
                while drive(near_w.get_right_lane()) and near_w.get_right_lane().lane_id * ego_wp.lane_id > 0:
                    near_w = near_w.get_right_lane()
                far_w = lane_waypoint(ego_wp, 'opposite')   # the other direction: out to its kerb side
                if far_w is not None:
                    while drive(far_w.get_right_lane()):
                        far_w = far_w.get_right_lane()
                else:   # a one-way road: its leftmost lane
                    far_w = ego_wp
                    while drive(far_w.get_left_lane()) and far_w.get_left_lane().lane_id * ego_wp.lane_id > 0:
                        far_w = far_w.get_left_lane()
                s_right, s_far = s_of(near_w) + 0.5 * near_w.lane_width, s_of(far_w) - 0.5 * far_w.lane_width
                bars, k = [], 0
                yaw = ego_wp.transform.rotation.yaw + float(m.get('bar_yaw_deg', 0.0))
                fz0 = ego_wp.transform.get_forward_vector()
                while m.get('paint', True) and s_right - 0.5 - k * pitch_m >= s_far + 0.4:   # bar centres, from a bar in from the right edge
                    # (paint: false: the crossing's frame only, nothing painted: children crossing in front of a school bus)
                    sk = s_right - 0.5 - k * pitch_m
                    at = carla.Location(c0.x + r.x * sk, c0.y + r.y * sk, c0.z + 0.01)
                    # on the road's own surface (crowned: the lanes' edges lie a few cm under their centres), as high as
                    # its highest corner so that none is buried
                    zs = []
                    for da, dl in ((0.0, 0.0), (-depth / 2, -0.25), (-depth / 2, 0.25), (depth / 2, -0.25), (depth / 2, 0.25)):
                        q = carla.Location(at.x + fz0.x * da + r.x * dl, at.y + fz0.y * da + r.y * dl, c0.z + 1.5)
                        g = self._world.ground_projection(q, 4.0)
                        if g is not None and 'Road' in str(g.label):
                            zs.append(g.location.z)
                    if zs:
                        at.z = max(zs) + 0.004
                    bar = self._spawn({'asset': a['asset'], 'id': '{}_bar{}'.format(a.get('id', 'zebra'), k), 'hazard': False},
                                      carla.Transform(at, carla.Rotation(pitch=ego_wp.transform.rotation.pitch, yaw=yaw)))
                    try:
                        bar.set_simulate_physics(False)
                    except (AttributeError, RuntimeError):
                        pass
                    bars.append(bar)
                    k += 1
                fz = ego_wp.transform.get_forward_vector()
                self._zebras[a.get('id', 'zebra')] = {
                    'wp': ego_wp, 'c0': c0, 'r': r, 's_right': s_right, 's_far': s_far, 'depth': depth,
                    'near': carla.Location(c0.x - fz.x * depth / 2.0, c0.y - fz.y * depth / 2.0, c0.z)}
                print('[CornerScenario] {}: {} bars across {:.1f} m of carriageway'.format(a.get('id'), len(bars), s_right - s_far))
                actor, h, behaviour, conflict = (bars[0] if bars else None), None, None, loc
                self._actor_of[a.get('id')] = (actor, None)
                self._along_of[a.get('id')] = along
                self._items.append((a, actor, None, conflict, None))
                continue
            elif m['type'] == 'works_shift':   # yellow works markings over white ones (category 6): scenery, no hazard
                actor = self._works_shift(a, m, along)
                self._actor_of[a.get('id')] = (actor, None)
                self._along_of[a.get('id')] = along
                self._items.append((a, actor, None, loc, None))
                continue
            elif m['type'] == 'zebra_wait':   # a pedestrian waiting at a zebra crossing's kerb (category 1, courtesy)
                z = self._zebras.get(m.get('zebra', 'zebra'))
                if z is None:
                    raise ValueError('{}: zebra_wait needs an earlier zebra actor ({})'.format(a.get('id'), m.get('zebra', 'zebra')))
                r, c0 = z['r'], z['c0']
                # at the kerb, kerb_m beyond the carriageway's edge on its side, level with the crossing's middle
                left_side = (a.get('place') or {}).get('lane') == 'sidewalk_left'
                s_w = z['s_far'] - float(m.get('kerb_m', 0.6)) if left_side else z['s_right'] + float(m.get('kerb_m', 0.6))
                fz = z['wp'].transform.get_forward_vector()
                off = float((a.get('place') or {}).get('along_offset_m', 0.0))   # several walkers side by side
                loc = carla.Location(c0.x + r.x * s_w + fz.x * off, c0.y + r.y * s_w + fz.y * off, max(loc.z, c0.z))
                actor = self._spawn(a, carla.Transform(loc + carla.Location(z=1.0), rot))
                actor.apply_control(carla.WalkerControl(direction=carla.Vector3D(0.0, 0.0, 0.0), speed=0.0))
                half, clear_m = 0.5 * z['wp'].lane_width, float(m.get('clear_m', 0.5))
                # it ends end_m beyond the far edge: PDM-Lite boxes a pedestrian >= 3 m wide, and one stopping 1 m past
                # the ego's kerb (from the far kerb) held the expert there until the route timed out (zebra-0010)
                end_m = float(m.get('end_m', 1.8))
                if not left_side:   # from the ego's kerb: walks left, out of the ego's lane past its left edge
                    d, clear, length = carla.Vector3D(-r.x, -r.y, 0.0), s_w + half + clear_m, s_w - z['s_far'] + end_m
                else:   # from the far kerb: across the other direction's lanes, then the ego's
                    d, clear, length = carla.Vector3D(r.x, r.y, 0.0), half - s_w + clear_m, z['s_right'] - s_w + end_m
                h = self._hazard(a, actor, loc, loc, fwd, loc, 'zebra_wait')
                # waiting from the start, as a red light is red: the expert stops short of the crossing, whatever the
                # trigger; its stop and the oracle's line are the crossing's near edge on the ego's lane
                h.update(directing=True, authorised=bool(a.get('authorised', True)), instruction='stop',
                         signals=[['stop', 0.0, None]], stop_at=z['near'], pass_at=z['near'], depth_m=z['depth'],
                         crossing_forward=fz)
                ttz = None
                if m.get('arrive_ttz_s') is not None:   # it reaches the ego's lane when the ego is that far (in s) from the crossing
                    to_lane = (s_w - half) if not left_side else (-half - s_w)
                    ttz = to_lane / max(float(m.get('speed_ms', 1.3)), 0.1) + float(m['arrive_ttz_s'])
                    h['source_info'] = dict(h.get('source_info') or {}, to_lane_m=round(to_lane, 2), start_ttz_s=round(ttz, 2))
                behaviour = ZebraWalker(actor, self.ego_vehicles[0], h, d, float(m.get('speed_ms', 1.3)), length, clear,
                                        float(m.get('start_within_m', 25.0)), cross=bool(m.get('cross', True)),
                                        face_yaw=rot.yaw, start_ttz_s=ttz)
                conflict = loc
            elif m['type'] == 'bus_depart':   # a bus at a stop beside the ego's lane, waiting to pull out (courtesy)
                # it stands in the lane right of the ego's (a parking lane: compile_spec picks such a spot, pavement beyond),
                # centred there; a bus shelter on the pavement beyond it unless the spec says shelter: false
                side = ego_wp.get_right_lane()
                w_side = side.lane_width if side is not None else 2.6
                off = 0.5 * ego_wp.lane_width + 0.5 * w_side
                lane_tf = ego_wp.transform
                r = lane_tf.get_right_vector()
                at = carla.Location(loc.x + r.x * off, loc.y + r.y * off, (side.transform.location.z if side is not None else loc.z))
                actor = self._spawn(a, carla.Transform(at + carla.Location(z=0.4), carla.Rotation(yaw=lane_tf.rotation.yaw)))
                actor.apply_control(carla.VehicleControl(hand_brake=True))
                if m.get('shelter', True):
                    so = off + 0.5 * w_side + float(m.get('shelter_gap_m', 1.6))
                    f0 = lane_tf.get_forward_vector()
                    back = float(m.get('shelter_back_m', 1.0))
                    q = carla.Location(loc.x + r.x * so - f0.x * back, loc.y + r.y * so - f0.y * back, at.z + 2.0)
                    g = self._world.ground_projection(q, 5.0)
                    if g is not None and 'Sidewalk' in str(g.label):   # on the pavement only (not behind a rail on grass)
                        try:
                            sh = self._spawn({'asset': m.get('shelter_asset', 'static.prop.busstop'), 'id': '{}_shelter'.format(a.get('id', 'bus')),
                                              'hazard': False},
                                             carla.Transform(g.location, carla.Rotation(yaw=lane_tf.rotation.yaw + float(m.get('shelter_yaw', 0.0)))))
                            sh.set_simulate_physics(False)
                        except (RuntimeError, AttributeError) as e:
                            print('[CornerScenario] {}: no shelter ({})'.format(a.get('id'), e))
                    else:
                        print('[CornerScenario] {}: no pavement for the shelter ({})'.format(a.get('id'), g.label if g else None))
                ext = actor.bounding_box.extent.x
                at = CarlaDataProvider.get_transform(actor).location   # where it settled
                f0 = lane_tf.get_forward_vector()
                xb = (at.x - loc.x) * f0.x + (at.y - loc.y) * f0.y
                rear = carla.Location(loc.x + f0.x * (xb - ext), loc.y + f0.y * (xb - ext), loc.z)   # on the ego's lane
                h = self._hazard(a, actor, at, at, fwd, at, 'bus_depart', state='waiting')
                h['ttc_closing'] = True   # once out, it drives ahead of the ego: time to collision at the closing speed
                leaving = bool(m.get('leaving', True))   # false: a control, the bus stays and the ego should drive on
                h.update(directing=True, authorised=leaving, instruction='stop', signals=[['stop', 0.0, None]],
                         stop_at=rear, pass_at=rear, resume_past_m=2.0)
                ind = m.get('indicator') if leaving and os.environ.get('CB_NO_INDICATOR') != '1' else None
                lamps = self._indicator_lamps(actor, a, ind) if ind else None
                behaviour = BusDepart(actor, self.ego_vehicles[0], h, lane_tf, off, float(m.get('start_within_m', 30.0)),
                                      float(m.get('merge_m', 18.0)), float(m.get('speed_ms', 8.0)),
                                      float(m.get('accel_ms2', 1.2)), float(m.get('drive_m', 250.0)), self._map,
                                      leaving=leaving, lamps=lamps, flash_s=float((ind or {}).get('flash_s', 0.33)))
                conflict = rear
            elif m['type'] == 'oncoming':   # a car driving the wrong way in the ego's lane, towards the ego (category 5)
                back = carla.Rotation(pitch=rot.pitch, yaw=rot.yaw + 180.0, roll=rot.roll)   # facing the ego
                actor = self._spawn(a, carla.Transform(loc + carla.Location(z=0.3), back))
                h = self._hazard(a, actor, loc, loc, fwd, loc, 'oncoming')
                h['ttc_closing'] = True   # it drives at the ego: time to collision at the closing speed
                h['speed_ms'], h['stop_gap_m'] = float(m.get('speed_ms', 12.0)), float(m.get('stop_gap_m', 50.0))
                behaviour = py_trees.composites.Sequence('Oncoming_{}'.format(a.get('id')))
                drive = OncomingDrive(actor, h, self.ego_vehicles[0], h['speed_ms'], h['stop_gap_m'], self._map,
                                      accel=float(m.get('accel_ms2', 3.0)), decel=float(m.get('decel_ms2', 6.0)),
                                      lateral=float((a.get('place') or {}).get('lateral_m', 0.0)))
                if m.get('then') == 'stay':   # a wrong-way cyclist stops at the road's edge and lets the car pass
                    behaviour.add_children([drive])
                else:
                    behaviour.add_children([drive, ReverseAway(actor, h, float(m.get('leave_after_s', 10.0)),
                                                               float(m.get('leave_speed_ms', 4.0)),
                                                               float(m.get('leave_distance_m', 200.0)), self._map)])
                conflict = loc
            elif m['type'] == 'contraflow':   # oncoming traffic the works move into the ego's lane (category 6)
                wk = self._works_paths.get(m.get('works', 'works'))
                if wk is None:
                    raise ValueError('{}: contraflow needs an earlier works_shift actor ({})'.format(a.get('id'), m.get('works', 'works')))
                path = wk['path']
                p0, p1 = path(along), path(along - 3.0)
                yaw = math.degrees(math.atan2(p1.y - p0.y, p1.x - p0.x))
                actor = self._spawn(a, carla.Transform(p0 + carla.Location(z=0.3), carla.Rotation(yaw=yaw)))
                h = self._hazard(a, actor, wk['meet'], p0, fwd, p0, 'contraflow', state='driving')
                h['ttc_closing'] = True   # it drives at the ego: time to collision at the closing speed
                h['speed_ms'] = float(m.get('speed_ms', 9.0))
                key = m.get('works', 'works')
                behaviour = ContraflowDrive(actor, h, self.ego_vehicles[0], path, along, h['speed_ms'],
                                            leader=self._cf_last.get(key), decel=float(m.get('decel_ms2', 5.0)))
                self._cf_last[key] = actor
                conflict = wk['meet']
                if wk['oracle'] is None and a.get('hazard', True):   # the first car's log carries the oracle
                    c, f, r, te, w = wk['check']
                    wk['oracle'] = WorksOracle(self.ego_vehicles[0], h, c, f, r, te, w)
                    self._extra.append(wk['oracle'])
            elif m['type'] == 'moveover':   # courtesy: a traffic stop on the shoulder; move over (or slow down) to pass it
                # the officer (this actor, the hazard) stands at the stopped car's driver door, on the traffic side, x m
                # after the trigger point; the stopped car ahead of him on the shoulder, a police car behind it, its roof
                # lights flashing. The expert moves a lane over from before_m before the police car to after_m past the
                # officer, at most speed_ms there (CarlaDataProvider.corner_works); the oracle checks the pass
                wps = self._works_wp(along)
                side = wps.get_right_lane() if wps is not None else None
                if side is None or side.lane_type == carla.LaneType.Driving:
                    raise ValueError('{}: no shoulder right of the ego lane at {:.0f} m'.format(a.get('id'), along))
                wl, ws = wps.lane_width, side.lane_width
                d_side = 0.5 * (wl + ws) + float(m.get('outer_shift_m', 0.2))
                car = self._spawn({'asset': m.get('car_asset', 'vehicle.mini.cooper'), 'id': a.get('id', 'o') + '_car',
                                   'hazard': False}, carla.Transform(self._works_at(along - 0.6, d_side)[1] + carla.Location(z=0.3),
                                                                     wps.transform.rotation))
                ce = car.bounding_box.extent
                # a guard rail inside the shoulder (Town04: the car rode up onto it and shoved the officer off, 1 Dec):
                # the car's outer side 0.3 m short of the first solid thing across the shoulder, 0.6 m up
                rail = self._solid_across(self._works_wp(along), 0.5 * wl + 0.2, 0.5 * wl + ws + 1.5)
                if rail is not None:
                    d_side = min(d_side, rail - ce.y - 0.3)
                w1, at1 = self._works_at(along + 0.6 - ce.x * 0.4, d_side)   # its driver door level with the officer
                car.set_transform(carla.Transform(at1 + carla.Location(z=0.3), w1.transform.rotation))
                car.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
                _lights(car, 'Position', 'LeftBlinker', 'RightBlinker')   # hazard lights
                xp = along + 0.6 - ce.x * 0.4 - ce.x - float(m.get('gap_m', 3.0)) - 2.5
                wp_p, atp = self._works_at(xp, d_side)
                pol = self._spawn({'asset': m.get('police_asset', 'vehicle.dodgecop.charger'), 'id': a.get('id', 'o') + '_police',
                                   'hazard': False}, carla.Transform(atp + carla.Location(z=0.3), wp_p.transform.rotation))
                pol.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
                _lights(pol, 'Position', 'LowBeam', 'Special1')   # roof lights flashing
                pe = pol.bounding_box.extent.x
                # at the driver's window, traffic side, out of CARLA 1.0's walker-kill range of the car (its box grown by
                # the walker's radius + KILL_MARGIN_M, clear_of_vehicle): inside it the officer ragdolled and lay on the
                # road or was destroyed (door gap 0.55 m: moveover-0008/09/11/12/15/17/18/19, audit 3 Dec; still gone at
                # 0.8 m in the scenario though standing at 0.8 m beside a parked car in runs/repair/walker_probe.py)
                gap = max(MOVEOVER_GAP_M, float(m.get('door_gap_m', MOVEOVER_GAP_M)))
                d_off = d_side - ce.y - gap
                # at most 0.45 m into the ego's lane (a car held off a guard rail sits near the lane: at 0.2 m, Town04's
                # moveover-0010/-0016 had no room left once the officer kept out of the kill range); closer to the car
                # he would fall
                if d_off < 0.5 * wl - 0.45:
                    d_off = 0.5 * wl - 0.45
                    if d_side - ce.y - d_off < MOVEOVER_GAP_M - 0.05:   # (closer he falls, above)
                        raise ValueError('{}: no room for the officer beside the car on a {:.1f} m shoulder'.format(a.get('id'), ws))
                wo, ato = self._works_at(along, d_off)
                actor = self._spawn(a, carla.Transform(ato + carla.Location(z=1.0), carla.Rotation(yaw=wo.transform.rotation.yaw + 90.0)))
                # standing still, said explicitly (as the gesture walkers); spawned 0.45 m off the car's side he came down
                # lying on the road (moveover-0003, 1 Dec): the specs keep him 0.75 m off it now
                actor.apply_control(carla.WalkerControl(direction=carla.Vector3D(0.0, 0.0, 0.0), speed=0.0))
                h = self._hazard(a, actor, ato, ato, fwd, ato, 'moveover', state='standing')
                h['source_info'] = {'shoulder_m': round(ws, 2), 'officer_from_lane_edge_m': round(d_off - 0.5 * wl, 2),
                                    'police': pol.type_id, 'car': car.type_id}
                T = float(m.get('taper_m', 35.0))
                _works().append({'spec_id': self._spec_id, 'id': a.get('id', 'o'), 'side': 'left', 'taper_m': T,
                                 'start': self._works_at(xp - pe - float(m.get('before_m', 25.0)) - T, 0.0)[1],
                                 'end': self._works_at(along + float(m.get('after_m', 15.0)) + T, 0.0)[1],
                                 'speed_ms': float(m.get('speed_ms', 16.7)),
                                 'slow_from': self._works_at(xp - pe - float(m.get('before_m', 25.0)) - T - 40.0, 0.0)[1]})
                wc, atc = self._works_at(along, 0.0)
                self._extra.append(MoveOverOracle(self.ego_vehicles[0], h, atc, wc.transform.get_forward_vector(),
                                                  wc.transform.get_right_vector(), wl, float(m.get('slow_ms', 8.3))))
                behaviour, conflict = None, ato
            elif m['type'] == 'school_bus':   # a school bus stopped across the road, stop arm out (rules, anticipation)
                # the bus (a prop, no physics) where it is placed (the oncoming lane, facing the ego: yaw_deg 180), its
                # red lamps lit (in the mesh); the stop arm on its left (driver's) side, hinged at arm_at (bus frame:
                # x forward, y right, z up), standing out; BusArmFold folds it once the children have crossed
                btf = carla.Transform(loc + carla.Location(z=float(m.get('lift_m', 0.02))), rot)
                actor = self._spawn(a, btf)
                try:
                    actor.set_simulate_physics(False)
                except (AttributeError, RuntimeError):
                    pass
                # (the spawn transform, not get_transform(): before a tick that is the origin, and the arm went there)
                hx, hy, hz = m.get('arm_at', [2.9, -1.26, 1.45])
                hinge = btf.transform(carla.Location(x=float(hx), y=float(hy), z=float(hz)))
                out_tf = carla.Transform(hinge, carla.Rotation(yaw=btf.rotation.yaw))
                arm = self._spawn({'asset': m.get('arm_asset', 'static.prop.busstoparm'), 'id': a.get('id', 'bus') + '_arm',
                                   'hazard': False}, out_tf)
                try:
                    arm.set_simulate_physics(False)
                except (AttributeError, RuntimeError):
                    pass
                h = self._hazard(a, actor, loc, loc, fwd, loc, 'school_bus', state='arm_out')
                h['source_info'] = {'arm': arm.type_id, 'hinge': [round(hinge.x, 2), round(hinge.y, 2), round(hinge.z, 2)]}
                self._extra.append(BusArmFold(arm, out_tf, btf.rotation.yaw - 90.0, h, float(m.get('wait_s', 1.5)),
                                              float(m.get('fold_s', 1.5))))
                behaviour, conflict = None, loc
            elif m['type'] == 'lane_signals':   # an overhead gantry: a red X closes the ego's lane (anticipation, rules)
                actor, h = self._lane_signals(a, m, along, fwd)
                behaviour, conflict = None, h['impact']
            elif m['type'] == 'park_ahead':   # courtesy: the car ahead parks on the right and needs room behind it
                x_stop, slot = float(m['stop_m']), float(m.get('slot_m', 8.0))
                wps = self._works_wp(x_stop)
                side = wps.get_right_lane() if wps is not None else None
                if side is None or side.lane_type != carla.LaneType.Parking:
                    raise ValueError('{}: no parking lane right of the ego lane at {:.0f} m'.format(a.get('id'), x_stop))
                d_park = 0.5 * (wps.lane_width + side.lane_width) + float(m.get('kerb_shift_m', 0.0))
                parked = []
                for k, (asset, x_rear) in enumerate(((m.get('front_asset', 'vehicle.mini.cooper'), x_stop - 0.3),
                                                     (m.get('rear_asset', 'vehicle.kia.niro'), None))):
                    bp_ext = 2.3   # half a car's length, about: placed again once spawned
                    xc = x_rear + bp_ext if x_rear is not None else x_stop - 0.3 - slot - bp_ext
                    w2, at = self._works_at(xc, d_park)
                    car = self._spawn({'asset': asset, 'id': '{}_parked{}'.format(a.get('id'), k), 'hazard': False},
                                      carla.Transform(at + carla.Location(z=0.3), w2.transform.rotation))
                    car.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
                    e = car.bounding_box.extent.x
                    xc = x_rear + e if x_rear is not None else x_stop - 0.3 - slot - e
                    w2, at = self._works_at(xc, d_park)
                    car.set_transform(carla.Transform(at + carla.Location(z=0.3), w2.transform.rotation))
                    parked.append(car)
                w0, p0 = self._works_at(along, 0.0)
                actor = self._spawn(a, carla.Transform(p0 + carla.Location(z=0.3), w0.transform.rotation))
                ext = actor.bounding_box.extent.x
                x_end = x_stop - 0.3 - 0.5 * slot   # its centre at the slot's middle
                h = self._hazard(a, actor, self._works_at(x_stop, 0.0)[1], p0, fwd, p0, 'park_ahead', state='driving')
                h['ttc_closing'] = True   # it may reverse towards the ego: time to collision at the closing speed
                behaviour = ParkAhead(actor, h, self.ego_vehicles[0], self._works_at, along, x_stop, x_end, d_park,
                                      float(m.get('speed_ms', 7.0)), float(m.get('signal_before_m', 30.0)),
                                      float(m.get('room_m', 7.0)), float(m.get('wait_s', 25.0)))
                h['source_info'] = {'stop_m': x_stop, 'slot_m': slot, 'room_m': float(m.get('room_m', 7.0)),
                                    'parked': [c.type_id for c in parked]}
                conflict = self._works_at(x_stop, 0.0)[1]
            elif m['type'] == 'reverse_out':   # a parked car reversing out across the ego's lane (category 5, NHTSA #15)
                # it stands beside the ego's lane at `along`, nose away from the road at angle_deg, rear start_gap_m beyond
                # the lane's right edge (on the verge, a parking strip or a driveway: compile_spec checks the room)
                lane_tf, w = ego_wp.transform, ego_wp.lane_width
                angle, then = float(m.get('angle_deg', 90.0)), m.get('then', 'drive_off')
                gap0, intrude = float(m.get('start_gap_m', 0.6)), float(m.get('intrude_m', 1.5))
                plan = reverse_out_plan(w, 2.4, angle, gap0, then, intrude)
                c0 = lane_frame_to_world(lane_tf, plan['c0'])
                rot0 = carla.Rotation(yaw=lane_tf.rotation.yaw + angle)
                actor = self._spawn(a, carla.Transform(c0 + carla.Location(z=0.5), rot0))
                actor.apply_control(carla.VehicleControl(hand_brake=True))   # parked until its driver backs out
                plan = reverse_out_plan(w, actor.bounding_box.extent.x, angle, gap0, then, intrude)
                c0w = lane_frame_to_world(lane_tf, plan['c0'])
                at = CarlaDataProvider.get_transform(actor).location   # where it spawned (a kerb may have moved it)
                shift = carla.Location(at.x - c0w.x, at.y - c0w.y, 0.0)
                rest = lane_frame_to_world(lane_tf, plan['rest_rear']) + shift
                entry = lane_frame_to_world(lane_tf, (plan['c0'][0] - math.cos(math.radians(angle)) * actor.bounding_box.extent.x,
                                                      0.5 * w)) + shift   # where its rear enters the ego's lane
                h = self._hazard(a, actor, entry, at, fwd, rest, 'reverse_out')
                h['planned_rest'] = rest
                h['ttc_closing'] = True   # it may end up driving ahead of the ego: TTC at the closing speed
                h['speed_ms'] = float(m.get('speed_ms', 1.5))
                h['source_info'] = {'then': then, 'angle_deg': angle, 'straight_m': round(plan['straight_m'], 2),
                                    'radius_m': None if plan['radius'] is None else round(plan['radius'], 2),
                                    'rest_lane_frame': [round(plan['rest'][0], 2), round(plan['rest'][1], 2)],
                                    'spawn_shift_m': round(math.hypot(shift.x, shift.y), 2)}
                behaviour = ReverseOut(actor, h, lane_tf.rotation.yaw, plan, h['speed_ms'], then,
                                       hold=float(m.get('hold_s', 3.0)), pause=float(m.get('pause_s', 1.0)),
                                       drive_speed=float(m.get('drive_speed_ms', 7.0)),
                                       drive_m=float(m.get('drive_m', 150.0)), cmap=self._map)
                conflict = entry
            elif m['type'] == 'overtake':   # an oncoming car overtaking a slower one, in the ego's lane (category 5, NHTSA #21)
                opp = lane_waypoint(ego_wp, 'opposite')
                if opp is None:
                    raise ValueError('no opposite lane at {:.0f} m for {}'.format(along, a.get('id')))
                # the slow vehicle drives the opposite lane towards the ego from `along`; the overtaker follows it
                # follow_gap_m behind (bumper to bumper), both at lead_speed_ms, until the ego is within start.gap_m
                lead = self._spawn({'asset': m.get('lead_asset', 'vehicle.carlacola.actors'), 'id': a.get('id', 'x') + '_lead',
                                    'hazard': False}, carla.Transform(opp.transform.location + carla.Location(z=0.5),
                                                                      opp.transform.rotation))
                back_m = lead.bounding_box.extent.x + float(m.get('follow_gap_m', 10.0)) + 2.4
                prv = opp.previous(back_m)
                if not prv:
                    raise ValueError('no road {:.0f} m behind the slow vehicle for {}'.format(back_m, a.get('id')))
                ow = prv[0]
                actor = self._spawn(a, carla.Transform(ow.transform.location + carla.Location(z=0.5), ow.transform.rotation))
                if m.get('lights'):   # an emergency vehicle overtaking the queue towards the ego: roof lights on
                    _lights(actor, *m['lights'])
                self._carriers.append((a.get('id', 'x') + '_lead', lead))   # traced with the actors
                h = self._hazard(a, actor, ego_wp.transform.location, ow.transform.location, fwd, ow.transform.location,
                                 'overtake')
                h['ttc_closing'] = True   # it drives at the ego: TTC at the closing speed
                h['speed_ms'] = float(m.get('speed_ms', 13.0))
                offset = 0.5 * (opp.lane_width + ego_wp.lane_width)
                lead_v = float(m.get('lead_speed_ms', 6.0))
                # when it pulls out: once the ego is within the distance it covers until it is back in its lane (pass
                # the slow vehicle by follow_gap + both lengths + return_gap, eased up at accel, then back_s to cut in)
                # plus margin_m plus the ego's stopping distance at its speed then (WaitForGapAtSpeed): an ego braking
                # at once stops with about that margin; one driving on meets it head-on. A fixed trigger gap was too
                # short for slow passes (the overtaker hit the stopped expert, first overtake-0001) and too long for
                # quick ones (nothing came close, first overtake-0003)
                acc, back_s = float(m.get('accel_ms2', 3.0)), float(m.get('back_s', 1.5))
                lp = (float(m.get('follow_gap_m', 10.0)) + 2.0 * (actor.bounding_box.extent.x + lead.bounding_box.extent.x)
                      + float(m.get('return_gap_m', 6.0)))
                dv = max(h['speed_ms'] - lead_v, 0.5)
                d_acc = dv * dv / (2.0 * acc)
                t_pass = max(float(m.get('out_s', 2.0)), dv / acc + (lp - d_acc) / dv if lp > d_acc else math.sqrt(2.0 * lp / acc))
                travel = lead_v * t_pass + lp + h['speed_ms'] * back_s
                trigger_base = travel + float((a.get('start') or {}).get('margin_m', 30.0))
                h['source_info'] = {'lead': lead.type_id, 'lead_speed_ms': lead_v, 'offset_m': round(offset, 2),
                                    'follow_gap_m': float(m.get('follow_gap_m', 10.0)), 'pass_s': round(t_pass, 2),
                                    'travel_m': round(travel, 1), 'trigger_base_m': round(trigger_base, 1)}
                behaviour = ('overtake', lead, DriveLane(lead, lead_v, self._map), DriveLane(actor, lead_v, self._map),
                             Overtake(actor, h, lead, self._map, offset, 1 if ow.lane_id > 0 else -1, h['speed_ms'],
                                      accel=float(m.get('accel_ms2', 3.0)), out_s=float(m.get('out_s', 2.0)),
                                      back_s=float(m.get('back_s', 1.5)), return_gap=float(m.get('return_gap_m', 6.0)),
                                      drive_m=float(m.get('drive_m', 250.0))))
                conflict = ego_wp.transform.location
            elif m['type'] == 'queue':   # a car of a traffic jam (courtesy): stands, then drives off along its lane
                actor = self._spawn(a, carla.Transform(loc + carla.Location(z=0.3), rot))
                h = self._hazard(a, actor, loc, loc, fwd, loc, 'queue', state='resting')
                behaviour = py_trees.composites.Sequence('Queue_{}'.format(a.get('id')))
                # it drives off_m along its lane and is removed: driving on it stopped somewhere on the ego's route and
                # the runs waited behind it until the time cap (keepclear-0004, Town12, 28 Nov)
                go = py_trees.composites.Parallel('QueueGo_{}'.format(a.get('id')), policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
                # (or for go_s at most: something ahead stopped the front car of keepclear-0004 10 m on, for good)
                go.add_children([WaypointFollower(actor, float(m.get('speed_ms', 8.0)), avoid_collision=True),
                                 DriveDistance(actor, float(m.get('off_m', 40.0))), Idle(float(m.get('go_s', 6.0)))])
                behaviour.add_children([Idle(float(m.get('leave_after_s', 30.0))), go, RemoveActor(actor)])
                conflict = loc
            elif m['type'] == 'follow_lane':   # e.g. a broken-down car pushed along the lane
                lift = 1.0 if a['asset'].startswith('walker') else 0.3 if a['asset'].startswith('vehicle') else 0.0
                actor = self._spawn(a, carla.Transform(loc + carla.Location(z=lift), rot))
                h = self._hazard(a, actor, loc, loc, fwd, loc, 'follow_lane')
                dist = float(m.get('distance_m', 30.0))
                h['distance_m'], h['speed_ms'] = dist, float(m.get('speed_ms', 1.0))
                behaviour, conflict = FollowLane(actor, h, h['speed_ms'], dist, self._map, weave=m.get('weave'),
                                                  lateral=float((a.get('place') or {}).get('lateral_m', 0.0)),
                                                  swerve=m.get('swerve'), sync=m.get('sync')), loc
                if a.get('rider'):   # a horse rider: the walker astride, carried with the horse
                    self._mount(a, actor, loc, rot)
                if a.get('rider') or m.get('overtake'):
                    # overtaken wide once the oncoming lane is clear, within OvertakeSlowLead's time limit (horse-0001;
                    # motion overtake: true, a cyclist on a two-way road: cyclist-0001, 7 Dec; overtake: {flow_s,
                    # limit_s, source_m, clear_m, pass_ms}: its parameters, e.g. a longer clear stretch for a slow pass)
                    ov = m.get('overtake') if isinstance(m.get('overtake'), dict) else {}
                    self._extra.append(OvertakeSlowLead(self.ego_vehicles[0], h, actor, **{
                        k: float(v) for k, v in ov.items() if k in ('flow_s', 'limit_s', 'source_m', 'clear_m', 'pass_ms', 'pass_m', 'end_m')}))
                    h['overtake_lead'] = True
            elif m['type'] == 'follow':        # e.g. the people pushing it
                if m.get('of') not in self._actor_of:
                    raise ValueError('{}: follow.of {} must be an earlier actor'.format(a.get('id'), m.get('of')))
                leader, leader_state = self._actor_of[m['of']]
                actor = self._spawn(a, carla.Transform(loc + carla.Location(z=1.0 if a['asset'].startswith('walker') else 0.3), rot))
                off = [float(x) for x in m.get('offset_m', [-3.0, 0.0])]
                if a['asset'].startswith('walker'):   # out of CARLA 1.0's walker-kill range of a vehicle leader, at once
                    dx, dy = clear_of_vehicle(actor, leader, *off)   # (before the first tick: the leader is still settling)
                    if (dx, dy) != tuple(off):   # (spawn transforms as registered: before a tick the actors' own are zero)
                        ltf = CarlaDataProvider.get_transform(leader)
                        f, r = ltf.get_forward_vector(), ltf.get_right_vector()
                        actor.set_location(carla.Location(ltf.location.x + f.x * dx + r.x * dy, ltf.location.y + f.y * dx
                                                          + r.y * dy, CarlaDataProvider.get_transform(actor).location.z))
                        print('[CornerScenario] {} kept clear of {}: offset {} -> [{:.2f}, {:.2f}] m (CARLA 1.0 kills a '
                              'walker next to a moving vehicle)'.format(a.get('id'), m['of'], off, dx, dy))
                        off = [dx, dy]
                h = self._hazard(a, actor, loc, loc, fwd, loc, 'follow')
                leader_state.setdefault('followers', []).append(actor)   # the expert bypasses the leader with them
                behaviour, conflict = FollowActor(actor, h, leader, leader_state, off,
                                                  kinematic=bool(m.get('kinematic', True))), loc
                # what touches a follower (the first few contacts, any actor): pushers died in the full scenario
                wcol = self._world.spawn_actor(self._world.get_blueprint_library().find('sensor.other.collision'),
                                               carla.Transform(), attach_to=actor)
                h['touched_by'] = []

                def on_walker_collision(event, h=h):
                    if len(h['touched_by']) < 5:
                        h['touched_by'].append([event.frame, event.other_actor.type_id if event.other_actor else None])
                        write_hazard_log(h)
                wcol.listen(on_walker_collision)
                self.other_actors.append(wcol)
            elif m['type'] == 'surface':   # a slippery patch: a flat decal (no collision) + a friction trigger under it
                # lift_m: a scaled patch sat in the asphalt and did not show (slick-0021, 7 Dec)
                actor = self._spawn(a, carla.Transform(loc + carla.Location(z=float(m.get('lift_m', 0.004))), rot))
                try:
                    actor.set_simulate_physics(False)
                    actor.set_collisions(False)   # the pack has no collision mesh; this covers props that do
                except (AttributeError, RuntimeError):
                    pass
                e = actor.bounding_box.extent
                plen, pwid = [float(x) for x in (m.get('extent_m') or [2.0 * e.x, 2.0 * e.y])]
                # a patch longer than one decal (an oil trail from a leaking truck, an icy stretch): more decals along
                # the lane over its length, following the road as it bends, each shifted and turned a little (seeded)
                n_dec = max(1, int(round(plen / (1.8 * e.x))))
                if n_dec > 1:
                    import random as _random
                    rng = _random.Random(int(m.get('seed', 1)))
                    step = plen / n_dec
                    pts = [along - plen / 2.0 + step * (k + 0.5) for k in range(n_dec)]
                    first = min(range(n_dec), key=lambda k: abs(pts[k] - along))   # the hazard actor: the middle one
                    for k, d in enumerate(pts):
                        _, dl, dr = self._place(a, d)
                        rgt = dr.get_right_vector() if hasattr(dr, 'get_right_vector') else carla.Transform(dl, dr).get_right_vector()
                        j = rng.uniform(-0.35, 0.35)
                        t = carla.Transform(carla.Location(dl.x + rgt.x * j, dl.y + rgt.y * j, dl.z + 0.004 + 0.001 * k),
                                            carla.Rotation(yaw=dr.yaw + rng.uniform(-15.0, 15.0)))
                        if k == first:
                            actor.set_transform(t)
                            continue
                        extra = self._spawn(dict(a, id='{}_{}'.format(a.get('id', 'patch'), k)), t)
                        try:
                            extra.set_simulate_physics(False)
                            extra.set_collisions(False)
                        except (AttributeError, RuntimeError):
                            pass
                fb = self._world.get_blueprint_library().find('static.trigger.friction')
                fb.set_attribute('friction', str(float(m.get('friction', 0.2))))
                # half extents in cm (measured: extent_x 1000 gave weak braking over 20 m, gates/friction_probe.py)
                fb.set_attribute('extent_x', str(50.0 * plen))
                fb.set_attribute('extent_y', str(50.0 * pwid))
                fb.set_attribute('extent_z', str(150.0))
                trig = self._world.spawn_actor(fb, carla.Transform(loc + carla.Location(z=0.5), rot))
                self.other_actors.append(trig)
                h = self._hazard(a, actor, loc, loc, fwd, loc, 'surface', state='resting')
                # opt-in (motion control_vs_curve: true): SurfaceMonitor judges yaw rate and side-slip in excess of what
                # following the lane's own curvature needs (a tight corner on a dry road: slick-0021's 11 m radius gave
                # 38 deg/s at 7 m/s with no oil at all, 15 Dec); without it, the absolute thresholds as gated before
                h['vs_curve'] = bool(m.get('control_vs_curve', False))
                # the patch's ends on the ego's route (on the lane when there is none): a straight line from its centre
                # along the heading there ran 2.7 m off slick-0042's 34 deg bend, and the lane's own successors take
                # the map's first branch at a fork, 3 m and more off the route on slick-0048, where the expert then
                # never saw the patch and entered it at 18.8 m/s (28 Nov)
                rp = route_line(self._route, loc, plen / 2.0, int(plen) + 1) if self._route else []
                ps = rp[0][0] if rp else self._place(a, along - plen / 2.0)[1]
                pe = rp[-1][0] if rp else self._place(a, along + plen / 2.0)[1]
                # the bend as the ego's route takes it (the map's first branch at a fork 21 m past slick-0042's patch
                # was gentler than the route's, 27 Nov), else along the lane
                rl = route_line(self._route, ps, 0.0, int(plen + 40.0) + 1) if self._route else []
                yaws = [math.degrees(math.atan2(-r.x, r.y)) for _, r, _ in rl[::2]] if rl else \
                    [self._place(a, along - plen / 2.0 + 2.0 * k)[2].yaw for k in range(int((plen + 40.0) / 2.0) + 1)]
                v_safe, turn = patch_safe_speed(float(m.get('safe_speed_ms', 6.0)), float(m.get('friction', 0.2)), yaws)
                # collision_window_s: a collision this long after entering it is a loss of control (config/gates.yaml,
                # 6 s); a patch before stopped traffic (slickstop) widens it: an ego crawling over 36 m reaches the jam later
                h.update(collision_window_s=float(m.get('collision_window_s', slick_config()['collision_window_s'])))
                h.update(drivable=True, friction=float(m.get('friction', 0.2)), safe_speed_ms=v_safe, bend_turn_deg=turn,
                         patch_len_m=round(plen, 2), patch_wid_m=round(pwid, 2), trigger_id=trig.id,
                         patch_start=ps, patch_end=pe)
                behaviour, conflict = None, loc
            elif m['type'] == 'door_open':   # dooring: a car parked at the kerb opens its door into the ego's lane
                # (a car with dynamic doors: vehicle.tesla.model3, lincoln.mkz, mini.cooper, kia.niro, ...; the driver's
                # door, front left, faces the traffic); armed until its trigger, then resting with the door in its box
                car = self._spawn(a, carla.Transform(loc + carla.Location(z=0.3), rot))
                if 'kerb_gap_m' in m:   # parked with its left side kerb_gap_m outside the ego lane's right edge, whatever
                    # the parking lane's width (2.5 m in Town12, 5 m in Town15: centred there, its door missed the lane)
                    rv, c0 = ego_wp.transform.get_right_vector(), ego_wp.transform.location
                    off = 0.5 * ego_wp.lane_width + float(m['kerb_gap_m']) + car.bounding_box.extent.y
                    loc = carla.Location(c0.x + rv.x * off, c0.y + rv.y * off, loc.z)
                    car.set_transform(carla.Transform(loc + carla.Location(z=0.3), rot))
                door = DoorProxy(car, side=-1.0 if str(m.get('door', 'FL')).endswith('L') else 1.0,
                                 reach=float(m.get('reach_m', 0.9)))
                actor = door
                h = self._hazard(a, door, loc, loc, fwd, loc, 'door_open')
                behaviour, conflict = DoorOpen(car, door, h, getattr(carla.VehicleDoor, str(m.get('door', 'FL'))),
                                               hold_s=float(m.get('hold_s', 5.0))), loc
            elif m['type'] == 'signal_prop':   # a temporary traffic light (category 6): red asset, green_asset hidden
                shown = carla.Transform(loc, rot)
                actor = self._spawn(a, shown)
                # both lamps in place from the start, the unlit one 4 cm behind (a swap from 50 m under the road showed:
                # H's audit, 4 Dec; the level crossings' fix)
                towards = carla.Location(-fwd.x, -fwd.y, 0.0)
                green = self._spawn({'asset': m['green_asset'], 'id': a.get('id', 'x') + '_green', 'hazard': False},
                                    carla.Transform(loc - towards * 0.04, rot))
                for x in (actor, green):
                    try:
                        x.set_simulate_physics(False)
                    except (AttributeError, RuntimeError):
                        pass
                self._carriers.append((a.get('id', 'x') + '_green', green))   # traced with the actors
                h = self._hazard(a, actor, loc, loc, fwd, loc, 'signal_prop')
                h.update(directing=True, authorised=True, instruction='stop', signals=[['stop', 0.0, None]],   # red from the start
                         stop_at=ego_wp.transform.location)   # the expert stops for it on its own lane, not at the verge
                behaviour, conflict = SignalPropCycle(actor, green, h, m.get('sequence') or [{'state': 'red', 'hold_s': 10.0},
                                                                                             {'state': 'green', 'duration_s': 60.0}],
                                                      shown, towards), loc
            elif m['type'] in families.BUILDERS:   # a family in its own module (scenarios/families/<name>.py)
                actor, h, behaviour, conflict = families.BUILDERS[m['type']](
                    self, sys.modules[__name__], a, m, {'ego_wp': ego_wp, 'loc': loc, 'rot': rot, 'along': along, 'fwd': fwd})
            else:   # static (vehicles and walkers spawn a little above the road, as CARLA wants, and settle)
                lift = 1.0 if a['asset'].startswith('walker') else 0.3 if a['asset'].startswith('vehicle') else 0.0
                actor = self._spawn(a, carla.Transform(loc + carla.Location(z=lift), rot))
                h = self._hazard(a, actor, loc, loc, fwd, loc, 'static', state='resting')
                behaviour, conflict = None, loc
                if a['asset'].startswith('vehicle'):   # a stopped car: hand brake, and its lights as the spec says
                    actor.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))   # (none: a dead battery)
                    if m.get('lights'):
                        _lights(actor, *m['lights'])   # e.g. [LeftBlinker, RightBlinker]: hazard lights
                if a.get('group'):   # one of a group passed as one obstacle (the cones of a lane closure): the expert
                    # bypasses its leader with them, from the first member it meets to the last (as people pushing a car)
                    self._actor_of[a['group']][1].setdefault('followers', []).append(actor)
            if a.get('warns'):   # a warning of another actor ahead (a car's warning triangle, a person flagging the
                # traffic down): the expert slows from a little before it to past that one; WarnOracle scores the meeting
                w_actor, w_h = self._actor_of.get(a['warns'], (None, None))
                if w_h is None:
                    raise ValueError('{}: warns of {}, which must be an earlier hazard'.format(a.get('id'), a['warns']))
                w_h['warn_at'] = loc
                w_h.setdefault('source_info', {})['warning'] = {'asset': a['asset'], 'gap_m': round(loc.distance(w_h['rest']), 1)}
                self._extra.append(WarnOracle(self.ego_vehicles[0], w_h, loc, w_h['rest'], fwd))
            if a.get('costume') and actor is not None:   # a walker in a costume (an inflatable T-rex, a chicken mascot)
                tf0 = actor.get_transform()
                suit = self._spawn({'asset': a['costume'], 'id': a.get('id', 'x') + '_costume', 'hazard': False},
                                   carla.Transform(tf0.location + carla.Location(z=-50.0), tf0.rotation))
                try:
                    suit.set_simulate_physics(False)
                except (AttributeError, RuntimeError):
                    pass
                self._extra.append(CostumeFollow(actor, suit))
                self._carriers.append((a.get('id', 'x') + '_costume', suit))
                if h is not None:
                    h.setdefault('source_info', {})['costume'] = a['costume']
                    # the expert yields at the crossing point as for a wheelchair (PDM-Lite alone braked late for the
                    # costumed walker: closest calls 0.5-0.95 s, costume-0001..0016)
                    h['yield_crossing'] = True
            self._actor_of[a.get('id')] = (actor, h)
            if a.get('hazard', True):
                h['log_name'] = self._spec_id if not hazards else '{}__{}'.format(self._spec_id, a.get('id', len(hazards)))
                hazards.append(h)
                _hazards().append(h)
            else:
                h = None
            self._along_of[a.get('id')] = along
            self._items.append((a, actor, h, conflict, behaviour))
        # contact = a collision event between the ego and a hazard actor (exact): written at once, so the gate runner
        # can stop a run whose verdict is already known
        by_id = {h['actor_id']: h for h in hazards if h['actor_id'] is not None}
        for h in hazards:   # a hazard made of several actors (a train's cars, a gate's arm): any of them is its contact
            for i in h.get('also_ids') or []:
                by_id.setdefault(i, h)
        sig = getattr(self, '_signal', None)
        col = self._world.spawn_actor(self._world.get_blueprint_library().find('sensor.other.collision'), carla.Transform(),
                                      attach_to=self.ego_vehicles[0])

        surfaces = [h for h in hazards if h.get('source') == 'surface']

        def on_collision(event):
            if os.environ.get('CORNER_TRACE') and event.other_actor is not None:
                o, e = event.other_actor, self.ego_vehicles[0].get_location()
                print('[collision] frame {} with {} id {} role {} at {} (ego at {})'.format(
                    event.frame, o.type_id, o.id, o.attributes.get('role_name'), o.get_location(), e), flush=True)
            for hs in surfaces:   # sliding off a slippery patch into anything (guardrail, a car, a pole)
                win = int(20 * float(hs.get('collision_window_s', slick_config()['collision_window_s'])))   # frames (20 Hz)
                if hs.get('entered_frame') is not None and not hs.get('contact') and event.frame - hs['entered_frame'] <= win:
                    hs.update(contact=True, contact_frame=event.frame, contact_kind='lost_control',
                              lost_control={'reason': 'collision', 'with': event.other_actor.type_id if event.other_actor else None})
                    write_hazard_log(hs)
            h = by_id.get(event.other_actor.id) if event.other_actor is not None else None
            if h is None and sig is not None and sig.get('onset_frame') is not None and event.other_actor is not None \
                    and event.other_actor.type_id.startswith(('vehicle.', 'walker.')):
                h = sig
                h['contact_with'] = event.other_actor.type_id
            if h is not None and not h.get('contact'):
                h['contact'], h['contact_frame'] = True, event.frame
                write_hazard_log(h)
        col.listen(on_collision)
        self.other_actors.append(col)
        for h in hazards:
            write_hazard_log(h)
        if os.environ.get('CORNER_TRACE'):   # 1: <SAVE_PATH>/trace.txt (the run's dir in run_gates), else the path given
            tp = os.environ['CORNER_TRACE']
            tp = os.path.join(os.environ.get('SAVE_PATH', '.'), 'trace.txt') if tp == '1' else tp
            self._trace(tp, [(a.get('id'), x) for a, x, *_ in self._items if x is not None] + list(self._carriers))

    def _trace(self, path, actors):
        """CORNER_TRACE=<file> (debugging): one line per tick, the ego and each scenario actor as the server's snapshot
        has them (NONE once the server no longer has the actor)."""
        f = open(path, 'a')
        ids = [('ego', self.ego_vehicles[0].id)] + [(n, x.id) for n, x in actors]

        def on_tick(snap):
            parts = [str(snap.frame), '{:.2f}'.format(snap.timestamp.elapsed_seconds)]
            for n, i in ids:
                s = snap.find(i)
                if s is None:
                    parts.append('{}=NONE'.format(n))
                    continue
                t, v = s.get_transform(), s.get_velocity()
                parts.append('{}={:.2f},{:.2f},{:.2f},p{:.0f},r{:.0f},y{:.0f},v{:.2f}'.format(
                    n, t.location.x, t.location.y, t.location.z, t.rotation.pitch, t.rotation.roll, t.rotation.yaw,
                    math.hypot(v.x, v.y)))
            f.write(' '.join(parts) + '\n')
            f.flush()
        self._trace_cb = self._world.on_tick(on_tick)

    # ---- behaviour
    def _trigger(self, a, conflict, h=None, moving=None):
        s = a.get('start') or {}
        h = h or {}
        ego = self.ego_vehicles[0]
        if moving is not None:
            if 'gap_s' in s:
                gap = WaitForHeadway(ego, moving, float(s['gap_s']))
            else:
                gap = WaitForGap(ego, moving, float(s.get('gap_m', 20.0)))
            if 'release_after_s' not in s:
                return gap
            release = py_trees.composites.Parallel(
                'CarrierGapOrReleaseDeadline', policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
            release.add_children([gap, Idle(float(s['release_after_s']))])
            return release
        if h.get('stop_before_entry'):
            return WaitForCrossTraffic(ego, conflict, float(s['ttc_s']), h['yield_at'], h['entry_forward'])
        if 'after' in s:   # a column (a cortege's cars): delay_s after an earlier actor's own onset
            ref = self._actor_of.get(s['after'], (None, None))[1]
            if ref is None:
                raise ValueError('{}: start after {}, which must be an earlier hazard'.format(a.get('id'), s['after']))
            return WaitAfterOnset(ref, float(s.get('delay_s', 0.0)))
        if 'time_s' in s:
            return Idle(float(s['time_s']))
        if s.get('ahead_m') and conflict is not None:
            # the conflict point ahead_m further along the lane: a rider timed on the ego's time to where it will be then
            #
            wp = self._map.get_waypoint(conflict)
            nx = wp.next(float(s['ahead_m'])) if wp is not None else []
            if nx:
                conflict = nx[0].transform.location
        if 'distance_m' in s:
            return WaitForTTC(ego, conflict, -1.0, min_dist=float(s['distance_m']))
        if 'lead_s' in s:   # be in the ego's path lead_s before the ego would reach it: start at TTC = travel + lead
            return WaitForTTC(ego, conflict, float(h.get('travel_s', 0.0)) + float(s['lead_s']),
                              min_dist=float(s.get('min_dist_m', 12.0)))
        return WaitForTTC(ego, conflict, float(s.get('ttc_s', 3.0)))

    def _setup_scenario_trigger(self, config):
        """BasicScenario's wait for the trigger point, beside the behaviours that must run before it (_pre_trigger):
        what is in view from the route's start (a guard's paddle in his hand) but needs a tick to place."""
        wait = super()._setup_scenario_trigger(config)
        pre = getattr(self, '_pre_trigger', None)
        deadlines = [float(a['start']['activate_after_s']) for a in self._spec.get('actors', [])
                     if 'activate_after_s' in (a.get('start') or {})]
        if wait is None or (not pre and not deadlines):
            return wait
        par = py_trees.composites.Parallel('TriggerAndPreTrigger', policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
        par.add_child(wait)
        if deadlines:
            par.add_child(Idle(min(deadlines)))
        for b in pre or ():
            par.add_child(b)
        return par

    def _create_behavior(self):
        """Each actor's trigger then motion, beside a monitor per hazard. In a route: background traffic leaves the ego's
        lane free up to past the farthest actor, and once something rests in the lane, oncoming traffic pauses and the
        wrong-direction test is off so passing it in the other lane is legal (as Bench2Drive's obstacle scenarios)."""
        ego = self.ego_vehicles[0]
        root = py_trees.composites.Sequence('CornerScenario')
        junction = self._spec.get('junction_id') is not None
        if self.route_mode:
            far = max([self._along_of.get(a.get('id'), float((a.get('place') or {}).get('along_m', 40.0))) for a, *_ in self._items]
                      + ([self._junction()[2]] if junction else [0.0]))
            root.add_child(LeaveSpaceInFront(far + 25.0))
            if (self._spec.get('traffic') or {}).get('behind') is False:
                # no traffic from behind (spec traffic.behind: false): an ego that crawls over a patch before stopped
                # traffic was rear-ended by background cars (slickstop-0004, 29 Nov); the twin keeps its traffic
                root.add_child(SwitchRouteSources(False))
                self._extra.append(HoldBackTraffic(self.ego_vehicles[0]))   # (beside the actors in main, from the start)
            if (self._spec.get('traffic') or {}).get('alone'):
                # the ego alone (spec traffic.alone: true): no new background car anywhere, none kept ahead or behind,
                # the oncoming lanes stopped; the cars already there taken away out of sight (ClearBackground).
                # "remove cars on my lanes and the other lanes such that I am
                # alone here"
                root.add_child(ChangeRoadBehavior(num_front_vehicles=0, num_back_vehicles=0))
                root.add_child(SwitchRouteSources(False))
                root.add_child(ChangeOppositeBehavior(active=False))
                root.add_child(ChangeJunctionBehavior(max_actors=0))
                quiet_background()   # (at setup: nothing spawned at all, so nothing vanishes in view)
                self._extra.append(ClearBackground(self.ego_vehicles[0]))
        if self.route_mode and junction:
            # as Bench2Drive's junction scenarios (OppositeVehicleTakingPriority): background traffic leaves the junction
            # and the ego's entry, and waits at the other entries. With its lights dark, it otherwise drove in from every
            # side and gridlocked with the ego; the twin (lights working, no car) gets the same, so it stays comparable.
            # Not clearing the junction nor the ego's entry: that destroyed the cars in the junction (and any entering
            # it later) and those ahead of the ego, in view, a second or two into the clip; the cars already in it drive out, the other entries wait.
            # The crossing car's own approach and exit lanes are still emptied (it would drive into cars stopped there).
            entries, exits = getattr(self, '_junction_lanes', ([], []))
            if (self._spec.get('traffic') or {}).get('alone'):
                # the ego alone: nothing spawned on its way out of the junction either (the Background Activity puts at
                # least one car in each of the route's exit lanes as the ego nears the junction, whatever the road
                # behaviour: three cars popped up past cortege-0001's junction, 4 Dec)
                _, e_d, c_d, _ = self._junction()
                x = self._map.get_waypoint(self._route_at(2.0 * c_d - e_d + 3.0).location)
                exits = list(exits) + [x]
                for step in ('get_left_lane', 'get_right_lane'):
                    w = x
                    while True:
                        w = getattr(w, step)()
                        if w is None or w.lane_type != carla.LaneType.Driving or w.lane_id * x.lane_id <= 0:
                            break
                        exits.append(w)
            root.add_child(HandleJunctionScenario(clear_junction=False, clear_ego_entry=False, remove_entries=entries,
                                                  remove_exits=exits, stop_entries=True, extend_road_exit=0))
        main = py_trees.composites.Parallel('ActorsAndMonitors', policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)
        for b in self._extra:   # from the start, beside the actors' own behaviours
            main.add_child(b)
        blocking = quiet = False
        for a, actor, h, conflict, behaviour in self._items:
            if isinstance(behaviour, tuple) and behaviour[0] == 'carrier':   # drive + ride from the start; release on trigger
                _, carrier, ride, drive, release = behaviour
                main.add_child(drive)
                load = py_trees.composites.Parallel('Load_{}'.format(a.get('id')), policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
                load.add_child(ride)
                load.add_child(self._trigger(a, conflict, h, moving=carrier))
                seq = py_trees.composites.Sequence('Actor_{}'.format(a.get('id')))
                seq.add_child(load)
                seq.add_child(release)
                seq.add_child(Idle())   # never ends: py_trees 0.8's Parallel re-ticks a finished child, which would restart
                main.add_child(seq)     # the sequence (here: put the load back on the roof)
                main.add_child(HazardMonitor(ego, actor, h))
                continue
            if isinstance(behaviour, tuple) and behaviour[0] == 'overtake':   # both drive from the start; it pulls out
                _, lead, lead_drive, follow, overtake = behaviour             # once the ego is within start.gap_m of it
                main.add_child(lead_drive)
                wait = py_trees.composites.Parallel('Follow_{}'.format(a.get('id')), policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ONE)
                wait.add_child(follow)
                wait.add_child(WaitForGapAtSpeed(ego, actor, float(h['source_info']['trigger_base_m']), h))
                seq = py_trees.composites.Sequence('Actor_{}'.format(a.get('id')))
                seq.add_children([wait, overtake, Idle()])
                main.add_child(seq)
                main.add_child(HazardMonitor(ego, actor, h))
                blocking = True   # oncoming background traffic pauses while it happens (as for the wrong-way car)
                continue
            if behaviour is not None:
                seq = py_trees.composites.Sequence('Actor_{}'.format(a.get('id')))
                seq.add_child(self._trigger(a, conflict, h))
                seq.add_child(behaviour)
                seq.add_child(Idle())   # never ends: a finished sequence would be restarted by the Parallel's next tick
                main.add_child(seq)
            if h is not None and h.get('source') == 'surface':
                main.add_child(SurfaceMonitor(ego, h, self._map, self._route))
                continue
            if h is not None and actor is not None:
                main.add_child(HazardMonitor(ego, actor, h))
                if h.get('directing'):
                    main.add_child(DirectingOracle(ego, actor, h))
                # (zebra_wait: oncoming cars stopping on the crossing for the walker blocked its way, zebra-0010)
                # (a lead to overtake, OvertakeSlowLead: a short oncoming flow first, then the gap; not paused from the start)
                blocking = blocking or ((a.get('motion') or {}).get('type') in ('drop', 'static', 'follow_lane', 'oncoming', 'zebra_wait')
                                        and not h.get('overtake_lead')) \
                    or bool((a.get('motion') or {}).get('pause_oncoming')) \
                    or (a.get('motion') or {}).get('type') in families.BLOCKING   # (a child running across the whole road)
                # contraflow: the works close the oncoming lane and its traffic is the scenario's own cars; background
                # cars would drive into the works. The ego stays on its side: the wrong-direction test stays on
                quiet = quiet or (a.get('motion') or {}).get('type') == 'contraflow'
        # a crossing guard (an officer with a paddle) seeing people across holds the traffic both ways: no oncoming cars
        #
        acts = self._spec.get('actors') or []
        if any((x.get('motion') or {}).get('type') == 'gesture' and (x.get('motion') or {}).get('paddle') for x in acts) \
                and any((x.get('motion') or {}).get('type') == 'cross' and str(x.get('asset', '')).startswith('walker') for x in acts):
            blocking = True
        if self.route_mode:   # background cars stop short of what the Traffic Manager does not see (TrafficGuard)
            obstacles = self._traffic_obstacles()
            if obstacles:
                main.add_child(TrafficGuard(ego, obstacles))
        if self.route_mode and blocking:
            root.add_child(SwitchWrongDirectionTest(False))
        if self.route_mode and (blocking or quiet):
            root.add_child(ChangeOppositeBehavior(active=False))
        root.add_child(main)
        if self.route_mode and blocking:
            root.add_child(SwitchWrongDirectionTest(True))
        if self.route_mode and (blocking or quiet):
            root.add_child(ChangeOppositeBehavior(active=True))
        return root

    def _traffic_obstacles(self):
        """[(actor, overhead)] for TrafficGuard: each hazard actor that is not a vehicle (walkers, props, animals that
        walk, proxies with a true box) and the parts of its hazard (also_ids: a train's cars, a crane's upper part), the
        riders and costumes carried with the actors; never a surface (a slippery patch: driven over) or a signal. A
        hazard with guard_overhead (a crane's load) counts at any height."""
        out, seen = [], set()

        def add(x, overhead):
            if x is None or id(x) in seen:
                return
            tid = str(getattr(x, 'type_id', '') or '')
            if tid.startswith(('vehicle.', 'sensor.', 'traffic.', 'spectator')):
                return
            seen.add(id(x))
            out.append((x, overhead))

        for a, actor, h, *_ in self._items:
            if h is None and actor is not None and (a.get('motion') or {}).get('type') == 'cross':
                add(actor, False)   # not a hazard itself but out in the road (a ball rolling out before a child)
                continue
            if h is None or h.get('source') in ('surface', 'signal', 'keep_clear'):
                continue
            oh = bool(h.get('guard_overhead'))
            add(actor, oh)
            for i in h.get('also_ids') or []:
                add(self._world.get_actor(i), oh)
        for name, x in self._carriers:
            if name.endswith(('_rider', '_costume', '_load', '_upper')):
                add(x, name.endswith(('_load', '_upper')))
        # every person the scenario spawned
        for x in self.other_actors:
            if str(getattr(x, 'type_id', '')).startswith('walker.'):
                add(x, False)
        return out

    def _create_test_criteria(self):
        return []   # the route's own criteria score it; the monitor logs add the oracle data

    def __del__(self):
        for a, actor, h, *_ in self._items:
            if h is not None:
                write_hazard_log(h)
                try:
                    _hazards().remove(h)
                except ValueError:
                    pass
        for w in [w for w in _works() if w.get('spec_id') == getattr(self, '_spec_id', None)]:
            _works().remove(w)
        self.remove_all_actors()
