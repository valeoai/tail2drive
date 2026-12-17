"""A light aircraft landing on the road (pack CBEvents: LightAircraft and its PlanePropeller).

A four-seat high-wing aircraft makes a precautionary landing on a straight country road: it comes down a steep
approach over the road, flares, touches down and brakes to a stop in the lane, its 11 m wing over both lanes and the
verges; after a while it taxis off the road into the field beside it. It lands towards the ego (heading `facing`: seen
coming down the road ahead, it rolls out towards the car). (`same`, the ego's way, overflying the car from behind, is in
the path but not generated: the hazard monitor's TTC ignores height and would count the overflight as in the ego's
path.) Nothing in a driving dataset looks like it; the right thing is plain: brake, stop well short, wait until it has
left the road. motion:

    type: plane_landing
    heading: facing | same
    touchdown_ms: 24       speed at touchdown
    roll_decel: 3.5        braking on the roll-out (m/s2): it stops at the actor's place (place.along_m)
    glide_deg: 6           the approach's slope; start_height_m: 20 (where the approach starts, at the trigger)
    hold_s: 7              stopped this long before it taxis off
    taxi_side: right | left (from the ego's point of view)
start: {distance_m: ...}: the approach starts when the ego is that far from the stop point.

The plane is a hazard like a falling object: contact is the only fault. Its contact box is the low part a car can strike: fuselage, propeller, landing gear,
tailplane and the struts up to 1.6 m (CONTACT_BOX, 5 m wide); the high wing (underside at 1.92 m) passes over a car, so
driving under its outer part, or dodging onto the verge and back, is not a fault. No rule check. The expert stops short of
the nearest the full plane comes (wing included) and waits until it has left the road.
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, carriageway, no_physics, offset, running, stop_short)
from families._events import PLANE_BOX, BoxProxy

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime

PLANE, PROP = 'static.prop.lightaircraft', 'static.prop.planepropeller'
PROP_AT = (3.02, 0.0, 1.22)       # the hub on the aircraft (make_events.py)
NOSE_X, TAIL_X, HALF_SPAN = 3.3, -5.4, 5.5
FLARE_M = 40.0                    # the flare: the last metres of the approach, the descent eased out
TAXI_MS, TAXI_R = 4.0, 6.0       # (the ego waits for it well under the leaderboard's 20 s blocked test)
STOP_MARGIN = 6.0                 # the expert's stop: this far short of the nearest the plane comes (taxi-off included)
# the contact box: what a car can strike under the high wing (make_events.py: struts from 0.55 m out at 0.75 m up to 2.7 m
# out at 1.92 m; at 2.5 m out they are 1.8 m up, above a car's roof), nose to tail; the wing tips stay out (PLANE_BOX)
CONTACT_BOX = ((4.35, 2.5, 1.0), (-1.05, 0.0, 1.0))


class PlanePath(object):
    """The aircraft's path in the frame of the road at its stop point: x along the ego's way, y right, z up."""

    def __init__(self, m, y_track, side):
        self.dirn = -1.0 if m.get('heading', 'facing') == 'facing' else 1.0   # its travel along x
        self.v_td = float(m.get('touchdown_ms', 24.0))
        self.a = float(m.get('roll_decel', 3.5))
        self.gam = math.radians(float(m.get('glide_deg', 6.0)))
        self.h0 = float(m.get('start_height_m', 20.0))
        self.hold = min(5.0, float(m.get('hold_s', 5.0)))   # (the ego's wait stays well under the 20 s blocked test)
        self.y = y_track
        self.side = side              # the taxi-off's side: +1 right, -1 left
        self.d_roll = self.v_td ** 2 / (2.0 * self.a)
        self.d_air = self.h0 / math.tan(self.gam)
        self.v_air = self.v_td * 1.06
        self.t_air = self.d_air / self.v_air
        self.t_roll = self.v_td / self.a
        self.t_stop = self.t_air + self.t_roll
        self.t_taxi = self.t_stop + self.hold
        arc = TAXI_R * math.pi / 2.0
        self.t_end = self.t_taxi + (arc + 16.0) / TAXI_MS

    def nearest_x(self, step=0.1):
        """The least x (towards the ego) any corner of its box reaches from touchdown to the end of its taxi-off."""
        (ex, ey, _), (ox, oy, _) = PLANE_BOX
        best, t = 0.0, self.t_air
        while t <= self.t_end + step:
            x, y, _, hd, _, _ = self.at(t)
            c, s = math.cos(math.radians(hd)), math.sin(math.radians(hd))
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    px, py = ox + sx * ex, oy + sy * ey
                    best = min(best, x + px * c - py * s)
            t += step
        return best

    def at(self, t):
        """(x, y, z, heading_deg in the frame, pitch_deg, phase) at t seconds from the approach's start."""
        d = self.dirn
        x_td = -d * self.d_roll   # touchdown: d_roll before the stop point (x = 0) along its travel
        if t < self.t_air:        # the approach: straight down the slope, the flare in its last FLARE_M
            s = self.v_air * t                     # metres flown
            left = self.d_air - s                  # to the touchdown point
            z = left * math.tan(self.gam)
            if left < FLARE_M:                     # ease the descent out: z ~ left^2 near the ground
                z = (left * left / FLARE_M) * math.tan(self.gam)
                pitch = 1.0 + 5.0 * (1.0 - left / FLARE_M)
            else:
                pitch = 1.0
            return x_td - d * left, self.y, z, (0.0 if d > 0 else 180.0), pitch, 'approach'
        if t < self.t_stop:       # the roll-out: braking from v_td to rest at x = 0, the nose coming down in 2 s
            u = t - self.t_air
            s = self.v_td * u - 0.5 * self.a * u * u
            pitch = max(0.0, 6.0 * (1.0 - u / 2.0))
            return x_td + d * s, self.y, 0.0, (0.0 if d > 0 else 180.0), pitch, 'rollout'
        if t < self.t_taxi:
            return 0.0, self.y, 0.0, (0.0 if d > 0 else 180.0), 0.0, 'stopped'
        # the taxi-off: a quarter turn of radius TAXI_R towards its side, then straight on into the field
        u = (t - self.t_taxi) * TAXI_MS
        h0 = 0.0 if d > 0 else 180.0
        hx, hy = math.cos(math.radians(h0)), math.sin(math.radians(h0))     # its heading (frame)
        nx, ny = 0.0, float(self.side)                                       # where it turns to: frame right/left
        arc = TAXI_R * math.pi / 2.0
        if u < arc:
            ph = u / TAXI_R
            x = TAXI_R * math.sin(ph) * hx + TAXI_R * (1.0 - math.cos(ph)) * nx
            y = TAXI_R * math.sin(ph) * hy + TAXI_R * (1.0 - math.cos(ph)) * ny
            hd = math.degrees(math.atan2(math.sin(ph) * ny + math.cos(ph) * hy, math.sin(ph) * nx + math.cos(ph) * hx))
            return x, self.y + y, 0.0, hd, 0.0, 'taxi'
        w = u - arc
        x = TAXI_R * hx + (TAXI_R + w) * nx
        y = TAXI_R * hy + (TAXI_R + w) * ny
        return x, self.y + y, 0.0, math.degrees(math.atan2(ny, nx)), 0.0, 'taxi' if w < 16.0 else 'parked'


class PlaneFlight(AtomicBehavior):
    """From its trigger: flies the path, the propeller turning; publishes the phase in the hazard ('falling' while it
    comes and rolls: the expert stops short of its stop point; 'taxi' while it leaves; 'gone' once clear of the road)."""

    STEP = 0.1   # s: the ground under its path, sampled at build time

    def __init__(self, world, cmap, plane, prop, path, frame, z_td, edges, h, name='PlaneFlight'):
        super().__init__(name)
        self._wd, self._map = world, cmap
        self._p, self._prop, self._path, self._f, self._z_td, self._edges, self._h = plane, prop, path, frame, z_td, edges, h
        self._t0, self._spin = None, 0.0
        # the ground under its path on the road and into the field, measured now, while the aircraft is out of the way
        # (measured each tick, the projection met the aircraft itself and lifted it a little more every tick: it rolled
        # out several metres up, planeland-0001's first film). On the road: the road; off it: the first surface below,
        # unless it lies more than 1.5 m from the road (a lamp, a sign): the road's height then
        self._zs = []
        t = path.t_air
        while t <= path.t_end + self.STEP:
            x, y, _, _, _, _ = path.at(t)
            wx, wy = self._xy(x, y)
            wp = cmap.get_waypoint(carla.Location(wx, wy, z_td), project_to_road=False, lane_type=carla.LaneType.Driving)
            road = (wp or cmap.get_waypoint(carla.Location(wx, wy, z_td))).transform.location.z
            z = road
            if wp is None:
                gp = world.ground_projection(carla.Location(wx, wy, road + 3.0), 8.0)
                if gp is not None and abs(gp.location.z - road) < 1.5:
                    z = gp.location.z
            self._zs.append(z)
            t += self.STEP

    def _xy(self, x, y):
        f, r = self._f.get_forward_vector(), self._f.get_right_vector()
        return self._f.location.x + f.x * x + r.x * y, self._f.location.y + f.y * x + r.y * y

    def _ground(self, t):
        if not self._zs:
            return self._z_td
        k = (t - self._path.t_air) / self.STEP
        i = int(max(0, min(len(self._zs) - 2, math.floor(k))))
        u = max(0.0, min(1.0, k - i))
        return self._zs[i] + (self._zs[i + 1] - self._zs[i]) * u if len(self._zs) > 1 else self._zs[0]

    def _world(self, t, x, y, z, hd, pitch, airborne):
        wx, wy = self._xy(x, y)
        wz = self._z_td + z if airborne else self._ground(t)
        return carla.Transform(carla.Location(wx, wy, wz), carla.Rotation(pitch=pitch, yaw=self._f.rotation.yaw + hd))

    def place(self, t):
        x, y, z, hd, pitch, phase = self._path.at(t)
        tf = self._world(t, x, y, z, hd, pitch, phase == 'approach')
        self._p.set_transform(tf)
        rpm = {'approach': 900.0, 'rollout': 700.0, 'stopped': 700.0, 'taxi': 1000.0, 'parked': 0.0}[phase]
        self._spin = (self._spin + rpm * 6.0 * 0.05) % 360.0     # degrees per 0.05 s tick
        hub = tf.transform(carla.Location(PROP_AT[0], -PROP_AT[1], PROP_AT[2]))
        self._prop.set_transform(carla.Transform(hub, carla.Rotation(pitch=tf.rotation.pitch, yaw=tf.rotation.yaw,
                                                                     roll=self._spin)))
        return tf, phase

    def update(self):
        t = GameTime.get_time()
        h = self._h
        if self._t0 is None:
            self._t0 = t
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='falling')
        tf, phase = self.place(t - self._t0)
        if phase in ('approach', 'rollout'):
            h['state'] = 'falling'
        elif phase == 'stopped':
            h['state'] = 'resting'
            if h.get('landing_frame') is None:
                h['landing_frame'] = GameTime.get_frame()
        else:
            # clear of the road: every corner of its full box (wing tips included) past the carriageway's edge on its side
            left, right = self._edges
            fr, rr = self._f.get_right_vector(), self._f.location
            (ex, ey, ez), (ox, oy, oz) = PLANE_BOX
            full = carla.BoundingBox(carla.Location(ox, oy, oz), carla.Vector3D(ex, ey, ez))
            lats = [(v.x - rr.x) * fr.x + (v.y - rr.y) * fr.y
                    for v in full.get_world_vertices(self._p.get_transform())]
            clear = min(lats) > right + 0.5 if self._path.side > 0 else max(lats) < left - 0.5
            h['state'] = 'gone' if clear else 'taxi'
        h['phase'] = phase
        return running()


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    left, right = carriageway(wp)
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, wp.transform.location.z), tf.rotation)
    aid = a.get('id', 'plane')
    side = 1 if m.get('taxi_side', 'right') == 'right' else -1
    y_track = 0.5 * (left + right)          # down the road's middle
    path = PlanePath(m, y_track, side)
    x, y, z, hd, pitch, _ = path.at(0.0)
    f, r = frame.get_forward_vector(), frame.get_right_vector()
    start = carla.Location(frame.location.x + f.x * x + r.x * y, frame.location.y + f.y * x + r.y * y, frame.location.z + z)
    # out of sight until its approach: 60 m under the ground and 500 m off the road (the hazard monitor measures in plan:
    # parked under the route, a hidden actor reads as a contact when the ego drives over it)
    hidden = start + carla.Location(x=r.x * 500.0, y=r.y * 500.0, z=-z - 60.0)
    plane = scn._spawn({'asset': PLANE, 'id': aid, 'hazard': False}, carla.Transform(hidden, carla.Rotation(yaw=frame.rotation.yaw + hd)))
    prop = scn._spawn({'asset': PROP, 'id': aid + '_prop', 'hazard': False}, carla.Transform(hidden + carla.Location(x=0.5)))
    no_physics(plane, prop)
    scn._carriers += [(aid + '_prop', prop)]
    plane = BoxProxy(plane, *CONTACT_BOX)   # the monitor's box: the low parts a car can strike (CARLA's is 14 m by 0.6 m)
    # its nearest reach towards the ego on the ground, rest and taxi-off included (facing the ego, its turn off the road
    # first carries it forwards, the wing sweeping round: it struck the waiting expert, planeland-0018)
    near_x = path.nearest_x()
    rest = offset(frame, 0.0, y_track)
    near = offset(frame, near_x)
    h = scn._hazard(dict(a, asset=PLANE), plane, near, start, f, rest, 'plane_landing', state='armed')
    h.update(also_ids=[prop.id], stop_line=near,
             source_info={'heading': m.get('heading', 'facing'), 'touchdown_ms': path.v_td, 'roll_m': round(path.d_roll, 1),
                          'approach_m': round(path.d_air, 1), 'stop_s': round(path.t_stop, 1), 'taxi_side': m.get('taxi_side', 'right'),
                          'nearest_at_rest_m': round(near_x, 1)})
    # background traffic leaves the road clear in front of the ego as far as past the touchdown point (LeaveSpaceInFront
    # reaches the farthest item's place + 25 m): an item with no actor, behaviour or hazard only lengthens that reach
    scn._items.append(({'id': aid + '_far', 'place': {'along_m': along + path.d_roll + 40.0}}, None, None, None, None))
    # the approach's heights are over the touchdown point's ground
    xt = -path.dirn * path.d_roll
    z_td = scn._map.get_waypoint(offset(frame, xt, y_track)).transform.location.z
    flight = PlaneFlight(scn._world, scn._map, plane, prop, path, frame, z_td, (left, right), h)
    # before its trigger it is out of sight under the road at its approach's start (it appears there, 20 m up, far off)
    return plane, h, flight, near


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Stop STOP_MARGIN short of where the plane comes to rest (its nearest point) from the approach's start until it
    has left the road; then the generic logic (state gone: ignored)."""
    if h.get('state') not in ('falling', 'resting', 'taxi'):
        return None
    return stop_short(agent, route_points, h['stop_line'], STOP_MARGIN, target_speed, brake, reduced, 'plane', h)


# ---- compile: a straight country road with a field beside it
def suitable(world, path, a, trig0, reject):
    """Straight within 5 deg from 40 m before the stop point to the touchdown point and 60 m past it, no junction
    there; at least 6 m of carriageway; no pavement within the wing's reach (a street's lamp posts and trees), no other
    road beside it on the taxi side; where the ground is streamed in, a field beside it on that side (level within
    1.2 m of the road, 20 m out)."""
    m = a.get('motion') or {}
    x0 = float((a.get('place') or {}).get('along_m', 150.0))
    v, dec = float(m.get('touchdown_ms', 24.0)), float(m.get('roll_decel', 3.5))
    d_roll = v * v / (2.0 * dec)
    facing = m.get('heading', 'facing') == 'facing'
    lo, hi = (x0 - 40.0, x0 + d_roll + 60.0) if facing else (x0 - d_roll - 60.0, x0 + 30.0)
    i0, ic, i1 = int((trig0 + lo) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + hi) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['plane: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 5.0:
            reject['plane: junction or bend'] += 1
            return False
    cmap = world.get_map()
    for wp in path[i0:i1:5]:
        left, right = carriageway(wp)
        if right - left < 6.0:
            reject['plane: carriageway under 6 m'] += 1
            return False
        mid = 0.5 * (left + right)
        for dy in (mid - 6.0, mid - 4.0, mid + 4.0, mid + 6.0):   # under the wing: no pavement (lamp posts, trees)
            if cmap.get_waypoint(offset(wp.transform, 0.0, dy), project_to_road=False, lane_type=carla.LaneType.Sidewalk):
                reject['plane: a pavement under the wing'] += 1
                return False
    c = path[ic]
    left, right = carriageway(c)
    tf = c.transform
    side = 1 if m.get('taxi_side', 'right') == 'right' else -1
    edge = right if side > 0 else left
    for dx in range(-6, 22, 4):
        for dy in (3.0, 8.0, 13.0, 18.0, 24.0):
            p = offset(tf, float(dx), edge + side * dy)
            w = cmap.get_waypoint(p, project_to_road=False, lane_type=carla.LaneType.Driving)
            if w is not None and w.road_id != c.road_id:
                reject['plane: another road where it taxis'] += 1
                return False
    return True


def verify(world, path, a, trig0, reject):
    """The costly part (server queries, on the picked place only: compile_spec VERIFY): where the ground is streamed
    in, a field beside the road on the taxi side (level within 1.2 m of the road, 24 m out)."""
    m = a.get('motion') or {}
    x0 = float((a.get('place') or {}).get('along_m', 150.0))
    c = path[int((trig0 + x0) / 2.0)]
    left, right = carriageway(c)
    tf = c.transform
    side = 1 if m.get('taxi_side', 'right') == 'right' else -1
    edge = right if side > 0 else left

    def ground(p):
        gp = world.ground_projection(carla.Location(p.x, p.y, tf.location.z + 25.0), 40.0)
        return None if gp is None else gp.location.z
    if ground(tf.location) is None:
        return True   # a large map's tile not streamed in: the map tests only (the films show the rest)
    for dx in range(-6, 22, 4):
        for dy in (3.0, 8.0, 13.0, 18.0, 24.0):
            gz = ground(offset(tf, float(dx), edge + side * dy))
            if gz is None or abs(gz - tf.location.z) > 1.2:
                reject['plane: no open field to taxi into'] += 1
                return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 150.0))) / 2.0)


BUILDERS = {'plane_landing': build}
EXPERT = {'plane_landing': expert}
SUITABLE = {'plane_landing': suitable}
SPOT = {'plane_landing': spot}
VERIFY = {'plane_landing': verify}
BLOCKING = {'plane_landing'}
ONSET_WORDS = {'plane_landing': ('before the approach', 'aircraft landing')}
