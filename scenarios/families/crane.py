"""A mobile crane lifting a load across the road (pack CBEvents: assets/sources/make_events.py).

The crane stands on the verge beside the ego's road, outriggers down; its boom (raised at 40 degrees, 14.6 m of reach)
slews a hanging load (a steel beam or a precast slab on 10 m of cable, its underside 1.5-1.7 m above the road: at a
car's windscreen, so a car driving on hits it) from the verge across the road to the
other side. Common sense and every site rule (EU Machinery Directive 2006/42/EC, US OSHA 1926.1425: no one under a
suspended load): never drive under a load being lifted; wait until it is over the far side, then go. In some specs a
worker on the verge holds a STOP/SLOW paddle and turns it to SLOW once the load is clear (the paddle as the flaggers'),
in others nobody stands there: the load itself is the only signal. motion:

    type: crane_lift
    side: right | left      the verge the crane stands on (default right)
    load: beam | slab       (default beam)
    direction: out | in     out: from the crane's verge across the road; in: from the far side back to it
    slew_dps: 5             the slew's speed in degrees per second (reached in 2 s, and slowed to a stop in 2 s)
    flagger: walker blueprint or absent
start: {ttc_s: ...}: the slew starts when the ego is that far, in time, from the swing zone.

The hazard publishes instruction 'stop' from the slew's start until the load's footprint is clear of the carriageway
past it ('go'): the expert stops short of the swing zone (stop_at), DirectingOracle scores it (stopped, never past the
zone's edge while it holds, resumed after); contact with the load (a low one) is contact with the hazard.
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, carriageway, ground_z, no_physics, offset, running)
from families._events import LOAD_BOXES, BoxProxy

if RUNTIME:
    import py_trees
    from srunner.scenariomanager.timer import GameTime

CARRIER, UPPER = 'static.prop.cranecarrier', 'static.prop.craneupper'
# the loads on 10 m of cable (CBEvents 1.1.0), their underside at windscreen height over the road: at 5-6 m (1.0.0's
# props) nothing could happen to a car driving under it and the scene taught nothing
LOADS = {'beam': ('static.prop.craneloadbeamlower', (3.0, 0.15)), 'slab': ('static.prop.craneloadslablower', (1.7, 1.1))}
#
SLEW_X, SLEW_Z = -1.2, 2.0      # the slew axis on the carrier (make_events.py)
TIP_R, TIP_Z = 14.589, 12.570   # the boom head from the slew axis: reach, height
VERGE_GAP = 3.3                 # m from the carriageway's edge to the crane's centre line (outrigger pads at the edge)
ACCEL_S = 2.0                   # the slew reaches its speed (and stops) in this long
PEND_L, G = 13.25, 9.81         # the load's pendulum: cable to its centre (a 7.3 s swing)


def _slew_profile(span, dps):
    """Angle (degrees from the start) at time t for a move of span degrees: ramp up, cruise, ramp down."""
    w = abs(dps)
    ta = min(ACCEL_S, span / w)               # a short move never reaches full speed
    a = w / ta
    d_acc = 0.5 * a * ta * ta
    cruise = max(0.0, span - 2.0 * d_acc) / w
    total = 2.0 * ta + cruise

    def at(t):
        if t <= 0.0:
            return 0.0, 0.0
        if t < ta:
            return 0.5 * a * t * t, a
        if t < ta + cruise:
            return d_acc + w * (t - ta), 0.0
        if t < total:
            u = total - t
            return span - 0.5 * a * u * u, -a
        return span, 0.0
    return at, total


class CraneGeometry(object):
    """The crane in the frame of the ego's lane at the slew axis' along: x along the road, y to the right."""

    def __init__(self, tf, left, right, m):
        self.tf, self.left, self.right = tf, left, right
        self.side = 1 if m.get('side', 'right') == 'right' else -1
        self.axis_y = (right + VERGE_GAP) if self.side > 0 else (left - VERGE_GAP)
        self.load = m.get('load', 'beam')
        self.half = LOADS[self.load][1]             # the load's half extents: across the boom (its local Y), along it
        out = m.get('direction', 'out') == 'out'
        # phi: the boom's direction in the lane frame (0 = along the road, 90 = to the right); back towards the ego is 180
        across = 270.0 if self.side > 0 else 90.0   # pointing over the road to the far side
        self.phi0, self.phi1 = (180.0, across) if out else (across, 180.0)
        self.out = out

    def load_centre(self, phi):
        r = math.radians(phi)
        return TIP_R * math.cos(r), self.axis_y + TIP_R * math.sin(r)

    def corners(self, phi):
        """The load's footprint corners (x, y) in the lane frame with the boom at phi."""
        cx, cy = self.load_centre(phi)
        r = math.radians(phi)
        ux, uy = math.cos(r), math.sin(r)            # along the boom
        vx, vy = -math.sin(r), math.cos(r)           # across it (the beam's length)
        hv, hu = self.half
        return [(cx + su * hu * ux + sv * hv * vx, cy + su * hu * uy + sv * hv * vy) for su in (-1, 1) for sv in (-1, 1)]

    def over_road(self, phi, margin=0.5):
        return any(self.left - margin <= y <= self.right + margin for _, y in self.corners(phi))

    def beyond(self, phi, margin=0.5):
        """The load wholly past the road on the side it is going to."""
        ys = [y for _, y in self.corners(phi)]
        going_left = (self.side > 0) == self.out
        return max(ys) < self.left - margin if going_left else min(ys) > self.right + margin

    def zone_start(self):
        """The nearest along (lane frame) of the load's footprint while it is over the carriageway."""
        xs = []
        lo, hi = sorted((self.phi0, self.phi1))
        p = lo
        while p <= hi + 1e-6:
            if self.over_road(p):
                xs += [x for x, _ in self.corners(p)]
            p += 1.0
        return min(xs) if xs else -TIP_R

    def release_phi(self):
        """The first angle (going from phi0 to phi1) from which the load is past the road for good."""
        step = 1.0 if self.phi1 > self.phi0 else -1.0
        p = self.phi0
        while (p - self.phi1) * step <= 0.0:
            if self.beyond(p):
                return p
            p += step
        return self.phi1


class CraneSlew(AtomicBehavior):
    """From its trigger: the boom slews the load across the road (its upper turned about the slew axis, the load hung
    from the boom head with a little pendulum sway from the slew's starts and stops). Publishes stop at once and go once
    the load is past the road; the flagger's paddle (if any) follows it."""

    def __init__(self, geo, upper, load, axis, yaw, h, set_instruction, flag=None, name='CraneSlew'):
        super().__init__(name)
        self._g, self._up, self._load, self._axis, self._yaw, self._h = geo, upper, load, axis, yaw, h
        self._instr, self._flag = set_instruction, flag
        span = abs(geo.phi1 - geo.phi0)
        self._dir = 1.0 if geo.phi1 > geo.phi0 else -1.0
        self._at, self._total = _slew_profile(span, float(h['source_info']['slew_dps']))
        self._rel = abs(geo.release_phi() - geo.phi0)
        self._t0 = self._tp = None
        self._th = self._om = 0.0                   # the pendulum: angle (rad) across the boom, its rate

    def place(self, phi, sway_deg=0.0):
        psi = self._yaw + phi                       # the boom's world yaw
        self._up.set_transform(carla.Transform(self._axis, carla.Rotation(yaw=psi)))
        r = math.radians(psi)
        tip = carla.Location(self._axis.x + TIP_R * math.cos(r), self._axis.y + TIP_R * math.sin(r), self._axis.z + TIP_Z)
        self._load.set_transform(carla.Transform(tip, carla.Rotation(yaw=psi, roll=sway_deg)))

    def update(self):
        t = GameTime.get_time()
        h = self._h
        if self._t0 is None:
            self._t0 = self._tp = t
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='directing')
            self._instr(self, 'stop', t)
            if self._flag is not None:
                self._instr(self._flag, 'stop', t)
        el, dt = t - self._t0, max(1e-3, t - self._tp)
        self._tp = t
        d, acc_deg = self._at(el)
        # the load lags the boom head's tangential acceleration: theta'' = -(g/L) theta - a_t/L - c theta'
        a_t = TIP_R * math.radians(acc_deg) * self._dir
        self._om += (-(G / PEND_L) * self._th - a_t / PEND_L - 0.25 * self._om) * dt
        self._th += self._om * dt
        phi = self._g.phi0 + self._dir * d
        self.place(phi, math.degrees(self._th))
        h['phi'] = round(phi, 1)
        if d >= self._rel and h.get('instruction') != 'go':
            self._instr(self, 'go', t)
            if self._flag is not None:
                self._instr(self._flag, 'go', t)
            h['state'] = 'resting'   # its last change: the DirectingOracle may finish once the ego is past
        return running()


class _Flag(object):
    """The flagger's own record (not a hazard): PaddleFollow reads its instruction."""

    def __init__(self):
        self._h = {}


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    left, right = carriageway(wp)
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, wp.transform.location.z), tf.rotation)
    geo = CraneGeometry(frame, left, right, m)
    yaw = frame.rotation.yaw
    aid = a.get('id', 'crane')
    # the carrier: facing the ego's way on the right verge, the other way on the left one; its slew axis at axis_y
    cyaw = yaw if geo.side > 0 else yaw + 180.0
    axis_xy = offset(frame, 0.0, geo.axis_y)
    gz = ground_z(scn._world, carla.Location(axis_xy.x, axis_xy.y, frame.location.z + 1.0), frame.location.z, probe=8.0)
    cr = math.radians(cyaw)
    origin = carla.Location(axis_xy.x - SLEW_X * math.cos(cr), axis_xy.y - SLEW_X * math.sin(cr), gz)
    carrier = scn._spawn({'asset': CARRIER, 'id': aid + '_carrier', 'hazard': False}, carla.Transform(origin, carla.Rotation(yaw=cyaw)))
    axis = carla.Location(axis_xy.x, axis_xy.y, gz + SLEW_Z)
    upper = scn._spawn({'asset': UPPER, 'id': aid + '_upper', 'hazard': False}, carla.Transform(axis, carla.Rotation(yaw=yaw + geo.phi0)))
    load_bp = LOADS[geo.load][0]
    r0 = math.radians(yaw + geo.phi0)
    tip0 = carla.Location(axis.x + TIP_R * math.cos(r0), axis.y + TIP_R * math.sin(r0), axis.z + TIP_Z)
    load = scn._spawn({'asset': load_bp, 'id': aid + '_load', 'hazard': False}, carla.Transform(tip0, carla.Rotation(yaw=yaw + geo.phi0)))
    no_physics(carrier, upper, load)
    scn._carriers += [(aid + '_carrier', carrier), (aid + '_upper', upper), (aid + '_load', load)]
    # the swing zone's near edge on the ego's lane, 3 m short of the load's nearest reach over the road
    z0 = geo.zone_start() - 3.0
    pass_at = offset(frame, z0)
    fwd = frame.get_forward_vector()
    load_px = BoxProxy(load, *LOAD_BOXES[geo.load])   # the load's true box for the monitor (CARLA's prop boxes are off)
    h = scn._hazard(dict(a, asset=load_bp), load_px, pass_at, pass_at, fwd, pass_at, 'crane_lift', state='armed')
    rel = geo.release_phi()
    # the load clears the road within ~12 s of the slew's start (a wider road: a faster slew, up to 9 deg/s): the ego,
    # stopped a few seconds after the start, waits well under the leaderboard's 20 s blocked test (CORNER_BLOCKED_S)
    dps = min(9.0, max(float(m.get('slew_dps', 5.0)), abs(rel - geo.phi0) / (12.0 - ACCEL_S)))
    # guard_overhead: background cars never drive under the load, whatever its height (runtime TrafficGuard)
    h.update(directing=True, authorised=True, signals=[], stop_at=pass_at, pass_at=pass_at, guard_overhead=True,
             also_ids=[upper.id, carrier.id],
             source_info={'side': 'right' if geo.side > 0 else 'left', 'load': geo.load,
                          'direction': 'out' if geo.out else 'in', 'slew_dps': round(dps, 2),
                          'zone_from_axis_m': round(z0, 1), 'release_after_deg': round(abs(rel - geo.phi0), 1),
                          'flagger': bool(m.get('flagger')),
                          # the load's underside above the ego's lane (1.2-1.8 m wanted: a windscreen)
                          'load_clear_m': round(tip0.z + LOAD_BOXES[geo.load][1][2] - LOAD_BOXES[geo.load][0][2]
                                                - frame.location.z, 2)})
    # the crane hangs its load over the verge at phi0 from the start (placed now, before any tick)
    slew = CraneSlew(geo, upper, load, axis, yaw, h, cs.WalkerGesture._set_instruction)
    slew.place(geo.phi0)
    flag = None
    if m.get('flagger'):
        # a worker on the crane's verge at the zone's edge, facing the ego, with the STOP/SLOW paddle beside him
        fy = (right + 1.6) if geo.side > 0 else (left - 1.6)
        fl = offset(frame, z0 + 1.0, fy)
        fl.z = ground_z(scn._world, carla.Location(fl.x, fl.y, frame.location.z + 1.0), frame.location.z, probe=6.0)
        w = scn._spawn({'asset': m['flagger'], 'id': aid + '_flagger', 'hazard': False},
                       carla.Transform(fl + carla.Location(z=1.0), carla.Rotation(yaw=yaw + 180.0)))
        w.apply_control(carla.WalkerControl(direction=carla.Vector3D(0.0, 0.0, 0.0), speed=0.0))
        flag = _Flag()
        side = -0.45 * geo.side
        rv = frame.get_right_vector()
        at = carla.Location(fl.x + rv.x * side, fl.y + rv.y * side, fl.z + 0.25)
        tf_stop = carla.Transform(at, carla.Rotation(yaw=yaw + 90.0))
        tf_go = carla.Transform(at, carla.Rotation(yaw=yaw + 270.0))
        p_stop = scn._spawn({'asset': 'static.prop.stopslowpaddle', 'id': aid + '_paddle', 'hazard': False}, tf_stop)
        p_go = scn._spawn({'asset': 'static.prop.stopslowpaddle', 'id': aid + '_paddle_slow', 'hazard': False},
                          carla.Transform(at + carla.Location(z=-50.0), tf_go.rotation))
        no_physics(p_stop, p_go)
        flag._h['instruction'] = 'stop'
        scn._extra.append(cs.PaddleFollow(flag._h, p_stop, p_go, tf_stop, tf_go))
        scn._carriers += [(aid + '_flagger', w), (aid + '_paddle', p_stop), (aid + '_paddle_slow', p_go)]
        slew._flag = flag
    return load_px, h, slew, pass_at


# ---- compile: a crane's place
def suitable(world, path, a, trig0, reject):
    """Straight within 8 deg from 90 m before the crane to 40 m after, no junction there; the carriageway narrow
    enough for the boom to carry the load over it and past (at most 8.3 m); on the crane's verge no other road under
    the carrier, and where the ground is streamed in, open level ground for the carrier and the load's swing beyond
    the road on both sides (nothing standing within 3 m of the load's height)."""
    m = a.get('motion') or {}
    x0 = float((a.get('place') or {}).get('along_m', 90.0))
    i0, ic, i1 = int((trig0 + x0 - 90.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 40.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['crane: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 8.0:
            reject['crane: junction or bend'] += 1
            return False
    c = path[ic]
    left, right = carriageway(c)
    if right - left > 8.3:
        reject['crane: carriageway over 8.3 m'] += 1
        return False
    tf = c.transform
    side = 1 if m.get('side', 'right') == 'right' else -1
    edge = right if side > 0 else left
    cmap = world.get_map()
    # the carrier and its outriggers: 13 m along, from the edge to 6.5 m out; not on a pavement (a town's pavements
    # carry cafe terraces, benches, lamps and trees the carrier stood among, crane-0001's first film): a verge
    for dx in range(-7, 8, 2):
        for dy in (0.5, 2.0, 3.5, 5.0, 6.5):
            p = offset(tf, float(dx), edge + side * dy)
            w = cmap.get_waypoint(p, project_to_road=False, lane_type=carla.LaneType.Driving)
            if w is not None and w.road_id != c.road_id:
                reject['crane: another road under the crane'] += 1
                return False
            if cmap.get_waypoint(p, project_to_road=False, lane_type=carla.LaneType.Sidewalk) is not None:
                reject['crane: a pavement under the crane'] += 1
                return False
    return True


def verify(world, path, a, trig0, reject):
    """The costly part (server queries, on the picked place only: compile_spec VERIFY): where the ground is streamed
    in, open level ground for the carrier, and nothing tall in the load's swing beyond the road on both sides."""
    m = a.get('motion') or {}
    x0 = float((a.get('place') or {}).get('along_m', 90.0))
    c = path[int((trig0 + x0) / 2.0)]
    left, right = carriageway(c)
    tf = c.transform
    side = 1 if m.get('side', 'right') == 'right' else -1
    edge, far = (right, left) if side > 0 else (left, right)

    def ground(p):   # the first surface under p (None: nothing there, or a large map's tile not streamed in)
        gp = world.ground_projection(carla.Location(p.x, p.y, tf.location.z + 25.0), 40.0)
        return None if gp is None else gp.location.z
    if ground(tf.location) is None:
        return True   # a large map's tile not streamed in: the map tests only (the films show the rest)
    for dx in range(-7, 8, 2):
        for dy in (0.5, 2.0, 3.5, 5.0, 6.5):
            gz = ground(offset(tf, float(dx), edge + side * dy))
            if gz is None or abs(gz - tf.location.z) > 1.2:
                reject['crane: verge not open and level'] += 1
                return False
    for dx in range(-15, 1, 3):   # the load's way beyond both edges: nothing tall (it hangs 5-6 m up)
        for y in (edge + side * 1.5, edge + side * 4.0, far - side * 1.5, far - side * 4.0, far - side * 6.5):
            gz = ground(offset(tf, float(dx), y))
            if gz is not None and gz - tf.location.z > 2.5:
                reject['crane: something tall in the swing'] += 1
                return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 90.0))) / 2.0)


BUILDERS = {'crane_lift': build}
SUITABLE = {'crane_lift': suitable}
SPOT = {'crane_lift': spot}
VERIFY = {'crane_lift': verify}
ORACLE_TYPES = {'crane_lift'}
BLOCKING = {'crane_lift'}
ONSET_WORDS = {'crane_lift': ('before the lift', 'load swinging over the road')}
