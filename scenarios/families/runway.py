"""A road crossing an airfield's taxiway, as Gibraltar's road crosses its runway (packs CBAirfield, CBAirfieldFlat:
assets/sources/make_airfield.py; the aircraft of CBEvents and the gates of CBRail).

The taxiway (14 m of light concrete with its yellow centre and edge lines) crosses the ego's road at right angles and
runs on over the fields either side; on the road a white stop line before it each way, a gate each side (the level
crossing's boom and post), a road signal each side (two red lamps that flash alternately, the lit props swapped by 2 cm
as on the level crossings, an aircraft warning plate above them and STOP WHEN LIGHTS FLASH under them), an AIRCRAFT
CROSSING sign sign_m before it and a windsock beside the taxiway. A light aircraft (planeland's four-seater, its
propeller turning) waits on the taxiway beside the road from the start, its nose hold_m from the ego's lane. motion:

    type: runway_crossing
    from_side: 1 (the aircraft waits on the ego's right) or -1 (left), default 1
    taxi_ms: 6.0        its taxi speed (accel 1.2 m/s2 from rest)
    arrive_s            seconds from the onset to its nose at the ego lane's edge (default: the onset's TTC - 0.5, at
                        least LOWER_AFTER_S + LOWER_S + 0.5: an ego that does not stop meets the lowered boom, then the
                        aircraft); its hold point follows from it
    sign_m: 70          the AIRCRAFT CROSSING sign this far before the stop line (false: none)
start: {ttc_s: ...} times the onset (the lamps start flashing, the aircraft starts to roll) by the ego's time to the stop
line, so the crossing closes as hard at any speed.

The hazard publishes instruction 'stop' from the onset and 'go' once the aircraft has crossed, the gates are up and the
lamps dark: the expert stops before the stop line and drives on after, DirectingOracle scores it (stopped, not past the
stop line during the stop, resumed). Contact with the aircraft (its low parts: planeland's contact box) or a lowered boom
is contact with the hazard; crossing the stop line while the lamps flash is the disobeyed signal.
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, carriageway, ground_z, no_physics, offset, running
from families._events import BoxProxy
from families.level_crossing import (ARM, ARM_UP_ROLL, CLEAR_AFTER_S, Crossing, FLASH_S, LAMP_BEHIND_M, LOWER_AFTER_S,
                                     LOWER_S, POST, RAISE_S, SIGNAL_YAW)
from families.plane import CONTACT_BOX, NOSE_X, PLANE, PROP, PROP_AT, TAIL_X

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime

DECK, SLAB, STOPBAR = 'static.prop.taxiwaydeck', 'static.prop.taxiwayslab', 'static.prop.runwaystopbar'
SIG_OFF, SIG_L, SIG_R = 'static.prop.runwaysignaloff', 'static.prop.runwaysignall', 'static.prop.runwaysignalr'
SIGN, SOCK = 'static.prop.airfieldsign', 'static.prop.windsock'
TW_HALF = 7.0            # the taxiway's concrete: 14 m along the road
STOP_X = -9.0            # the stop line's centre, from the taxiway's centre line (the ego's way)
GATE_X = -8.0            # the gate posts
SIGNAL_X = -9.6          # the road signals
SLAB_N = 9               # 10 m slabs each side beyond the road (the aircraft waits and parks within 70 m of it)
TAXI_A = 1.2             # m/s2: the aircraft's acceleration and braking on the taxiway
PARK_M = 55.0            # its nose stops this far past the far edge of the road
EXPERT_BEFORE_M = 1.5    # the expert stops this far before the stop line (the generic directing stop is 6 m before
                         # stop_at: stop_at lies 4.5 m past the line)


class Taxiway(Crossing):
    """The crossing's props in the crossing frame (origin on the taxiway's centre line on the ego's route, x along the
    road, y to the ego's right): Crossing's lamps, booms and frame helpers, the taxiway's pieces instead of a track."""

    def __init__(self, scn, a, m, tf, left, right):
        self.scn, self.world, self.tf, self.left, self.right = scn, scn._world, tf, left, right
        self.ego = scn.ego_vehicles[0] if scn.ego_vehicles else None
        self.yaw = tf.rotation.yaw
        self.z0 = tf.location.z
        self.variant = 'gate'
        self.parts, self.lamps, self.booms, self.cars = [], [], [], []
        self.broken, self.fixed_up = set(), set()
        self._lit = None
        aid = a.get('id', 'runway')
        put = lambda bp, loc, rot, tag, hazard=False: self._put(bp, loc, rot, '{}_{}'.format(aid, tag), hazard)
        yaw = carla.Rotation(yaw=self.yaw)
        # the deck across the carriageway and a metre past each edge, 4 m pieces across the road
        y, k = left - 1.0, 0
        while y < right + 1.0:
            put(DECK, self.at(0.0, y + 2.0, 0.004), yaw, 'deck%d' % k)
            y, k = y + 4.0, k + 1
        self.deck_y = (left - 1.0, y)
        # the slabs beyond, each way: on the ground, at the highest point under them (the 0.5 m slab hides a lower
        # ground's gap; under the highest point no grass shows through)
        self.slabs = []   # (y of the centre, top z)
        for side in (1, -1):
            for k in range(SLAB_N):
                yy = (y + 5.0 + 10.0 * k) if side > 0 else (left - 1.0 - 5.0 - 10.0 * k)
                zs = []
                for dx in (-6.5, 0.0, 6.5):
                    for dy in (-4.8, 0.0, 4.8):
                        loc = self.at(dx, yy + dy, 0.0)
                        gz = ground_z(self.world, loc, self.z0, probe=8.0)
                        zs.append(gz if abs(gz - self.z0) < 1.5 else self.z0)
                z = max(zs)
                put(SLAB, carla.Location(self.at(0.0, yy).x, self.at(0.0, yy).y, z), yaw,
                    'slab%d%s' % (k, 'r' if side > 0 else 'l'))
                self.slabs.append((yy, z + 0.03))
        self.slabs.sort()
        # the stop lines on the road before it, each way, across that way's lane
        lw = scn._map.get_waypoint(tf.location).lane_width
        put(STOPBAR, self.at(STOP_X, 0.0, 0.006), yaw, 'stop1')
        put(STOPBAR, self.at(-STOP_X, -lw, 0.006), yaw, 'stop2')
        # a signal each side, before the crossing on the right of each direction, facing its traffic; the dark one
        # always there, a lit one 2 cm in front of it when lit, 4 cm behind it when not (level_crossing.py)
        for sgn, (x, yy) in ((1, (SIGNAL_X, right + 1.2)), (-1, (-SIGNAL_X, left - 1.2))):
            rot = carla.Rotation(yaw=self.yaw + SIGNAL_YAW + (0.0 if sgn > 0 else 180.0))
            loc = self.at(x, yy, 0.0, ground=True)
            trio = [put(bp, loc, rot, 'sig%s%d' % (n, sgn)) for bp, n in ((SIG_OFF, 'off'), (SIG_L, 'l'), (SIG_R, 'r'))]
            f = self.tf.get_forward_vector()
            towards = carla.Vector3D(-sgn * f.x, -sgn * f.y, 0.0)
            for p in trio[1:]:
                p.set_transform(carla.Transform(loc - towards * LAMP_BEHIND_M, rot))
            self.lamps.append((trio, carla.Transform(loc, rot), towards))
        # a gate each side: the level crossing's post at the kerb, its boom hinged 1.05 m up across the lanes of its side
        for sgn, x, yy in ((1, GATE_X, right + 0.6), (-1, -GATE_X, left - 0.6)):
            gyaw = self.yaw + (0.0 if sgn > 0 else 180.0)
            post = self.at(x, yy, 0.0, ground=True)
            put(POST, post, carla.Rotation(yaw=gyaw), 'post%d' % sgn)
            hinge = carla.Location(post.x, post.y, post.z + 1.05)
            boom = put(ARM, hinge, carla.Rotation(yaw=gyaw, roll=ARM_UP_ROLL), 'boom%d' % sgn, hazard=True)
            self.booms.append((boom, hinge, gyaw))
        self.set_booms(1.0)
        # the warning sign on the right verge, facing the ego (make_airfield's -Y face: lane yaw + 90)
        if m.get('sign_m', 70.0):
            put(SIGN, self.at(STOP_X - float(m.get('sign_m', 70.0)), right + 1.6, 0.0, ground=True),
                carla.Rotation(yaw=self.yaw + 90.0), 'sign')
        # the windsock beside the taxiway, on the far side of it, away from the aircraft's side
        side = 1 if int(m.get('from_side', 1)) >= 0 else -1
        ws = self.at(TW_HALF + 6.0, (right + 22.0) if side < 0 else (left - 22.0), 0.0, ground=True)
        put(SOCK, ws, carla.Rotation(yaw=self.yaw + 30.0), 'windsock')

    def surface_z(self, y):
        """The taxiway's top under y (crossing frame): the deck on the road, the slabs beyond, linear between."""
        y0, y1 = self.deck_y
        if y0 <= y <= y1:
            return self.z0 + 0.02
        pts = sorted(self.slabs + [(y0, self.z0 + 0.02), (y1, self.z0 + 0.02)])
        if y <= pts[0][0]:
            return pts[0][1]
        if y >= pts[-1][0]:
            return pts[-1][1]
        for (ya, za), (yb, zb) in zip(pts, pts[1:]):
            if ya <= y <= yb:
                u = (y - ya) / max(yb - ya, 1e-3)
                return za + (zb - za) * u
        return self.z0


class TaxiPath(object):
    """The aircraft along the taxiway, its nose's distance s(t) from the hold point (t from the onset): waits, then
    accelerates at TAXI_A to v, crosses, brakes to a stop PARK_M past the road."""

    def __init__(self, v, hold_m, park_m):
        self.v, self.hold, self.park = v, hold_m, park_m
        self.t_acc = v / TAXI_A
        self.d_acc = 0.5 * v * self.t_acc
        self.d_brk = self.d_acc
        self.total = hold_m + park_m
        self.t_brk = self.t_acc + max(0.0, self.total - self.d_acc - self.d_brk) / v
        self.t_end = self.t_brk + self.t_acc

    def s(self, t):
        if t <= 0.0:
            return 0.0, 0.0
        if t < self.t_acc:
            return 0.5 * TAXI_A * t * t, TAXI_A * t
        if t < self.t_brk:
            return self.d_acc + self.v * (t - self.t_acc), self.v
        if t < self.t_end:
            u = t - self.t_brk
            return self.d_acc + self.v * (self.t_brk - self.t_acc) + self.v * u - 0.5 * TAXI_A * u * u, self.v - TAXI_A * u
        return self.total, 0.0

    @staticmethod
    def time_to(d, v):
        """Time from rest to d metres at TAXI_A, capped at v."""
        t_acc = v / TAXI_A
        d_acc = 0.5 * v * t_acc
        return math.sqrt(2.0 * d / TAXI_A) if d <= d_acc else t_acc + (d - d_acc) / v


class TaxiSequence(AtomicBehavior):
    """From its trigger: the lamps flash, the booms come down, the aircraft taxis across and parks beyond, the booms
    rise, the lamps go dark. Publishes instruction stop / go in the hazard. The propeller turns from the start (Idle)."""

    def __init__(self, xing, h, plane, prop, path, side, y_nose0, clear_t, set_instruction, name='TaxiSequence'):
        super().__init__(name)
        self._x, self._h, self._p, self._prop, self._path = xing, h, plane, prop, path
        self._side, self._y0, self._clear, self._instr = side, y_nose0, clear_t, set_instruction
        self._t0 = None

    def update(self):
        t = GameTime.get_time()
        x, h = self._x, self._h
        if self._t0 is None:
            self._t0 = t
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='directing')
            self._instr(self, 'stop', t)
        el = t - self._t0
        s, v = self._path.s(el)
        place_plane(x, self._p, self._prop, self._side, self._y0, s, v, h)
        end = self._clear + CLEAR_AFTER_S + RAISE_S
        closed = el < end
        x.set_lamps(('l' if int(el / FLASH_S) % 2 == 0 else 'r') if closed else None)
        if el < LOWER_AFTER_S:
            up = 1.0
        elif el < self._clear + CLEAR_AFTER_S:
            up = max(0.0, 1.0 - (el - LOWER_AFTER_S) / LOWER_S)
        else:
            up = min(1.0, (el - self._clear - CLEAR_AFTER_S) / RAISE_S)
        x.set_booms(up, [x.ego] if x.ego is not None else [])
        h['phase'] = 'waiting' if el <= 0.0 else 'taxi' if v > 0.0 else 'parked'
        if not closed and h.get('instruction') != 'go':
            self._instr(self, 'go', t)
            h['state'] = 'resting'
        return running()


class PropIdle(AtomicBehavior):
    """Before the onset: the aircraft at its hold point, the propeller at idle (it never stops: no frozen prop)."""

    def __init__(self, xing, plane, prop, side, y_nose0, h, name='PropIdle'):
        super().__init__(name)
        self._a = (xing, plane, prop, side, y_nose0)
        self._h = h

    def update(self):
        if self._h.get('onset_frame') is None:
            xing, plane, prop, side, y0 = self._a
            place_plane(xing, plane, prop, side, y0, 0.0, 0.0, self._h)
        return running()


def place_plane(xing, plane, prop, side, y_nose0, s, v, h):
    """The aircraft with its nose s metres on from y_nose0 (towards -side), on the taxiway's surface, its propeller
    turning (idle 700 rpm, 1000 while taxiing), by game time so it turns at the same rate whatever the tick."""
    y_nose = y_nose0 - side * s
    y_c = y_nose + side * NOSE_X
    loc = xing.at(0.0, y_c, 0.0)
    z = xing.surface_z(y_c)
    yaw = xing.yaw + (-90.0 if side > 0 else 90.0)
    tf = carla.Transform(carla.Location(loc.x, loc.y, z), carla.Rotation(yaw=yaw))
    plane.set_transform(tf)
    t = GameTime.get_time()
    rpm = 1000.0 if v > 0.0 else 700.0
    h['_spin'] = (h.get('_spin', 0.0) + rpm * 6.0 * max(0.0, t - h.get('_spin_t', t))) % 360.0
    h['_spin_t'] = t
    hub = tf.transform(carla.Location(PROP_AT[0], -PROP_AT[1], PROP_AT[2]))
    prop.set_transform(carla.Transform(hub, carla.Rotation(yaw=yaw, roll=h['_spin'])))


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    left, right = carriageway(wp)
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, wp.transform.location.z), tf.rotation)
    xing = Taxiway(scn, a, m, frame, left, right)
    scn._carriers += xing.parts
    fwd = frame.get_forward_vector()
    aid = a.get('id', 'runway')
    side = 1 if int(m.get('from_side', 1)) >= 0 else -1
    v = float(m.get('taxi_ms', 6.0))
    onset_ttc = float((a.get('start') or {}).get('ttc_s', 7.0))
    arrive = max(float(m.get('arrive_s', onset_ttc - 0.5)), LOWER_AFTER_S + LOWER_S + 0.5)
    half = 0.5 * wp.lane_width
    lane_edge = half if side > 0 else -half          # the ego lane's edge on the aircraft's side
    hold = 0.5 * TAXI_A * min(arrive, v / TAXI_A) ** 2 + v * max(0.0, arrive - v / TAXI_A)
    y_nose0 = lane_edge + side * hold
    far = (left - 1.0) if side > 0 else (right + 1.0)  # the road's far edge (and a metre)
    park = abs(y_nose0 - far) - hold + PARK_M
    path = TaxiPath(v, hold, park)
    # the road clear: its tail (TAIL_X behind the origin, NOSE_X ahead of it) past the far edge
    clear_d = abs(y_nose0 - far) + (NOSE_X - TAIL_X)
    clear_t = TaxiPath.time_to(clear_d, v)
    # the aircraft at its hold point from the start (no pop-in), its propeller at idle
    plane = scn._spawn({'asset': PLANE, 'id': aid + '_plane', 'hazard': False},
                       carla.Transform(xing.at(0.0, y_nose0 + side * NOSE_X, 0.6), carla.Rotation(yaw=frame.rotation.yaw)))
    prop = scn._spawn({'asset': PROP, 'id': aid + '_prop', 'hazard': False}, carla.Transform(xing.at(0.0, y_nose0, 1.5)))
    no_physics(plane, prop)
    scn._carriers += [(aid + '_plane', plane), (aid + '_prop', prop)]
    stop_line = offset(frame, STOP_X)
    stop_at = offset(frame, STOP_X + 6.0 - EXPERT_BEFORE_M)   # (the generic directing stop: 6 m before stop_at)
    pass_at = offset(frame, STOP_X + 0.3)
    proxy = BoxProxy(plane, *CONTACT_BOX)
    h = scn._hazard(dict(a, asset=PLANE), proxy, stop_line, stop_line, fwd, frame.location, 'runway_crossing', state='armed')
    h.update(directing=True, authorised=True, signals=[], stop_at=stop_at, pass_at=pass_at,
             also_ids=[prop.id] + [b.id for b, _, _ in xing.booms],
             source_info={'taxi_ms': v, 'arrive_s': round(arrive, 2), 'from_side': side, 'hold_m': round(hold, 1),
                          'clear_s': round(clear_t, 2), 'carriageway_m': round(right - left, 1)})
    place_plane(xing, plane, prop, side, y_nose0, 0.0, 0.0, h)
    scn._extra.append(PropIdle(xing, plane, prop, side, y_nose0, h))
    behaviour = TaxiSequence(xing, h, plane, prop, path, side, y_nose0, clear_t, cs.WalkerGesture._set_instruction)
    return proxy, h, behaviour, stop_line


# ---- compile: an open, level place where a taxiway can cross a two-lane country road
def suitable(world, path, a, trig0, reject):
    """Straight within 6 deg for 90 m before the crossing and 40 m after, no junction there, one lane each way and
    undivided, no pavement along it (out of town), the carriageway at most 9 m; no driving lane in the taxiway's corridor
    (90 m each side of the road, 16 m wide)."""
    x0 = float((a.get('place') or {}).get('along_m', 110.0))
    i0, ic, i1 = int((trig0 + x0 - 90.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 40.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['runway: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 6.0:
            reject['runway: junction or bend'] += 1
            return False
    for wp in path[i0:i1:4]:
        lft, rgt = wp.get_left_lane(), wp.get_right_lane()
        if lft is None or lft.lane_type != carla.LaneType.Driving or lft.lane_id * wp.lane_id > 0:
            reject['runway: not one lane each way'] += 1
            return False
        if rgt is not None and rgt.lane_type == carla.LaneType.Driving and rgt.lane_id * wp.lane_id > 0:
            reject['runway: not one lane each way'] += 1
            return False
        out = lft.get_right_lane()
        if out is not None and out.lane_type == carla.LaneType.Driving:
            reject['runway: not one lane each way'] += 1
            return False
    for wp in path[max(0, ic - 15):ic + 15:2]:
        outs = [wp.get_right_lane()]
        lft = wp.get_left_lane()
        if lft is not None:
            outs.append(lft.get_right_lane())
        for o in outs:
            for _ in range(3):
                if o is None:
                    break
                if o.lane_type == carla.LaneType.Sidewalk:
                    reject['runway: a pavement along the road (town)'] += 1
                    return False
                o = o.get_right_lane()
    c = path[ic]
    left, right = carriageway(c)
    if right - left > 9.0:
        reject['runway: carriageway over 9 m'] += 1
        return False
    cmap = world.get_map()
    tf = c.transform
    for side, edge in ((1, right), (-1, left)):
        for d in range(4, 96, 4):
            for dx in (-8.0, -4.0, 0.0, 4.0, 8.0):
                if cmap.get_waypoint(offset(tf, dx, edge + side * d, 0.0), project_to_road=False,
                                     lane_type=carla.LaneType.Driving) is not None:
                    reject['runway: a driving lane in the taxiway corridor'] += 1
                    return False
    return True


def verify(world, path, a, trig0, reject):
    """The taxiway's corridor over open, nearly level ground (within 0.6 m of the road's height, 5 to 85 m out each side,
    across its 14 m), on the picked place only; a large map's unloaded tile passes (the films show the rest)."""
    x0 = float((a.get('place') or {}).get('along_m', 110.0))
    c = path[int((trig0 + x0) / 2.0)]
    left, right = carriageway(c)
    tf = c.transform

    def ground(p):
        gp = world.ground_projection(carla.Location(p.x, p.y, tf.location.z + 25.0), 40.0)
        return None if gp is None else gp.location.z
    if ground(tf.location) is None:
        return True
    for side, edge in ((1, right), (-1, left)):
        for d in (5, 15, 25, 35, 45, 55, 65, 75, 85):
            for dx in (-6.0, 0.0, 6.0):
                gz = ground(offset(tf, dx, edge + side * d, 0.0))
                if gz is None or abs(gz - tf.location.z) > 0.6:
                    reject['runway: corridor not open and level'] += 1
                    return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 110.0))) / 2.0)


BUILDERS = {'runway_crossing': build}
SUITABLE = {'runway_crossing': suitable}
SPOT = {'runway_crossing': spot}
VERIFY = {'runway_crossing': verify}
ORACLE_TYPES = {'runway_crossing'}
BLOCKING = {'runway_crossing'}
ONSET_WORDS = {'runway_crossing': ('before the lights', 'aircraft crossing')}
