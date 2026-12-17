"""An opening road bridge (signals, closures and damaged roads): a motorway bridge over water whose middle span is a
bascule leaf. Town04's four-lane motorway bridge (road 6) gets a single leaf over 41 m of its span (packs CBDrawbridge,
no collision, and CBDrawbridgeBoom: assets/sources/make_drawbridge.py): the leaf lies on the map's own deck (3 cm above
it; the car drives on the map's deck), hinged at its far end beside two hinge piers with control cabins. An OPENING
BRIDGE warning sign stands sign_m before it; at the stop line, bridge signals each side (twin red lamps, STOP WHEN LIGHTS
FLASH) and two long barrier booms (from the right edge and from the median) across the carriageway.

As the ego comes (start: ttc_s, as the level crossings), the lamps start flashing; 1.5 s later the booms come down
(LOWER_S); then the map's deck under the leaf is hidden and the leaf rises about its hinge to LIFT_DEG, opening a 41 m gap
over the water, stays up HOLD_S, comes down, the deck is shown again, the booms rise and the lamps go dark.

The right response is a level crossing's: stop at the line while the lamps flash and wait until the leaf is down, the
booms are up and the lamps dark, then drive on. Passing the stop line while the lamps flash is the disobeyed signal
(DirectingOracle); contact with a boom, or entering the gap while the leaf is up, is contact with the hazard. The
hazard publishes instruction 'stop' from the onset and 'go' once the bridge is closed: the generic directing stop.

    type: drawbridge
    lift_deg    how far the leaf rises (default 78)
    hold_s      how long it stays up (default 8)
    sign_m      the advance warning sign this far before the stop line (default 150)
place: the gap's near edge on the route (Town04's bridge at world y 200: along_m from the trigger point), lane ego.
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, no_physics, running

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

LEAF, RAIL, PIER = 'static.prop.drawbridgeleaf', 'static.prop.bridgerail7', 'static.prop.bridgepier'
SIG_OFF, SIG_L, SIG_R = 'static.prop.bridgesignaloff', 'static.prop.bridgesignall', 'static.prop.bridgesignalr'
SIGN, BOOM, BOOM_POST = 'static.prop.openingbridgesign', 'static.prop.bridgeboom', 'static.prop.bridgeboompost'
STOPBAR = 'static.prop.runwaystopbar'   # (CBAirfield: a 0.4 x 3.5 m white bar)
# Town04's motorway bridge (road 6, both carriageways; world metres): the leaf's hinge line, its length and half width;
# the map's pieces it replaces
X_MID, Y_HINGE, Y_GAP, LEAF_L, HALF_W, Z_DECK = -499.2, 241.0, 200.0, 41.0, 21.4, 0.0
RAIL_X = -520.15                    # the ego side's guard rail (the map's, SM_Beam*: hidden from the start, ours instead)
RAIL_Y = (178.9, 248.5)             # ... the map's rails over this stretch
STOP_Y, BOOM_Y, SIGNAL_Y = 193.0, 195.8, 192.4
BOOM_R_X, BOOM_M_X = -519.75, -500.55   # the ego carriageway's booms: from its right edge, from the median
SIGNAL_R_X, SIGNAL_M_X = -519.75, -500.55
LANE_X = (-514.4, -510.9, -507.4, -503.9)   # the ego carriageway's lane centres near the stop line
FLASH_S, LOWER_AFTER_S, LOWER_S, RAISE_S = 0.5, 1.5, 3.0, 4.0   # (booms down 4.5 s after the lamps: at 2 + 3 a blind
# run at motorway speed was under them first, drawbridge-0001 dev, 16 Dec)
LIFT_AFTER_S, LIFT_S = 1.0, 12.0     # after the booms are down: the leaf rises over LIFT_S, ...
HIDE_Z = 60.0


def _smooth(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _w(x, y, z=Z_DECK):
    return carla.Location(x, y, z)


class GapProxy(object):
    """The open gap as the monitor sees it: a box over the leaf's footprint, from the water to 2 m above the deck, while
    the leaf is up; far under the ground while it is down. id and type from the leaf."""

    def __init__(self, leaf):
        self._leaf = leaf
        self.open = False
        self.bounding_box = carla.BoundingBox(carla.Location(0, 0, 0), carla.Vector3D(0.5 * LEAF_L, HALF_W, 5.0))

    def get_transform(self):
        if self.open:
            return carla.Transform(_w(X_MID, 0.5 * (Y_GAP + Y_HINGE), -3.0), carla.Rotation(yaw=90.0))
        # closed: far away in plan, not under the road (the monitor measures gaps in plan: under the deck it read a
        # TTC of 0 for the expert driving over the closed bridge, drawbridge-0001, 17 Dec)
        return carla.Transform(_w(X_MID, Y_HINGE + 3000.0, -200.0), carla.Rotation(yaw=90.0))

    def get_location(self):
        return self.get_transform().location

    def get_velocity(self):
        return carla.Vector3D(0.0, 0.0, 0.0)

    def __getattr__(self, name):
        return getattr(self._leaf, name)


class Bridge(object):
    """The props and their states: the leaf (angle), the booms (up 1 .. down 0), the lamps; the map's deck shown or
    hidden."""

    def __init__(self, scn, aid, m):
        self.scn, self.world = scn, scn._world
        self.parts, self.booms, self.lamps = [], [], []
        self._lit, self._deck_shown = None, True
        put = lambda bp, loc, rot, tag: self._put(bp, loc, rot, '{}_{}'.format(aid, tag))
        self.leaf = put(LEAF, _w(X_MID, Y_HINGE), carla.Rotation(yaw=90.0), 'leaf')
        # the leaf's pitch sign that raises its near end (Blender -X, at the gap's near edge)
        rel = lambda s: carla.Transform(carla.Location(), carla.Rotation(pitch=s * 10.0, yaw=90.0)).transform(
            carla.Location(-LEAF_L, 0.0, 0.0)).z
        self.sgn = 1.0 if rel(1.0) > rel(-1.0) else -1.0
        # the map's pieces: its deck and markings over the leaf's span (hidden while the leaf is up); its guard rail
        # along the ego side and the median lamp post on the span (hidden from the start: our rails and none)
        self.deck_ids, always = [], []
        for o in self.world.get_environment_objects(carla.CityObjectLabel.Any):
            b = o.bounding_box
            c = b.location
            lab = str(o.type)
            if lab in ('Roads', 'RoadLines') and X_MID - HALF_W - 1.0 < c.x < X_MID + HALF_W + 1.0 and Y_GAP + 1.0 < c.y < Y_HINGE - 1.0:
                self.deck_ids.append(o.id)
            elif lab == 'Bridge' and abs(c.x - RAIL_X) < 1.5 and RAIL_Y[0] - 1.0 < c.y < RAIL_Y[1] + 1.0 and max(b.extent.x, b.extent.y) < 20:
                always.append(o.id)
            elif lab in ('Static', 'Poles') and abs(c.x - X_MID) < 1.5 and Y_GAP + 1.0 < c.y < Y_HINGE - 1.0:
                always.append(o.id)
        if always:
            self.world.enable_environment_objects(set(always), False)
        self.hidden_always = always
        # our guard rail over the fixed spans beside the leaf (7 m pieces)
        y = RAIL_Y[0] + 3.5
        k = 0
        while y - 3.5 < Y_GAP:
            put(RAIL, _w(RAIL_X, min(y, Y_GAP - 3.5)), carla.Rotation(yaw=90.0), 'rail%d' % k)
            y, k = y + 7.0, k + 1
        y = Y_HINGE + 3.5
        while y - 3.5 < RAIL_Y[1]:
            put(RAIL, _w(RAIL_X, min(y, RAIL_Y[1] - 3.5)), carla.Rotation(yaw=90.0), 'rail%d' % k)
            y, k = y + 7.0, k + 1
        # the hinge piers, outside both edges
        put(PIER, _w(X_MID - HALF_W - 1.55, Y_HINGE + 1.0), carla.Rotation(yaw=90.0), 'pier_r')
        put(PIER, _w(X_MID + HALF_W + 1.55, Y_HINGE + 1.0), carla.Rotation(yaw=90.0), 'pier_l')
        # the stop line (four bars across the lanes)
        for i, x in enumerate(LANE_X):
            put(STOPBAR, _w(x, STOP_Y, 0.006), carla.Rotation(yaw=0.0), 'stop%d' % i)
        # signals each side of the ego carriageway, facing the ego
        for x, tag in ((SIGNAL_R_X, 'r'), (SIGNAL_M_X, 'm')):
            loc = _w(x, SIGNAL_Y)
            rot = carla.Rotation(yaw=90.0 + 90.0)   # (make_airfield's -Y face: lane yaw + 90)
            trio = [put(bp, loc, rot, 'sig%s%s' % (n, tag)) for bp, n in ((SIG_OFF, 'off'), (SIG_L, 'l'), (SIG_R, 'r'))]
            towards = carla.Vector3D(0.0, -1.0, 0.0)   # towards the ego (it comes up the bridge in +y)
            for p in trio[1:]:
                p.set_transform(carla.Transform(loc - towards * 0.04, rot))
            self.lamps.append((trio, carla.Transform(loc, rot), towards))
        # the booms: posts at the edges, the boom hinged 1.0 m up, lying across the lanes when down
        for x, yaw, yy, tag in ((BOOM_R_X, 90.0, BOOM_Y, 'r'), (BOOM_M_X, 270.0, BOOM_Y + 0.5, 'm')):
            put(BOOM_POST, _w(x, yy), carla.Rotation(yaw=yaw), 'boompost' + tag)
            hinge = _w(x, yy, Z_DECK + 1.0)
            b = put(BOOM, hinge, carla.Rotation(yaw=yaw, roll=90.0), 'boom' + tag)
            self.booms.append((b, hinge, yaw))
        # the advance warning sign on the right verge, facing the ego
        sm = float(m.get('sign_m', 150.0))
        put(SIGN, _w(RAIL_X + 0.6, STOP_Y - sm), carla.Rotation(yaw=90.0 + 90.0), 'sign')
        self.set_booms(1.0)
        self.set_leaf(0.0)

    def _put(self, bp, loc, rot, tag):
        a = self.scn._spawn({'asset': bp, 'id': tag, 'hazard': False}, carla.Transform(loc, rot))
        no_physics(a)
        self.parts.append((tag, a))
        return a

    def set_leaf(self, deg):
        self.leaf.set_transform(carla.Transform(_w(X_MID, Y_HINGE, Z_DECK + 0.0), carla.Rotation(pitch=self.sgn * deg, yaw=90.0)))

    def show_deck(self, shown):
        if shown != self._deck_shown and self.deck_ids:
            self.world.enable_environment_objects(set(self.deck_ids), shown)
        self._deck_shown = shown

    def set_booms(self, up):
        for b, hinge, yaw in self.booms:
            b.set_transform(carla.Transform(hinge, carla.Rotation(yaw=yaw, roll=90.0 * max(0.0, min(1.0, up)))))

    def set_lamps(self, lit):
        if lit == self._lit:
            return
        for trio, tf, towards in self.lamps:
            show = {None: 0, 'l': 1, 'r': 2}[lit]
            for i, p in enumerate(trio[1:], start=1):
                d = 0.02 if i == show else -0.04
                p.set_transform(carla.Transform(tf.location + towards * d, tf.rotation))
        self._lit = lit

    def restore(self):
        try:
            self.show_deck(True)
            if self.hidden_always:
                self.world.enable_environment_objects(set(self.hidden_always), True)
        except RuntimeError:
            pass


class BridgeSequence(AtomicBehavior):
    """From its trigger: lamps, booms down, deck hidden, leaf up, hold, leaf down, deck shown, booms up, lamps dark.
    Publishes instruction stop / go."""

    def __init__(self, br, h, proxy, lift_deg, hold_s, set_instruction, name='BridgeSequence'):
        super().__init__(name)
        self._b, self._h, self._p, self._instr = br, h, proxy, set_instruction
        self._deg, self._hold = lift_deg, hold_s
        self._t0 = None
        down = LOWER_AFTER_S + LOWER_S
        self.t_lift0 = down + LIFT_AFTER_S
        self.t_lift1 = self.t_lift0 + LIFT_S
        self.t_drop0 = self.t_lift1 + hold_s
        self.t_drop1 = self.t_drop0 + LIFT_S
        self.t_raise0 = self.t_drop1 + 1.0
        self.t_end = self.t_raise0 + RAISE_S + 0.5

    def update(self):
        t = GameTime.get_time()
        b, h = self._b, self._h
        if self._t0 is None:
            self._t0 = t
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='directing')
            self._instr(self, 'stop', t)
        el = t - self._t0
        closed = el < self.t_end
        b.set_lamps(('l' if int(el / FLASH_S) % 2 == 0 else 'r') if closed else None)
        if el < LOWER_AFTER_S:
            up = 1.0
        elif el < self.t_raise0:
            up = max(0.0, 1.0 - (el - LOWER_AFTER_S) / LOWER_S)
        else:
            up = min(1.0, (el - self.t_raise0) / RAISE_S)
        b.set_booms(up)
        if el < self.t_lift0:
            deg = 0.0
        elif el < self.t_lift1:
            deg = self._deg * _smooth((el - self.t_lift0) / LIFT_S)
        elif el < self.t_drop0:
            deg = self._deg
        else:
            deg = self._deg * (1.0 - _smooth((el - self.t_drop0) / LIFT_S))
        b.show_deck(not (self.t_lift0 <= el < self.t_drop1))
        b.set_leaf(deg)
        self._p.open = deg > 0.5
        h['phase'] = 'lamps' if el < LOWER_AFTER_S else 'booms' if el < self.t_lift0 else 'open' if el < self.t_drop1 else 'closing' if closed else 'closed'
        if not closed and h.get('instruction') != 'go':
            self._instr(self, 'go', t)
            h['state'] = 'resting'
            write_hazard_log(h)
        return running()

    def terminate(self, new_status):
        self._b.restore()
        super().terminate(new_status)


def build(scn, cs, a, m, ctx):
    if 'Town04' not in scn._map.name:
        raise ValueError('drawbridge: built for Town04\'s motorway bridge, not {}'.format(scn._map.name))
    aid = a.get('id', 'drawbridge')
    br = Bridge(scn, aid, m)
    scn._carriers += br.parts
    tr = scn._route_track() or []
    along_of = lambda y: min(tr, key=lambda p: abs(p[1].location.y - y))[0] if tr else None
    a_stop = along_of(STOP_Y)
    stop_line = scn._route_at(a_stop).location
    stop_at = scn._route_at(a_stop + 6.0 - 1.5).location   # (the generic directing stop: 6 m before stop_at)
    pass_at = scn._route_at(a_stop + 0.3).location
    proxy = GapProxy(br.leaf)
    fwd = carla.Vector3D(0.0, 1.0, 0.0)
    h = scn._hazard(dict(a, asset=LEAF), proxy, stop_line, stop_line, fwd, _w(X_MID, 0.5 * (Y_GAP + Y_HINGE)), 'drawbridge',
                    state='armed')
    h.update(directing=True, authorised=True, signals=[], stop_at=stop_at, pass_at=pass_at,
             also_ids=[bb.id for bb, _, _ in br.booms],
             source_info={'leaf_m': LEAF_L, 'lift_deg': float(m.get('lift_deg', 78.0)), 'hold_s': float(m.get('hold_s', 8.0)),
                          'hidden_map_pieces': len(br.deck_ids), 'replaced_map_pieces': len(br.hidden_always),
                          # the film's hazard camera: on the right, behind the stop line, over the water, looking ahead
                          # past the signals and booms at the leaf
                          'camera': {'at': [-14.0, 14.0, 9.0], 'aim': [22.0, -6.0, 3.0]}})
    behaviour = BridgeSequence(br, h, proxy, float(m.get('lift_deg', 78.0)), float(m.get('hold_s', 8.0)),
                               cs.WalkerGesture._set_instruction)
    return proxy, h, behaviour, stop_line


def suitable(world, path, a, trig0, reject):
    """Town04's motorway bridge only: the route on road 6's ego carriageway across world y 200 heading +y."""
    if 'Town04' not in world.get_map().name:
        reject['drawbridge: not Town04'] += 1
        return False
    if not any(abs(w.transform.location.y - Y_GAP) < 2.0 and X_MID - HALF_W < w.transform.location.x < X_MID for w in path):
        reject['drawbridge: the route does not cross the bridge'] += 1
        return False
    return True


BUILDERS = {'drawbridge': build}
SUITABLE = {'drawbridge': suitable}
ORACLE_TYPES = {'drawbridge'}
ONSET_WORDS = {'drawbridge': ('before the lamps', 'bridge opening')}
