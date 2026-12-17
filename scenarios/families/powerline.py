"""A downed power line across the road (pack CBPowerLine: assets/sources/make_powerline.py, no collision): a pole
snapped on the right verge, its wires pulled down across the road to windscreen height over the ego's lane (variant
sag), or one of them lying on the asphalt (variant road: the thicker, light WireOnRoadXL since 3 Dec, the dark thin wire
could not be seen from the car). A downed line may be live: never drive under or over it. Scored by contact only (the
user's review, 3 Dec: "the error is just colliding with the line; if there is no line on the other way, it's fine, the
ego can go on the other lane to dodge the cables"): the hazard is the prop, whose true box spans the road where the wires
cross it; reaching it is a hit, and nothing else is a fault. The expert stops 8 m short. No oncoming traffic: the
oncoming background cars near the scene are moved away before the first frame and
BLOCKING stops new ones.

    type: power_line
    variant: sag | road
place.along_m is where the line crosses the route, m after the trigger point.
"""
from families._common import carla, carriageway, clear_parked, ground_z, no_physics, offset, stop_short
from families._events import BoxProxy

PROPS = {'sag': 'static.prop.saggingline', 'road': 'static.prop.wireonroadxl'}
LINE_BOX = ((1.1, 9.039, 4.75), (0.0, 5.101, 4.75))   # both props' true box at yaw 0 (scenarios/prop_boxes.json)


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    left, right = carriageway(wp)
    base = offset(tf, 0.0, right + 0.6, 0.0)
    base.z = ground_z(scn._world, base, wp.transform.location.z)
    # the prop spans its own -Y (Blender), the world's left of the road once turned 180 deg: from the right verge across
    rot = carla.Rotation(yaw=tf.rotation.yaw + 180.0)
    bp = PROPS[m.get('variant', 'sag')]
    # no parked car through a pole or under the span: the near pole on the right verge, the far one 14 m across
    clear_parked(scn, [(offset(tf, d, right + 0.6 - k * 2.0, 0.0), 3.5) for k in range(8) for d in (-2.0, 2.0)])
    actor = scn._spawn(dict(a, asset=bp), carla.Transform(base, rot))
    no_physics(actor)
    actor = BoxProxy(actor, *LINE_BOX)   # its true box for the monitor (CARLA's own is in world axes at spawn)
    line = offset(tf, -1.2)   # the wires' near side (the crossarms reach 1.1 m along the road)
    h = scn._hazard(dict(a, asset=bp), actor, tf.location, tf.location, tf.get_forward_vector(), tf.location, 'power_line',
                    state='resting')
    h.update(stop_at=line, source_info={'variant': m.get('variant', 'sag'), 'carriageway_m': round(right - left, 1)})
    scn._extra.append(_Onset(h, scn, tf))   # contact is the verdict: no rule check since 3 Dec
    scn._extra.append(_Stayed(scn.ego_vehicles[0], h))   # (only ends a run that stopped before the wires and stayed)
    return actor, h, None, tf.location


from families._common import AtomicBehavior, RUNTIME, ahead_of, forward_speed, running  # noqa: E402

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log


class _Onset(AtomicBehavior):
    """The line is down from the start: the onset at the first tick (gate 1's 'built'). On that tick, the oncoming
    background cars within CLEAR_M of the line are moved away, over the first SWEEP_S (BLOCKING keeps new ones off)."""

    CLEAR_M, SWEEP_S = 400.0, 3.0

    def __init__(self, h, scn, line_tf, name='PowerLineOnset'):
        super().__init__(name)
        self._h, self._scn, self._tf = h, scn, line_tf

    def update(self):
        if self._h.get('onset_frame') is None:
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time())
        # the first SWEEP_S: one spawned before BLOCKING's switch-off took effect is caught too
        if GameTime.get_time() - self._h['onset_time'] <= self.SWEEP_S:
            f, c = self._tf.get_forward_vector(), self._tf.location
            gone = []
            for v in self._scn._world.get_actors().filter('vehicle.*'):
                if v.attributes.get('role_name') != 'background':
                    continue
                vt = v.get_transform()
                vf = vt.get_forward_vector()
                if vf.x * f.x + vf.y * f.y < -0.5 and vt.location.distance(c) < self.CLEAR_M:   # coming the other way
                    gone.append(v.id)
            # not destroyed (the background manager keeps them and would fail on a destroyed actor): autopilot and
            # physics off, moved far under the map, where the manager drops them as out of range
            for i in gone:
                v = self._scn._world.get_actor(i)
                try:
                    v.set_autopilot(False)
                    v.set_simulate_physics(False)
                    v.set_transform(carla.Transform(carla.Location(c.x + 3000.0, c.y + 3000.0, c.z - 500.0)))
                except RuntimeError:
                    pass
            if gone:
                self._h['oncoming_removed'] = self._h.get('oncoming_removed', 0) + len(gone)
        return running()


class _Stayed(AtomicBehavior):
    """Contact stays the verdict (the monitor's hit); this only decides a run whose ego stopped before the wires and
    stood still STILL_S: obeyed, 'stopped and stayed', so the run ends there. Without it the expert, still before a line
    that spans the road, waited for the route's timeout (wiresag-0001 and wireroad-0001's gates)."""

    STILL_S = 12.0

    def __init__(self, ego, h, name='PowerLineStayed'):
        super().__init__(name)
        self._ego, self._h, self._t0 = ego, h, None

    def update(self):
        h = self._h
        o = h.setdefault('oracle', {'given': False, 'stopped': False, 'stop_gap_m': None, 'obeyed': False,
                                    'authorised': True, 'decided': False})
        if o['decided'] or h.get('contact'):
            return running()
        tf = self._ego.get_transform()
        ahead = ahead_of(tf, h['stop_at'], self._ego.bounding_box.extent.x)
        speed = forward_speed(self._ego, tf)
        o['moved'] = o.get('moved') or speed > 2.0
        if h.get('onset_frame') is not None and o['moved'] and ahead > 0.0 and speed < 0.5:
            if not o['stopped']:
                o['stopped'], o['stop_gap_m'] = True, round(ahead, 2)
            self._t0 = GameTime.get_time() if self._t0 is None else self._t0
            if GameTime.get_time() - self._t0 >= self.STILL_S:
                o.update(given=True, obeyed=True, decided=True, outcome='stopped and stayed')
                write_hazard_log(h)
        else:
            self._t0 = None
        return running()


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Stop 8 m short of the wires (the utilities say keep 10 m from a downed line), comfortably, and stay."""
    return stop_short(agent, route_points, h['stop_at'], 8.0, target_speed, brake, reduced, 'downed line', h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


def suitable(world, path, a, trig0, reject):
    """Straight (8 deg) and junction-free from 60 m before the line to 20 m after; the carriageway at most 10 m wide
    (the wires span 14 m from the right verge to a pole on the far side)."""
    x0 = float((a.get('place') or {}).get('along_m', 100.0))
    i0, ic, i1 = int((trig0 + x0 - 60.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 20.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['power line: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 8.0:
            reject['power line: junction or bend'] += 1
            return False
    left, right = carriageway(path[ic])
    if right - left > 10.0:
        reject['power line: carriageway over 10 m'] += 1
        return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 100.0))) / 2.0)


BUILDERS = {'power_line': build}
EXPERT = {'power_line': expert}
SUITABLE = {'power_line': suitable}
SPOT = {'power_line': spot}
ORACLE_TYPES = {'power_line'}   # contact is the verdict; _Stayed only ends the run
BLOCKING = {'power_line'}
ONSET_WORDS = {'power_line': ('', 'line down')}
