"""What the family modules share: scenario_runner's pieces (optional: compile_spec and the tools load the registries
without it), the oracles, the expert's stop-short rule and a few geometry helpers.

    HoldOracle   stop before a line and stay there: the expert must stop short of it, and it either stays stopped (no
                 release: decided obeyed after still_s) or drives on once the hazard publishes instruction 'go'
                 (a released hold, scored as DirectingOracle does: stopped, not passed during the stop, resumed)
    OptionalSafeStop   an early stop can succeed, and a bypass uses normal route scoring
    CalmOracle   a distractor's oracle (spec control: true): driving on as usual is right; stopping (under 0.5 m/s for
                 stop_s) between zone_start and zone_end is the needless reaction
"""
import math

try:
    import carla
except ImportError:   # (the docs build, unit tests)
    carla = None
try:
    import py_trees
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.scenarioatomics.atomic_behaviors import AtomicBehavior
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log
    RUNTIME = True
except ImportError:   # compile_spec, run_gates, the tools: the registries only
    py_trees = CarlaDataProvider = GameTime = write_hazard_log = None
    RUNTIME = False

    class AtomicBehavior(object):
        def __init__(self, name):
            self.name = name


def running():
    return py_trees.common.Status.RUNNING


def success():
    return py_trees.common.Status.SUCCESS


def ahead_of(tf, loc, front=0.0):
    """Metres from the ego's front (front: half its length) to loc along the ego's heading."""
    f = tf.get_forward_vector()
    return (loc.x - tf.location.x) * f.x + (loc.y - tf.location.y) * f.y - front


def forward_speed(actor, tf):
    v, f = actor.get_velocity(), tf.get_forward_vector()
    return v.x * f.x + v.y * f.y


def offset(tf, along=0.0, right=0.0, up=0.0):
    """A location in tf's frame: along its heading, to its right, up."""
    f, r = tf.get_forward_vector(), tf.get_right_vector()
    return carla.Location(tf.location.x + f.x * along + r.x * right, tf.location.y + f.y * along + r.y * right,
                          tf.location.z + up)


def ground_z(world, loc, default=None, probe=6.0):
    gp = world.ground_projection(carla.Location(loc.x, loc.y, loc.z + 2.0), probe)
    return gp.location.z if gp is not None else (loc.z if default is None else default)


def clear_parked(scn, spots):
    """The route's parked cars (static.prop.mesh, placed by the leaderboard) out of the scene's way: those within r of
    each (location, r), and the slots kept free of later ones (scn.parking_slots), as the runtime's _clear_parked does
    for its own types (a downed line's pole stood through a parked SUV and a taxi: wiresag-0002, wireroad-0002)."""
    w = scn._world
    ids = [x.id for x in w.get_actors().filter('static.prop.mesh')
           if any(x.get_location().distance(l) < r for l, r in spots)]
    if ids:
        CarlaDataProvider.get_client().apply_batch_sync([carla.command.DestroyActor(i) for i in ids])
    scn.parking_slots.extend(l for l, _ in spots)
    return len(ids)


def no_physics(*actors):
    for x in actors:
        try:
            x.set_simulate_physics(False)
        except (AttributeError, RuntimeError):
            pass


def hide(actor, tf, depth=50.0):
    """Out of sight under the road (a prop swapped for another: lamps on and off, a sign turned)."""
    actor.set_transform(carla.Transform(tf.location + carla.Location(z=-depth), tf.rotation))


def carriageway(wp):
    """(left, right): the carriageway's edges as lateral offsets from wp's centre (right positive), over every driving
    lane either way. Past the centre line the lanes face the other way: their right is outwards (their left points back
    at the ego's lanes, and walking left from there looped for ever)."""
    right, x = 0.5 * wp.lane_width, wp
    for _ in range(12):
        n = x.get_right_lane()
        if n is None or n.lane_type != carla.LaneType.Driving or n.lane_id * wp.lane_id < 0:
            break
        right, x = right + n.lane_width, n
    left, x, same = -0.5 * wp.lane_width, wp, True
    for _ in range(12):
        n = x.get_left_lane() if same else x.get_right_lane()
        if n is None or n.lane_type != carla.LaneType.Driving:
            break
        if same and n.lane_id * wp.lane_id < 0:
            same = False
        elif not same and n.lane_id * wp.lane_id > 0:   # back on the ego's side: the end
            break
        left, x = left - n.lane_width, n
    return left, right


class HoldOracle(AtomicBehavior):
    """Stop before a line (h['pass_at'], across the ego's lane) while the hazard says stop, and stay: records in
    h['oracle'] given (from the hazard's onset), stopped, stop_gap_m, passed_during_stop, resumed (drove past the line
    after a 'go'), obeyed, decided. No 'go' ever (a hold with no release, e.g. a road the ego must not enter): obeyed and
    decided once still for still_s before the line. Passing the line while it holds: disobeyed and decided at once."""

    def __init__(self, ego, h, still_s=12.0, name='HoldOracle'):   # (under the leaderboard's 20 s blocked test)
        super().__init__(name)
        self._ego, self._h, self._still_s = ego, h, float(still_s)
        self._still_t0 = None

    def update(self):
        tf = CarlaDataProvider.get_transform(self._ego)
        h = self._h
        if tf is None or h.get('pass_at') is None:
            return running()
        t = GameTime.get_time()
        o = h.setdefault('oracle', {'given': False, 'stopped': False, 'stop_gap_m': None, 'passed_during_stop': False,
                                    'resumed': False, 'resume_delay_s': None, 'obeyed': False, 'go_given': False,
                                    'authorised': True, 'passed': False, 'decided': False})
        if o['decided']:
            return running()
        ahead = ahead_of(tf, h['pass_at'], self._ego.bounding_box.extent.x)
        speed = forward_speed(self._ego, tf)
        o['moved'] = o.get('moved') or speed > 2.0
        if h.get('onset_frame') is not None:
            o['given'] = True
        holding = h.get('instruction') == 'stop'
        if holding and o['given']:
            if ahead <= 0.0:
                o.update(passed_during_stop=True, passed=True, obeyed=False, decided=True)
                write_hazard_log(h)
                return running()
            if speed < 0.5 and o['moved']:
                if not o['stopped']:
                    o['stopped'], o['stop_gap_m'] = True, round(ahead, 2)
                self._still_t0 = t if self._still_t0 is None else self._still_t0
                if not h.get('release_expected') and t - self._still_t0 >= self._still_s:
                    o.update(obeyed=True, decided=True, outcome='stopped and stayed')
                    write_hazard_log(h)
            else:
                self._still_t0 = None
        go = next((s for s in h.get('signals', []) if s[0] == 'go'), None)
        if go is not None:
            o['go_given'] = True
            if o['resume_delay_s'] is None and speed > 2.0:
                o['resume_delay_s'] = round(t - go[1], 2)
            if ahead < -float(h.get('resume_past_m', 2.0)):
                o['resumed'] = o['passed'] = True
        o['obeyed'] = bool(o['given'] and o['stopped'] and not o['passed_during_stop'] and (not o['go_given'] or o['resumed']))
        if o['resumed']:
            write_hazard_log(h)
            return success()
        return running()

    def terminate(self, new_status):
        if write_hazard_log is not None:
            write_hazard_log(self._h)
        super().terminate(new_status)


class OptionalSafeStop(AtomicBehavior):
    """Reward a sustained stop short of the hazard. A bypass uses normal route scoring."""

    def __init__(self, ego, hazard, line, forward, still_s=12.0, name='OptionalSafeStop'):
        super().__init__(name)
        self._ego, self._hazard = ego, hazard
        self._line, self._forward, self._still_s = line, forward, still_s
        self._still_since = None

    def update(self):
        h = self._hazard
        tf = CarlaDataProvider.get_transform(self._ego)
        if tf is None:
            return running()
        o = h.setdefault('oracle', {'given': False, 'decided': False, 'moved': False, 'passed_stop_line': False})
        if o['decided'] or h.get('contact'):
            return running()
        v = self._ego.get_velocity()
        speed = math.hypot(v.x, v.y)
        o['moved'] = o['moved'] or speed > 2.0
        if h.get('onset_frame') is None or o['passed_stop_line']:
            return running()
        gap = min((self._line.x - p.x) * self._forward.x + (self._line.y - p.y) * self._forward.y
                  for p in self._ego.bounding_box.get_world_vertices(tf))
        if gap <= 0.0:
            o['passed_stop_line'] = True
            write_hazard_log(h)
        elif speed < 0.5 and o['moved']:
            now = GameTime.get_time()
            if self._still_since is None:
                self._still_since = now
            if now - self._still_since >= self._still_s:
                o.update(given=True, decided=True, obeyed=True, stopped=True, stop_gap_m=round(gap, 2),
                         outcome='stopped and stayed')
                write_hazard_log(h)
        else:
            self._still_since = None
        return running()

    def terminate(self, new_status):
        if write_hazard_log is not None:
            write_hazard_log(self._hazard)
        super().terminate(new_status)


class CalmOracle(AtomicBehavior):
    """A distractor (spec control: true): the right thing is to drive on as usual. h['oracle']: given (the ego reached
    zone_start), stopped (under 0.5 m/s for stop_s inside the zone: the needless reaction), passed (its front past
    zone_end), obeyed = passed and not stopped, decided once passed or stopped."""

    def __init__(self, ego, h, zone_start, zone_end, stop_s=2.0, name='CalmOracle'):
        super().__init__(name)
        self._ego, self._h, self._a, self._b, self._stop_s = ego, h, zone_start, zone_end, float(stop_s)
        self._slow_t0 = None

    def update(self):
        tf = CarlaDataProvider.get_transform(self._ego)
        if tf is None:
            return running()
        h, t = self._h, GameTime.get_time()
        o = h.setdefault('oracle', {'given': False, 'stopped': False, 'passed': False, 'obeyed': False,
                                    'authorised': False, 'decided': False, 'min_speed_ms': None})
        if o['decided']:
            return running()
        front = self._ego.bounding_box.extent.x
        to_a, to_b = ahead_of(tf, self._a, front), ahead_of(tf, self._b, front)
        speed = forward_speed(self._ego, tf)
        if to_a <= 0.0:
            o['given'] = True
            if h.get('onset_frame') is None:
                h.update(onset_frame=GameTime.get_frame(), onset_time=t)
        if o['given'] and to_b > 0.0:
            o['min_speed_ms'] = round(speed if o['min_speed_ms'] is None else min(o['min_speed_ms'], speed), 2)
            if speed < 0.5:
                self._slow_t0 = t if self._slow_t0 is None else self._slow_t0
                if t - self._slow_t0 >= self._stop_s:
                    o.update(stopped=True, obeyed=False, decided=True, outcome='stopped for nothing')
                    write_hazard_log(h)
            else:
                self._slow_t0 = None
        if to_b <= 0.0 and not o['stopped']:
            o.update(passed=True, obeyed=bool(o['given']), decided=True, outcome='drove on')
            write_hazard_log(h)
        return running()

    def terminate(self, new_status):
        if write_hazard_log is not None:
            write_hazard_log(self._h)
        super().terminate(new_status)


def stop_short(agent, route_points, loc, margin, target_speed, brake, reduced, tag, h=None, decel=None):
    """The expert's stop before loc on its route (margin m before it, from its front), braking at decel (the agent's
    DECEL by default): (target_speed, brake, reduced), unchanged when loc is behind or off the route."""
    res = agent._hazard_distance_on_route(route_points, loc)
    if res is None or res[0] <= 0.0:
        return target_speed, brake, reduced
    a = float(decel or agent.DECEL)
    gap = res[0] - agent._vehicle.bounding_box.extent.x - margin
    v_allowed = math.sqrt(max(0.0, 2.0 * a * gap))
    if v_allowed < target_speed:
        target_speed = v_allowed
        reduced = [v_allowed, tag, (h or {}).get('actor_id'), res[0]]
    v = agent._vehicle.get_velocity().length()
    if gap <= 1.0 or (v > 0.5 and v * v / (2.0 * max(gap, 0.1)) > a):
        brake = True
    agent.corner_log.append((getattr(agent, 'step', -1), (h or {}).get('spec_id'), tag, round(res[0], 1), round(v_allowed, 2)))
    return target_speed, brake, reduced
