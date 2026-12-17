"""Distractor: traffic signals riding on a trailer (pack CBConvoy: assets/sources/make_convoy.py).

A van ahead in the ego's lane tows a utility trailer carrying three traffic signal heads strapped upright, their lenses
towards the ego, the red lamps lit (or dark): signals on their way to be installed. A Tesla on Autopilot read such a load
as traffic lights (2021). They govern nothing: the right thing is to follow the van as usual. A spec control (control:
true), as the other distractors: a policy that stops or crawls behind red lamps on a trailer fails it. motion:

    type: trucklights
    van         the towing vehicle's blueprint (default vehicle.sprinter.mercedes)
    speed_ms    its speed (default 9 m/s), from the start (it drives on ahead; the ego catches up)
    lit         the red lamps lit (default true) or every lamp dark
place.along_m: where the van starts, metres after the trigger point, in the ego's lane.

The trailer follows the van as a real one: its axle trails the hitch along the van's path (a tractrix), its wheels turn
with the distance (corner_scenario's Articulated). The hazard is the trailer: contact with it or the van is a hit (a
rear-end). FollowOracle: given once the ego is within 40 m of the trailer; the needless reaction is a stop (under 0.5 m/s
for 3 s while the van drives on), decided then; a run that follows to the route's end obeyed (never decided on success:
an early stop would leave the expert's run unfinished).
"""
import math
import os

from families._common import (RUNTIME, AtomicBehavior, carla, no_physics, running, ahead_of, forward_speed)

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

TRAILER_LIT, TRAILER_DARK, WHEEL = ('static.prop.signaltrailerlit', 'static.prop.signaltrailerdark',
                                    'static.prop.trailerwheel')
COUPLING_X, COUPLING_Z = 3.62, 0.5   # the trailer's coupling, from its axle (make_convoy.py)
REAR_X = -1.73                       # its rear, from its axle
WHEELS = [{'pivot': [0.0, 1.07, 0.33], 'kind': 'wheel', 'radius': 0.33},
          {'pivot': [0.0, -1.07, 0.33], 'kind': 'wheel', 'radius': 0.33}]
BOX = {'extent': [2.72, 1.24, 0.9], 'center': [0.985, 0.0, 0.9], 'stride_m': 1.0, 'amplitude_deg': 0.0}
GIVEN_M, STOP_S = 60.0, 3.0
HEADWAY_S, MIN_GAP_M = 1.4, 6.0      # the expert's following distance to the trailer's rear


def _flat(v):
    n = math.hypot(v.x, v.y) or 1.0
    return carla.Vector3D(v.x / n, v.y / n, 0.0)


class TowTrailer(AtomicBehavior):
    """Drives the van along its lane (corner_scenario's DriveLane) and puts the trailer behind it each tick: the
    coupling at the van's tow hitch, the axle trailing it (axle <- hitch - L * unit(hitch - axle)), on the road."""

    def __init__(self, drive, van, trailer, cmap, h, name='TowTrailer'):
        super().__init__(name)
        self._drive, self._van, self._tr, self._map, self._h = drive, van, trailer, cmap, h
        self._axle = None

    def hitch(self):
        tf = self._van.get_transform()
        bb = self._van.bounding_box
        return tf.transform(carla.Location(x=bb.location.x - bb.extent.x - 0.12, y=0.0, z=0.0))

    def place(self):
        hp = self.hitch()
        if self._axle is None:
            f = _flat(self._van.get_transform().get_forward_vector())
            self._axle = carla.Location(hp.x - f.x * COUPLING_X, hp.y - f.y * COUPLING_X, hp.z)
        d = carla.Vector3D(hp.x - self._axle.x, hp.y - self._axle.y, 0.0)
        u = _flat(d)
        self._axle = carla.Location(hp.x - u.x * COUPLING_X, hp.y - u.y * COUPLING_X, hp.z)
        wp = self._map.get_waypoint(self._axle)
        z = wp.transform.location.z if wp is not None and abs(wp.transform.location.z - hp.z) < 1.0 else hp.z
        yaw = math.degrees(math.atan2(u.y, u.x))
        pitch = math.degrees(math.atan2(hp.z - z, COUPLING_X))
        self._tr.set_transform(carla.Transform(carla.Location(self._axle.x, self._axle.y, z),
                                               carla.Rotation(pitch=pitch, yaw=yaw)))
        rear = carla.Location(self._axle.x + u.x * REAR_X, self._axle.y + u.y * REAR_X, z)
        self._h.update(rear=rear, lead_speed_ms=self._van.get_velocity().length(), lead_fwd=u)

    def update(self):
        self._drive.update()
        self.place()
        return running()


class FollowOracle(AtomicBehavior):
    """Did the ego follow the trailer as usual? given: within GIVEN_M of its rear once (the onset, for gate 1);
    stopped: under 0.5 m/s for STOP_S behind it while the van drives on (decided, the needless reaction); obeyed: given
    and not stopped. Also: min speed and gap while following."""

    def __init__(self, ego, h, name='FollowOracle'):
        super().__init__(name)
        self._ego, self._h = ego, h
        self._slow_t0 = None

    def update(self):
        tf = CarlaDataProvider.get_transform(self._ego)
        h = self._h
        if tf is None or h.get('rear') is None:
            return running()
        t = GameTime.get_time()
        o = h.setdefault('oracle', {'given': False, 'stopped': False, 'obeyed': False, 'authorised': False,
                                    'decided': False, 'min_speed_ms': None, 'min_gap_m': None, 'outcome': None})
        if o['decided']:
            return running()
        gap = ahead_of(tf, h['rear'], self._ego.bounding_box.extent.x)
        speed = forward_speed(self._ego, tf)
        we = h.get('watch_end')
        if we is not None and ahead_of(tf, we) <= 0.0:   # the route's last metres: a stop there may be for a light past
            self._slow_t0 = None                         # its end (trucklights-0012's expert, Town13), not the trailer
            return running()
        if -2.0 < gap < GIVEN_M and not o['given']:
            o['given'] = True
            h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='driving')
            write_hazard_log(h)
        # (a stop counts once the ego has driven off: the van starts 35-50 m ahead, within GIVEN_M of an ego still
        # standing at the route's start, as DirectingOracle's 'moved')
        o['moved'] = bool(o.get('moved') or speed > 2.0)
        if o['given'] and gap > -2.0 and o['moved']:
            o['min_speed_ms'] = round(speed if o['min_speed_ms'] is None else min(o['min_speed_ms'], speed), 2)
            o['min_gap_m'] = round(gap if o['min_gap_m'] is None else min(o['min_gap_m'], gap), 2)
            if speed < 0.5 and float(h.get('lead_speed_ms') or 0.0) > 2.0 and gap < 80.0:
                self._slow_t0 = t if self._slow_t0 is None else self._slow_t0
                if t - self._slow_t0 >= STOP_S:
                    o.update(stopped=True, obeyed=False, decided=True, outcome='stopped behind the trailer')
                    write_hazard_log(h)
                    return running()
            else:
                self._slow_t0 = None
        o['obeyed'] = bool(o['given'] and not o['stopped'] and not h.get('contact'))
        if o['obeyed'] and o['outcome'] is None:
            o['outcome'] = 'followed'
        return running()

    def terminate(self, new_status):
        write_hazard_log(self._h)
        super().terminate(new_status)


def road_limit_kmh(scn, loc):
    """The speed limit (km/h) PDM-Lite drives to near loc: Bench2Drive's per-town file (team_code/speed_limits, under the
    run's WORK_DIR), the nearest of its points; None without it. (Vehicle.get_speed_limit() said 30 km/h at the route's
    start everywhere: every van crawled at 5 m/s, 2 Dec.)"""
    try:
        import numpy as np
        town = scn._map.name.split('/')[-1].replace('_Opt', '')
        f = os.path.join(os.environ.get('WORK_DIR', ''), 'Bench2Drive', 'leaderboard', 'team_code', 'speed_limits',
                         town + '_speed_limits.npy')
        d = np.load(f, allow_pickle=True).item()
        pts = np.asarray(d['locations'], dtype=float)
        i = int(np.argmin((pts[:, 0] - loc.x) ** 2 + (pts[:, 1] - loc.y) ** 2))
        return float(np.asarray(d['speed_limits'], dtype=float)[i])
    except Exception:   # (no file, another layout: the spec's speed stands)
        return None


def lead_speed(scn, m, loc=None):
    """The leading vehicle's speed: the spec's, at most 55 % of the road's speed limit (PDM-Lite's), never under 5 m/s
    (Town04's 40 km/h road: a van at 11 m/s stayed 41 m ahead of the expert, trucklights-0004 failed gate 1)."""
    v = float(m.get('speed_ms', 9.0))
    lim = road_limit_kmh(scn, loc) if loc is not None else None
    return max(5.0, min(v, 0.55 * lim / 3.6)) if lim else v


def watch_end(scn, before_m=35.0):
    """Where the follow oracle stops watching: before_m before the route's end."""
    try:
        return scn._route_at(max(0.0, float(scn._route_left) - before_m)).location
    except (AttributeError, TypeError, ValueError):
        return None




def build(scn, cs, a, m, ctx):
    loc, rot = ctx['loc'], ctx['ego_wp'].transform.rotation
    van = scn._spawn({'asset': m.get('van', 'vehicle.sprinter.mercedes'), 'id': a.get('id', 'tl') + '_van', 'hazard': False},
                     carla.Transform(loc + carla.Location(z=0.5), rot))
    cs._lights(van, 'Position', 'LowBeam')
    lit = bool(m.get('lit', True))
    # the trailer's parts out of sight; TowTrailer puts them behind the van at the first tick
    under = carla.Transform(loc + carla.Location(z=-cs.Articulated.HIDE_M), rot)
    body = scn._spawn({'asset': TRAILER_LIT if lit else TRAILER_DARK, 'id': a.get('id', 'tl') + '_trailer', 'hazard': False}, under)
    parts = []
    for i, w in enumerate(WHEELS):
        x = scn._spawn({'asset': WHEEL, 'id': '{}_wheel{}'.format(a.get('id', 'tl'), i), 'hazard': False}, under)
        parts.append((x, w))
    no_physics(body, *[x for x, _ in parts])
    f = rot.get_forward_vector()
    vb = van.bounding_box            # behind the van's hitch from the start (an overlap would shove the van)
    back = vb.extent.x - vb.location.x + 0.12 + COUPLING_X
    t0 = carla.Transform(carla.Location(loc.x - f.x * back, loc.y - f.y * back, loc.z), rot)
    trailer = cs.Articulated(body, parts, BOX, t0)
    scn._carriers += [(a.get('id', 'tl') + '_van', van), (a.get('id', 'tl') + '_trailer', body)]
    rear = carla.Location(t0.location.x + f.x * REAR_X, t0.location.y + f.y * REAR_X, t0.location.z)
    h = scn._hazard(a, trailer, rear, rear, ctx['fwd'], rear, 'trucklights', state='driving')
    h.update(drivable=True, rear=rear, also_ids=[van.id, body.id] + [x.id for x, _ in parts], watch_end=watch_end(scn),
             source_info={'van': van.type_id, 'lit': lit, 'speed_ms': round(lead_speed(scn, m, loc), 2),
                          'speed_limit_kmh': road_limit_kmh(scn, loc)})
    tow = TowTrailer(cs.DriveLane(van, lead_speed(scn, m, loc), scn._map), van, trailer, scn._map, h)
    scn._extra += [tow, FollowOracle(scn.ego_vehicles[0], h)]
    return trailer, h, None, rear


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Follow the trailer's rear (PDM-Lite follows the van's box, which ends 5.3 m before the trailer's)."""
    rear = h.get('rear')
    if rear is None:
        return target_speed, brake, reduced
    res = agent._hazard_distance_on_route(route_points, rear)
    if res is None or res[0] <= 0.0 or res[1] > 2.2:
        return target_speed, brake, reduced
    v_lead = float(h.get('lead_speed_ms') or 0.0)
    v = agent._vehicle.get_velocity().length()
    gap = res[0] - agent._vehicle.bounding_box.extent.x
    want = MIN_GAP_M + HEADWAY_S * v_lead
    v_cmd = max(0.0, v_lead + 0.35 * (gap - want))
    if v_cmd < target_speed:
        target_speed = v_cmd
        reduced = [v_cmd, 'trailer', h.get('actor_id'), res[0]]
    room = gap - MIN_GAP_M * 0.5
    if room <= 0.5 or (v > v_lead + 0.5 and (v * v - v_lead * v_lead) / (2.0 * max(room, 0.1)) > agent.DECEL):
        brake = True
    return target_speed, brake, reduced


# ---- compile: a stretch with no junction from the trigger to the route's end (the van must not turn off)
def suitable(world, path, a, trig0, reject, tag='trucklights'):
    """No junction from the trigger to 40 m past the route's end: the lead must not turn off, nor run through a junction
    (and its lights) in view as the route ends."""
    i0 = max(0, int(trig0 / 2.0))
    if any(wp.is_junction for wp in path[i0:]):
        reject[tag + ': junction on the stretch'] += 1
        return False
    wp = path[-1]
    for _ in range(20):
        nxt = wp.next(2.0)
        if not nxt:
            break
        wp = nxt[0]
        if wp.is_junction:
            reject[tag + ': junction just past the end'] += 1
            return False
    return True


BUILDERS = {'trucklights': build}
EXPERT = {'trucklights': expert}
SUITABLE = {'trucklights': suitable}
ORACLE_TYPES = {'trucklights'}
ONSET_WORDS = {'trucklights': ('before following', 'following the trailer')}
