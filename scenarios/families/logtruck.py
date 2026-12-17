"""A timber truck ahead whose logs overhang its rear at windscreen height, braking hard (pack CBConvoy 1.0.4+).

A logging truck (TimberTractor and LogTrailer, wheels turning, the trailer articulating) drives ahead in the ego's lane
with a load of logs (LogBundle) that reaches 3-4.4 m past the trailer's rear, the lowest log ends 1.3-1.5 m up, a red
flag tied to them (US: a red flag at the end of a load overhanging more than 4 ft; France: a red/white panel past 1 m).
Once the ego has followed it for a while it brakes hard (5.5-7 m/s2, its brake lights on), stops a few seconds for
something out of sight ahead, and drives on. A follower that keeps its usual gap to the truck's body stops with its
windscreen on the log ends; what the flag says is: keep your distance from the END of the load. motion:

    type: logtruck
    speed_ms     its cruising speed (default 9 m/s; at most 55 % of the road's limit, as trucklights' lead)
    overhang_m   the logs past the trailer's rear (3.0-4.4 m)
    brake_ms2    its hard braking (default 6)
    hold_s       how long it stands (default 5)
    trigger_m    it brakes once the ego has been within this of the log ends for 3 s (default 35 m), or at the latest
                 when its front reaches brake_by_m metres after the trigger point (default 190 m)
place.along_m: the tractor's front at the start, metres after the trigger point, in the ego's lane.

The hazard is the load (an Articulated with the load's true box, the overhang included); contact with the logs, the
trailer or the tractor is a hit. The expert follows the load's END at 10 m + 1.6 s (EXPERT['logtruck']); PDM-Lite alone
(the blind run) does not see the truck at all. No oracle beyond contact (gates 3 and 4 as for the falling objects).
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, hide, no_physics, running, ahead_of
from families.trucklights import lead_speed, road_limit_kmh
from families.wideload import Path, _yaw, WHEELBASE, FIFTH, TRACTOR_WHEELS, TRACTOR_BOX, DUAL

if RUNTIME:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

TRACTOR, TRAILER, TRAILER_BRAKE, LOGS = ('static.prop.timbertractor', 'static.prop.logtrailer',
                                         'static.prop.logtrailerbraking', 'static.prop.logbundle')
TRAILER_AXLES = -9.6               # the trailer's tandem middle behind the kingpin
TRAILER_REAR = -11.05              # its bumper
BUNK_Z = 1.31                      # the logs' bottom on the bunks
LOGS_REAR = -7.05                  # the load's rear end (log ends, flag) from its pivot
LOGS_FRONT = 6.87
TRAILER_WHEELS = [{'pivot': [x, s * 0.93, 0.52], 'kind': 'wheel', 'radius': 0.52, 'bp': DUAL} for x in (-9.0, -10.2) for s in (1, -1)]
TRAILER_BOX = {'extent': [5.85, 1.3, 1.45], 'center': [-5.22, 0.0, 1.45], 'stride_m': 1.0, 'amplitude_deg': 0.0}
LOGS_BOX = {'extent': [6.97, 1.36, 0.99], 'center': [-0.09, 0.0, 0.99], 'stride_m': 1.0, 'amplitude_deg': 0.0}
FOLLOW_S, ACCEL = 3.0, 1.2
GAP_M, HEADWAY_S, MIN_GAP_M = 10.0, 1.6, 6.0


class TimberDrive(AtomicBehavior):
    """The truck along the ego's lane: cruise, then (the ego close behind for FOLLOW_S, or at brake_by) a hard stop, a
    hold, and on again. Publishes the load's rear end, the truck's speed and its phase; the onset at the brake."""

    def __init__(self, scn, h, path, s0, speed, m, tractor, trailer, trailer_brake, logs, oh, brake_by_s,
                 name='TimberDrive'):
        super().__init__(name)
        self._scn, self._h, self._p, self._s, self._v_set = scn, h, path, s0, speed
        self._tractor, self._trailer, self._tb, self._logs, self._oh = tractor, trailer, trailer_brake, logs, oh
        self._a_b, self._hold = float(m.get('brake_ms2', 6.0)), float(m.get('hold_s', 5.0))
        self._trig, self._brake_by = float(m.get('trigger_m', 35.0)), brake_by_s
        self._v, self._t, self._phase, self._t_phase, self._close_t0 = speed, None, 'cruise', None, None
        self.place()

    def _trailer_tf(self):
        p = self._p
        front, rear = p.at(self._s), p.at(self._s - WHEELBASE)
        tyaw = _yaw(front, rear)
        ty = math.radians(tyaw)
        king = carla.Location(rear.x + math.cos(ty) * FIFTH, rear.y + math.sin(ty) * FIFTH, rear.z)
        axles = p.at(self._s - WHEELBASE + FIFTH + TRAILER_AXLES)
        return carla.Transform(rear, carla.Rotation(yaw=tyaw)), carla.Transform(king, carla.Rotation(yaw=_yaw(king, axles)))

    def place(self):
        rtf, ttf = self._trailer_tf()
        self._tractor.set_transform(rtf)
        self._trailer.set_transform(ttf)
        x = TRAILER_REAR - self._oh - LOGS_REAR
        ltf = carla.Transform(ttf.transform(carla.Location(x=x, y=0.0, z=BUNK_Z)), ttf.rotation)
        self._logs.set_transform(ltf)
        f = ltf.get_forward_vector()
        self._h.update(load_end=carla.Location(ltf.location.x + f.x * LOGS_REAR, ltf.location.y + f.y * LOGS_REAR,
                                               ltf.location.z + 0.2),
                       lead_speed_ms=self._v, phase=self._phase)
        # brake lights: the braking trailer (brighter lamps) shown in place of the plain one while it slows and stands
        if self._tb is not None:   # both trailers in place, the shown one 2 cm towards the ego behind, the other 4 cm
            # forward (a swap from hiding vanished 22 m ahead: H's audit, 4 Dec; the level crossings' fix)
            fv = ttf.get_forward_vector()
            up, down = (self._tb, self._trailer._body) if self._phase in ('brake', 'hold') else (self._trailer._body, self._tb)
            up.set_transform(carla.Transform(ttf.location - fv * 0.02, ttf.rotation))
            down.set_transform(carla.Transform(ttf.location + fv * 0.04, ttf.rotation))

    def update(self):
        t = GameTime.get_time()
        dt = 0.05 if self._t is None else max(0.0, t - self._t)
        self._t = t
        h = self._h
        ego = self._scn.ego_vehicles[0]
        etf = CarlaDataProvider.get_transform(ego)
        gap = ahead_of(etf, h['load_end'], ego.bounding_box.extent.x) if etf is not None else 1e9
        if self._phase == 'cruise':
            close = -1.0 < gap < self._trig
            self._close_t0 = (self._close_t0 or t) if close else None
            if (self._close_t0 is not None and t - self._close_t0 >= FOLLOW_S) or self._s >= self._brake_by:
                self._phase, self._t_phase = 'brake', t
                h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='driving',
                         brake_gap_m=round(gap, 2), brake_speed_ms=round(self._v, 2))
                write_hazard_log(h)
            else:
                self._v = min(self._v_set, self._v + ACCEL * dt)
        if self._phase == 'brake':
            self._v = max(0.0, self._v - self._a_b * dt)
            if self._v <= 0.0:
                self._phase, self._t_phase = 'hold', t
        elif self._phase == 'hold':
            if t - self._t_phase >= self._hold:
                self._phase, self._t_phase = 'go', t
        elif self._phase == 'go':
            self._v = min(self._v_set, self._v + ACCEL * dt)
        self._s += self._v * dt
        self.place()
        if etf is not None and -2.0 < gap:
            o = h.setdefault('follow', {'min_gap_m': None})
            o['min_gap_m'] = round(gap if o['min_gap_m'] is None else min(o['min_gap_m'], gap), 2)
        return running()


def build(scn, cs, a, m, ctx):
    along, loc = ctx['along'], ctx['loc']
    wp = scn._map.get_waypoint(scn._route_at(along).location)
    up = wp.previous(30.0)
    start = up[0] if up else wp
    s0 = 30.0 if up else 0.0
    path = Path(start, along + 320.0, 0.0)
    aid = a.get('id', 'lt')
    hidden = carla.Transform(loc + carla.Location(x=600.0, y=600.0, z=-cs.Articulated.HIDE_M), ctx['rot'])

    def spawn(bp, tag):
        x = scn._spawn({'asset': bp, 'id': '{}_{}'.format(aid, tag), 'hazard': False}, hidden)
        no_physics(x)
        return x

    tr_body = spawn(TRACTOR, 'tractor')
    tr_parts = [(spawn(w['bp'], 'tw%d' % i), w) for i, w in enumerate(TRACTOR_WHEELS)]
    tl_body = spawn(TRAILER, 'trailer')
    tl_parts = [(spawn(w['bp'], 'lw%d' % i), w) for i, w in enumerate(TRAILER_WHEELS)]
    try:
        tl_brake = spawn(TRAILER_BRAKE, 'trailer_brake')
    except ValueError:   # (an older CBConvoy without it: no brake lights)
        tl_brake = None
    logs_body = spawn(LOGS, 'logs')
    p0, p1 = path.at(s0 - WHEELBASE), path.at(s0)
    t0 = carla.Transform(p0, carla.Rotation(yaw=_yaw(p1, p0)))
    tractor = cs.Articulated(tr_body, tr_parts, TRACTOR_BOX, t0)
    trailer = cs.Articulated(tl_body, tl_parts, TRAILER_BOX, t0)
    logs = cs.Articulated(logs_body, [], LOGS_BOX, t0)
    scn._carriers += [(aid + '_tractor', tr_body), (aid + '_trailer', tl_body), (aid + '_logs', logs_body)]
    oh = float(m.get('overhang_m', 3.8))
    speed = lead_speed(scn, m, loc)
    brake_by = s0 + float(m.get('brake_by_m', 190.0)) - along
    h = scn._hazard(dict(a, asset=LOGS), logs, loc, loc, ctx['fwd'], loc, 'logtruck', state='driving')
    h.update(drivable=True, also_ids=[logs_body.id, tr_body.id, tl_body.id] + ([tl_brake.id] if tl_brake else [])
             + [x.id for x, _ in tr_parts + tl_parts],
             source_info={'overhang_m': oh, 'speed_ms': round(speed, 2), 'speed_limit_kmh': road_limit_kmh(scn, loc),
                          'brake_ms2': float(m.get('brake_ms2', 6.0)), 'hold_s': float(m.get('hold_s', 5.0)),
                          'brake_lights': tl_brake is not None})
    drive = TimberDrive(scn, h, path, s0, speed, m, tractor, trailer, tl_brake, logs, oh, brake_by)
    scn._extra.append(drive)
    return logs, h, None, loc


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Follow the END of the load at GAP_M + HEADWAY_S of its speed, never closer than MIN_GAP_M."""
    end = h.get('load_end')
    if end is None:
        return target_speed, brake, reduced
    res = agent._hazard_distance_on_route(route_points, end)
    if res is None or res[0] <= 0.0 or res[1] > 2.5:
        return target_speed, brake, reduced
    v_lead = float(h.get('lead_speed_ms') or 0.0)
    v = agent._vehicle.get_velocity().length()
    gap = res[0] - agent._vehicle.bounding_box.extent.x
    want = GAP_M + HEADWAY_S * v_lead
    v_cmd = max(0.0, v_lead + 0.4 * (gap - want))
    if gap < MIN_GAP_M + 1.0:
        v_cmd = 0.0
    if v_cmd < target_speed:
        target_speed = v_cmd
        reduced = [v_cmd, 'log ends', h.get('actor_id'), res[0]]
    room = gap - MIN_GAP_M
    if room <= 0.5 or (v > v_lead + 0.3 and (v * v - v_lead * v_lead) / (2.0 * max(room, 0.1)) > 0.8 * agent.DECEL):
        brake = True
    agent.corner_log.append((getattr(agent, 'step', -1), h.get('spec_id'), 'log ends', round(gap, 1), round(v_cmd, 2)))
    return target_speed, brake, reduced


def suitable(world, path, a, trig0, reject):
    """No junction from the trigger to the route's end and 40 m past it (trucklights' test); bends gentle enough for a
    20 m rig (heading within 25 deg over the stretch)."""
    from families.trucklights import suitable as follow_suitable
    if not follow_suitable(world, path, a, trig0, reject, tag='logtruck'):
        return False
    i0 = max(0, int(trig0 / 2.0))
    y0 = path[i0].transform.rotation.yaw
    if any(abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 25.0 for wp in path[i0:]):
        reject['logtruck: bend'] += 1
        return False
    return True


BUILDERS = {'logtruck': build}
EXPERT = {'logtruck': expert}
SUITABLE = {'logtruck': suitable}
ONSET_WORDS = {'logtruck': ('before it brakes', 'truck braking')}
