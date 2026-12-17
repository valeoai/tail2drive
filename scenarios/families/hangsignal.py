"""A traffic signal hanging by its cables after a storm (pack CBHangSignal: assets/sources/make_hangsignal.py, no
collision). On a town street just before a junction without lights of its own, two strain poles on the verges carry a
span wire across the road with the junction's signal heads, dark (the power is out). The head over the ego's lane has been torn from its hanger and hangs by its power cable at windscreen height
(its backplate's lower edge about 1 m above the road), swaying a little in the wind; a broken branch lies on the verge
by the pole and the head's broken pieces, twigs and leaves lie on the road under it. There from the first frame.

Contact with the hanging head is the fault (a hit), nothing else: stopping short and waiting is right, and so is
passing it in a free lane. The expert stops 8 m short and stays (decided after 12 s still, as a downed power line).
No background traffic (spec traffic.alone).

    type: hang_signal
    lateral_m: 0.2      where the head hangs, m right of the ego lane's centre
place.along_m: where the span crosses the route, m after the trigger point.

The head is a pendulum about its torn clamp on the wire (the prop's origin): a sway along the road and a smaller one
across it at the cable's own period, their amplitude rising and falling with the gusts, and a slow twist; placed every
tick from the route's start. A car that hits it kicks it forward on its cable (then a damped pendulum).
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, carriageway, clear_parked, ground_z, no_physics, offset,
                              running, stop_short, ahead_of, forward_speed)
from families._events import BoxProxy

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

POLE, HEAD, LOOSE, DEBRIS, BRANCH = ('static.prop.spanpole', 'static.prop.signalhead', 'static.prop.signalheadloose',
                                     'static.prop.signaldebris', 'static.prop.brokenbranch')
WIRE_Z, SAG = 7.0, 0.45            # the span's clamp above a pole's base; its sag at mid span (make_hangsignal.py)
SPANS = range(9, 19)               # span wire props, m
VERGE = 0.9                        # a pole's centre beyond the carriageway's edge
HEAD_DROP = 5.37                   # the loose head's backplate's lower edge under its clamp (cable 4.1 m)
HEAD_LOW = 0.95                    # wanted: that edge above the road (a windscreen)
# the loose head's true box in its own frame (the head and backplate, turned 24 deg on its cable)
LOOSE_BOX = ((0.45, 0.52, 0.8), (0.0, 0.0, -4.63))
L_PEND = 4.75                      # the pendulum: clamp to the head's centre of mass
G = 9.81


def lanes(wp):
    """[(lateral offset of the lane's centre from wp's, same direction)] over the carriageway."""
    out = [(0.0, True)]
    y, x = 0.0, wp
    for _ in range(8):   # right: the ego's way
        n = x.get_right_lane()
        if n is None or n.lane_type != carla.LaneType.Driving or n.lane_id * wp.lane_id < 0:
            break
        y += 0.5 * (x.lane_width + n.lane_width)
        out.append((y, True))
        x = n
    y, x, same = 0.0, wp, True
    for _ in range(8):   # left: the ego's way, then the other
        n = x.get_left_lane() if same else x.get_right_lane()
        if n is None or n.lane_type != carla.LaneType.Driving:
            break
        if same and n.lane_id * wp.lane_id < 0:
            same = False
        elif not same and n.lane_id * wp.lane_id > 0:
            break
        y -= 0.5 * (x.lane_width + n.lane_width)
        out.append((y, same))
        x = n
    return out


def wire_dz(y_from_right_clamp, L):
    u = min(1.0, max(0.0, -y_from_right_clamp / L))
    return -SAG * 4.0 * u * (1.0 - u)


class Pendulum(object):
    """The loose head's swing: (along, across, twist) in degrees at t. Analytic (gusts modulating a sway at the cable's
    period) until a kick, then integrated (the along swing as a damped pendulum from where it was)."""

    def __init__(self, seed=0.0):
        self._w = math.sqrt(G / L_PEND)
        self._ph = seed
        self._sim = None     # (t, phi rad, phi' rad/s) once kicked
        self._t0 = None      # the first tick: the sway grows from rest over RAMP_S (spawned hanging still)

    RAMP_S = 3.0

    def free(self, t):
        w, ph = self._w, self._ph
        if self._t0 is None:
            self._t0 = t
        u = min(1.0, max(0.0, (t - self._t0) / self.RAMP_S))
        gust = (0.75 + 0.25 * math.sin(2 * math.pi * t / 17.0 + ph) + 0.12 * math.sin(2 * math.pi * t / 6.3 + 2 * ph)) \
            * u * u * (3.0 - 2.0 * u)
        along = 3.0 * gust * math.sin(w * t + ph)
        across = 1.4 * gust * math.sin(1.03 * w * t + 1.7 + ph)
        twist = (6.0 * math.sin(2 * math.pi * t / 7.3 + ph) + 2.0 * math.sin(2 * math.pi * t / 3.1 + 0.4)) * u * u * (3.0 - 2.0 * u)
        return along, across, twist

    def kick(self, t, dphi):
        """A blow along the road (rad/s, positive: away from the ego's side it came from)."""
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
        while t0 + 1e-6 < t:   # semi-implicit Euler, 0.01 s steps
            dt = min(0.01, t - t0)
            v += (-(G / L_PEND) * math.sin(p) - 0.35 * v) * dt
            p += v * dt
            t0 += dt
        self._sim = [t0, p, v]
        return math.degrees(p), across, twist


class Sway(AtomicBehavior):
    """Places the loose head every tick (one instance before the trigger, one after: both read the same pendulum, so
    the swing goes on unbroken). After the trigger it also kicks the head when the ego's box reaches it."""

    def __init__(self, actor, pivot, yaw, pend, h=None, ego=None, name='HangSway'):
        super().__init__(name)
        self._a, self._pivot, self._yaw, self._p, self._h, self._ego = actor, pivot, yaw, pend, h, ego

    def update(self):
        t = GameTime.get_time()
        along, across, twist = self._p.at(t)
        # along: the head swinging forward along the road (a nose-up pitch carries what hangs under the pivot to +x)
        self._a.set_transform(carla.Transform(self._pivot, carla.Rotation(pitch=along, yaw=self._yaw + twist, roll=across)))
        h = self._h
        if h is not None and h.get('contact') and not h.get('kicked'):
            v = self._ego.get_velocity()
            f = h['fwd']
            vf = v.x * f.x + v.y * f.y
            self._p.kick(t, 0.6 * vf / L_PEND)
            h['kicked'] = round(vf, 2)
        return running()


class Onset(AtomicBehavior):
    """There from the start: the onset at the first tick (gate 1's 'built')."""

    def __init__(self, h, name='HangOnset'):
        super().__init__(name)
        self._h = h

    def update(self):
        if self._h.get('onset_frame') is None:
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time())
        return running()


class Stayed(AtomicBehavior):
    """Contact is the verdict; this only decides a run whose ego stopped before the head and stood STILL_S (obeyed,
    'stopped and stayed'), so the run ends there instead of waiting for the route's timeout."""

    STILL_S = 12.0

    def __init__(self, ego, h, name='HangStayed'):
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


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    left, right = carriageway(wp)
    road_z = wp.transform.location.z
    yaw = tf.rotation.yaw
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, road_z), tf.rotation)
    aid = a.get('id', 'signal')
    # the span: from the right pole's clamp across to the left one, its length a prop's (the left pole where it ends)
    yr = right + VERGE
    L = min(SPANS, key=lambda n: abs(n - (yr - (left - VERGE))))
    yl = yr - L
    pr, pl = offset(frame, 0.0, yr), offset(frame, 0.0, yl)
    gr = ground_z(scn._world, carla.Location(pr.x, pr.y, road_z + 1.0), road_z, probe=4.0)
    gl = ground_z(scn._world, carla.Location(pl.x, pl.y, road_z + 1.0), road_z, probe=4.0)
    yh = float(m.get('lateral_m', 0.2))
    # the poles set so that the loose head's lower edge hangs HEAD_LOW over the road (sunk a little, never floating)
    base = min(gr, gl, road_z + HEAD_LOW + HEAD_DROP - wire_dz(yh - yr, L) - WIRE_Z)
    clamp_z = base + WIRE_Z
    clear_parked(scn, [(offset(frame, d, y), 3.0) for y in (yr, yl) for d in (-3.0, 0.0, 3.0)]
                 + [(offset(frame, d, yy), 3.0) for d in (-3.0, 3.0) for yy in (left, right)])
    parts = []
    for nm, p in (('_pole_r', pr), ('_pole_l', pl)):
        x = scn._spawn({'asset': POLE, 'id': aid + nm, 'hazard': False},
                       carla.Transform(carla.Location(p.x, p.y, base), carla.Rotation(yaw=yaw)))
        parts.append((aid + nm, x))
    span = scn._spawn({'asset': 'static.prop.spanwire%d' % L, 'id': aid + '_span', 'hazard': False},
                      carla.Transform(carla.Location(pr.x, pr.y, clamp_z), carla.Rotation(yaw=yaw)))
    parts.append((aid + '_span', span))
    # the other heads, hung where they belong: one per lane facing its traffic (the ego's way: the lanes beside its
    # own; on a two-lane road a second ego-facing head over the centre line, back to back with the oncoming one)
    ls = lanes(wp)
    spots = [(y, True) for y, same in ls if same and abs(y) > 0.1]
    spots += [(y, False) for y, same in ls if not same]
    if not any(s for _, s in spots):
        ego_left = -0.5 * wp.lane_width
        spots.append((ego_left - 0.35, True))
    for k, (y, same) in enumerate(spots):
        hz = clamp_z + wire_dz(y - yr, L)
        p = offset(frame, 0.0, y)
        x = scn._spawn({'asset': HEAD, 'id': '%s_head%d' % (aid, k), 'hazard': False},
                       carla.Transform(carla.Location(p.x, p.y, hz), carla.Rotation(yaw=yaw if same else yaw + 180.0)))
        parts.append(('%s_head%d' % (aid, k), x))
    # the loose head: its clamp on the wire over the ego's lane
    pz = clamp_z + wire_dz(yh - yr, L)
    pp = offset(frame, 0.0, yh)
    pivot = carla.Location(pp.x, pp.y, pz)
    pend = Pendulum(seed=float(m.get('phase', 0.6)))
    head = scn._spawn(dict(a, asset=LOOSE), carla.Transform(pivot, carla.Rotation(yaw=yaw)))   # still: the sway ramps up
    # the head's pieces, twigs and leaves under it; a broken branch on the verge beside the right pole
    dp = offset(frame, 0.4, yh + 0.5)
    dz = ground_z(scn._world, carla.Location(dp.x, dp.y, road_z + 1.0), road_z, probe=3.0)
    deb = scn._spawn({'asset': DEBRIS, 'id': aid + '_debris', 'hazard': False},
                     carla.Transform(carla.Location(dp.x, dp.y, dz + 0.005), carla.Rotation(yaw=yaw + 17.0)))
    parts.append((aid + '_debris', deb))
    bp_ = offset(frame, -3.2, yr + 0.4)   # its torn end on the verge, its leafy end reaching back onto the road's edge
    bz = ground_z(scn._world, carla.Location(bp_.x, bp_.y, road_z + 1.5), road_z, probe=4.0)
    try:
        br = scn._spawn({'asset': BRANCH, 'id': aid + '_branch', 'hazard': False},
                        carla.Transform(carla.Location(bp_.x, bp_.y, bz - 0.02), carla.Rotation(yaw=yaw + 162.0)))
        parts.append((aid + '_branch', br))
    except ValueError:
        pass
    no_physics(head, *[x for _, x in parts])
    scn._carriers += parts
    proxy = BoxProxy(head, *LOOSE_BOX)
    stop_at = offset(frame, -0.7, yh)
    fwd = frame.get_forward_vector()
    h = scn._hazard(dict(a, asset=LOOSE), proxy, stop_at, pivot, fwd, stop_at, 'hang_signal', state='resting')
    h.update(stop_at=stop_at, source_info={'span_m': L, 'lanes': len(ls), 'carriageway_m': round(right - left, 1),
                                           'head_low_m': round(pz - HEAD_DROP - road_z, 2),
                                           'poles_sunk_m': round(min(gr, gl) - base, 2)})
    ego = scn.ego_vehicles[0]
    scn._pre_trigger.append(Sway(head, pivot, yaw, pend, name='HangSwayEarly'))
    scn._extra += [Sway(head, pivot, yaw, pend, h, ego), Onset(h), Stayed(ego, h)]
    return proxy, h, None, stop_at


def expert(agent, h, route_points, target_speed, brake, reduced):
    """Stop 8 m short of the hanging head, comfortably, and stay."""
    return stop_short(agent, route_points, h['stop_at'], 8.0, target_speed, brake, reduced, 'hanging signal', h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


JUNCTION_M = 45.0   # the junction the span's signals serve starts within this past the span


def junction_ahead(path, x_span, trig0):
    """m from the span to the first junction waypoint past the path's end (compile's routes stop short of junctions:
    the spec's route ends 20 m past the span), or None within JUNCTION_M."""
    cur, d = path[-1], (len(path) - 1) * 2.0 - (trig0 + x_span)
    while d < JUNCTION_M:
        nxt = cur.next(2.0)
        if not nxt:
            return None
        cur, d = nxt[0], d + 2.0
        if cur.is_junction:
            return d
    return None


def suitable(world, path, a, trig0, reject):
    """A town street before a junction: straight (8 deg) and junction-free from 70 m before the span to the route's
    end (20 m past it), a junction starting within JUNCTION_M of the span (the span's dark heads are its signals);
    pavements on both sides (a street, not a road through woods: hangsignal-0001's first place); the carriageway at
    most 16 m wide (the longest span is 18 m); no other road under either pole."""
    x0 = float((a.get('place') or {}).get('along_m', 100.0))
    i0, ic = int((trig0 + x0 - 70.0) / 2.0), int((trig0 + x0) / 2.0)
    if i0 < 0 or ic + 4 >= len(path):
        reject['hang signal: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 8.0:
            reject['hang signal: junction or bend'] += 1
            return False
    if junction_ahead(path, x0, trig0) is None:
        reject['hang signal: no junction just past the span'] += 1
        return False
    c = path[ic]
    left, right = carriageway(c)
    if right - left > 16.0 - 2 * VERGE + 0.4:
        reject['hang signal: carriageway over 16 m'] += 1
        return False
    cmap = world.get_map()
    for dx in (-30.0, -15.0, 0.0):
        for y in (right + 1.5, left - 1.5):
            if cmap.get_waypoint(offset(c.transform, dx, y), project_to_road=False, lane_type=carla.LaneType.Sidewalk) is None:
                reject['hang signal: no pavement both sides'] += 1
                return False
    for y in (right + VERGE, left - VERGE):
        w = cmap.get_waypoint(offset(c.transform, 0.0, y), project_to_road=False, lane_type=carla.LaneType.Driving)
        if w is not None and w.road_id != c.road_id:
            reject['hang signal: another road under a pole'] += 1
            return False
    return True


def verify(world, path, a, trig0, reject):
    """The junction has no traffic lights of its own (the span's heads are its signals): none within 45 m past the
    span."""
    c = path[-1].transform.location
    for tl in world.get_actors().filter('traffic.traffic_light'):
        if tl.get_location().distance(c) < 45.0:
            reject['hang signal: the junction has lights'] += 1
            return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 100.0))) / 2.0)


BUILDERS = {'hang_signal': build}
EXPERT = {'hang_signal': expert}
SUITABLE = {'hang_signal': suitable}
SPOT = {'hang_signal': spot}
VERIFY = {'hang_signal': verify}
ORACLE_TYPES = {'hang_signal'}   # contact is the verdict; Stayed only ends a run stopped short
BLOCKING = {'hang_signal'}
ONSET_WORDS = {'hang_signal': ('', 'signal head hanging')}
