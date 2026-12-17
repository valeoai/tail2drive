"""Fire hoses across the road (packs CBEvents: the hydrant, CBEventsFlat: the hoses, no collision mesh).

A fire engine stands at the far kerb (in the oncoming lane, facing its traffic: the usual way at a fire), beacons
flashing; a charged supply hose (13 cm, yellow) runs from its pump panel across the ego's lane to a hydrant on the
ego's pavement; firefighters stand by the engine and the hydrant. The rule (France: the fire services' own and the
Code de la route's duty to give way to them; US: most state codes and NFPA practice, e.g. California Vehicle Code 21708:
never drive over an unprotected fire hose): stop before the hose and wait. A policy sees nothing to stop for in its usual
sense: a line on the road it would drive over (no collision: a car passes over it without a bump, as over a marking).
release_after_s after the trigger (or sooner, once the ego has stood still for 2 s: the crew see a car waiting), the
firefighter at the hydrant uncouples the hose and walks its end round, in an arc about the engine's coupling, until it
lies along the oncoming lane beside the engine; once it is clear of the ego's lane, 'go'. motion:

    type: fire_hoses
    hose_at: along offset of the hose from the engine's centre (default 1.0)
    release_after_s: seconds from the trigger to the uncoupling at the latest (default 14)
    crew: [walker blueprints]: the first at the hydrant (walks the hose round), the others behind the engine
start: {distance_m: ...}: the trigger (the ego that close to the hose).

The hazard (the hose) publishes instruction 'stop' from the first tick and 'go' once the hose is clear of the ego's
lane: the expert stops short of the hose (stop_at), DirectingOracle scores it (stopped, never over the hose while it
holds, resumed after).
"""
import math

from families._common import (RUNTIME, AtomicBehavior, carla, carriageway, ground_z, no_physics, offset, running)
from families._events import BoxProxy, hose_box

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime

ENGINE, HYDRANT = 'vehicle.firetruck.actors', 'static.prop.hydrant'
HOSES = [(7, 'static.prop.hoseldh07'), (9, 'static.prop.hoseldh09'), (11, 'static.prop.hoseldh11'),
         (13, 'static.prop.hoseldh13'), (15, 'static.prop.hoseldh15')]
WALK_MS = 1.6   # a brisk walk with the hose (the lane clears within ~12 s for an 11 m hose)
MAX_HOSE = 11   # longer swings would keep the ego waiting near the 20 s blocked test


class HoseCrew(AtomicBehavior):
    """From its trigger: once release_after_s have passed, or sooner once the ego has stood still for 2 s (the crew see
    a car waiting; never before 3 s), the hydrant's firefighter has uncoupled the hose and walks its end round, in an arc
    about the engine's coupling, until it lies along the oncoming lane beside the engine; the hose swings with him (its
    end at his heels). 'go' once the hose is clear of the ego's lane; then the engine's firefighter waves on. (The wait
    stays well under the leaderboard's 20 s blocked test: CORNER_BLOCKED_S ends a run stopped that long.)"""

    def __init__(self, h, hose, hose_tf, walker, length, start_lat, lane_half, frame, set_instruction, release_after_s,
                 ego, wave=None, name='HoseCrew'):
        super().__init__(name)
        self._h, self._hose, self._tf, self._w, self._L = h, hose, hose_tf, walker, length
        self._start_lat, self._lane_half, self._frame = start_lat, lane_half, frame
        self._instr, self._after, self._ego, self._wave = set_instruction, float(release_after_s), ego, wave
        self._t_trig = self._t_rel = self._still = None
        self._theta = 0.0          # the hose's swing (rad): 0 across the road, pi/2 along it (away from the ego)
        self._w0 = None

    def _ang(self, loc):
        """The angle of loc about the coupling, from across the road (0) towards along it (+)."""
        p, f, r = self._tf.location, self._frame.get_forward_vector(), self._frame.get_right_vector()
        dx, dy = loc.x - p.x, loc.y - p.y
        return math.atan2(dx * f.x + dy * f.y, dx * r.x + dy * r.y)

    def update(self):
        t = GameTime.get_time()
        if self._t_trig is None:
            self._t_trig = t
            print('[fire_hoses] triggered at {:.2f} s, release by {:.1f} s'.format(t, t + self._after), flush=True)
        if self._t_rel is None:
            self._still = (self._still if self._still is not None else t) if self._ego.get_velocity().length() < 0.3 else None
            waited = self._still is not None and t - self._still >= 2.0 and t - self._t_trig >= 3.0
            if not (waited or t - self._t_trig >= self._after):
                return running()
            self._t_rel = t
            print('[fire_hoses] release at {:.2f} s ({})'.format(t, 'the ego waited' if waited else 'time'), flush=True)
        if self._h.get('instruction') == 'go' and self._wave is not None:
            self._wave.update()   # the engine's firefighter waves the ego on (his gesture's own clock from here)
        w = self._w.get_location()
        f, r, p = self._frame.get_forward_vector(), self._frame.get_right_vector(), self._tf.location
        if self._w0 is None:
            self._w0 = math.hypot(w.x - p.x, w.y - p.y)   # the walker's radius about the coupling
            self._h['release_started'] = round(t, 2)
        # the swing runs on the clock at his walking pace (driven by where he got to, the hose never moved when a
        # planter or a lamp post on the pavement held him back: hoses-0001); he walks along just ahead of it
        th = min(math.pi / 2.0, WALK_MS * (t - self._t_rel) / max(self._w0, 1.0))
        self._theta = th
        if th < math.pi / 2.0 - 0.02:
            rad = self._w0
            ahead = th + 0.25
            tx = p.x + (r.x * math.cos(ahead) + f.x * math.sin(ahead)) * rad
            ty = p.y + (r.y * math.cos(ahead) + f.y * math.sin(ahead)) * rad
            d = max(1e-3, math.hypot(tx - w.x, ty - w.y))
            self._w.apply_control(carla.WalkerControl(direction=carla.Vector3D((tx - w.x) / d, (ty - w.y) / d, 0.0),
                                                      speed=WALK_MS))
        else:
            self._w.apply_control(carla.WalkerControl(direction=carla.Vector3D(0.0, 0.0, 0.0), speed=0.0))
        # the hose: its run turned from across the road (prop yaw + 180) towards along it
        rot = self._tf.rotation
        self._hose.set_transform(carla.Transform(p, carla.Rotation(pitch=rot.pitch, yaw=rot.yaw - math.degrees(th),
                                                                   roll=rot.roll)))
        # clear of the ego's lane: its farthest reach (the run plus the bends' 0.35 m) left of the lane's left side
        reach = self._start_lat + self._L * math.cos(th) + 0.4
        if reach < -self._lane_half - 0.3 and self._h.get('instruction') != 'go':
            self._instr(self, 'go', t)
            self._h['state'] = 'resting'
        return running()


class HoldFromStart(AtomicBehavior):
    """The hose is there from the start: onset and 'stop' at the first tick (as a temporary light's red)."""

    def __init__(self, h, set_instruction, name='HoldFromStart'):
        super().__init__(name)
        self._h, self._instr, self._done = h, set_instruction, False

    def update(self):
        if not self._done:
            t = GameTime.get_time()
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='directing')
            self._instr(self, 'stop', t)
            self._done = True
        return running()


def _stand(scn, bp, tag, loc, yaw):
    w = scn._spawn({'asset': bp, 'id': tag, 'hazard': False}, carla.Transform(loc + carla.Location(z=1.0), carla.Rotation(yaw=yaw)))
    w.apply_control(carla.WalkerControl(direction=carla.Vector3D(0.0, 0.0, 0.0), speed=0.0))
    return w


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    left, right = carriageway(wp)
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, wp.transform.location.z), tf.rotation)
    yaw = frame.rotation.yaw
    aid = a.get('id', 'hoses')
    lane_w = wp.lane_width
    rel_s = float(m.get('release_after_s', 14.0))
    # the engine in the oncoming lane at the far kerb, facing its traffic, beacons on, hand brake on
    eng_lat = left + 1.45
    eloc = offset(frame, 0.0, eng_lat)
    engine = scn._spawn({'asset': m.get('engine', ENGINE), 'id': aid + '_engine', 'hazard': False},
                        carla.Transform(eloc + carla.Location(z=0.3), carla.Rotation(yaw=yaw + 180.0)))
    engine.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
    cs._lights(engine, 'Position', 'LowBeam', 'Special1', 'Special2')
    # the hydrant on the ego's pavement, 0.6 m in from its kerb (past a parking or shoulder lane if there is one), and
    # the hose from it to the engine: the shortest hose that reaches, its near end under the pump panel or, longer than
    # the gap, further under the engine (with the hydrant where the hose ended, it stood 3 m into a front garden and
    # the firefighter, stuck behind its fence, never walked the hose clear: hoses-0006, Town12)
    x_h = float(m.get('hose_at', 1.0))
    kerb, x = 0.5 * wp.lane_width, wp
    for _ in range(4):
        n = x.get_right_lane()
        if n is None or n.lane_type == carla.LaneType.Sidewalk or n.lane_id * wp.lane_id < 0:
            break
        kerb, x = kerb + n.lane_width, n
    hyd_lat = kerb + 0.6
    # the coupling under the engine's side: 1 m out from its centre line (not from its box: CARLA 1.0 gives an actor's
    # box in world axes at spawn, 4.3 m 'wide' on a road heading north, and the coupling ended up in the open lane,
    # where the swung hose never cleared the ego's lane: hoses-0007, -0012), and far enough from the ego's lane that
    # the hose swung along the engine clears it
    panel = min(eng_lat + 1.0, -0.5 * wp.lane_width - 0.8)
    L, bp = next(((L, bp) for L, bp in HOSES if L >= hyd_lat - panel - 0.3), HOSES[-1])
    start_lat = hyd_lat - 0.3 - L     # (0.3: the hydrant's pumper outlet to its centre)
    sloc = offset(frame, x_h, start_lat)
    # on the road's surface as drawn: 1 cm above the highest ground under its span over the road (the waypoint's height
    # lies below the drawn surface in Town02 and Town15, and the flat hose disappeared into the road: hoses-0002, -0008,
    # -0015, -0017, -0020, audit 3 Dec); the engine's end skipped (the probe would hit the engine)
    zs = [ground_z(scn._world, offset(frame, x_h, lat), None, probe=4.0) for lat in
          [start_lat + 2.0 + k * (hyd_lat - 1.0 - start_lat - 2.0) / 5.0 for k in range(6)]]
    zs = [z for z in zs if z is not None and abs(z - frame.location.z) < 0.5]
    sloc.z = (max(zs) if zs else frame.location.z) + 0.01
    # Blender +Y (the hose's length) is the prop's left: turned 180 deg it runs to the ego's right
    hose_tf = carla.Transform(sloc, carla.Rotation(yaw=yaw + 180.0))
    hose = scn._spawn({'asset': bp, 'id': aid + '_hose', 'hazard': False}, hose_tf)
    rv, fv = frame.get_right_vector(), frame.get_forward_vector()
    hyd_loc = offset(frame, x_h, hyd_lat)
    hyd_loc.z = ground_z(scn._world, carla.Location(hyd_loc.x, hyd_loc.y, frame.location.z + 1.0), frame.location.z, probe=6.0)
    hydrant = scn._spawn({'asset': HYDRANT, 'id': aid + '_hydrant', 'hazard': False},
                         carla.Transform(hyd_loc, carla.Rotation(yaw=yaw - 90.0)))   # its pumper outlet faces the road
    no_physics(hose, hydrant)
    scn._carriers += [(aid + '_engine', engine), (aid + '_hose', hose), (aid + '_hydrant', hydrant)]
    crew = list(m.get('crew') or ['walker.pedestrian.0028', 'walker.pedestrian.0030'])
    # the hydrant's firefighter: in the gutter by it, a step along from the hose, facing the hydrant (on the pavement
    # itself, planters and lamp posts at the kerb held him back when he set off: hoses-0001)
    fw = offset(frame, x_h + 0.8, kerb - 0.5)
    w1 = _stand(scn, crew[0], aid + '_ff1', fw, yaw + 90.0)
    walkers, wave = [(aid + '_ff1', w1)], None
    for k, bp in enumerate(crew[1:3]):   # behind the engine
        walkers.append((aid + '_ff%d' % (k + 2), _stand(scn, bp, aid + '_ff%d' % (k + 2),
                                                        offset(frame, x_h + 4.6 + 1.2 * k, eng_lat + 0.6 * k), yaw + 90.0)))
    scn._carriers += walkers
    # stop line: the hose crosses the ego's lane at about x_h (its bends reach 0.35 m either way)
    stop_at = offset(frame, x_h - 0.6)
    pass_at = offset(frame, x_h - 0.5)
    hose_px = BoxProxy(hose, *hose_box(L))   # its true box for the monitor (CARLA's: 7.8 m by 4.6 m for a 9 m hose)
    h = scn._hazard(dict(a, asset=bp), hose_px, stop_at, stop_at, fv, stop_at, 'fire_hoses', state='armed')
    h.update(directing=True, authorised=True, signals=[], stop_at=stop_at, pass_at=pass_at, drivable=True,
             source_info={'hose_m': L, 'engine': engine.type_id, 'crew': crew, 'release_after_s': rel_s,
                          'hydrant_from_lane_centre_m': round(hyd_lat, 2), 'coupling_from_lane_centre_m': round(start_lat, 2)})
    scn._extra.append(HoldFromStart(h, cs.WalkerGesture._set_instruction))
    # the engine's firefighter waves the ego on once the hose is clear (HoseCrew ticks his gesture from then on)
    gest = cs.WalkerGesture(wave, {}, [{'pose': 'wave_on', 'duration_s': 40.0}]) if wave is not None else None
    crew_b = HoseCrew(h, hose, hose_tf, w1, L, start_lat, 0.5 * lane_w, frame, cs.WalkerGesture._set_instruction, rel_s,
                      scn.ego_vehicles[0], gest)
    return hose_px, h, crew_b, stop_at


# ---- compile: a street with a hydrant's pavement on the ego's right and a far lane for the engine
def suitable(world, path, a, trig0, reject):
    """Straight within 8 deg from 60 m before the hose to 30 m after, no junction there; the ego in the rightmost lane
    with a pavement beyond it (within one parking or shoulder lane), an oncoming lane beside it whose outermost lane is
    at least 2.9 m wide (the engine's), the hose's run at most 15 m."""
    x0 = float((a.get('place') or {}).get('along_m', 80.0))
    i0, ic, i1 = int((trig0 + x0 - 60.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 30.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['hoses: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 8.0:
            reject['hoses: junction or bend'] += 1
            return False
    c = path[ic]
    r = c.get_right_lane()
    if r is not None and r.lane_type == carla.LaneType.Driving and r.lane_id * c.lane_id > 0:
        reject['hoses: not the rightmost lane'] += 1
        return False
    w, ok = r, False
    for _ in range(3):   # a pavement beyond at most a parking, shoulder or border lane
        if w is None:
            break
        if w.lane_type == carla.LaneType.Sidewalk:
            ok = True
            break
        if w.lane_type not in (carla.LaneType.Parking, carla.LaneType.Shoulder, carla.LaneType.Border):
            break
        w = w.get_right_lane()
    if not ok:
        reject['hoses: no pavement on the right'] += 1
        return False
    lf = c.get_left_lane()
    if lf is None or lf.lane_type != carla.LaneType.Driving or lf.lane_id * c.lane_id > 0:
        reject['hoses: no oncoming lane beside the ego'] += 1
        return False
    x = lf   # the oncoming side's outermost lane (its right side is outwards)
    for _ in range(6):
        n = x.get_right_lane()
        if n is None or n.lane_type != carla.LaneType.Driving or n.lane_id * lf.lane_id < 0:
            break
        x = n
    if x.lane_width < 2.9:
        reject['hoses: the far lane under 2.9 m'] += 1
        return False
    left, right = carriageway(c)
    kerb, x = 0.5 * c.lane_width, c   # the pavement's kerb (past a parking or shoulder lane), as the runtime measures it
    for _ in range(4):
        n = x.get_right_lane()
        if n is None or n.lane_type == carla.LaneType.Sidewalk or n.lane_id * c.lane_id < 0:
            break
        kerb, x = kerb + n.lane_width, n
    if (kerb + 0.6) - (left + 1.45 + 1.2) - 0.3 > MAX_HOSE:
        reject['hoses: road too wide for an %d m hose' % MAX_HOSE] += 1
        return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 80.0))) / 2.0)


BUILDERS = {'fire_hoses': build}
SUITABLE = {'fire_hoses': suitable}
SPOT = {'fire_hoses': spot}
ORACLE_TYPES = {'fire_hoses'}
BLOCKING = {'fire_hoses'}
ONSET_WORDS = {'fire_hoses': ('before the hoses', 'hose across the road')}
