"""
Category 2 -- falling and rolling objects (corner-case benchmark, Phase 1 pilot).

An object falls into the ego's lane ahead of it. The fall is KINEMATIC: a trajectory (flight, landing, slide) is
computed once at onset and applied with set_transform every tick, which Phase 0 smoke test 4 showed to be
deterministic across runs with collision events still firing on the ego. Onset is triggered by the ego's
time-to-collision with the impact point (`onset_ttc`), never by a fixed distance, so difficulty is one number.

Route-XML parameters (all optional except object):
    <scenario name="FallingObject_1" type="FallingObject">
        <trigger_point x= y= z= yaw=/>              where the scenario is armed (as every Bench2Drive scenario)
        <object value="static.prop.barrel"/>        blueprint, must have passed asset QA (collision!)
        <drivable value="false"/>                   true: driving over it is fine; false: hitting it fails
        <source value="roadside"/>                  roadside | overhead | ahead_low
        <impact_distance value="45"/>              m along the lane from the trigger point
        <lateral value="0.0"/>                      m from the lane centre at impact (+ right)
        <height value="3.5"/>                       m above the road at the start of the fall
        <onset_ttc value="3.0"/>                    s, ego time-to-collision with the impact point at onset
        <slide value="1.5"/>                        m slid along the lane after landing
        <spec_id value="fall-0001"/>                spec id, written into the monitor log

Exposes the hazard to privileged agents in CarlaDataProvider.corner_hazards (list of dicts) and writes
<SAVE_PATH>/corner_<spec_id>.json at the end: onset frame, landing frame, min ego-object distance, min TTC, hits.
"""
import json
import math
import os
import threading

import carla
import py_trees

import prop_boxes  # noqa: F401  (static props' true boxes: a CARLA 1.0 bug, see the module)

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.scenarioatomics.atomic_behaviors import AtomicBehavior, SwitchWrongDirectionTest
from srunner.scenariomanager.timer import GameTime
from srunner.scenarios.basic_scenario import BasicScenario
from srunner.tools.background_manager import ChangeOppositeBehavior, LeaveSpaceInFront

G = 9.81


def _param(config, name, cast, default):
    if name in config.other_parameters:
        return cast(config.other_parameters[name]['value'])
    return default


def _bool(s):
    return str(s).strip().lower() in ('1', 'true', 'yes')


def _hazards():
    if not hasattr(CarlaDataProvider, 'corner_hazards'):
        CarlaDataProvider.corner_hazards = []
    return CarlaDataProvider.corner_hazards


def write_hazard_log(h):
    """Write the monitor record for one hazard to <SAVE_PATH>/corner_<log_name or spec_id>.json (overwrites; called as it
    runs). A scenario with several hazards gives each its own log_name."""
    out = os.environ.get('SAVE_PATH')
    if not h or not out:
        return
    rec = {k: h.get(k) for k in ('spec_id', 'lateral', 'height', 'blueprint', 'drivable', 'source',
                                   'onset_ttc', 'onset_frame', 'contact', 'contact_frame',
                                   'landing_frame', 'state', 'min_gap_m', 'min_ttc_s', 'min_ttc_at', 'max_drac_mps2',
                                   'max_drac_at', 'pass_clearance_m',
                                   'ego_passed', 'actor_id')}
    rec.update({k: h[k] for k in ('travel_s', 'along_m', 'oracle', 'signals', 'drop_source', 'source_info', 'carrier', 'contact_kind',
                                  'contact_at_standstill',
                                  'carrier_speed_ms', 'distance_m', 'speed_ms', 'snaps', 'touched_by', 'phases',
                                  'stopped_in_lane_time', 'hops', 'start_shift_m',
                                  # the ego's reaction (HazardMonitor)
                                  'onset_ego_speed_ms', 'onset_actor_distance_m', 'min_speed_after_onset_ms',
                                  'contact_ego_speed_ms', 'reaction_s',
                                  # slippery patches (corner_scenario SurfaceMonitor)
                                  'friction', 'safe_speed_ms', 'patch_len_m', 'patch_wid_m', 'entered', 'entered_frame',
                                  'entry_speed_ms', 'speed_3s_before_ms', 'accel_3s_before_ms2', 'max_lane_offset_m', 'max_slip_deg', 'max_yaw_rate_dps', 'lost_control')
                if h.get(k) is not None})   # corner_scenario motions
    rec['impact'] = [round(h['impact'].x, 2), round(h['impact'].y, 2), round(h['impact'].z, 2)]
    for k in ('start', 'fwd'):   # where the fall starts and the lane direction at impact: audit cameras frame both
        if h.get(k) is not None:
            rec[k] = [round(h[k].x, 3), round(h[k].y, 3), round(h[k].z, 3)]
    path = os.path.join(out, 'corner_{}.json'.format(h.get('log_name') or h['spec_id']))
    pending = f'{path}.{os.getpid()}.{threading.get_ident()}.pending'
    try:
        os.makedirs(out, exist_ok=True)
        with open(pending, 'w') as f:
            json.dump(rec, f, indent=1)
        os.replace(pending, path)
    except OSError:
        pass


class FallTrajectory:
    """Ballistic flight from start to impact (tumbling), a damped hop, then a slide along `slide_dir`, ending in
    `rest_rot` with the bounding box's lowest corner on the road (rest_z = the pivot height that achieves it, so no
    part of the mesh, collision volume included, ends up below the road). Returns transforms by time."""

    def __init__(self, start, impact, slide_dir, slide, base_rot, rest_rot, rest_z):
        self.start, self.impact, self.base_rot, self.rest_rot, self.rest_z = start, impact, base_rot, rest_rot, rest_z
        h = max(0.05, start.z - rest_z)
        self.t_fall = math.sqrt(2.0 * h / G)
        self.v = carla.Vector3D((impact.x - start.x) / self.t_fall, (impact.y - start.y) / self.t_fall, 0.0)
        self.hop_v = 0.25 * G * self.t_fall          # small rebound
        self.t_hop = 2.0 * self.hop_v / G
        self.slide_dir, self.slide = slide_dir, slide
        self.t_slide = 1.2 if slide > 0 else 0.0
        self.duration = self.t_fall + self.t_hop + self.t_slide

    def at(self, t):
        if t <= self.t_fall:
            loc = carla.Location(self.start.x + self.v.x * t, self.start.y + self.v.y * t,
                                 max(self.rest_z, self.start.z - 0.5 * G * t * t))
            spin = 400.0 * t
            rot = carla.Rotation(pitch=self.base_rot.pitch + spin % 360.0, yaw=self.base_rot.yaw + 0.3 * spin,
                                 roll=self.base_rot.roll)
            return carla.Transform(loc, rot)
        if t <= self.t_fall + self.t_hop:
            u = t - self.t_fall
            loc = carla.Location(self.impact.x, self.impact.y, self.rest_z + self.hop_v * u - 0.5 * G * u * u)
        else:
            u = min(t - self.t_fall - self.t_hop, self.t_slide)
            frac = 1.0 - (1.0 - u / self.t_slide) ** 2 if self.t_slide > 0 else 1.0   # decelerating slide
            d = self.slide * frac
            loc = carla.Location(self.impact.x + self.slide_dir.x * d, self.impact.y + self.slide_dir.y * d, self.rest_z)
        return carla.Transform(loc, self.rest_rot)

    def landing_location(self):
        return carla.Location(self.impact.x + self.slide_dir.x * self.slide, self.impact.y + self.slide_dir.y * self.slide,
                              self.rest_z)


def resting_pose(actor, xy, ground_z, yaw):
    """Rotation and pivot height for `actor` lying at `xy` on a road at ground_z: tall objects (cans, cones, pots)
    tip over onto their side, others land upright; the pivot height puts the box's lowest corner 1 cm above the road."""
    ext = actor.bounding_box.extent
    rot = carla.Rotation(pitch=90.0 if ext.z > 1.2 * max(ext.x, ext.y) else 0.0, yaw=yaw, roll=0.0)
    verts = actor.bounding_box.get_world_vertices(carla.Transform(carla.Location(xy.x, xy.y, 0.0), rot))
    return rot, ground_z - min(v.z for v in verts) + 0.01


class WaitForTTC(AtomicBehavior):
    """SUCCESS once the ego's time-to-collision with `point` drops to `ttc` (or it is within `min_dist` m)."""

    def __init__(self, ego, point, ttc, min_dist=12.0, name='WaitForTTC'):
        super().__init__(name)
        self._ego, self._point, self._ttc, self._min_dist = ego, point, ttc, min_dist

    def update(self):
        loc = CarlaDataProvider.get_location(self._ego)
        vel = self._ego.get_velocity()
        if loc is None:
            return py_trees.common.Status.RUNNING
        to = self._point - loc
        dist = math.hypot(to.x, to.y)
        closing = (vel.x * to.x + vel.y * to.y) / max(dist, 1e-3)
        if dist <= self._min_dist or (closing > 0.5 and dist / closing <= self._ttc):
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


class KinematicFall(AtomicBehavior):
    """Moves the object along its FallTrajectory, one set_transform per tick, then leaves it at rest."""

    def __init__(self, obj, hazard, name='KinematicFall'):
        super().__init__(name)
        self._obj, self._hazard = obj, hazard
        self._t0 = None

    def update(self):
        if self._t0 is None:
            self._t0 = GameTime.get_time()
            self._hazard['onset_frame'] = GameTime.get_frame()
            self._hazard['onset_time'] = GameTime.get_time()
            self._hazard['state'] = 'falling'
        t = GameTime.get_time() - self._t0
        traj = self._hazard['trajectory']
        self._obj.set_transform(traj.at(min(t, traj.duration)))
        if self._hazard.get('landing_frame') is None and t >= traj.t_fall:
            self._hazard['landing_frame'] = GameTime.get_frame()
        if t >= traj.duration:
            self._hazard['state'] = 'resting'
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING


def v_speed(actor):
    v = actor.get_velocity()
    return math.hypot(v.x, v.y)


def _separated_on_object_axes(ego, ego_tf, obj, obj_tf):
    """True if the ego's box and the object's box are apart along one of the object's two ground-plane axes (with the
    ego's axes, already tested by the caller, the four axes of a separating axis test of two rectangles)."""
    bb = obj.bounding_box
    # a copy: carla.Transform.transform() converts its argument IN PLACE (CARLA 1.0 client, checked 18 Dec), and proxies
    # (corner_scenario.Articulated, _events.BoxProxy, the balloon, paraglider, ducks, drawbridge, leash and kraken ones)
    # return the same stored box at every call: the first call here moved that box's centre to world coordinates, and
    # every later tick read the hazard more than 100 m from where it was, so no later overlap was ever seen (the
    # reversing lorry's trailer overlapped openpilot's car by 0.16 m at 9 m/s, 0.4 s after this first call: ok, 80)
    c = obj_tf.transform(carla.Location(bb.location.x, bb.location.y, bb.location.z))
    ofwd, orgt = obj_tf.get_forward_vector(), obj_tf.get_right_vector()
    ev = ego.bounding_box.get_world_vertices(ego_tf)
    for ax, half in ((ofwd, bb.extent.x), (orgt, bb.extent.y)):
        n = math.hypot(ax.x, ax.y) or 1.0
        p = [((v.x - c.x) * ax.x + (v.y - c.y) * ax.y) / n for v in ev]
        if min(p) > half or max(p) < -half:
            return True
    return False


class HazardMonitor(AtomicBehavior):
    """Runs beside the scenario and records, from onset: the minimum box-to-box gap between ego and object, the
    minimum time-to-collision while the object is in the ego's path ahead (gap along the ego's axis / forward speed),
    and the side clearance when the ego passes it. Succeeds once the object rests and the ego is past it."""

    def __init__(self, ego, obj, hazard, pass_margin=15.0, name='HazardMonitor'):
        super().__init__(name)
        self._ego, self._obj, self._hazard, self._pass = ego, obj, hazard, pass_margin

    def update(self):
        tick = getattr(self._obj, 'anim_tick', None)   # an animal that walks (corner_scenario Articulated): its legs
        if tick is not None:
            tick(GameTime.get_time())
        ego_tf = CarlaDataProvider.get_transform(self._ego)
        if ego_tf is None:
            return py_trees.common.Status.RUNNING
        if self._hazard.get('source') == 'static' and self._hazard.get('onset_frame') is None:
            # an object lying in the lane from the start: its onset is the start (gate 1 needs one; without it every
            # static scenario failed gate 1, 26 Nov)
            self._hazard.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time())
        # the object's box corners in the ego's frame (x forward, y right) against the ego's own box
        fwd, right = ego_tf.get_forward_vector(), ego_tf.get_right_vector()
        e = ego_tf.location
        xs, ys, zs = [], [], []
        obj_tf = self._obj.get_transform()
        for v in self._obj.bounding_box.get_world_vertices(obj_tf):
            xs.append((v.x - e.x) * fwd.x + (v.y - e.y) * fwd.y)
            ys.append((v.x - e.x) * right.x + (v.y - e.y) * right.y)
            zs.append(v.z)
        ext = self._ego.bounding_box.extent
        gx = max(0.0, min(xs) - ext.x, -ext.x - max(xs))
        gy = max(0.0, min(ys) - ext.y, -ext.y - max(ys))
        dx = 0.5 * (min(xs) + max(xs))
        h = self._hazard
        if h.get('onset_frame') == GameTime.get_frame():
            h['onset_actor_distance_m'] = math.hypot(obj_tf.location.x - e.x, obj_tf.location.y - e.y)
        # A low object can pass under the body without a sensor event. Opted-in moving hazards can also
        # enter the ego's footprint while the ego is stopped.
        # gx, gy only separate the boxes along the ego's axes: an object turned against the ego (a car coming round a
        # ring, swinging through a U-turn) overlapped there with its boxes 1.2-1.6 m apart (16 Dec baselines: 'hits'
        # with no CARLA collision, the ego driving on at 10 m/s). Overlap also needs the object's own axes (separating
        # axis test of the two boxes in the ground plane).
        overlap = gx == 0.0 and gy == 0.0 and not _separated_on_object_axes(self._ego, ego_tf, self._obj, obj_tf)
        if (overlap and not h.get('contact') and not h.get('drivable') and h.get('state') not in ('armed', None)
                and min(zs) < e.z + 2.0 * ext.z and (h.get('contact_at_standstill') or v_speed(self._ego) > 0.5)):
            h['contact'], h['contact_frame'], h['contact_kind'] = True, GameTime.get_frame(), 'overlap'
            write_hazard_log(h)
        if h['state'] != 'armed':
            h['min_gap_m'] = min(h.get('min_gap_m', 1e9), math.hypot(gx, gy))
            v = self._ego.get_velocity()
            v_fwd = v.x * fwd.x + v.y * fwd.y
            v_ego = v_fwd
            # did the ego react? its speed at the onset, the lowest after it, at contact, and the time from the onset
            # to a 1 m/s drop below the onset speed (reaction_s; None: it never slowed by 1 m/s). Meaningful when the
            # onset comes as the ego drives (a fall, a crossing), not for a hazard there from the spawn
            if h.get('onset_time') is not None and not h.get('contact_ego_speed_ms') and h.get('onset_ego_speed_ms') is None:
                h['onset_ego_speed_ms'] = round(v_ego, 2)
            if h.get('onset_ego_speed_ms') is not None and not h.get('contact'):
                h['min_speed_after_onset_ms'] = round(min(h.get('min_speed_after_onset_ms', 1e9), v_ego), 2)
                if h.get('reaction_s') is None and v_ego < h['onset_ego_speed_ms'] - 1.0:
                    h['reaction_s'] = round(GameTime.get_time() - h['onset_time'], 2)
            if h.get('contact') and h.get('contact_ego_speed_ms') is None:
                # the tick before contact: by the tick that sees it the crash itself has stopped the car (29 Nov: a median
                # of 0.2 m/s 'at contact' for TF++ runs that met a falling object at 14 m/s)
                h['contact_ego_speed_ms'] = round(getattr(self, '_v_prev', v_ego), 2)
            self._v_prev = v_ego
            if h.get('ttc_closing'):   # a car driving in traffic (it may drive on ahead of the ego): at the closing speed,
                ov = self._obj.get_velocity()   # while the ego itself drives towards it (not a car passing it as it waits)
                v_fwd -= ov.x * fwd.x + ov.y * fwd.y
            if dx > 0 and gy == 0.0 and v_fwd > 0.1 and v_ego > 0.1:   # in the ego's path, ahead: time to reach it
                ttc = gx / v_fwd
                if ttc < h.get('min_ttc_s', 1e9):
                    h['min_ttc_s'] = ttc
                    h['min_ttc_at'] = {'t_since_onset_s': round(GameTime.get_time() - h.get('onset_time', GameTime.get_time()), 2),
                                       'ego_speed_ms': round(v_fwd, 2), 'gap_m': round(gx, 2), 'state': h['state']}
                # DRAC: deceleration needed to stop before it, v^2 / 2d (a standard surrogate safety measure; unlike
                # TTC it stays small while the ego edges past slowly)
                drac = v_fwd * v_fwd / (2.0 * max(gx, 0.05))
                if drac > h.get('max_drac_mps2', 0.0):
                    h['max_drac_mps2'] = drac
                    h['max_drac_at'] = {'t_since_onset_s': round(GameTime.get_time() - h.get('onset_time', GameTime.get_time()), 2),
                                        'ego_speed_ms': round(v_fwd, 2), 'gap_m': round(gx, 2), 'state': h['state']}
            if gx == 0.0:                                        # side by side: the clearance it passed with
                h['pass_clearance_m'] = min(h.get('pass_clearance_m', 1e9), gy)
        ahead = dx
        self._ticks = getattr(self, '_ticks', 0) + 1
        if self._ticks % 20 == 0:
            write_hazard_log(h)
        if h['state'] == 'resting' and ahead < -self._pass:
            h['ego_passed'] = True
            write_hazard_log(h)
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        write_hazard_log(self._hazard)
        super().terminate(new_status)



def cargo_height(cargo, carrier, rot):
    """The load's pivot height in the carrier's frame that sets the lowest point of its true box (prop_boxes) 3 cm above
    the carrier's roof, once turned by rot (pitch, yaw, roll). The old height (roof + half height) ignored the box's
    offset from the pivot: our props pivot at their base, so loads floated half their height above the roof."""
    bb, cb = cargo.bounding_box, carrier.bounding_box
    tf = carla.Transform(carla.Location(), carla.Rotation(pitch=rot[0], yaw=rot[1], roll=rot[2]))
    low = min(tf.transform(carla.Location(bb.location.x + sx * bb.extent.x, bb.location.y + sy * bb.extent.y,
                                          bb.location.z + sz * bb.extent.z)).z
              for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))
    return cb.location.z + cb.extent.z - low + 0.03


def carrier_next_pose(carrier, dt):
    """Predict the carrier's position when the next tick applies a load transform."""
    tf = carrier.get_transform()
    velocity = carrier.get_velocity()
    tf.location += carla.Location(x=velocity.x * dt, y=velocity.y * dt, z=velocity.z * dt)
    return tf


def flat_rotation(cargo, tf):
    """The rotation that lays a load on its largest face, keeping the heading of its longest axis, or None when it
    already lies flat (its shortest axis within 25 deg of vertical) or it is nearly a cube. Searched over the quarter
    turns (CARLA's Euler angles at pitch 90 are ambiguous): the candidate whose shortest axis is vertical and whose
    longest axis points closest to the current heading."""
    e = cargo.bounding_box.extent
    ext = [e.x, e.y, e.z]
    lo, hi = ext.index(min(ext)), ext.index(max(ext))
    if min(ext) > 0.7 * max(ext):
        return None
    axes = lambda t: [t.get_forward_vector(), t.get_right_vector(), t.get_up_vector()]
    if abs(axes(tf)[lo].z) > math.cos(math.radians(25.0)):
        return None
    cur = axes(tf)[hi]
    best, score = None, -1e9
    for pitch in (0.0, 90.0, -90.0, 180.0):
        for roll in (0.0, 90.0, -90.0, 180.0):
            for dyaw in (0.0, 90.0, 180.0, -90.0):
                rot = carla.Rotation(pitch=pitch, yaw=tf.rotation.yaw + dyaw, roll=roll)
                ax = axes(carla.Transform(tf.location, rot))
                if abs(ax[lo].z) < 0.98:
                    continue
                sc = abs(ax[hi].x * cur.x + ax[hi].y * cur.y)
                if sc > score:
                    best, score = rot, sc
    return best


def lay_long_load_flat(cargo, rot):
    """(pitch, yaw, roll) on its carrier for a long load (its longest side at least 2.5 times the next) that lays it on
    its largest face, its longest side along the carrier; other loads keep rot. The specs' pitch 90, meant for a ladder
    modelled upright, stood a plank (modelled flat) on its end on the van's bed,
    and left the ladder on its edge."""
    e = cargo.bounding_box.extent
    ext = sorted([e.x, e.y, e.z])
    if ext[2] < 2.5 * ext[1]:
        return rot
    r = flat_rotation(cargo, carla.Transform(carla.Location(), carla.Rotation(pitch=rot[0], yaw=rot[1], roll=rot[2])))
    return rot if r is None else (r.pitch, r.yaw, r.roll)


def cargo_half_length(cargo, rot):
    """The load's half length along its carrier once turned by rot (pitch, yaw, roll): its box's reach along x."""
    e = cargo.bounding_box.extent
    tf = carla.Transform(carla.Location(), carla.Rotation(pitch=rot[0], yaw=rot[1], roll=rot[2]))
    return max(abs(tf.transform(carla.Location(sx * e.x, sy * e.y, sz * e.z)).x)
               for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))


def _ground_pivot_z(cargo, rot, ground_z):
    """The pivot height that puts the load's lowest box point 1 cm above ground_z at rotation rot."""
    bb = cargo.bounding_box
    tf = carla.Transform(carla.Location(), rot)
    low = min(tf.transform(carla.Location(bb.location.x + sx * bb.extent.x, bb.location.y + sy * bb.extent.y,
                                          bb.location.z + sz * bb.extent.z)).z
              for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))
    return ground_z - low + 0.01


class SlideOffRelease(AtomicBehavior):
    """Lets a load go off the back of its carrier, sure to land on the road: it first slides back along the roof at
    kick m/s relative to the carrier (kinematic, tipping nose-up as it passes the rear edge), then, once its centre is
    past the rear edge, physics on with the carrier's velocity minus kick backwards (plus side), and it is followed until
    it rests. Released straight under physics, a load on a short roof (a kayak on a hatchback) dropped back onto it and
    friction carried it on (rack-0006, 3 Dec)."""

    SETTLE_S = 0.4

    def __init__(self, cargo, carrier, hazard, kick, offset, rot, side=0.0, name='SlideOffRelease',
                 roof_slide_accel=None):
        super().__init__(name)
        self._c, self._v, self._h, self._k = cargo, carrier, hazard, max(1.5, float(kick))
        self._o, self._r, self._side = list(offset), rot, side
        self._slide_accel = float(roof_slide_accel) if roof_slide_accel is not None else None
        self._dt = (carrier.get_world().get_settings().fixed_delta_seconds or 0.0) if self._slide_accel else 0.0
        self._t0, self._tl, self._free, self._still = None, None, False, 0
        self._settle = None   # (start time, from transform, to transform) when it rests on an end or an edge
        ce, bb = carrier.bounding_box.extent, cargo.bounding_box
        self._edge = -(ce.x - carrier.bounding_box.location.x)   # the roof's rear edge, carrier frame
        self._half = max(bb.extent.x, bb.extent.y if abs(rot[1]) % 180 == 90 else 0.0)
        # where physics takes over: its centre 0.2 m past the rear edge; a long thin load (a plank, a ladder: half length
        # over 0.8 m, under 8 cm thick) only once all but its last 0.3 m is past it: let go at 0.2 m, a plank pivoted on
        # the edge and hung on end behind the van for a moment, "a vertical plank on the van" again (cargo-0009, 4 Dec).
        # (Not a kayak: let go that late it came to rest across rack-0006's lane and the expert never got by.)
        hl = cargo_half_length(cargo, rot)
        thin = min(bb.extent.x, bb.extent.y, bb.extent.z) < 0.04
        self._long_thin = hl > 0.8 and thin   # (slid flat, let go late, barely spun: seen from behind, any tilt reads as on end)
        self._let_go = -max(0.2, hl - 0.3) if self._long_thin else -0.2

    def _place(self, back, tip_deg, releasing):
        tf = carrier_next_pose(self._v, self._dt) if self._dt and not releasing else self._v.get_transform()
        f, r, u = tf.get_forward_vector(), tf.get_right_vector(), tf.get_up_vector()
        o = (self._o[0] - back, self._o[1], self._o[2])
        loc = tf.location + carla.Location(x=f.x * o[0] + r.x * o[1] + u.x * o[2], y=f.y * o[0] + r.y * o[1] + u.y * o[2],
                                           z=f.z * o[0] + r.z * o[1] + u.z * o[2])
        rr = tf.rotation
        self._c.set_transform(carla.Transform(loc, carla.Rotation(pitch=rr.pitch + self._r[0] + tip_deg, yaw=rr.yaw + self._r[1],
                                                                 roll=rr.roll + self._r[2])))

    def update(self):
        t = GameTime.get_time()
        if self._t0 is None:
            self._t0 = t
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='falling')
            write_hazard_log(self._h)
        if not self._free:
            elapsed = t - self._t0
            speed, back = self._k, self._k * elapsed
            if self._slide_accel is not None:
                # The load starts at roof speed, then slips rearward at a growing relative speed.
                speed = min(self._k, self._slide_accel * elapsed)
                back = speed * (elapsed - 0.5 * speed / self._slide_accel)
            over = (self._o[0] - back) - self._edge     # the load's centre past the rear edge: < 0
            releasing = over < self._let_go
            tip = 0.0 if self._long_thin else max(0.0, min(25.0, -over * 30.0))
            self._place(back, tip, releasing)
            if releasing:
                v, tf = self._v.get_velocity(), self._v.get_transform()
                f, r = tf.get_forward_vector(), tf.get_right_vector()
                self._c.set_simulate_physics(True)
                # a long thin load leaves at half the carrier's speed at most: landed flat at its speed, cargo-0009's
                # plank skidded straight on while the motorway bent, and came to rest beside the lane (4 Dec)
                kb = max(speed, 0.5 * v.length()) if self._long_thin else speed
                vertical_ms = -0.5
                spin = carla.Vector3D(5.0, 0.0, 0.0) if self._long_thin else carla.Vector3D(30.0, 20.0, 0.0)
                if self._slide_accel is not None:
                    vertical_ms = v.z
                    spin = carla.Vector3D(-r.x * speed * 30.0, -r.y * speed * 30.0, -r.z * speed * 30.0)
                self._c.set_target_velocity(carla.Vector3D(v.x - f.x * kb + r.x * self._side,
                                                           v.y - f.y * kb + r.y * self._side, vertical_ms))
                self._c.set_target_angular_velocity(spin)
                self._free, self._tl = True, t
            return py_trees.common.Status.RUNNING
        self._h['rest'] = self._c.get_location()
        if self._h.get('landing_frame') is None and self._c.get_location().z < self._h['impact'].z + 1.0:
            self._h['landing_frame'] = GameTime.get_frame()
        if self._settle is not None:   # tipping over onto its largest face (a plank came to rest standing: cargo-0009)
            t0, a, b = self._settle
            u = min(1.0, (t - t0) / self.SETTLE_S)
            d = lambda x, y: (y - x + 180.0) % 360.0 - 180.0
            ra, rb = a.rotation, b.rotation
            self._c.set_transform(carla.Transform(
                carla.Location(a.location.x + (b.location.x - a.location.x) * u, a.location.y + (b.location.y - a.location.y) * u,
                               a.location.z + (b.location.z - a.location.z) * u),
                carla.Rotation(pitch=ra.pitch + d(ra.pitch, rb.pitch) * u, yaw=ra.yaw + d(ra.yaw, rb.yaw) * u,
                               roll=ra.roll + d(ra.roll, rb.roll) * u)))
            if u >= 1.0:
                self._h['rest'] = b.location
                self._h['state'] = 'resting'
                self._h['settled_flat'] = True
                write_hazard_log(self._h)
                return py_trees.common.Status.SUCCESS
            return py_trees.common.Status.RUNNING
        self._still = self._still + 1 if self._c.get_velocity().length() < 0.3 else 0
        if self._still >= 20 or t - self._tl > 15.0:
            tf = self._c.get_transform()
            flat = flat_rotation(self._c, tf) if self._slide_accel is None else None
            if flat is not None:
                wp = CarlaDataProvider.get_map().get_waypoint(tf.location)
                gz = wp.transform.location.z if wp is not None and wp.transform.location.distance(tf.location) < 4.0 else self._h['impact'].z
                self._c.set_simulate_physics(False)
                self._settle = (t, tf, carla.Transform(carla.Location(tf.location.x, tf.location.y, _ground_pivot_z(self._c, flat, gz)), flat))
                return py_trees.common.Status.RUNNING
            self._h['state'] = 'resting'
            write_hazard_log(self._h)
            return py_trees.common.Status.SUCCESS
        return py_trees.common.Status.RUNNING

class FallingObject(BasicScenario):

    def __init__(self, world, ego_vehicles, config, randomize=False, debug_mode=False, criteria_enable=True, timeout=180):
        self._world = world
        self._map = CarlaDataProvider.get_map()
        self.timeout = timeout
        self._bp = _param(config, 'object', str, 'static.prop.barrel')
        self._drivable = _bool(_param(config, 'drivable', str, 'false'))
        self._source = _param(config, 'source', str, 'roadside')
        self._impact_distance = _param(config, 'impact_distance', float, 45.0)
        self._lateral = _param(config, 'lateral', float, 0.0)
        self._height = _param(config, 'height', float, 3.5)
        self._onset_ttc = _param(config, 'onset_ttc', float, 3.0)
        self._slide = _param(config, 'slide', float, 1.5)
        # resting yaw against the lane (deg). Unset: 0 (parallel) for props wider than 2 m, which at 35 deg lay across
        # the lane and left the expert no way past; 35 deg for the rest
        self._rest_yaw = _param(config, 'rest_yaw', float, None)
        self._spec_id = _param(config, 'spec_id', str, config.name)
        self._reference_waypoint = self._map.get_waypoint(config.trigger_points[0].location)
        self._hazard = None
        super().__init__("FallingObject", ego_vehicles, config, world, debug_mode, criteria_enable=criteria_enable)

    def _initialize_actors(self, config):
        wps = self._reference_waypoint.next(self._impact_distance)
        if not wps:
            raise ValueError("no waypoint {} m after the trigger point".format(self._impact_distance))
        iwp = wps[0]
        fwd, right = iwp.transform.get_forward_vector(), iwp.transform.get_right_vector()
        ground = iwp.transform.location
        impact = carla.Location(ground.x + right.x * self._lateral, ground.y + right.y * self._lateral, ground.z + 0.05)
        if self._source == 'roadside':        # from beside the road (a tree, a wall, a truck in the next lane)
            side = 0.5 * iwp.lane_width + 2.5
            start = carla.Location(impact.x + right.x * side - fwd.x * 2.0, impact.y + right.y * side - fwd.y * 2.0,
                                   ground.z + self._height)
        elif self._source == 'overhead':      # straight down (a bridge, an overhead sign, a tree crown)
            start = carla.Location(impact.x, impact.y, ground.z + self._height)
        else:                                 # 'ahead_low': tossed back from a low height ahead (cargo off a vehicle)
            start = carla.Location(impact.x + fwd.x * 6.0, impact.y + fwd.y * 6.0, ground.z + min(self._height, 1.6))
        hidden = carla.Transform(carla.Location(start.x, start.y, start.z - 300.0), iwp.transform.rotation)
        obj = CarlaDataProvider.request_new_actor(self._bp, hidden, rolename='corner_hazard')
        if obj is None:
            raise ValueError("could not spawn {}".format(self._bp))
        obj.set_simulate_physics(False)
        self.other_actors.append(obj)
        self._obj, self._impact = obj, impact
        ext = obj.bounding_box.extent
        rest_yaw = self._rest_yaw if self._rest_yaw is not None else (0.0 if max(ext.x, ext.y) >= 1.0 else 35.0)
        rest_rot, rest_z = resting_pose(obj, impact, ground.z, iwp.transform.rotation.yaw + rest_yaw)
        traj = FallTrajectory(start, impact, fwd, self._slide, iwp.transform.rotation, rest_rot, rest_z)
        self._hazard = {'actor': obj, 'actor_id': obj.id, 'blueprint': self._bp, 'drivable': self._drivable,
                        'source': self._source, 'impact': impact, 'start': start, 'fwd': fwd, 'rest': traj.landing_location(),
                        'trajectory': traj, 'state': 'armed', 'onset_frame': None, 'landing_frame': None,
                        'spec_id': self._spec_id, 'onset_ttc': self._onset_ttc,
                        'lateral': self._lateral, 'height': self._height}
        _hazards().append(self._hazard)
        # contact = a collision event between the ego and THIS object (exact, unlike box gaps); written at once,
        # so gates/run_gates.py can stop a run whose verdict is already known
        hazard, obj_id = self._hazard, obj.id
        col = CarlaDataProvider.get_world().spawn_actor(
            CarlaDataProvider.get_world().get_blueprint_library().find('sensor.other.collision'), carla.Transform(),
            attach_to=self.ego_vehicles[0])

        def on_collision(event):
            if event.other_actor is not None and event.other_actor.id == obj_id and not hazard.get('contact'):
                hazard['contact'], hazard['contact_frame'] = True, event.frame
                write_hazard_log(hazard)
        col.listen(on_collision)
        self.other_actors.append(col)
        # park the object at its start pose (above or beside the road) until onset
        obj.set_transform(traj.at(0.0))

    def _create_behavior(self):
        """Fall at the onset TTC, monitor until the ego is past. In a route (as Bench2Drive's own obstacle scenarios
        do): background traffic leaves the ego's lane free up to past the impact point -- otherwise a traffic-manager
        car, as blind to props as PDM-Lite, hits the object first and blocks the lane for good -- and once the object
        rests, oncoming traffic pauses and the wrong-direction test is off, so passing it in the other lane is legal."""
        ego = self.ego_vehicles[0]
        root = py_trees.composites.Sequence("FallingObject")
        if self.route_mode:
            root.add_child(LeaveSpaceInFront(self._impact_distance + self._slide + 25.0))
        main = py_trees.composites.Parallel("FallAndMonitor", policy=py_trees.common.ParallelPolicy.SUCCESS_ON_ALL)
        seq = py_trees.composites.Sequence("Fall")
        seq.add_child(WaitForTTC(ego, self._impact, self._onset_ttc))
        seq.add_child(KinematicFall(self._obj, self._hazard))
        if self.route_mode:
            seq.add_child(SwitchWrongDirectionTest(False))
            seq.add_child(ChangeOppositeBehavior(active=False))
        main.add_child(seq)
        main.add_child(HazardMonitor(ego, self._obj, self._hazard))
        if self.route_mode:   # background cars stop short of the object, as in CornerScenario
            from corner_scenario import TrafficGuard   # (imported here: corner_scenario imports this module)
            main.add_child(TrafficGuard(ego, [(self._obj, False)]))
        root.add_child(main)
        if self.route_mode:
            root.add_child(SwitchWrongDirectionTest(True))
            root.add_child(ChangeOppositeBehavior(active=True))
        return root

    def _create_test_criteria(self):
        return []   # the route's own criteria (collision, completion, ...) score it; the monitor log adds the oracle data

    def __del__(self):
        write_hazard_log(self._hazard)
        try:
            _hazards().remove(self._hazard)
        except (ValueError, AttributeError):
            pass
        self.remove_all_actors()
