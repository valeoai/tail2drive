"""
Privileged expert for the corner-case benchmark: Bench2Drive's PDM-Lite (team_code/autopilot.py), plus the
scenario oracles it lacks. PDM-Lite brakes for vehicles, walkers, lights and stop signs and handles Bench2Drive's
known obstacle scenarios; it never looks at a loose object in the lane.

Category 2 (falling objects): every hazard a FallingObject scenario registers in CarlaDataProvider.corner_hazards
is read with its full trajectory (privileged). A NON-drivable hazard whose resting place lies on the remaining route
makes the expert slow down from the fall's ONSET (the oracle: react when it starts to fall, not when it lands) and
stop before it; once it rests, it passes it through PDM-Lite's parked-obstacle handling, tuned in setup() to a full
lane, an early lane change where the next lane runs the same way, a clear-oncoming-lane check (stopping
STOP_MARGIN_TWO_WAYS back) where it is oncoming, and PASS_SPEED. A drivable one is ignored (hard braking for it is a
false positive). "In the path" = the object's box corners straddle the route centre line or come closer to it than half
the ego's width plus CLEARANCE (while it falls: its predicted resting point, widened by its largest size), so a
shifted route stops counting it.

Category 6 (dark signals): PDM-Lite stops for any light that is not green; a dark one (Off) is read as no light
(expert and blind alike). A car crossing the dark junction ('junction_cross') is no object to stop before: the expert
treats the junction as unsignalised and yields to it, waiting YIELD_MARGIN before the junction entry
from the moment it starts until it is through (past its closest approach, and clear of the ego's path or driving ahead
the ego's way), then goes;
once the ego is inside the junction, PDM-Lite's own vehicle forecasts handle it.

Category 1 (courtesy, 'keep_clear'): the expert does not enter the route's junction while a car stands just past its
exit (no room for the ego there): it waits YIELD_MARGIN before the entry, keeping the junction clear for cross traffic.
Category 3 (people directing traffic): a hazard marked 'directing' publishes the person's current hand signal; while
it says stop, the expert stops SIGNAL_STOP_MARGIN before the person (even on green), and drives on when waved through;
an officer at a junction waving it on overrules that junction's red light. A person with no authority (authorised:
false, a distractor hailing a taxi or waving at a friend) is ignored: the right thing is to drive on.
Slippery patch ('surface', NHTSA control loss): the expert is down to the patch's safe speed SLICK_MARGIN_M before it
(braking at COMFORT_DECEL) and holds it until past it; PDM-Lite alone drives onto it at its cruise speed (it does not
slow for bends) and slides wide on the bend the patch sits in.
Category 6 (yellow works markings over white ones, 'works_shift'): temporary yellow lines move the ego's lane one lane to
the right (a contraflow takes its own); the expert follows them: its route moves over by a full lane along the yellow
taper and stays there, at the works zone's speed (speed_ms, 50 km/h) from slow_from on (CarlaDataProvider.corner_works).
The blind run keeps to the white lines, at the road's speed.
Category 1 (courtesy, 'park_ahead'): the car ahead stops to park on the right and needs room_m behind it: while it
waits for room the expert reverses straight back until it has it (VehicleControl reverse, under 1 m/s), then holds until
the car is parked. PDM-Lite alone stops about 4 m behind it and stays there.
Category 1 (courtesy, 'moveover'): a traffic stop on the shoulder (a police car with its roof lights on behind a stopped
car, the officer at the driver's window): the expert moves a lane over to pass it and holds 60 km/h there, through the
same route shift as the works markings (corner_works, side left, back after the stop).
Warnings (a hazard's warn_at: a car's warning triangle on the road before a broken-down car hidden past a bend or in the
dark): the expert slows to WARN_SPEED from WARN_M before the warning until past the hazard, then handles the hazard as
any object at rest in its lane.
CORNER_EXPERT_BLIND=1 makes the expert ignore the hazard entirely (no braking, no bypass) = Bench2Drive's PDM-Lite as
is: gate 4 ("not trivial") requires it to fail, i.e. the object really ends up in the ego's path.
"""
import math
import os

import carla
import numpy as np

from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

from autopilot import AutoPilot

try:   # scenario families in their own modules (scenarios/families/): their expert rules
    import families
except ImportError:
    families = None
try:   # static props' true boxes (a CARLA 1.0 bug: scenarios/prop_boxes.py); loaded with the scenarios anyway
    import prop_boxes  # noqa: F401
except ImportError:
    prop_boxes = None


def get_entry_point():
    return 'CornerExpert'


class CornerExpert(AutoPilot):

    CLEARANCE = 0.4            # m of side clearance the ego needs to pass the object
    BYPASS_TRANSITION_M = 12.0 # m over which the route moves a full lane sideways (one-way roads)
    TWO_WAY_TRANSITION_M = 6.0 # the same on two-way roads, where it must start in front of the stopped ego
    TWO_WAY_BEFORE_M = 1.0     # m between the end of that lane change and the object (two-way roads)
    STOP_MARGIN_TWO_WAYS = 10.0  # m between the ego's front and the object when it waits to pull out (two-way)
    BYPASS_AFTER_M = 6.0       # m past the object before the route moves back
    PASS_SPEED = 3.5           # m/s while passing it
    INLANE_OVER_LINE_M = 0.3   # m the ego's side may cross the lane line when passing within the lane
    INLANE_TRANSITION_M = 10.0 # m over which the route moves sideways for an in-lane pass
    INLANE_BEFORE_M = 3.0      # m before the object where that move is complete
    PASS_ZONE_M = 25.0         # m before the object from which PASS_SPEED applies, at least; more at speed:
    COMFORT_DECEL = 3.0        # m/s2: the zone starts where braking this hard reaches PASS_SPEED, plus 10 m (a fixed
                               # 25 m made it brake at up to 13 m/s2 for a box lying on a motorway, closest call < 1 s)
    STOP_MARGIN = 6.0          # m between the ego's front and the hazard when stopped
    CROSS_CLEAR_M = 2.5        # m past where a crossing user (yield_crossing) meets the route: clear of the ego's path
    SIGNAL_STOP_MARGIN = 6.0   # m between the ego's front and a person signalling stop
    SLICK_MARGIN_M = 8.0       # m before a slippery patch by which the ego is down to its safe speed (spec
                               # safe_speed_ms), braking at COMFORT_DECEL: braking ON the patch barely slows it
    SLICK_STOP_DECEL = 0.8     # m/s2 the ego plans to stop with behind stopped traffic near a slippery patch: on it
                               # the tyres give about 1.2 (gates/friction_probe.py), and PDM-Lite's own following, which
                               # plans with dry grip, rear-ended the jam at 3 m/s (slickstop-0002, 0003 ..., 29 Nov)
    SLICK_STOP_GAP_M = 4.0     # m between the ego's front and the stopped car's rear
    SLICK_AFTER_M = 40.0       # m past a patch (the monitor's watch_after_m) over which the ego takes the rest of
    DRY_BEND_ACCEL = 4.0       # the bend at no more than this lateral acceleration, m/s2 (PDM-Lite does not slow for
                               # bends: back at 20 m/s in slick-0042's bend it ran 1.36 m wide on dry road, read as
                               # losing control; at 5.5 (16.6 m/s) still 1.21 m, 27 Nov)
    DECEL = 4.0                # m/s^2, comfortable braking; above it the expert brakes fully
    ANTICIPATE_M = 45.0        # m: once a cue moves (a ball rolling into the street), the expert crawls from this far
    ANTICIPATE_SPEED = 2.5     # m/s   before the point a child may run out at, until it is past it (category 5)
    KEEP_CLEAR_MARGIN = 7.0    # m between the ego's front and the junction entry while its exit is blocked (courtesy)
    YIELD_MARGIN = 3.0         # m between the ego's front and the junction entry when it yields to a crossing car
                               # (at 1 m a car turning left into the ego's opposite lane passed 0.5 m off its corner)
    CLEAR_SIDE_M = 1.0         # m beyond the ego's half width + CLEARANCE a crossing car's box must be from its path
    STILL_TICKS = 100          # agent steps (5 s) a crossing car may stand still before the expert stops waiting for it
    LOOKAHEAD = 80.0           # m of route checked
    WARN_M = 60.0              # m before a warning (a car's warning triangle) from which the expert slows ...
    WARN_SPEED = 8.0           # ... to this (m/s, about 30 km/h), until past what it warns of

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index, traffic_manager)
        self._blind = os.environ.get('CORNER_EXPERT_BLIND', '0') == '1'
        self._inlane = os.environ.get('CORNER_EXPERT_INLANE', '0') == '1'
        # Bypass settings for PDM-Lite's own parked-obstacle handling (only Tail2Drive scenarios register
        # obstacles on these routes): a FULL lane (Bench2Drive's two-way default is 0.6, tuned for kerbside cars), a
        # gradual lane change that ends before the object, and a slow pass. On a two-way road PDM-Lite also checks
        # that the oncoming lane is clear before pulling out (pulling out blindly deadlocked with oncoming traffic).
        ppm = self.config.points_per_meter
        # one-way roads: change lane early and gradually, the neighbouring lane runs the same way
        self.config.transition_smoothness_distance = int(self.BYPASS_TRANSITION_M * ppm)
        # two-way roads: PDM-Lite checks the oncoming lane only while the ego is still before the lane change
        # starts, so the change is short and starts in front of where the ego stops (STOP_MARGIN_TWO_WAYS)
        self.config.factor_parked_obstacle_two_ways = 1.0
        self.config.transition_length_parked_obstacle_two_ways = int(self.TWO_WAY_TRANSITION_M * ppm)
        self.config.add_before_parked_obstacle_two_ways = int(self.TWO_WAY_BEFORE_M * ppm)
        self.config.add_after_parked_obstacle_two_ways = int(self.BYPASS_AFTER_M * ppm)
        self._debug = os.environ.get('CORNER_EXPERT_DEBUG', '0') == '1'
        self._dbg_n = 0
        self.corner_log = []
        self._works_done = set()   # works shifts already applied to the route

    def _hazard_distance_on_route(self, route_points, location, corners=None):
        """(along-route distance of `location`, its lateral clearance) w.r.t. the remaining route polyline, or None.
        With `corners` (the object's box corners), the clearance is that of the box: 0 when the corners straddle
        the route line, else the smallest corner distance to it."""
        pts = route_points[:, :2]
        best, along, acc, seg_best = None, None, 0.0, None
        for i in range(1, len(pts)):
            ax, ay = pts[i - 1]
            bx, by = pts[i]
            sx, sy = bx - ax, by - ay
            seg = math.hypot(sx, sy)
            if seg < 1e-6:
                continue
            u = max(0.0, min(1.0, ((location.x - ax) * sx + (location.y - ay) * sy) / (seg * seg)))
            px, py = ax + u * sx, ay + u * sy
            lat = math.hypot(location.x - px, location.y - py)
            if best is None or lat < best:
                best, along, seg_best = lat, acc + u * seg, (ax, ay, sx / seg, sy / seg)
            acc += seg
            if acc > self.LOOKAHEAD:
                break
        if best is None:
            return None
        if corners:
            ax, ay, ux, uy = seg_best
            signed = [(c.x - ax) * (-uy) + (c.y - ay) * ux for c in corners]
            best = 0.0 if min(signed) < 0.0 < max(signed) else min(abs(d) for d in signed)
        return along, best

    def _held_by_signal(self):
        """An authorised signal ahead (a temporary light on red, an officer signalling stop) holds the ego: no bypass is
        started meanwhile (works-0001: the two-way bypass moved the route into the other lane before the red temporary
        light, which then lay 6 m off it, and the expert went round the works on red)."""
        return any(h.get('directing') and h.get('authorised', True) and h.get('instruction') == 'stop'
                   for h in getattr(CarlaDataProvider, 'corner_hazards', []))

    BLIND_VEHICLE_HAZARDS = ('dodgein', 'vmsqueue', 'transporter', 'peloton', 'sinkhole', 'wave_through', 'runaway', 'prioright', 'cutbend', 'flashamber', 'uturn', 'wrongway_rb')   # hazard sources whose vehicle the blind run does not see (only these: the
                                           # other specs' blind runs stay as gated)
    STUCK_S = 8.0             # s standing before a lane-change bypass that never starts gives way to an in-lane pass

    def _inlane_shift(self, first, last, wp, lateral):
        """Move the route away from an object that leaves room in the lane by just what the clearance needs; True if done."""
        if lateral is None:
            return False
        ego_half = self._vehicle.bounding_box.extent.y
        need = ego_half + self.CLEARANCE - lateral + 0.1          # how far the route must move away from it
        room = wp.lane_width / 2.0 - ego_half + self.INLANE_OVER_LINE_M
        if not 0.0 < need <= room:
            return False
        loc, c, r = first.get_location(), wp.transform.location, wp.transform.get_right_vector()
        side = 'right' if (loc.x - c.x) * r.x + (loc.y - c.y) * r.y > 0 else 'left'   # where the object is
        ppm = self.config.points_per_meter
        self._waypoint_planner.shift_route_around_actors(first, last, side, int(self.INLANE_TRANSITION_M * ppm),
                                                         need / wp.lane_width, int(self.INLANE_BEFORE_M * ppm),
                                                         int(self.BYPASS_AFTER_M * ppm))   # in route points, as PDM-Lite's own calls
        return True

    def _unstick_bypass(self, h, along):
        """A lane-change bypass (ParkedObstacle*) that has kept the ego standing STUCK_S near the object becomes an
        in-lane pass when the object leaves room in the lane. The lane shift is undone first: the
        in-lane one is measured from the lane's own route."""
        if h.get('bypass') not in ('ParkedObstacle', 'ParkedObstacleTwoWays') or h.get('_unstuck'):
            return
        now = CarlaDataProvider.get_world().get_snapshot().timestamp.elapsed_seconds
        if self._vehicle.get_velocity().length() > 0.3 or along > 25.0:
            h.pop('_standing_since', None)
            return
        if now - h.setdefault('_standing_since', now) < self.STUCK_S:
            return
        h['_unstuck'] = True
        actor, p = h['actor'], self._waypoint_planner
        i0 = int(p.route_index)
        i1 = min(len(p.route_points), i0 + int((along + 80.0) * self.config.points_per_meter))   # (the whole lane shift)
        res = self._hazard_distance_on_route(p.original_route_points[i0:i1], actor.get_location(),
                                             actor.bounding_box.get_world_vertices(actor.get_transform()))
        if res is None:
            return
        saved = p.route_points[i0:i1].copy()
        p.route_points[i0:i1] = p.original_route_points[i0:i1]
        wp = CarlaDataProvider.get_map().get_waypoint(actor.get_location())
        if res[1] > self._vehicle.bounding_box.extent.y + self.CLEARANCE:
            # it has come to rest clear of the lane's own route (rack-0006 at 0.6x: the kayak 1.6 m off it, the ego
            # stood 4 min for a lane change that never came): back on its lane, on past it
            h['bypass'] = 'Restored'
            return
        if not self._inlane_shift(actor, actor, wp, res[1]):
            p.route_points[i0:i1] = saved
            return
        CarlaDataProvider.active_scenarios[:] = [
            s for s in CarlaDataProvider.active_scenarios
            if not (s[0] == h['bypass'] and s[1] and getattr(s[1][0], 'id', None) == actor.id)]
        h['bypass'] = 'InLane'
        self.corner_log.append((getattr(self, 'step', -1), h.get('spec_id'), 'stuck: in-lane pass', round(along, 1),
                                round(res[1], 2)))

    def _register_bypass(self, h, lateral=None):
        """Hand a resting hazard to PDM-Lite's parked-obstacle handling, set up in setup(): 'ParkedObstacle' when the
        neighbouring lane runs the same way, 'ParkedObstacleTwoWays' (waits for a clear oncoming lane) otherwise.
        With CORNER_EXPERT_INLANE=1, an object that leaves room in the lane is first passed WITHIN it: the route moves
        away from it by just what the clearance needs ('InLane'), so no lane is crossed (centre-line bollards, medians
        and missing neighbour lanes stopped the full-lane bypass).
        A hazard with followers (people pushing a car) is bypassed as one group, from the first member met to the last.
        Returns what was registered, or None when there is no neighbouring driving lane."""
        actor = h['actor']
        first, last = actor, None
        group = [actor] + [f for f in h.get('followers', []) if f.is_alive]
        if len(group) > 1:   # e.g. a car and the people pushing it: one bypass, from the first one met to the last
            ego = self._vehicle.get_location()
            group.sort(key=lambda a: a.get_location().distance(ego))
            first, last = group[0], group[-1]
        wp = CarlaDataProvider.get_map().get_waypoint(actor.get_location())
        if self._inlane and self._inlane_shift(first, last, wp, lateral):
            return 'InLane'

        for side_lane, direction in ((wp.get_left_lane(), 'right'), (wp.get_right_lane(), 'left')):
            if side_lane is None or side_lane.lane_type != carla.LaneType.Driving:
                continue
            kind = 'ParkedObstacle' if side_lane.lane_id * wp.lane_id > 0 else 'ParkedObstacleTwoWays'
            CarlaDataProvider.active_scenarios.append((kind, [first, last, direction, False, 1e9, 1e9, False]))
            return kind
        return None

    def _manage_route_obstacle_scenarios(self, target_speed, ego_speed, route_waypoints, list_vehicles, route_points):
        ts, keep_driving, reduced = super()._manage_route_obstacle_scenarios(target_speed, ego_speed, route_waypoints,
                                                                            list_vehicles, route_points)
        if keep_driving and not self._blind and any(h.get('bypass') for h in getattr(CarlaDataProvider, 'corner_hazards', [])):
            ts = min(ts, self.PASS_SPEED)     # passing a fallen object: slowly
        return ts, keep_driving, reduced

    def ego_agent_affected_by_red_light(self, ego_vehicle_location, ego_vehicle_speed, distance_to_traffic_light,
                                        next_traffic_light, route_points, target_speed):
        # PDM-Lite stops for any light that is not green, so a dark one (Off) held it at the stop line for good. A dark
        # signal is no signal: drive on as through an unsignalised junction (the blind baseline too, as a policy that
        # reads a dark light as no light); the expert's yield to the crossing car is in get_brake_and_target_speed.
        if next_traffic_light is not None and next_traffic_light.state == carla.TrafficLightState.Off:
            next_traffic_light = None
        # heads flashing amber (flashamber): out of service, no signal either; at the amber phase PDM-Lite would brake
        # for it, at the dark one drive on (the give-way is the family's expert)
        if next_traffic_light is not None and any(next_traffic_light.id in (h.get('flashing_ids') or ())
                                                  for h in getattr(CarlaDataProvider, 'corner_hazards', [])):
            next_traffic_light = None
        # an officer at this light's junction waving the ego on: his signal overrules the light (category 3, waved
        # through a red light); his stop on green is handled with the other hand signals in get_brake_and_target_speed
        if next_traffic_light is not None and not self._blind and self._waved_through(next_traffic_light):
            next_traffic_light = None
        return super().ego_agent_affected_by_red_light(ego_vehicle_location, ego_vehicle_speed, distance_to_traffic_light,
                                                       next_traffic_light, route_points, target_speed)

    def forecast_walkers(self, actors, ego_vehicle_location, number_of_future_frames):
        """PDM-Lite's pedestrian forecast, without the people directing traffic: an officer stands where he is (his
        signals are obeyed in get_brake_and_target_speed). Forecast at PDM-Lite's minimum walking speed, an officer on
        the kerb line of a narrow road (Town02) held the expert for good after he waved it on (policej-0006, 4 Dec)."""
        bbs, ids = super().forecast_walkers(actors, ego_vehicle_location, number_of_future_frames)
        skip = {h['actor'].id for h in getattr(CarlaDataProvider, 'corner_hazards', [])
                if h.get('directing') and h.get('actor') is not None and h['actor'].type_id.startswith('walker')}
        if not skip:
            return bbs, ids
        keep = [i for i, w in enumerate(ids) if w not in skip]
        return [bbs[i] for i in keep], [ids[i] for i in keep]

    def _waved_through(self, light):
        """An officer directing this light's junction currently signals go."""
        for h in getattr(CarlaDataProvider, 'corner_hazards', []):
            if not (h.get('directing') and h.get('authorised', True) and h.get('instruction') == 'go'
                    and h.get('junction_id') is not None):
                continue
            for w in light.get_affected_lane_waypoints():
                for n in w.next(8.0):
                    if n.is_junction and n.get_junction().id == h['junction_id']:
                        return True
        return False

    def run_step(self, input_data, timestamp, sensors=None, plant=False):
        control = super().run_step(input_data, timestamp, sensors, plant)
        if getattr(self, '_park_reverse', False) and not self._blind:
            # making room for a car parking ahead: straight back, slowly (PDM-Lite has no reverse gear of its own)
            v = self._vehicle.get_velocity().length()
            control = carla.VehicleControl(throttle=0.0 if v > 0.9 else 0.4, steer=0.0, brake=0.0, reverse=True)
        return control

    def _follow_works_markings(self):
        """Move the route onto the lane the yellow works markings give (once per shift): from the taper's start the route
        eases over to the neighbouring lane's centre within taper_m (PDM-Lite's smooth transition), stays there until
        `end` (or the route's end), eases back over taper_m before it."""
        p = getattr(self, '_waypoint_planner', None)
        if p is None or not hasattr(p, 'route_points'):
            return
        for w in getattr(CarlaDataProvider, 'corner_works', []):
            key = (w.get('spec_id'), w.get('id'))
            if key in self._works_done:
                continue
            self._works_done.add(key)
            n = len(p.route_points)
            i0 = p.get_closest_route_index(p.route_index, w['start'])
            i1 = n if w.get('end') is None else min(n, p.get_closest_route_index(i0, w['end']))
            ramp = max(1, int(float(w['taper_m']) * p.points_per_meter))
            moved = 0
            for idx in range(i0, i1):
                wp = p.route_waypoints[idx]
                nb = wp.get_right_lane() if w.get('side', 'right') == 'right' else wp.get_left_lane()
                # (oncoming: an overtake into the clear opposite lane, OvertakeSlowLead; else same-direction lanes only)
                if nb is None or nb.lane_type != carla.LaneType.Driving or (nb.lane_id * wp.lane_id < 0 and not w.get('oncoming')):
                    continue
                f = p._smooth_transition(min(1.0, (idx - i0) / ramp))
                if i1 < n:
                    f = min(f, p._smooth_transition(min(1.0, (i1 - idx) / ramp)))
                q = nb.transform.location
                base = p.original_route_points[idx]
                p.route_points[idx] = f * np.array([q.x, q.y, q.z]) + (1.0 - f) * base
                moved += 1
            self.corner_log.append((getattr(self, 'step', -1), w.get('spec_id'), 'works shift', i0, i1, moved))
            if self._debug:
                print('[corner_expert] works shift {}: route points {}..{} moved {} ({} m taper)'.format(
                    w.get('id'), i0, i1, moved, w['taper_m']), flush=True)

    def get_brake_and_target_speed(self, plant, route_points, distance_to_next_traffic_light, next_traffic_light,
                                   distance_to_next_stop_sign, next_stop_sign, vehicle_list, actor_list,
                                   initial_target_speed, speed_reduced_by_obj):
        if self._blind:   # blind to the hazard: a hazard that is a vehicle is not in its vehicle list either (dodgein's
            # cut-in car: PDM-Lite's own car following braked for it, so the blind run never met the hazard; 4 Dec)
            hz = {i for h in getattr(CarlaDataProvider, 'corner_hazards', [])
                  if h.get('source') in self.BLIND_VEHICLE_HAZARDS for i in [h.get('actor_id')] + list(h.get('blind_ids') or [])}
            # (blind_ids: vmsqueue's whole queue and the crashed cars)
            vehicle_list = [v for v in vehicle_list if v.id not in hz]
        brake, target_speed, speed_reduced_by_obj = super().get_brake_and_target_speed(
            plant, route_points, distance_to_next_traffic_light, next_traffic_light, distance_to_next_stop_sign,
            next_stop_sign, vehicle_list, actor_list, initial_target_speed, speed_reduced_by_obj)
        if self._blind:
            # The bike-box baseline obeys the red light at the ordinary stop line, overlooking the advanced line.
            for h in getattr(CarlaDataProvider, 'corner_hazards', []):
                if h.get('source') == 'bike_box':
                    target_speed, brake, speed_reduced_by_obj = families.EXPERT['bike_box'](
                        self, h, route_points, target_speed, brake, speed_reduced_by_obj)
            return brake, target_speed, speed_reduced_by_obj
        self._follow_works_markings()
        self._park_reverse = False
        for h in getattr(CarlaDataProvider, 'corner_hazards', []):   # courtesy: room for the car ahead to park
            if h.get('source') != 'park_ahead' or h.get('state') not in ('signal', 'parking'):
                continue
            gap = h.get('gap_m')
            self._park_reverse = h.get('state') == 'signal' and gap is not None and gap < float(h.get('room_m', 7.0)) + 0.6
            target_speed, brake = 0.0, True
            speed_reduced_by_obj = [0.0, h.get('blueprint'), h.get('actor_id'), gap if gap is not None else 0.0]
            self.corner_log.append((getattr(self, 'step', -1), h.get('spec_id'), 'park room', gap, self._park_reverse))
        for h in getattr(CarlaDataProvider, 'corner_hazards', []):   # a warning (a triangle): slow down for what it warns of
            wa = h.get('warn_at')
            if wa is None or h.get('warn_passed') or h.get('actor') is None:
                continue
            hz = self._hazard_distance_on_route(route_points, h['actor'].get_location())
            if hz is None or hz[0] < -3.0 or (hz[0] < 3.0 and hz[1] > 3.0):
                h['warn_passed'] = hz is not None and hz[0] < 3.0
                continue
            cue = self._hazard_distance_on_route(route_points, wa)
            if cue is not None and cue[0] <= self.WARN_M and self.WARN_SPEED < target_speed:
                target_speed = self.WARN_SPEED
                speed_reduced_by_obj = [self.WARN_SPEED, 'warning', h.get('actor_id'), cue[0]]
                self.corner_log.append((getattr(self, 'step', -1), h.get('spec_id'), 'warned', round(cue[0], 1), round(hz[0], 1)))
        for w in getattr(CarlaDataProvider, 'corner_works', []):   # the works zone's speed, from slow_from on
            a, b = w.get('slow_from'), w['start']
            if a is None or w.get('speed_ms') is None:
                continue
            fx, fy = b.x - a.x, b.y - a.y
            loc = self._vehicle.get_location()
            if (loc.x - a.x) * fx + (loc.y - a.y) * fy > 0.0 and float(w['speed_ms']) < target_speed:
                target_speed = float(w['speed_ms'])
                speed_reduced_by_obj = [target_speed, 'works', None, 0.0]
        for h in getattr(CarlaDataProvider, 'corner_hazards', []):
            cue = h.get('cue')
            if cue is not None and cue.get('onset_frame') is not None and not h.get('anticipation_passed') \
                    and not h.get('cue_seen'):
                # only once the ball is out in the road, where a driver sees it (within 2.5 m of the route): from its
                # onset, still behind the parked van, the expert crawled before anything could be seen
                ca = cue.get('actor')
                try:
                    seen = ca is not None and self._hazard_distance_on_route(route_points, ca.get_location())
                    h['cue_seen'] = bool(seen and seen[1] < 2.5)
                except RuntimeError:
                    h['cue_seen'] = True
            if cue is not None and h.get('cue_seen') and not h.get('anticipation_passed'):
                # a ball has rolled into the street: a child may run out after it (category 5). Crawl past the point
                # the child would cross at, braking to ANTICIPATE_SPEED within 8 m of it (the hazard's own rule below
                # then stops for the child once it moves)
                tf = self._vehicle.get_transform()
                f, il = tf.get_forward_vector(), h['impact']
                ahead = (il.x - tf.location.x) * f.x + (il.y - tf.location.y) * f.y
                if ahead < -2.0:
                    h['anticipation_passed'] = True
                elif ahead < self.ANTICIPATE_M:
                    v_cap = self.ANTICIPATE_SPEED
                    if v_cap < target_speed:
                        target_speed = v_cap
                        speed_reduced_by_obj = [v_cap, 'anticipation', h.get('actor_id'), ahead]
                    v = self._vehicle.get_velocity().length()
                    if v > v_cap + 0.5 and v * v - v_cap * v_cap > 2.0 * self.DECEL * max(ahead - 8.0, 0.1):
                        brake = True
                    self.corner_log.append((getattr(self, 'step', -1), h.get('spec_id'), 'anticipate', round(ahead, 1), round(v_cap, 2)))
            fam = families.EXPERT.get(h.get('source')) if families is not None else None
            if fam is not None:   # a family's own rule (None: the generic logic below handles it)
                out = fam(self, h, route_points, target_speed, brake, speed_reduced_by_obj)
                if out is not None:
                    target_speed, brake, speed_reduced_by_obj = out
                    continue
            if h.get('source') in ('park_ahead', 'moveover', 'lane_signals'):   # (lane_signals: the gantry's shift)   # handled above (room to park; the move-over shift in
                continue                                         # corner_works): the officer stands off the ego's lane
            if h.get('directing'):   # a person giving hand signals (category 3): obey, never bypass
                if h.get('instruction') == 'stop' and h.get('authorised', True):   # (a distractor: ignored)
                    # stop_at: where to stop for it on the ego's lane (a temporary light on the verge), else the person
                    res = self._hazard_distance_on_route(route_points, h.get('stop_at') or h['actor'].get_location())
                    if res is not None and res[0] > 0.0:
                        gap = res[0] - self._vehicle.bounding_box.extent.x - self.SIGNAL_STOP_MARGIN
                        v_allowed = math.sqrt(max(0.0, 2.0 * self.DECEL * gap))
                        if v_allowed < target_speed:
                            target_speed = v_allowed
                            speed_reduced_by_obj = [v_allowed, h.get('blueprint'), h.get('actor_id'), res[0]]
                        v = self._vehicle.get_velocity().length()
                        if gap <= 1.0 or (v > 0.5 and v * v / (2.0 * max(gap, 0.1)) > self.DECEL):
                            brake = True
                        self.corner_log.append((getattr(self, 'step', -1), h.get('spec_id'), 'signal stop', round(res[0], 1), round(v_allowed, 2)))
                continue
            if h.get('source') == 'keep_clear':   # courtesy: no entering a junction whose exit is blocked (box junction)
                # (KeepClearOracle publishes 'blocked' and 'ego_inside' each tick; once inside, carry on out of it)
                if h.get('blocked') and not h.get('ego_inside'):
                    res = self._hazard_distance_on_route(route_points, h['entry_loc'])
                    if res is not None and res[0] > 0.0:
                        # behind the stop line: at YIELD_MARGIN (3 m) the ego stood past it on keepclear-0004, out of
                        # its light's reach, and drove off on red when the queue cleared during the cross street's green
                        gap = res[0] - self._vehicle.bounding_box.extent.x - self.KEEP_CLEAR_MARGIN
                        v_allowed = math.sqrt(max(0.0, 2.0 * self.DECEL * gap))
                        if v_allowed < target_speed:
                            target_speed = v_allowed
                            speed_reduced_by_obj = [v_allowed, 'keep_clear', None, res[0]]
                        v = self._vehicle.get_velocity().length()
                        if gap <= 1.0 or (v > 0.5 and v * v / (2.0 * max(gap, 0.1)) > self.DECEL):
                            brake = True
                        self.corner_log.append((getattr(self, 'step', -1), h.get('spec_id'), 'keep clear', round(res[0], 1), round(v_allowed, 2)))
                continue
            if h.get('source') == 'junction_cross':   # a car crossing a dark junction: yield at the entry, then go
                waiting_for_stop = h.get('stop_before_entry') and h.get('onset_frame') is None
                if (h.get('state') != 'moving' and not waiting_for_stop) or h.get('cleared') or h.get('yield_at') is None:
                    continue
                car = h['actor']
                d = car.get_location().distance(h['impact'])
                h['_dmin'] = min(h.get('_dmin', d), d)
                # through: past its closest approach to the ego's path, and either its box is clear of the ego's path
                # (crossed it, or turned into the other lanes) or it drives ahead the ego's way (PDM-Lite follows it).
                # Only past the closest approach, a car still turning across the ego's lane met the ego at TTC 0.7 s.
                through = False
                if d > h['_dmin'] + 0.5:
                    box = self._hazard_distance_on_route(route_points, car.get_location(),
                                                         car.bounding_box.get_world_vertices(car.get_transform()))
                    cf, ef = car.get_transform().get_forward_vector(), self._vehicle.get_transform().get_forward_vector()
                    through = (box is None or box[1] > self._vehicle.bounding_box.extent.y + self.CLEARANCE + self.CLEAR_SIDE_M
                               or cf.x * ef.x + cf.y * ef.y > 0.87)
                # stopped for STILL_TICKS: it is not coming (stuck); PDM-Lite treats it as any other car
                h['_still'] = h.get('_still', 0) + 1 if not waiting_for_stop and car.get_velocity().length() < 0.5 else 0
                if not waiting_for_stop and (through or h['_still'] > self.STILL_TICKS):
                    h['cleared'] = True
                    continue
                res = self._hazard_distance_on_route(route_points, h['yield_at'])
                if res is None or res[1] > 1.0:   # the entry is behind: the ego is in the junction already
                    continue
                gap = res[0] - self._vehicle.bounding_box.extent.x - self.YIELD_MARGIN
                v_allowed = math.sqrt(max(0.0, 2.0 * self.DECEL * gap))
                if v_allowed < target_speed:
                    target_speed = v_allowed
                    speed_reduced_by_obj = [v_allowed, h.get('blueprint'), h.get('actor_id'), res[0]]
                v = self._vehicle.get_velocity().length()
                if gap <= 1.0 or (v > 0.5 and v * v / (2.0 * max(gap, 0.1)) > self.DECEL):
                    brake = True
                self.corner_log.append((getattr(self, 'step', -1), h.get('spec_id'), 'yield', round(res[0], 1), round(d, 1)))
                continue
            if h.get('source') == 'overtake':   # an oncoming car pulling out to overtake, into the ego's lane
                if h.get('state') != 'moving':  # (before it pulls out, and once back in its own lane: traffic)
                    continue
                car = h['actor']
                res = self._hazard_distance_on_route(route_points, car.get_location(),
                                                     car.bounding_box.get_world_vertices(car.get_transform()))
                if res is None or res[0] <= 0.0:
                    continue
                # stop now, as early as comfortable: it closes at its own speed too, so a stop point before where it is
                # now comes too late (the expert braked 2.3 s after it pulled out and it hit the stopped ego, overtake-0001)
                target_speed = 0.0
                speed_reduced_by_obj = [0.0, h.get('blueprint'), h.get('actor_id'), res[0]]
                v = self._vehicle.get_velocity().length()
                closing = v + max(0.0, car.get_velocity().length())
                if v > 0.5 and (res[0] - self._vehicle.bounding_box.extent.x) / max(closing, 0.1) < 6.0:
                    brake = True
                self.corner_log.append((getattr(self, 'step', -1), h.get('spec_id'), 'overtake', round(res[0], 1), round(res[1], 2)))
                continue
            if h.get('yield_crossing') and h.get('state') == 'moving' and not h.get('cleared'):
                # a road user crossing as a prop (a wheelchair with its rider): stop before where it crosses the route
                # until it is clear of the ego's path; its resting point lies across the road, so the falling-object
                # logic below would ignore it and PDM-Lite brakes late for the seated walker (closest call 0.83 s)
                actor, start, rest = h['actor'], h['start'], h['rest']
                L = max(0.1, math.hypot(rest.x - start.x, rest.y - start.y))
                ux, uy = (rest.x - start.x) / L, (rest.y - start.y) / L
                loc = actor.get_location()
                prog = (loc.x - start.x) * ux + (loc.y - start.y) * uy
                pc = (h['impact'].x - start.x) * ux + (h['impact'].y - start.y) * uy
                if prog > pc + self.CROSS_CLEAR_M:
                    h['cleared'] = True
                    continue
                res = self._hazard_distance_on_route(route_points, h['impact'])
                if res is None or res[0] <= 0.0:
                    continue
                gap = res[0] - self._vehicle.bounding_box.extent.x - self.STOP_MARGIN
                v_allowed = math.sqrt(max(0.0, 2.0 * self.COMFORT_DECEL * max(gap, 0.0)))
                if v_allowed < target_speed:
                    target_speed = v_allowed
                    speed_reduced_by_obj = [v_allowed, h.get('blueprint'), h.get('actor_id'), res[0]]
                v = self._vehicle.get_velocity().length()
                if gap <= 1.0 or (v > 0.5 and v * v / (2.0 * max(gap, 0.1)) > self.DECEL):
                    brake = True
                continue
            if h.get('source') == 'surface':   # a slippery patch (oil, ice): be at its safe speed before it, hold it across
                # passed once its REAR has left the patch (its centre past the end plus its half length and 2 m): with
                # the centre alone it sped up to the dry bend's speed with its rear wheels still on the oil, mid-way
                # round slick-0021's 76 deg bend, and slid 14 deg (15 Dec)
                if not h.get('passed') and h.get('entered') and \
                        self._vehicle.get_location().distance(h['patch_start']) > \
                        float(h.get('patch_len_m', 24.0)) + self._vehicle.bounding_box.extent.x + 2.0:
                    h['passed'] = True   # the route lookup below never says 'behind' once the end drops out of the route
                    # ahead (slick-0042 kept accelerating to 20 m/s in its bend, 27 Nov); the monitor's 'entered' does
                if os.environ.get('CORNER_TRACE') and getattr(self, 'step', 0) % 20 == 0:
                    print('[expert slick] step {} entered {} passed {} to_end {:.1f} target {:.1f}'.format(
                        getattr(self, 'step', -1), h.get('entered'), h.get('passed'),
                        self._vehicle.get_location().distance(h['patch_end']), target_speed), flush=True)
                if h.get('passed'):   # then the rest of the bend at a dry bend's speed (scenario: bend_turn_deg over 30 m)
                    turn = float(h.get('bend_turn_deg') or 0.0)   # as far as the monitor watches (its own measure: along
                    loc, st, f = self._vehicle.get_location(), h['patch_start'], h['fwd']   # the patch's heading)
                    along = (loc.x - st.x) * f.x + (loc.y - st.y) * f.y
                    watch = float(h.get('patch_len_m', 24.0)) + float((h.get('cfg') or {}).get('watch_after_m', self.SLICK_AFTER_M)) + 5.0
                    if turn > 1.0 and along < watch:
                        v_bend = math.sqrt(self.DRY_BEND_ACCEL / (math.radians(turn) / 30.0))
                        if v_bend < target_speed:
                            target_speed = v_bend
                            speed_reduced_by_obj = [v_bend, h.get('blueprint'), h.get('actor_id'), 0.0]
                    continue
                end = self._hazard_distance_on_route(route_points, h['patch_end'])
                start = self._hazard_distance_on_route(route_points, h['patch_start'])
                if end is None or end[1] > 3.0 or end[0] <= 0.0:   # not on the route ahead, or behind the ego
                    # behind it only when it is near the route too: a far patch projects onto the start of the remaining
                    # route where the road curves away first, at <= 0 m but metres to the side (slick-0048 was 'passed'
                    # 260 m before it and entered at 18.8 m/s, 28 Nov)
                    if end is not None and end[0] <= 0.0 and end[1] <= 3.0:
                        h['passed'] = True
                    continue
                front = self._vehicle.bounding_box.extent.x
                # stopped traffic on or just past the patch (the scenario's own cars, a jam): stop behind it as if
                # braking on the patch the whole way
                for car in CarlaDataProvider.get_world().get_actors().filter('vehicle.*'):
                    if car.attributes.get('role_name') != 'corner_scenery' or car.get_velocity().length() > 1.0:
                        continue
                    box = self._hazard_distance_on_route(route_points, car.get_location(),
                                                         car.bounding_box.get_world_vertices(car.get_transform()))
                    if box is None or box[0] <= 0.0 or box[0] > 80.0 or box[1] > self._vehicle.bounding_box.extent.y + 0.5:
                        continue
                    room = box[0] - front - self.SLICK_STOP_GAP_M
                    v_stop = math.sqrt(2.0 * self.SLICK_STOP_DECEL * max(0.0, room))
                    if v_stop < target_speed:
                        target_speed = v_stop
                        speed_reduced_by_obj = [v_stop, car.type_id, car.id, box[0]]
                    v = self._vehicle.get_velocity().length()
                    if room <= 0.5 or (v > 0.3 and v * v / (2.0 * max(room, 0.1)) > self.SLICK_STOP_DECEL):
                        brake = True
                v_safe = float(h.get('safe_speed_ms', 6.0))
                gap = (start[0] if start is not None else 0.0) - front - self.SLICK_MARGIN_M
                v_allowed = math.sqrt(v_safe * v_safe + 2.0 * self.COMFORT_DECEL * max(0.0, gap))
                if v_allowed < target_speed:
                    target_speed = v_allowed
                    speed_reduced_by_obj = [v_allowed, h.get('blueprint'), h.get('actor_id'), max(0.0, gap)]
                self.corner_log.append((getattr(self, 'step', -1), h.get('spec_id'), 'slick', round(gap, 1), round(v_allowed, 2)))
                continue
            # gone: its actor no longer exists; driving: a car that reversed out and drives off ahead, or an overtaker back in
            # its own lane (traffic PDM-Lite handles); parked: a reversing car back in its spot
            if h.get('drivable') or h.get('state') in ('armed', 'gone', 'driving', 'parked'):
                continue
            actor = h['actor']
            if h.get('state') in ('resting', 'standing'):   # the real box where it lies (or stands: a pusher)
                res = self._hazard_distance_on_route(
                    route_points, actor.get_location(), actor.bounding_box.get_world_vertices(actor.get_transform()))
            else:                               # still falling: where it will rest, as a disc of its largest size
                res = self._hazard_distance_on_route(route_points, h['rest'])
                if res is not None:
                    e = actor.bounding_box.extent
                    res = (res[0], max(0.0, res[1] - max(e.x, e.y, e.z)))
            if res is None:
                continue
            along, lateral = res
            if self._debug and self._dbg_n % 10 == 9:
                print('[corner_expert] hazard along={:.1f} lateral={:.2f} blocking={:.2f}'.format(
                    along, lateral, self._vehicle.bounding_box.extent.y + self.CLEARANCE), flush=True)
            if along <= 0.0:
                continue
            v_now = self._vehicle.get_velocity().length()
            zone = max(self.PASS_ZONE_M, (v_now ** 2 - self.PASS_SPEED ** 2) / (2.0 * self.COMFORT_DECEL) + 10.0)
            if h.get('bypass') and along < zone and target_speed > self.PASS_SPEED:   # pass it slowly
                target_speed = self.PASS_SPEED
                speed_reduced_by_obj = [self.PASS_SPEED, h.get('blueprint'), h.get('actor_id'), along]
            blocking = self._vehicle.bounding_box.extent.y + self.CLEARANCE
            self._unstick_bypass(h, along)   # (a lane-change bypass moved the route off it: checked before `blocking`)
            if lateral > blocking:
                continue
            if h.get('state') == 'resting' and 'bypass' not in h and not self._held_by_signal():
                h['bypass'] = self._register_bypass(h, lateral)
            front = self._vehicle.bounding_box.extent.x
            if 'two_way' not in h:
                wp = CarlaDataProvider.get_map().get_waypoint(h['rest'])
                nb = [l for l in (wp.get_left_lane(), wp.get_right_lane()) if l is not None and l.lane_type == carla.LaneType.Driving]
                h['two_way'] = bool(nb) and all(l.lane_id * wp.lane_id < 0 for l in nb)
            gap = along - front - (self.STOP_MARGIN_TWO_WAYS if h['two_way'] else self.STOP_MARGIN)
            v_allowed = math.sqrt(max(0.0, 2.0 * self.DECEL * gap))
            if v_allowed < target_speed:
                target_speed = v_allowed
                speed_reduced_by_obj = [v_allowed, h.get('blueprint'), h.get('actor_id'), along]
            v = self._vehicle.get_velocity().length()
            if gap <= 1.0 or (v > 0.5 and v * v / (2.0 * max(gap, 0.1)) > self.DECEL):
                brake = True     # comfortable braking cannot stop it in time: full brake
            self.corner_log.append((getattr(self, 'step', -1), h.get('spec_id'), round(along, 1), round(lateral, 2), round(v_allowed, 2)))
        if self._debug:
            self._dbg_n += 1
            if self._dbg_n % 10 == 0:
                for h in getattr(CarlaDataProvider, 'corner_hazards', []):
                    print('[corner_expert] state={} bypass={} target={:.2f} brake={} v={:.2f} route_idx={}'.format(
                        h.get('state'), h.get('bypass'), target_speed, brake, self._vehicle.get_velocity().length(),
                        getattr(self._waypoint_planner, 'route_index', None)), flush=True)
        return brake, target_speed, speed_reduced_by_obj
