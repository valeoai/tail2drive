"""
Leaderboard entry point of every Tail2Drive run: applies Tail2Drive's runtime fixes to Bench2Drive's code, then runs
leaderboard_evaluator.py as if it were the script started.

    python3 gates/lb_entry.py <path to leaderboard_evaluator.py> --routes=... (the evaluator's own arguments)

run_gates.run_route starts the evaluator through it (so do render_clips.py and speed_gate.py, which call run_route).
The fixes make the new CARLA 1.0 maps (Town_C, Eixample) run without touching the port tree (rvla_carla10): they are
patched in when their module is imported, in this process only, and are no-ops on Town01-15.

1. scenario_runner's RunningRedLightTest.get_traffic_light_waypoints walks each light's lanes forward with
   `wpx.next(0.5)[0]`: on Town_C, light 109 at (1057, -51) feeds a dead-end lane (road 112, lane 1) whose last waypoint
   has no successor, the list is empty, and every Town_C route crashed at setup (the criterion scans every light of the
   map). Patched: an empty list ends the walk, as the loop's own `None` test meant to.
2. PDM-Lite's PrivilegedRoutePlanner.compute_speed_limits loads team_code/speed_limits/<town>_speed_limits.npy, which the
   port tree has for Town01-15 only. When that file is missing it now reads this repository's expert/speed_limits/
   (made with gates/compute_speed_limits.py on a CARLA 1.0 server); with the file present, the stock method runs as is.
"""
import importlib.abc
import importlib.util
import json
import os
import runpy
import sys

from policy_film import capture_policy_camera
from traffic_contact import VehicleContactAudit

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository root
SPEED_LIMITS_DIR = os.path.join(HERE, 'expert', 'speed_limits')


def _patch_atomic_criteria(mod):
    cls = getattr(mod, 'RunningRedLightTest', None)
    if cls is None or getattr(cls.get_traffic_light_waypoints, '_corner_patched', False):
        return
    carla, np = mod.carla, mod.np

    def get_traffic_light_waypoints(self, traffic_light):
        """Stock body (atomic_criteria.py), except an empty `next()` (a dead-end lane) ends the walk."""
        base_transform = traffic_light.get_transform()
        base_rot = base_transform.rotation.yaw
        area_loc = base_transform.transform(traffic_light.trigger_volume.location)
        area_ext = traffic_light.trigger_volume.extent
        x_values = np.arange(-0.9 * area_ext.x, 0.9 * area_ext.x, 1.0)
        area = []
        for x in x_values:
            point = self.rotate_point(carla.Vector3D(x, 0, area_ext.z), base_rot)
            area.append(area_loc + carla.Location(x=point.x, y=point.y))
        ini_wps = []
        for pt in area:
            wpx = self._map.get_waypoint(pt)
            if not ini_wps or ini_wps[-1].road_id != wpx.road_id or ini_wps[-1].lane_id != wpx.lane_id:
                ini_wps.append(wpx)
        wps = []
        for wpx in ini_wps:
            while not wpx.is_intersection:
                nxt = wpx.next(0.5)
                next_wp = nxt[0] if nxt else None
                if next_wp and not next_wp.is_intersection:
                    wpx = next_wp
                else:
                    break
            wps.append(wpx)
        return area_loc, wps

    get_traffic_light_waypoints._corner_patched = True
    cls.get_traffic_light_waypoints = get_traffic_light_waypoints


def _patch_route_planner(mod):
    cls = getattr(mod, 'PrivilegedRoutePlanner', None)
    if cls is None or getattr(cls.compute_speed_limits, '_corner_patched', False):
        return
    stock = cls.compute_speed_limits

    def compute_speed_limits(self, carla_map):
        from srunner.tools.carla_compat import route_town
        town = route_town(carla_map.name.split('/')[-1])
        stock_file = os.path.join(os.path.dirname(mod.__file__), 'speed_limits', town + '_speed_limits.npy')
        ours = os.path.join(SPEED_LIMITS_DIR, town + '_speed_limits.npy')
        if os.path.exists(stock_file) or not os.path.exists(ours):
            return stock(self, carla_map)   # Town01-15 (and an unknown map fails as before)
        # the stock method builds its path from the module's __file__: point it at this repository's folder for this call
        real = mod.__file__
        mod.__file__ = os.path.join(SPEED_LIMITS_DIR, os.pardir, 'privileged_route_planner.py')
        try:
            return stock(self, carla_map)
        finally:
            mod.__file__ = real

    compute_speed_limits._corner_patched = True
    cls.compute_speed_limits = compute_speed_limits


def _patch_score_trace(mod):
    if os.environ.get('CORNER_SCORE_TRACE') != '1':
        return
    tick = mod.ScenarioManager._tick_scenario
    path = os.path.join(os.environ['SAVE_PATH'], 'score_trace.jsonl')
    traffic_audit = VehicleContactAudit()

    def tick_with_score(self):
        frame_before = mod.GameTime.get_frame()
        tick(self)
        frame = mod.GameTime.get_frame()
        if frame == frame_before:
            return
        stats = self._statistics_manager
        stats.compute_route_statistics(self.route_index)
        record = stats._results.checkpoint.records[self.route_index]
        ego_vehicle = self.ego_vehicles[0]
        ego = ego_vehicle.get_location()
        speed = ego_vehicle.get_velocity().length()
        collision_messages = [
            message for name, messages in record.infractions.items() if name.startswith('collisions')
            for message in messages
        ]
        hazards = getattr(mod.CarlaDataProvider, 'corner_hazards', ())
        hazard_ids = {actor_id for h in hazards for actor_id in (h.get('actor_id'), *(h.get('also_ids') or ()))}
        traffic_contacts = traffic_audit.observe(mod.CarlaDataProvider.get_world(), ego_vehicle, frame, hazard_ids)
        oracles = [hazard['oracle'] for hazard in hazards if hazard.get('oracle')]
        disobeyed = any(
            (oracle.get('given') or oracle.get('go_given')) and oracle.get('obeyed') is False
            and (oracle.get('decided') or oracle.get('passed_during_stop') or oracle.get('violation_frame') is not None)
            for oracle in oracles
        )
        with open(path, 'a') as trace:
            trace.write(json.dumps({
                'frame': frame, 'completion': record.scores['score_route'],
                'carla_penalty': record.scores['score_penalty'], 'ego_xyz': [ego.x, ego.y, ego.z],
                'game_time_s': mod.GameTime.get_time(), 'ego_speed_ms': speed,
                'collision_messages': collision_messages, 'disobeyed': disobeyed, 'oracles': oracles,
                'traffic_contacts': traffic_contacts,
                'hazard_actors': [{'id': h.get('actor_id'), 'related_ids': h.get('also_ids') or []}
                                  for h in hazards if h.get('actor_id') is not None and h.get('also_ids')],
            }, default=str) + '\n')

    mod.ScenarioManager._tick_scenario = tick_with_score


_PATCHES = {'srunner.scenariomanager.scenarioatomics.atomic_criteria': _patch_atomic_criteria,
            'leaderboard.scenarios.scenario_manager': _patch_score_trace,
            'leaderboard.envs.sensor_interface': capture_policy_camera,
            'privileged_route_planner': _patch_route_planner,
            'team_code.privileged_route_planner': _patch_route_planner}


class _PatchOnImport(importlib.abc.MetaPathFinder):
    """Finds the patched modules through the other finders, then patches each right after it executes."""

    def find_spec(self, name, path, target=None):
        if name not in _PATCHES:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, 'find_spec'):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None and spec.loader is not None and hasattr(spec.loader, 'exec_module'):
                loader, patch = spec.loader, _PATCHES[name]

                class _Loader(importlib.abc.Loader):
                    def create_module(self, s):
                        return loader.create_module(s)

                    def exec_module(self, module):
                        loader.exec_module(module)
                        patch(module)

                spec.loader = _Loader()
                return spec
            if spec is not None:
                return spec
        return None


def install():
    if not any(isinstance(f, _PatchOnImport) for f in sys.meta_path):
        sys.meta_path.insert(0, _PatchOnImport())


if __name__ == '__main__':
    evaluator = os.path.abspath(sys.argv[1])
    install()
    sys.argv = [evaluator] + sys.argv[2:]
    sys.path[0] = os.path.dirname(evaluator)   # what `python3 leaderboard_evaluator.py` would have
    runpy.run_path(evaluator, run_name='__main__')
