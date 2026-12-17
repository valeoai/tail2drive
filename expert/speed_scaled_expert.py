"""
The corner expert (expert/corner_expert.py) cruising at CORNER_SPEED_SCALE times its usual speed, for the speed gate
(gates/speed_gate.py): does the scenario's event still come at the right moment for an ego that drives slower or
faster than the expert does? Run as a custom agent (run_gates.run_route agent='custom', CB_AGENT=<this file>), blind or
not (CORNER_EXPERT_BLIND as usual).

PDM-Lite cruises at min(speed limit x ratio_target_speed_limit (0.72), 72 km/h), at most max_speed_in_junction (64 km/h)
near junctions (autopilot.py run_step, config.py). Scaled here: the ratio and the junction speed, and the 72 km/h cap
(a scale above 1 would otherwise not be faster on roads above 100 km/h). Only the cruise speed: every speed the expert
derives for a hazard (stopping profiles, passing speed, warnings) keeps its own value, so 1.3x does not brake later
than it can.
"""
import os

from corner_expert import CornerExpert

CAP_MS = 72.0 / 3.6   # autopilot.run_step's literal cap


def get_entry_point():
    return 'SpeedScaledExpert'


class SpeedScaledExpert(CornerExpert):

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index, traffic_manager)
        self._speed_scale = float(os.environ.get('CORNER_SPEED_SCALE') or 1.0)
        self.config.ratio_target_speed_limit *= self._speed_scale
        self.config.max_speed_in_junction *= self._speed_scale
        print('SpeedScaledExpert: cruise x{:.2f} (ratio {:.3f} of the limit, junctions {:.1f} m/s)'.format(
            self._speed_scale, self.config.ratio_target_speed_limit, self.config.max_speed_in_junction), flush=True)

    def _init(self, hd_map):
        super()._init(hd_map)
        s = self._speed_scale
        if s <= 1.0:
            return
        planner, ctl = self._waypoint_planner, self._longitudinal_controller
        plan_step, gtb = planner.run_step, ctl.get_throttle_and_brake
        last = {'limit': None}

        def run_step(agent_position):
            out = plan_step(agent_position)
            last['limit'] = out[-1]   # the speed limit, m/s (autopilot.run_step unpacks it last)
            return out

        def get_throttle_and_brake(hazard_brake, target_speed, current_speed):
            if not hazard_brake and last['limit'] and abs(target_speed - CAP_MS) < 1e-6:   # cruising at the cap
                target_speed = min(last['limit'] * self.config.ratio_target_speed_limit, CAP_MS * s)
            return gtb(hazard_brake, target_speed, current_speed)

        planner.run_step = run_step
        ctl.get_throttle_and_brake = get_throttle_and_brake
