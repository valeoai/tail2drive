"""Priority for oncoming traffic at a short, clearly visible one-lane works section."""

from families._common import (AtomicBehavior, HoldOracle, RUNTIME, ahead_of, carla, ground_z, no_physics,
                              offset, running, stop_short)
from families.precrash import _at, _poly, _project, _steer
from families.roadevents import _spot, _straight

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime


START_M, END_M = 0.0, 29.0
HOLD_M, RETURN_M = -16.0, -13.0
PULL_IN_M, SPAWN_M = 46.0, 69.0


class Passage(AtomicBehavior):
    def __init__(self, ego, car, h, path, frame, instruction):
        super().__init__('NarrowPassage')
        self.ego, self.car, self._h, self.path, self.frame = ego, car, h, path, frame
        self.instruction = instruction
        self.departed = False
        self.last = None
        self.speed = 0.0

    def update(self):
        time = GameTime.get_time()
        if self.last is None:
            self.last = time
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=time, state='directing')
            self.instruction(self, 'stop', time)
        dt, self.last = time - self.last, time
        if ahead_of(self.ego.get_transform(), self._h['pass_at']) < 48.0:
            self.departed = True
        if not self.departed:
            return running()
        loc = self.car.get_location()
        progress = _project(self.path, loc)
        target = 7.0 if progress < self.path[-1][0] - 5.0 else 0.0
        self.speed += max(-3.0 * dt, min(2.3 * dt, target - self.speed))
        _steer(self.car, _at(self.path, progress + 4.0), self.speed)
        self._h['rest'] = loc
        if self._h.get('instruction') == 'stop' and ahead_of(self.frame, loc) < RETURN_M - 3.0:
            self.instruction(self, 'go', time)
            self._h['source_info']['oncoming_clear_frame'] = GameTime.get_frame()
        return running()


def build(scn, cs, a, m, ctx):
    tf = scn._route_at(ctx['along'])
    wp = scn._map.get_waypoint(tf.location)
    other = wp.get_left_lane()
    if other is None or other.lane_id * wp.lane_id >= 0:
        raise ValueError('narrow priority requires opposing lanes')
    adjacent = other
    opposing_lanes = [other]
    while True:
        candidate = adjacent.get_right_lane()
        if (candidate is None or candidate.lane_type != carla.LaneType.Driving or
                candidate.lane_id * other.lane_id <= 0 or
                abs(candidate.lane_id) <= abs(adjacent.lane_id)):
            break
        opposing_lanes.append(candidate)
        adjacent = candidate
    right = tf.get_right_vector()
    centers = [(lane.transform.location - tf.location).dot(right) for lane in opposing_lanes]
    opponent_lateral = centers[0]
    road_edge = centers[-1] - opposing_lanes[-1].lane_width / 2.0

    def scenery(asset, actor_id, x, y, yaw):
        loc = offset(tf, x, y)
        loc.z = ground_z(scn._world, loc, loc.z)
        actor = scn._spawn({'asset': asset, 'id': actor_id, 'hazard': False},
                           carla.Transform(loc, carla.Rotation(yaw=tf.rotation.yaw + yaw)))
        no_physics(actor)
        scn._carriers.append((actor_id, actor))
        return actor

    entry_sign = scenery('static.prop.narrowyieldsign', 'give_priority', HOLD_M, wp.lane_width / 2.0 + 0.75, 90.0)
    scenery('static.prop.narrowprioritysign', 'has_priority', PULL_IN_M + 5.0, road_edge - 0.75, -90.0)
    for i, x in enumerate(range(0, 30, 3)):
        scenery('static.prop.constructioncone', f'cone_{i}', x, -0.5 * wp.lane_width - 0.12, 0.0)
        if i % 2 == 0:
            for lane, lateral in enumerate(centers):
                scenery('static.prop.streetbarrier', f'works_{i}_{lane}', x, lateral, 0.0)
    for lane, lateral in enumerate(centers[1:], 1):
        for side in (-1, 1):
            x = START_M - 1.0 if side < 0 else END_M + 1.0
            scenery('static.prop.constructioncone', f'closure_{lane}_{side}', x, lateral, 0.0)

    path = _poly([offset(tf, x, y) for x, y in ((SPAWN_M, opponent_lateral), (PULL_IN_M, opponent_lateral),
              (END_M + 2.0, 0.0), (START_M - 1.0, 0.0), (RETURN_M, opponent_lateral),
              (HOLD_M - 48.0, opponent_lateral))])
    spawn = offset(tf, SPAWN_M, opponent_lateral, 0.30)
    car = scn._spawn(a, carla.Transform(spawn, carla.Rotation(yaw=tf.rotation.yaw + 180.0)))
    cs._lights(car, 'Position', 'LowBeam')
    line = offset(tf, HOLD_M)
    h = scn._hazard(a, car, tf.location, spawn, tf.get_forward_vector(), tf.location, 'narrow_priority')
    h.update(pass_at=line, instruction='stop', release_expected=True, drivable=False,
             source_info={'single_lane_m': END_M - START_M, 'closed_lanes': len(centers),
                          'yield_sign': 'B,5', 'priority_sign': 'B,6',
                          'entry_sign_id': entry_sign.id})
    scn._extra.append(Passage(scn.ego_vehicles[0], car, h, path, tf, cs.WalkerGesture._set_instruction))
    scn._extra.append(HoldOracle(scn.ego_vehicles[0], h))
    return car, h, None, tf.location


def expert(agent, h, route_points, target_speed, brake, reduced):
    if h.get('instruction') != 'stop':
        return target_speed, brake, reduced
    return stop_short(agent, route_points, h['pass_at'], 0.5, target_speed, brake, reduced, 'yield at narrow passage', h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


def suitable(world, path, a, trig0, reject):
    along = float(a['place']['along_m'])
    i0, i1 = int((trig0 + along - 61.0) / 2.0), int((trig0 + along + SPAWN_M + 6.0) / 2.0)
    if not _straight(path, i0, i1, 4.0, reject, 'narrow passage'):
        return False
    for wp in path[i0:i1:3]:
        other = wp.get_left_lane()
        if (other is None or other.lane_type != carla.LaneType.Driving or other.lane_id * wp.lane_id >= 0 or
                min(other.lane_width, wp.lane_width) < 3.1):
            reject['narrow passage: no single opposing lane'] += 1
            return False
    return True


BUILDERS = {'narrow_priority': build}
EXPERT = {'narrow_priority': expert}
ORACLE_TYPES = {'narrow_priority'}
SUITABLE = {'narrow_priority': suitable}
SPOT = {'narrow_priority': _spot(75.0)}
ONSET_WORDS = {'narrow_priority': ('approaching works', 'oncoming priority')}
