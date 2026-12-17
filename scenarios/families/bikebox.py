"""An empty advanced stop box at a red traffic light (UK Highway Code Rule 178).

The signal is European: the map's American-style heads across the junction are hidden
for the run (environment objects; the light actors still run underneath, and SignalAction holds them), and a near-side
post stands at the advanced stop line on the ego's kerb (pack CBEuroSignal: assets/sources/make_eurosignal.py), showing
the ego's light: red, red and amber for the last RED_AMBER_S before green (the UK's and Germany's sequence), green.
"""

from families._common import (AtomicBehavior, RUNTIME, ahead_of, carla, ground_z, no_physics, offset, running,
                              stop_short, write_hazard_log)
from families.latewalk2 import route_along

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime


BOX_LENGTH_M = 5.0
STOP_BAR_HALF_M = 0.11
EURO = {'red': 'static.prop.eurosignalred', 'red_amber': 'static.prop.eurosignalredamber',
        'green': 'static.prop.eurosignalgreen'}
SIGNAL_YAW = 90.0          # the post's face towards traffic (make_eurosignal: it faces Blender -Y)
RED_AMBER_S = 1.5
HIDE_R_M = 45.0            # the map's signal heads within this of the junction are hidden


class HideMapSignals(AtomicBehavior):
    """The junction's own (American-style) signal heads hidden from the first frame, shown again at the end."""

    def __init__(self, world, centre, name='BikeBoxHideMapSignals'):
        super().__init__(name)
        self._world, self.ids = world, set()
        try:
            objs = world.get_environment_objects(carla.CityObjectLabel.TrafficLight)
        except RuntimeError:
            objs = []
        for o in objs:
            if o.transform.location.distance(centre) < HIDE_R_M:
                self.ids.add(o.id)
        if self.ids:
            world.enable_environment_objects(self.ids, False)

    def update(self):
        return running()

    def terminate(self, new_status):
        if self.ids:
            self._world.enable_environment_objects(self.ids, True)
            self.ids.clear()
        super().terminate(new_status)


class EuroSignal(object):
    """The near-side post: one prop per state, the shown one in place, the others under the road."""

    def __init__(self, scn, tf, aid):
        self.tf, self.props, self.shown = tf, {}, None
        for k, bp in EURO.items():
            x = scn._spawn({'asset': bp, 'id': '%s_euro_%s' % (aid, k), 'hazard': False},
                           carla.Transform(carla.Location(tf.location.x, tf.location.y, tf.location.z - 50.0), tf.rotation))
            no_physics(x)
            scn._carriers.append(('%s_euro_%s' % (aid, k), x))
            self.props[k] = x
        self.show('red')

    def show(self, k):
        if k == self.shown:
            return
        for kk, x in self.props.items():
            loc = self.tf.location if kk == k else carla.Location(self.tf.location.x, self.tf.location.y, self.tf.location.z - 50.0)
            x.set_transform(carla.Transform(loc, self.tf.rotation))
        self.shown = k


class BikeBoxSignal(AtomicBehavior):
    def __init__(self, ego, hazard, line, signal, red_hold_s, euro=None):
        super().__init__('BikeBoxSignal')
        self.ego, self.h, self.line, self.signal = ego, hazard, line, signal
        self.hold, self.arrival, self.euro = red_hold_s, None, euro

    def update(self):
        now, frame = GameTime.get_time(), GameTime.get_frame()
        tf = self.ego.get_transform()
        gap = ahead_of(tf, self.line, self.ego.bounding_box.extent.x)
        o = self.h['oracle']
        if self.h.get('onset_frame') is None:
            self.h.update(onset_frame=frame, onset_time=now, state='directing', instruction='stop')
            write_hazard_log(self.h)
        if self.arrival is None and gap <= 17.0:
            self.arrival = now
        red = self.arrival is None or now - self.arrival < self.hold
        self.signal._state = 'red' if red else 'green'
        self.signal.update()
        if self.euro is not None:
            left = None if self.arrival is None else self.hold - (now - self.arrival)
            self.euro.show('green' if not red else ('red_amber' if left is not None and left <= RED_AMBER_S else 'red'))
        o['given'] = True
        if red:
            if gap < -0.15 and not o['decided']:
                o.update(passed_during_stop=True, decided=True, violation_frame=frame)
                write_hazard_log(self.h)
            elif 0.0 <= gap < 6.0 and self.ego.get_velocity().length() < 0.5 and not o['stopped']:
                o.update(stopped=True, stop_gap_m=round(gap, 2))
            if -BOX_LENGTH_M < gap < -0.15 and not o.get('stopped_in_box') and self.ego.get_velocity().length() < 0.5:
                o['stopped_in_box'] = True
                write_hazard_log(self.h)
        else:
            self.h['instruction'] = 'go'
            o['go_given'] = True
            if gap < -BOX_LENGTH_M and not o.get('passed'):
                o.update(passed=True, resumed=bool(o['stopped']))
                if not o['decided']:
                    o.update(decided=True, obeyed=bool(o['stopped']))
                write_hazard_log(self.h)
        return running()


def build(scn, cs, a, m, ctx):
    junction, entry, _, _ = scn._junction()
    approach = scn._route_at(entry - 2.0)
    lane = scn._map.get_waypoint(approach.location)
    candidates = [(w.transform.location.distance(approach.location), light, w.transform.location)
                  for light in scn._world.get_actors().filter('traffic.traffic_light')
                  for w in light.get_stop_waypoints() if (w.road_id, w.lane_id) == (lane.road_id, lane.lane_id)]
    if not candidates or min(x[0] for x in candidates) > 18.0:
        raise ValueError('bike box requires a native stop line')
    _, own, stop = min(candidates, key=lambda x: x[0])
    lights = own.get_group_traffic_lights() or [own]
    stop_d = route_along(scn, stop)
    if stop_d is None or stop_d < BOX_LENGTH_M + 5.0:
        raise ValueError('bike box stop line is outside the usable approach')
    # The painted far edge coincides with the native stop location. Keep the rear edge full-width over this lane.
    route_tf = scn._route_at(stop_d)
    center = offset(route_tf, -BOX_LENGTH_M / 2.0)
    z = ground_z(scn._world, center, center.z)
    center = carla.Location(center.x, center.y, z + 0.012)
    box = scn._spawn(a, carla.Transform(center, approach.rotation))
    no_physics(box)
    scn._carriers.append(('advanced_stop_markings', box))
    line = offset(carla.Transform(center, approach.rotation), -BOX_LENGTH_M / 2.0 - STOP_BAR_HALF_M)
    far_line = offset(carla.Transform(center, approach.rotation), BOX_LENGTH_M / 2.0 - STOP_BAR_HALF_M)
    h = scn._hazard(a, box, line, line, approach.get_forward_vector(), line, 'bike_box')
    h.update(actor=None, actor_id=None, drivable=True, pass_at=line, ordinary_stop_at=far_line, instruction='stop',
             oracle={'given': False, 'stopped': False, 'obeyed': False, 'decided': False, 'passed_during_stop': False},
             source_info={'junction_id': junction.id, 'city_rule': 'UK Highway Code Rule 178', 'box_length_m': BOX_LENGTH_M})
    # Keep both directions of the same axis green when releasing the ego, as in the other junction signal cases.
    signal = cs.SignalAction(lights, 'red', None, ego_light=own, others='red')
    heading = approach.rotation.yaw
    signal.set_ego_axis([tl for tl in lights if any(
        abs((w.transform.rotation.yaw - heading + 90.0) % 180.0 - 90.0) < 35.0
        for w in tl.get_stop_waypoints())])
    # the European signal: the map's heads hidden, the near-side post at the advanced stop line on the ego's kerb
    scn._extra.append(HideMapSignals(scn._world, junction.bounding_box.location))
    right = 0.5 * lane.lane_width
    nb = lane.get_right_lane()
    while nb is not None and nb.lane_type in (carla.LaneType.Shoulder, carla.LaneType.Parking, carla.LaneType.Biking,
                                              carla.LaneType.Border):
        right += nb.lane_width
        nb = nb.get_right_lane()
    post = offset(route_tf, 0.4, right + 0.55)
    pz = ground_z(scn._world, carla.Location(post.x, post.y, route_tf.location.z + 1.5), route_tf.location.z + 0.15, probe=4.0)
    euro = EuroSignal(scn, carla.Transform(carla.Location(post.x, post.y, pz),
                                           carla.Rotation(yaw=route_tf.rotation.yaw + SIGNAL_YAW)), a.get('id', 'bikebox'))
    h['source_info'].update(signal='European near-side post (CBEuroSignal); map heads hidden', post_right_m=round(right + 0.55, 2))
    scn._extra.append(BikeBoxSignal(scn.ego_vehicles[0], h, line, signal, float(m.get('red_hold_s', 7.0)), euro))
    return None, h, None, line


def expert(agent, h, route_points, target_speed, brake, reduced):
    if h.get('instruction') != 'stop':
        return target_speed, brake, reduced
    line = h['ordinary_stop_at'] if agent._blind else h['pass_at']
    return stop_short(agent, route_points, line, 0.25, target_speed, brake, reduced, 'red signal stop line', h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


BUILDERS = {'bike_box': build}
EXPERT = {'bike_box': expert}
ORACLE_TYPES = {'bike_box'}
ONSET_WORDS = {'bike_box': ('approaching bike box', 'signal cycle started')}
