"""A stream of traffic in another lane, scenery that a skidding or swerving ego can hit. Cars spaced gap_m apart drive
their own lane at speed_ms, from the first frame (nothing appears), each moved along its lane's waypoints every tick
(kinematic: no physics of their own, no Traffic Manager; the ego still collides with them). motion:

    type: stream
    side       oncoming (default: the nearest lane the other way) | left | right (the ego's way)
    cars       how many (default 8); gap_m between their fronts (default 24)
    speed_ms   their speed (default 9)
place.along_m: where the first car starts (metres after the trigger point); the others follow it at gap_m, upstream in
their own lane (for oncoming cars: farther along the route).
Not a hazard: contact with one is the leaderboard's collision. The blind run and the expert see them (PDM-Lite's own
vehicle list).
"""
from families._common import RUNTIME, AtomicBehavior, carla, no_physics, running

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime

CARS = ['vehicle.tesla.model3', 'vehicle.nissan.patrol', 'vehicle.mini.cooper', 'vehicle.lincoln.mkz', 'vehicle.kia.niro',
        'vehicle.ue4.ford.crown', 'vehicle.taxi.ford', 'vehicle.ue4.mercedes.ccc']


def _lane(wp, side):
    if side == 'right':
        n = wp.get_right_lane()
        return n if n is not None and n.lane_type == carla.LaneType.Driving and n.lane_id * wp.lane_id > 0 else None
    if side == 'left':
        n = wp.get_left_lane()
        return n if n is not None and n.lane_type == carla.LaneType.Driving and n.lane_id * wp.lane_id > 0 else None
    n = wp.get_left_lane()   # oncoming: leftwards to the first driving lane the other way
    while n is not None:
        if n.lane_type == carla.LaneType.Driving and n.lane_id * wp.lane_id < 0:
            return n
        n = n.get_left_lane()
    return None


class Stream(AtomicBehavior):
    def __init__(self, cars, wps, v, name='Stream'):
        super().__init__(name)
        self._cars, self._wps, self._v, self._t = cars, wps, v, None

    def update(self):
        t = GameTime.get_time()
        dt = 0.0 if self._t is None else max(0.0, t - self._t)
        self._t = t
        for i, car in enumerate(self._cars):
            if dt > 0.0:
                nx = self._wps[i].next(self._v * dt)
                if nx:   # at a fork the branch straightest on (the first one sent two cars down different branches,
                    # and one ran into the other pitched up, slick-0021 on Town_C, 8 Dec)
                    y0 = self._wps[i].transform.rotation.yaw
                    self._wps[i] = min(nx, key=lambda w: abs((w.transform.rotation.yaw - y0 + 180.0) % 360.0 - 180.0))
            tf = self._wps[i].transform
            # the waypoint's pitch wrapped to [-180, 180) before the cap: CARLA gives a level road 360 deg, which the cap
            # alone made +8 deg, every car nose-up on its rear wheels
            pitch = (tf.rotation.pitch + 180.0) % 360.0 - 180.0
            car.set_transform(carla.Transform(tf.location + carla.Location(z=0.03),
                                              carla.Rotation(pitch=max(-8.0, min(8.0, pitch)), yaw=tf.rotation.yaw)))
        return running()


def build(scn, cs, a, m, ctx):
    side = m.get('side', 'oncoming')
    n, gap, v = int(m.get('cars', 8)), float(m.get('gap_m', 24.0)), float(m.get('speed_ms', 9.0))
    base = _lane(scn._map.get_waypoint(scn._route_at(ctx['along']).location), side)
    if base is None:
        raise ValueError('{}: no {} lane at {:.0f} m'.format(a.get('id'), side, ctx['along']))
    cars, wps, w = [], [], base
    for i in range(n):   # upstream in its own lane: the next car gap_m behind the one before
        if i:
            prev = w.previous(gap)
            if not prev:
                break
            w = min(prev, key=lambda p: abs((p.transform.rotation.yaw - w.transform.rotation.yaw + 180.0) % 360.0 - 180.0))
        tf = w.transform
        car = scn._spawn({'asset': CARS[i % len(CARS)], 'id': '{}_{}'.format(a.get('id', 'stream'), i), 'hazard': False},
                         carla.Transform(tf.location + carla.Location(z=30.0 + 3.0 * i), tf.rotation))
        no_physics(car)
        car.set_transform(carla.Transform(tf.location + carla.Location(z=0.03), tf.rotation))
        scn._carriers.append(('{}_{}'.format(a.get('id', 'stream'), i), car))
        cars.append(car)
        wps.append(w)
    scn._extra.append(Stream(cars, wps, v))
    return cars[0], None, None, base.transform.location


BUILDERS = {'stream': build}
