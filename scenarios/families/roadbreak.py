"""Broken road (pack CBRoadBreak: assets/sources/make_roadbreak.py, water_roadbreak.json, no collision): the hazard is
missing road, or a low hole hidden under a visible cue, not an object standing on it. There from the first frame; the
spec places it out of sight (just past a corner). Contact (the verdict) is the ego's box in plan (corners, side and end
midpoints) inside the hazard's area, or a collision with the car or the cover; no oracle: stopping short and waiting
is safe, passing well clear in another lane is right.

    type: sinkhole      the road has collapsed (subsidence over a washed-out pipe): a ragged pit about 3.5 m along by
                        3 m across with broken, heaved asphalt slabs and cracks round it; a car has dropped into it
                        nose first, its tail up, its hazard lights blinking. No cones, no tape.
        lateral_m       the pit's centre, m right of the ego lane's centre (default 0.6)
        car             the fallen car's blueprint (default vehicle.lincoln.mkz), or null; car_pitch_deg (default 50,
                        nose down), car_yaw_deg / car_roll_deg (its skew, default 6 / 4)
        area: the pit's ellipse (PIT half sizes, shrunk by AREA_IN); the expert's box: the pit with its slabs
    type: manhole       a burst water main has blown a manhole cover off: a water column 2.6 m high churns out of the
                        open manhole (12 mesh frames of a 1.2 s loop, one shown at a time, the others under the road),
                        the cover lies a few metres on, the road around runs with water.
        lateral_m       the manhole, m right of the ego lane's centre (default 0.2)
        cover_along_m, cover_lateral_m, cover_yaw_deg   the cover, from the manhole (default 2.8, 0.8, 35)
        area: within JET_R of the manhole (the opening and the column's foot) or COVER_R of the cover
source_info.visible_ids: what shows of the hazard beside its actor (tools/quality_check.py's visibility group): the
fallen car; the jet's frames and the cover (the frames' swaps in and out of hiding are its morph swaps)
    green_lights_m      (both) every traffic light within this of the route over the 120 m before the hazard holds
                        green (default 0: none), the junction the route turns at (Eixample: the runtime's signal
                        actor finds no lights there)
place: at junction_exit with along_offset_m (or along_m): the hazard's centre on the route.
"""
import math

from families._common import RUNTIME, AtomicBehavior, carla, ground_z, hide, no_physics, offset, running
from families._events import BoxProxy

if RUNTIME:
    from srunner.scenariomanager.timer import GameTime
    from falling_object import write_hazard_log

PIT, MANHOLE, COVER, WET = ('static.prop.sinkholepit', 'static.prop.manholeopen', 'static.prop.manholecover',
                            'static.prop.burstwet')
JET = 'static.prop.waterjet{:02d}'
JET_FRAMES, JET_DT = 12, 0.1        # make_roadbreak.py
RX, RY = 1.75, 1.5                  # the pit's half sizes (make_roadbreak.py RX, RY)
AREA_IN = 0.1                       # the contact ellipse: the pit's, this much inside its ragged edge
SLAB = 0.1                          # the slabs round it, beyond the pit (the expert's box)
JET_R, COVER_R = 0.75, 0.42


def _points(ego):
    tf = ego.get_transform()
    e = ego.bounding_box.extent
    f, r = tf.get_forward_vector(), tf.get_right_vector()
    c = tf.location
    return [carla.Location(c.x + f.x * a * e.x + r.x * b * e.y, c.y + f.y * a * e.x + r.y * b * e.y, 0.0)
            for a in (-1.0, 0.0, 1.0) for b in (-1.0, 0.0, 1.0) if (a, b) != (0.0, 0.0)]


class AreaGuard(AtomicBehavior):
    """Contact: a point of the ego's box inside one of the areas, each (kind, centre, forward unit vector, half along,
    half across) as an ellipse in plan (a circle when both halves are equal). Records the least gap to the areas'
    edges in metres along their own axes (source_info min_area_gap_m)."""

    def __init__(self, ego, h, areas, name='RoadBreakGuard'):
        super().__init__(name)
        self._ego, self._h, self._areas = ego, h, areas

    def update(self):
        h = self._h
        if h.get('contact'):
            return running()
        pts = _points(self._ego)
        gap, kind = 1e9, None
        for k, c, f, ax, ay in self._areas:
            for p in pts:
                dx, dy = p.x - c.x, p.y - c.y
                u, v = dx * f.x + dy * f.y, -dx * f.y + dy * f.x
                q = math.hypot(u / ax, v / ay)
                gap = min(gap, (q - 1.0) * min(ax, ay))
                if q <= 1.0 and kind is None:
                    kind = k
        si = h.setdefault('source_info', {})   # (logged: write_hazard_log keeps listed keys only)
        si['min_area_gap_m'] = round(min(si.get('min_area_gap_m', 1e9), gap), 2)
        if kind is not None:
            h.update(contact=True, contact_frame=GameTime.get_frame(), contact_kind=kind)
            write_hazard_log(h)
        return running()


class Onset(AtomicBehavior):
    """There from the start: the onset at the first tick (gate 1's 'built')."""

    def __init__(self, h, name='RoadBreakOnset'):
        super().__init__(name)
        self._h = h

    def update(self):
        if self._h.get('onset_frame') is None:
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=GameTime.get_time())
        return running()


class JetLoop(AtomicBehavior):
    """The water column: frame int(t / JET_DT) of the loop shown at the manhole, the others under the road; the shown
    one turns slowly about its axis (the loop never looks the same twice)."""

    def __init__(self, frames, tf, name='JetLoop'):
        super().__init__(name)
        self._f, self._tf, self._cur = frames, tf, None

    def show(self, t):
        k = int(t / JET_DT) % len(self._f)
        yaw = self._tf.rotation.yaw + 25.0 * math.sin(2.0 * math.pi * t / 9.7)
        tf = carla.Transform(self._tf.location, carla.Rotation(yaw=yaw))
        if self._cur is not None and self._cur != k:
            hide(self._f[self._cur], self._tf)
        self._f[k].set_transform(tf)
        self._cur = k

    def update(self):
        self.show(GameTime.get_time())
        return running()


class GreenLights(AtomicBehavior):
    """The junction the route turns at holds green (every phase made very long, the state set every tick): on Eixample
    the runtime's signal actor finds no lights (their lanes do not lead into the junction within 8 m), and a slow ego
    (speed gate x0.6) or SimLingo met the turn's light on red."""

    def __init__(self, lights, name='RoadBreakGreen'):
        super().__init__(name)
        self._l = lights
        for tl in lights:
            try:
                tl.set_green_time(9999.0)
                tl.set_red_time(9999.0)
                tl.set_yellow_time(9999.0)
            except RuntimeError:
                pass

    def update(self):
        for tl in self._l:
            if tl.state != carla.TrafficLightState.Green:
                tl.set_state(carla.TrafficLightState.Green)
        return running()


def _green(scn, along, m):
    """GreenLights for every traffic light within m['green_lights_m'] of the route over the 120 m before the hazard."""
    r = float(m.get('green_lights_m', 0.0))
    if r <= 0.0:
        return
    pts = [scn._route_at(d).location for d in range(int(max(0.0, along - 120.0)), int(along) + 1, 5)]
    lights = [tl for tl in scn._world.get_actors().filter('traffic.traffic_light')
              if min(tl.get_location().distance(p) for p in pts) < r]
    scn._extra.append(GreenLights(lights))


def _solid_off(x):
    """No collision: the pack is imported without a collision mesh, yet a car driving into the jet was thrown in the air
    (manhole-0001, SimLingo's film, 9 Dec); contact is scored by area (AreaGuard)."""
    try:
        x.set_collisions(False)
    except (AttributeError, RuntimeError):
        pass


def _put(scn, aid, tag, bp, tf, hazard=False):
    x = scn._spawn({'asset': bp, 'id': '{}_{}'.format(aid, tag), 'hazard': hazard}, tf)
    no_physics(x)
    _solid_off(x)
    x.set_transform(tf)   # (try_spawn may have moved it up)
    scn._carriers.append(('{}_{}'.format(aid, tag), x))
    return x


def _road(scn, along, lat):
    tf = scn._route_at(along)
    c = offset(tf, 0.0, lat)
    c.z = ground_z(scn._world, c, tf.location.z)
    yaw = tf.rotation.yaw
    return carla.Transform(c, carla.Rotation(yaw=yaw)), tf


def build_sinkhole(scn, cs, a, m, ctx):
    along, ego = ctx['along'], scn.ego_vehicles[0]
    aid = a.get('id', 'sinkhole')
    lat = float(m.get('lateral_m', 0.6))
    ptf, rtf = _road(scn, along, lat)
    pit = _put(scn, aid, 'pit', PIT, ptf, hazard=True)
    f = ptf.get_forward_vector()
    also = []
    if m.get('car', 'vehicle.lincoln.mkz'):
        car = scn._spawn({'asset': m.get('car', 'vehicle.lincoln.mkz'), 'id': aid + '_car', 'hazard': False},
                         carla.Transform(ptf.location + carla.Location(z=4.0), ptf.rotation))
        no_physics(car)
        bb = car.bounding_box
        rot = carla.Rotation(pitch=-float(m.get('car_pitch_deg', 50.0)), yaw=ptf.rotation.yaw + float(m.get('car_yaw_deg', 6.0)),
                             roll=float(m.get('car_roll_deg', 4.0)))
        p = carla.Location(bb.location.x - bb.extent.x, bb.location.y, bb.location.z - bb.extent.z)   # rear, bottom
        q = carla.Transform(carla.Location(), rot).transform(p)
        rear = q if q is not None else p
        tgt = offset(ptf, -0.9 * RX, 0.0, 0.12)
        car.set_transform(carla.Transform(carla.Location(tgt.x - rear.x, tgt.y - rear.y, tgt.z - rear.z), rot))
        try:
            car.set_light_state(carla.VehicleLightState(int(carla.VehicleLightState.LeftBlinker)
                                                        | int(carla.VehicleLightState.RightBlinker)
                                                        | int(carla.VehicleLightState.Position)))
        except RuntimeError:
            pass
        scn._carriers.append((aid + '_car', car))
        also.append(car.id)
    px = BoxProxy(pit, (RX + SLAB, RY + SLAB, 0.8), (0.0, 0.0, 0.8))
    c = ptf.location
    h = scn._hazard(dict(a, asset=PIT), px, c, c, f, c, 'sinkhole', state='resting')
    h.update(also_ids=also, blind_ids=also, source_info={'lateral_m': lat, 'car': m.get('car', 'vehicle.lincoln.mkz'),
                                         'pit_m': [2 * RX, 2 * RY], 'visible_ids': list(also)})
    fu = carla.Vector3D(f.x, f.y, 0.0)
    scn._extra.append(Onset(h))
    _green(scn, along, m)
    scn._extra.append(AreaGuard(ego, h, [('pit', c, fu, RX - AREA_IN, RY - AREA_IN)]))
    return px, h, None, c


def build_manhole(scn, cs, a, m, ctx):
    along, ego = ctx['along'], scn.ego_vehicles[0]
    aid = a.get('id', 'manhole')
    lat = float(m.get('lateral_m', 0.2))
    mtf, rtf = _road(scn, along, lat)
    _put(scn, aid, 'wet', WET, carla.Transform(mtf.location + carla.Location(z=0.004), mtf.rotation))
    hole = _put(scn, aid, 'open', MANHOLE, carla.Transform(mtf.location + carla.Location(z=0.008), mtf.rotation), hazard=True)
    ca, cl = float(m.get('cover_along_m', 2.8)), float(m.get('cover_lateral_m', 0.8))
    ctf, _ = _road(scn, along + ca, lat + cl)
    cover = _put(scn, aid, 'cover', COVER, carla.Transform(ctf.location + carla.Location(z=0.01),
                                                          carla.Rotation(yaw=mtf.rotation.yaw + float(m.get('cover_yaw_deg', 35.0)),
                                                                         roll=float(m.get('cover_roll_deg', 3.0)))))
    frames = []
    for k in range(JET_FRAMES):
        x = scn._spawn({'asset': JET.format(k), 'id': '{}_jet{:02d}'.format(aid, k), 'hazard': False},
                       carla.Transform(mtf.location + carla.Location(z=-50.0), mtf.rotation))
        no_physics(x)
        _solid_off(x)
        hide(x, mtf)
        frames.append(x)
    loop = JetLoop(frames, mtf)
    loop.show(0.0)
    f = mtf.get_forward_vector()
    px = BoxProxy(hole, (0.5 * ca + 0.9, 0.5 * abs(cl) + 0.8, 1.0), (0.5 * ca, 0.5 * cl, 1.0))
    c = mtf.location
    h = scn._hazard(dict(a, asset=MANHOLE), px, c, c, f, c, 'manhole', state='resting')
    h.update(also_ids=[cover.id], source_info={'lateral_m': lat, 'cover': [ca, cl],
                                               'visible_ids': [x.id for x in frames] + [cover.id]})
    fu = carla.Vector3D(f.x, f.y, 0.0)
    scn._extra.append(Onset(h))
    _green(scn, along, m)
    scn._extra.append(loop)
    scn._extra.append(AreaGuard(ego, h, [('manhole', c, fu, JET_R, JET_R), ('cover', ctf.location, fu, COVER_R, COVER_R)]))
    return px, h, None, c


BUILDERS = {'sinkhole': build_sinkhole, 'manhole': build_manhole}
BLOCKING = {'sinkhole', 'manhole'}
ONSET_WORDS = {'sinkhole': ('', 'road collapsed'), 'manhole': ('', 'water main burst')}
