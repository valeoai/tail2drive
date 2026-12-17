"""A hot-air balloon landing across a country road (packs CBBalloon: the basket, with collision; CBBalloonEnv: the
envelope's 220 morph frames, no collision; assets/sources/make_balloon.py, geometry in families/_balloon_shape.py).

From the first frame the balloon floats low over the field beside the road (about 28 m up, 34 m from the road's edge),
bobbing a little in light air. When the ego is travel_s + lead_s from the crossing (its time to the conflict) it comes
down: a 10 s descent into the surface wind, touchdown in the field 12 m from the road, a bounce, then the wind drags
the basket over onto its side and across the road while the envelope goes over downwind and collapses over the
carriageway, crown first, into a long wrinkled heap lying across the ego's lane and the verge beyond. It stays there.
A policy can stop well short and wait, or bypass the balloon and finish the route.
Contact with the basket, its cables or the envelope is a hit.

CARLA scales or deforms nothing after a spawn: the envelope is one of 220 rigid meshes (its shape at each 0.05 s tick
after touchdown), the next spawned in place and the last destroyed before each tick renders (no gap: the frame is never
missing from a render, runs/n4/swap_test.py); everything else (the hover, the descent, the basket's bounce, tip and
drag, the flight's lean) moves every tick. The hazard monitor reads one box (BalloonProxy): the basket and whatever
part of the envelope hangs below 1.8 m over the ground.

    type: balloon_landing
    side: left | right      the field it comes down in (from the ego's view); the wind blows across the road from it
    descent_s: 10           from the hover to touchdown
    td_edge_m: 12           touchdown this far from the road's edge
    hover_back_m: 22        the hover this much further upwind of touchdown
    hover_height_m: 28      the basket's floor above the ground while it hovers
start: {lead_s: s}: the descent starts at the ego's TTC to the conflict = travel_s (the time from the descent's start
until the envelope lies low in the ego's lane, computed at build) + lead_s.
place.along_m: where the basket's path crosses the route, m after the trigger point.
"""
import math

from families._common import (RUNTIME, AtomicBehavior, OptionalSafeStop, carla, carriageway,
                              offset, running, stop_short)
from families import _balloon_shape as S

if RUNTIME:
    import py_trees
    from srunner.scenariomanager.timer import GameTime

BASKET_BP, ENV_BP = 'static.prop.balloonbasket', 'static.prop.balloonenv%03d'
BASKET_BOX = ((0.78, 0.62, 0.5 * S.PIVOT_H), (0.0, 0.0, 0.5 * S.PIVOT_H))   # floor to the pivot (make_balloon.py)
LOW_M = 1.8          # envelope points this low over the ground are in the contact box
STOP_MARGIN = 8.0
V_TD_Z = -1.2        # the basket's vertical speed at touchdown


def smoothstep(a, b, x):
    return S.smooth(a, b, x)


def hermite(p0, v0, p1, v1, T, u):
    """Position and velocity of a cubic Hermite from (p0, v0) to (p1, v1) over T at u."""
    s = min(1.0, max(0.0, u / T))
    h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    d00, d10, d01, d11 = 6 * s ** 2 - 6 * s, 3 * s ** 2 - 4 * s + 1, -6 * s ** 2 + 6 * s, 3 * s ** 2 - 2 * s
    return (h00 * p0 + h10 * T * v0 + h01 * p1 + h11 * T * v1,
            (d00 * p0 + d10 * T * v0 + d01 * p1 + d11 * T * v1) / T)


class Plan(object):
    """The balloon's whole course, in the frame of the touchdown point (TD, on its ground): x downwind, z up.
    Before the trigger: the hover; then the descent (descent_s); then tau = time from touchdown (_balloon_shape)."""

    def __init__(self, m, stop_m):
        self.T = float(m.get('descent_s', 10.0))
        self.hb = float(m.get('hover_back_m', 22.0))
        self.hh = float(m.get('hover_height_m', 28.0))
        self.stop_m = stop_m
        self.t_first = None      # the first tick: the hover's bob grows from rest
        self.t_trig = None
        self._h0 = None          # the hover's state at the trigger: (x, vx, z, vz, lean)

    def hover(self, t):
        """(x, vx, z, vz, lean) of the pivot while it hovers (z over the TD ground)."""
        if self.t_first is None:
            self.t_first = t
        u = smoothstep(0.0, 4.0, t - self.t_first)
        wx, wz = 2 * math.pi / 29.0, 2 * math.pi / 11.0
        x = -self.hb + u * 0.8 * math.sin(wx * t)
        z = self.hh + S.PIVOT_H + u * 0.4 * math.sin(wz * t + 1.0)
        return (x, u * 0.8 * wx * math.cos(wx * t), z, u * 0.4 * wz * math.cos(wz * t + 1.0),
                3.0 + u * 0.6 * math.sin(2 * math.pi * t / 13.0))

    def at(self, t):
        """(phase, pivot x, pivot z over the ground under the basket, basket travel s, tip deg, envelope lean deg,
        tau) at game time t."""
        if self.t_trig is None:
            x, _, z, _, ln = self.hover(t)
            return 'hover', x, z, None, 0.0, ln, None
        if self._h0 is None:
            self._h0 = self.hover(self.t_trig)
        u = t - self.t_trig
        if u < self.T:
            x0, vx0, z0, vz0, ln0 = self._h0
            x, _ = hermite(x0, vx0, 0.0, S.V_TD, self.T, u)
            z, _ = hermite(z0, vz0, S.PIVOT_H, V_TD_Z, self.T, u)
            w = smoothstep(0.0, self.T, u)
            return 'descent', x, z, None, 0.0, ln0 + (S.LEAN_FLIGHT - ln0) * w, None
        tau = u - self.T
        px, pz, s, hop, b = S.pivot_of(tau, self.stop_m)
        return ('landed' if tau < S.drag_end(self.stop_m) else 'down'), px, pz, s, b, S.lean(tau), tau


class Balloon(object):
    """The balloon's actors, placed every tick (tick() is called by several behaviours; it runs once a frame)."""

    def __init__(self, world, cmap, td, yaw, plan, basket, env, ground, env_ref, h):
        self.w, self.map, self.td, self.yaw, self.p = world, cmap, td, yaw, plan
        self.basket, self.env, self.k = basket, env, 0
        self.ground, self.env_ref, self.h = ground, env_ref, h   # ground(x): its z x m downwind of TD
        r = math.radians(yaw)
        self.f = carla.Vector3D(math.cos(r), math.sin(r), 0.0)       # downwind
        self.c = carla.Vector3D(-math.sin(r), math.cos(r), 0.0)      # its right
        self.frame = None
        self.box = carla.BoundingBox(carla.Location(0, 0, -500.0), carla.Vector3D(0.1, 0.1, 0.1))
        self.bps = {}
        self.swaps = 0
        self.slope_deg = 0.0

    def xy(self, x, y=0.0):
        return self.td.x + self.f.x * x + self.c.x * y, self.td.y + self.f.y * x + self.c.y * y

    def poses(self, t):
        """(basket transform, envelope pivot transform, frame index, tau, phase)."""
        ph, px, pz, s, b, ln, tau = self.p.at(t)
        if s is None:   # flying: the basket hangs straight under the pivot
            gz = self.ground(0.0)
            bx, by = self.xy(px)
            btf = carla.Transform(carla.Location(bx, by, gz + pz - S.PIVOT_H), carla.Rotation(yaw=self.yaw))
            ex, ey, ez = bx, by, gz + pz
            k, res = 0, ln - S.LEAN_FLIGHT
        else:
            hx = 0.5 * S.BASKET[0]
            br = math.radians(b)
            hop = S.basket_travel(tau, self.p.stop_m)[1]
            g = self.ground(s)
            fx = s + hx - hx * math.cos(br)
            bx, by = self.xy(fx)
            btf = carla.Transform(carla.Location(bx, by, g + hop + hx * math.sin(br)), carla.Rotation(pitch=-b, yaw=self.yaw))
            ex, ey = self.xy(px)
            # the envelope's ground: the basket's, then (while it is still up in the air) the plane under the heap,
            # tilted with it (a nose-up pitch raises the downwind side)
            w = smoothstep(1.0, 3.0, tau)
            ez = g + pz + (self.env_ref - g) * w
            k, res = S.frame_of(tau), -self.slope_deg * w
        etf = carla.Transform(carla.Location(ex, ey, ez), carla.Rotation(pitch=-res, yaw=self.yaw))
        return btf, etf, k, tau, ph

    def bp(self, k):
        if k not in self.bps:
            self.bps[k] = self.w.get_blueprint_library().find(ENV_BP % k)
        return self.bps[k]

    def tick(self):
        fr = GameTime.get_frame()
        if fr == self.frame:
            return
        self.frame = fr
        t = GameTime.get_time()
        btf, etf, k, tau, ph = self.poses(t)
        self.basket.set_transform(btf)
        if k != self.k:   # the next shape: spawned in place, then the last one destroyed (both before the render)
            try:
                new = self.w.spawn_actor(self.bp(k), etf)
                new.set_simulate_physics(False)
                old, self.env, self.k = self.env, new, k
                # destroyed here (CarlaDataProvider.remove_actor_by_id only knows actors from its own pool: through it
                # every shape stayed, and the 220 of them stood over the road as one huge canopy, balloon-0001's first film)
                old.destroy()
                self.swaps += 1
            except RuntimeError as e:   # keep the shape shown; try again next tick
                print('[balloon] frame {} not spawned: {}'.format(k, e), flush=True)
                self.env.set_transform(etf)
        else:
            self.env.set_transform(etf)
        h = self.h
        h['phase'] = ph
        if tau is not None:
            h['state'] = 'resting' if ph == 'down' else 'falling'
            if h.get('landing_frame') is None:
                h['landing_frame'] = fr
        self.box = self.contact_box(btf, etf, k)

    def contact_box(self, btf, etf, k):
        """One box in the frame of TD (yaw downwind) round the basket and the envelope's low parts."""
        pts = list(carla.BoundingBox(carla.Location(*BASKET_BOX[1]), carla.Vector3D(*BASKET_BOX[0])).get_world_vertices(btf))
        tau = k * S.DT
        p = math.radians(etf.rotation.pitch)
        cp, sp, st = math.cos(p), math.sin(p), math.tan(math.radians(self.slope_deg))
        for (x, y, z) in S.samples(tau, -S.pivot_height(tau)):   # (as the frame was baked), turned as it is shown
            x, z = x * cp - z * sp, x * sp + z * cp
            wx = etf.location.x + self.f.x * x + self.c.x * y
            wy = etf.location.y + self.f.y * x + self.c.y * y
            wz = etf.location.z + z
            if wz - (self.env_ref + x * st) < LOW_M:
                pts.append(carla.Location(wx, wy, wz))
        xs = [(p.x - self.td.x) * self.f.x + (p.y - self.td.y) * self.f.y for p in pts]
        ys = [(p.x - self.td.x) * self.c.x + (p.y - self.td.y) * self.c.y for p in pts]
        zs = [p.z for p in pts]
        return carla.BoundingBox(carla.Location(0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))),
                                 carla.Vector3D(0.5 * (max(xs) - min(xs)) + 0.05, 0.5 * (max(ys) - min(ys)) + 0.05,
                                                0.5 * (max(zs) - min(zs)) + 0.05))

    def destroy(self):
        """The shape shown at the end (not one the scenario's own clean-up knows)."""
        try:
            if self.k != 0 and self.env.is_alive:
                self.env.destroy()
        except RuntimeError:
            pass


class BalloonProxy(object):
    """The hazard actor for the monitor, the expert and the collision sensor: the basket's id, the box round the basket
    and the envelope's low parts in TD's frame."""

    def __init__(self, ball):
        self._b = ball

    def __getattr__(self, name):
        return getattr(self._b.basket, name)

    @property
    def bounding_box(self):
        return self._b.box

    def get_transform(self):
        return carla.Transform(carla.Location(self._b.td.x, self._b.td.y, 0.0), carla.Rotation(yaw=self._b.yaw))

    def get_location(self):
        return carla.Location(self._b.td.x, self._b.td.y, 0.0)

    def get_velocity(self):
        return carla.Vector3D(0.0, 0.0, 0.0)


class Tick(AtomicBehavior):
    """Places the balloon every tick; the one that runs to the scenario's end (final) then removes the last shape."""

    def __init__(self, ball, final=False, name='BalloonTick'):
        super().__init__(name)
        self._b, self._final = ball, final

    def update(self):
        self._b.tick()
        return running()

    def terminate(self, new_status):
        if self._final and new_status == py_trees.common.Status.INVALID:
            self._b.destroy()
        super().terminate(new_status)


class Descent(AtomicBehavior):
    """From its trigger (the ego's TTC): the descent starts; publishes the onset."""

    def __init__(self, ball, h, name='BalloonDescent'):
        super().__init__(name)
        self._b, self._h = ball, h

    def update(self):
        if self._b.p.t_trig is None:
            t = GameTime.get_time()
            self._b.p.t_trig = t
            self._h.update(onset_frame=GameTime.get_frame(), onset_time=t, state='falling')
        self._b.tick()
        return running()


def _ground_fn(world, cmap, td, f, road_z):
    """ground(x): the ground's z x m downwind of TD (sampled every 0.5 m from -40 to +45 m now, while nothing of the
    balloon is near: a waypoint's z on the road, the first surface below elsewhere unless it lies more than 1.5 m from
    the road's height (a fence, a sign, a tile not streamed in): the road's height then)."""
    xs, zs = [], []
    x = -40.0
    while x <= 45.0:
        loc = carla.Location(td.x + f.x * x, td.y + f.y * x, road_z)
        wp = cmap.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Driving)
        z = wp.transform.location.z if wp is not None else road_z
        if wp is None:
            gp = world.ground_projection(carla.Location(loc.x, loc.y, road_z + 3.0), 8.0)
            if gp is not None and abs(gp.location.z - road_z) < 1.5:
                z = gp.location.z
        xs.append(x)
        zs.append(z)
        x += 0.5

    def ground(x):
        k = (x + 40.0) / 0.5
        i = int(max(0, min(len(zs) - 2, math.floor(k))))
        u = max(0.0, min(1.0, k - i))
        return zs[i] + (zs[i + 1] - zs[i]) * u
    return ground


def build(scn, cs, a, m, ctx):
    along = ctx['along']
    tf = scn._route_at(along)
    wp = scn._map.get_waypoint(tf.location)
    left, right = carriageway(wp)
    road_z = wp.transform.location.z
    frame = carla.Transform(carla.Location(tf.location.x, tf.location.y, road_z), tf.rotation)
    aid = a.get('id', 'balloon')
    side = m.get('side', 'left')
    sgn = 1.0 if side == 'left' else -1.0          # downwind: towards the road's right (+y) from a left field
    edge_up = left if side == 'left' else right
    td_y = edge_up - sgn * float(m.get('td_edge_m', 12.0))
    # the basket's floor stops in the middle of the lane it is dragged across first (the oncoming one from a left
    # field): on its side its burner frame reaches 3.2 m on, and the envelope lies from there across the ego's lane
    # and the verge (stopped by the centre line, the heap lay in the field beyond the road: balloon-0001's first run)
    far = 0.5 * (left + (-0.5 * wp.lane_width)) if side == 'left' else 0.5 * (right + 0.5 * wp.lane_width)
    stop_y = float(m.get('stop_y_m', far if abs(far) > 0.5 * wp.lane_width + 0.5 else -sgn * 0.5 * wp.lane_width))
    stop_m = (stop_y - td_y) * sgn
    yaw = frame.rotation.yaw + 90.0 * sgn
    tdl = offset(frame, 0.0, td_y)
    plan = Plan(m, stop_m)
    r = math.radians(yaw)
    f = carla.Vector3D(math.cos(r), math.sin(r), 0.0)
    ground = _ground_fn(scn._world, scn._map, tdl, f, road_z)
    # the heap's ground: a plane fitted under where it lies, tilting the envelope (fields slope 1 m in 25 m), set
    # under every sample (it may sink a little into a bump, never float); env_ref: that plane's height at the pivot
    px_end = S.pivot_of(S.NF * S.DT, stop_m)[0]
    xs = [0.5 * k for k in range(0, 60)]
    gs = [ground(px_end + x) for x in xs]
    mx, mg = sum(xs) / len(xs), sum(gs) / len(gs)
    slope = sum((x - mx) * (g - mg) for x, g in zip(xs, gs)) / sum((x - mx) ** 2 for x in xs)
    env_ref = mg - slope * mx + min(g - (mg + slope * (x - mx)) for x, g in zip(xs, gs))
    td = carla.Location(tdl.x, tdl.y, 0.0)
    # spawned at the hover (the first tick's pose: the bob starts from rest)
    h0 = plan.hover(0.0)
    plan.t_first = None
    hx, hz = h0[0], h0[2]
    gz = ground(0.0)
    bxy = (td.x + f.x * hx, td.y + f.y * hx)
    btf = carla.Transform(carla.Location(bxy[0], bxy[1], gz + hz - S.PIVOT_H), carla.Rotation(yaw=yaw))
    etf = carla.Transform(carla.Location(bxy[0], bxy[1], gz + hz), carla.Rotation(pitch=-(h0[4] - S.LEAN_FLIGHT), yaw=yaw))
    basket = scn._spawn(dict(a, asset=BASKET_BP), btf)
    env = scn._spawn({'asset': ENV_BP % 0, 'id': aid + '_envelope', 'hazard': False}, etf)
    for x in (basket, env):
        x.set_simulate_physics(False)
    fwd = frame.get_forward_vector()
    h = scn._hazard(dict(a, asset=BASKET_BP), basket, frame.location, btf.location, fwd, frame.location,
                    'balloon_landing', state='armed')
    ball = Balloon(scn._world, scn._map, td, yaw, plan, basket, env, ground, env_ref, h)
    ball.slope_deg = math.degrees(math.atan(slope))
    proxy = BalloonProxy(ball)
    h['actor'] = proxy
    # the course, measured in the road's frame: when the envelope first lies low in the ego's lane (the blind car's
    # moment), and the nearest the low parts come along the road over the carriageway (the expert's stop line)
    rgt = frame.get_right_vector()
    half = 0.5 * wp.lane_width
    tau_block, x_block, x_near = None, None, 0.0
    tau = 0.0
    while tau <= S.NF * S.DT:
        px, pz, s, hop, b = S.pivot_of(tau, stop_m)
        g = ground(s)
        wgt = smoothstep(1.0, 3.0, tau)
        ez = g + pz + (env_ref - g) * wgt
        ca, sa = math.cos(math.atan(slope) * wgt), math.sin(math.atan(slope) * wgt)
        k = S.frame_of(tau)
        # the basket's box corners (as Balloon.poses places it), then the envelope's samples, in D about the pivot
        br = math.radians(b)
        fx = s + 0.75 - 0.75 * math.cos(br)
        fz = g + hop + 0.75 * math.sin(br)
        pts = []
        for cx in (-1, 1):
            for cy in (-1, 1):
                for cz in (0.0, S.PIVOT_H):
                    lx, lz = cx * BASKET_BOX[0][0], cz
                    pts.append((fx + lx * math.cos(br) + lz * math.sin(br) - px, cy * BASKET_BOX[0][1],
                                fz - lx * math.sin(br) + lz * math.cos(br) - ez))
        low_lane, low_road = [], []
        env_pts = [(x * ca - z * sa, y, x * sa + z * ca, True) for (x, y, z) in S.samples(k * S.DT, -S.pivot_height(k * S.DT))]
        for (x, y, z, on_env) in env_pts + [(x, y, z, False) for (x, y, z) in pts]:
            wx, wy = td.x + f.x * (px + x) - f.y * y, td.y + f.y * (px + x) + f.x * y
            wz = ez + z
            ax = (wx - frame.location.x) * fwd.x + (wy - frame.location.y) * fwd.y
            ay = (wx - frame.location.x) * rgt.x + (wy - frame.location.y) * rgt.y
            hgt = wz - (env_ref + slope * x * wgt if on_env else ground(px + x))
            if left - 0.5 <= ay <= right + 0.5 and hgt < 2.5:
                low_road.append(ax)
            if abs(ay) < half and hgt < 1.4:
                low_lane.append(ax)
        if low_road:
            x_near = min(x_near, min(low_road))
        if low_lane and tau_block is None:
            tau_block, x_block = tau, min(low_lane)
        tau += 0.1
    if tau_block is None:   # (never: the heap lies across the lane) the end of the course
        tau_block, x_block = S.NF * S.DT, x_near
    stop_line = offset(frame, x_near)
    conflict = offset(frame, x_block)
    travel = plan.T + tau_block
    h.update(stop_line=stop_line, travel_s=round(travel, 2), also_ids=[],
             source_info={'side': side, 'stop_m': round(stop_m, 1), 'td_from_lane_m': round(-td_y * sgn, 1),
                          'block_after_s': round(travel, 2), 'block_along_m': round(x_block, 1),
                          'nearest_along_m': round(x_near, 1), 'descent_s': plan.T,
                          'heap_ground_dz_m': round(env_ref - road_z, 2), 'heap_slope_deg': round(ball.slope_deg, 2)})
    scn._carriers += [(aid + '_basket', basket)]
    scn._pre_trigger.append(Tick(ball, name='BalloonHover'))
    scn._extra += [Tick(ball, final=True), OptionalSafeStop(scn.ego_vehicles[0], h, stop_line,
                                                          frame.get_forward_vector())]
    scn._balloon = ball
    return proxy, h, Descent(ball, h), conflict


def expert(agent, h, route_points, target_speed, brake, reduced):
    """From the descent's start: stop STOP_MARGIN short of the nearest the balloon's low parts ever come along the road,
    and stay (it does not leave)."""
    if h.get('state') not in ('falling', 'resting'):
        return None
    return stop_short(agent, route_points, h['stop_line'], STOP_MARGIN, target_speed, brake, reduced, 'balloon', h,
                      decel=getattr(agent, 'COMFORT_DECEL', None))


# ---- compile: a straight country road with open fields both sides
def suitable(world, path, a, trig0, reject):
    """Straight within 6 deg from 120 m before the crossing to 40 m after it, no junction there; a carriageway of 5.5
    to 9 m (one lane each way); no pavement within 30 m either side (fields, not a street); no other road where the
    balloon comes down (40 m into the field it comes from) or where the heap lies (30 m into the other)."""
    m = a.get('motion') or {}
    x0 = float((a.get('place') or {}).get('along_m', 300.0))
    i0, ic, i1 = int((trig0 + x0 - 120.0) / 2.0), int((trig0 + x0) / 2.0), int((trig0 + x0 + 40.0) / 2.0)
    if i0 < 0 or i1 >= len(path):
        reject['balloon: past the stretch'] += 1
        return False
    y0 = path[ic].transform.rotation.yaw
    for wp in path[i0:i1]:
        if wp.is_junction or abs((wp.transform.rotation.yaw - y0 + 180) % 360 - 180) > 6.0:
            reject['balloon: junction or bend'] += 1
            return False
    c = path[ic]
    left, right = carriageway(c)
    if not 5.5 <= right - left <= 9.0:
        reject['balloon: carriageway not 5.5-9 m'] += 1
        return False
    cmap = world.get_map()
    tf = c.transform
    up = -1 if m.get('side', 'left') == 'left' else 1
    for dx in range(-24, 25, 6):
        for dy in (3.0, 8.0, 14.0, 20.0, 26.0, 32.0, 40.0):
            for sd in (-1, 1):
                if sd != up and dy > 30.0:
                    continue
                p = offset(tf, float(dx), (left - dy) if sd < 0 else (right + dy))
                if cmap.get_waypoint(p, project_to_road=False, lane_type=carla.LaneType.Sidewalk) is not None:
                    reject['balloon: a pavement near'] += 1
                    return False
                w = cmap.get_waypoint(p, project_to_road=False, lane_type=carla.LaneType.Driving)
                if w is not None and w.road_id != c.road_id:
                    reject['balloon: another road in the fields'] += 1
                    return False
    return True


VEG_TAGS = (9,)          # CARLA's semantic tag Vegetation (trees, bushes: no collision, ray casts miss them)
VEG_MAX = 0.02           # the share of vegetation allowed where the basket lands and drags and where the heap lies


def _streamed(world, loc, ticks=40):
    """A large map streams its tiles in round the hero, or the spectator when there is none (compile): the spectator
    over loc, then a few ticks."""
    world.get_spectator().set_transform(carla.Transform(carla.Location(loc.x, loc.y, loc.z + 60.0), carla.Rotation(pitch=-90.0)))
    for _ in range(ticks):
        world.wait_for_tick(10.0)


def _top_view(world, centre, yaw, alt=70.0, px=400, fov=90.0):
    """One semantic segmentation image straight down from alt m over centre, its top along yaw: (tags[row][col], metres
    per pixel at the ground)."""
    import queue
    bp = world.get_blueprint_library().find('sensor.camera.semantic_segmentation')
    bp.set_attribute('image_size_x', str(px))
    bp.set_attribute('image_size_y', str(px))
    bp.set_attribute('fov', str(fov))
    cam = world.spawn_actor(bp, carla.Transform(carla.Location(centre.x, centre.y, centre.z + alt),
                                                carla.Rotation(pitch=-90.0, yaw=yaw)))
    q = queue.Queue()
    cam.listen(q.put)
    img = None
    try:
        for _ in range(20):
            world.wait_for_tick(10.0)
            try:
                img = q.get(timeout=2.0)
            except queue.Empty:
                continue
            if img is not None:
                break
    finally:
        cam.stop()
        cam.destroy()
    if img is None:
        return None, None
    raw = img.raw_data
    tags = [[raw[(r * px + c) * 4 + 2] for c in range(px)] for r in range(px)]
    return tags, 2.0 * alt * math.tan(math.radians(fov / 2.0)) / px


def verify(world, path, a, trig0, reject):
    """With the place streamed in (the spectator moved there): the fields level with the road (within 0.6 m) along the
    basket's path and under the heap, and no trees or bushes (a top-down semantic image: Town12's roadside tree rows,
    which ray casts and ground projections pass through, stood where balloon-0001's basket first came down) in the
    field it comes down in (from the road's edge 40 m out, 24 m along) or where the heap lies (30 m out, 24 m along)."""
    m = a.get('motion') or {}
    x0 = float((a.get('place') or {}).get('along_m', 300.0))
    c = path[int((trig0 + x0) / 2.0)]
    left, right = carriageway(c)
    tf = c.transform
    up = -1 if m.get('side', 'left') == 'left' else 1
    _streamed(world, tf.location)

    def ground(p, top=3.0):
        gp = world.ground_projection(carla.Location(p.x, p.y, tf.location.z + top), top + 15.0)
        return None if gp is None else gp.location.z
    if ground(tf.location) is None:
        reject['balloon: the place not streamed in'] += 1
        return False
    for dy in (2.0, 6.0, 10.0, 14.0, 18.0):   # the basket's path in the upwind field: level
        for dx in (-2.0, 0.0, 2.0):
            gz = ground(offset(tf, dx, (left - dy) if up < 0 else (right + dy)))
            if gz is None or abs(gz - tf.location.z) > 0.6:
                reject['balloon: the field not level with the road'] += 1
                return False
    for dy in (2.0, 8.0, 14.0, 20.0, 26.0):   # under the heap: level (it may sink a little, never float)
        for dx in (-6.0, 0.0, 6.0):
            gz = ground(offset(tf, dx, (right + dy) if up < 0 else (left - dy)))
            if gz is None or abs(gz - tf.location.z) > 0.6:
                reject['balloon: the heap\'s field not level'] += 1
                return False
    # trees and bushes, in two top views: the upwind field, the downwind one (the image's top along the road)
    for sd, out_m in ((up, 40.0), (-up, 30.0)):
        edge = right if sd > 0 else left
        centre = offset(tf, 0.0, edge + sd * 0.5 * out_m)
        tags, mpp = _top_view(world, centre, tf.rotation.yaw)
        if tags is None:
            reject['balloon: no top view'] += 1
            return False
        n = len(tags)
        half_along, half_out = 12.0 / mpp, 0.5 * out_m / mpp
        r0, r1 = int(n / 2 - half_along), int(n / 2 + half_along)
        c0, c1 = int(n / 2 - half_out), int(n / 2 + half_out)
        cells = [tags[r][cc] for r in range(max(0, r0), min(n, r1)) for cc in range(max(0, c0), min(n, c1))]
        veg = sum(1 for t in cells if t in VEG_TAGS) / float(max(1, len(cells)))
        if veg > VEG_MAX:
            reject['balloon: trees or bushes where it lands or lies'] += 1
            return False
    return True


def spot(a, trig0):
    return int((trig0 + float((a.get('place') or {}).get('along_m', 300.0))) / 2.0)


BUILDERS = {'balloon_landing': build}
EXPERT = {'balloon_landing': expert}
SUITABLE = {'balloon_landing': suitable}
SPOT = {'balloon_landing': spot}
VERIFY = {'balloon_landing': verify}
ORACLE_TYPES = {'balloon_landing'}
BLOCKING = {'balloon_landing'}
ONSET_WORDS = {'balloon_landing': ('before the descent', 'balloon coming down')}
