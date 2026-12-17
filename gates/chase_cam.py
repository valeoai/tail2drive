"""
Chase camera from a second client: waits for the leaderboard's ego (role_name 'hero'), attaches an RGB camera
behind and above it, writes every `--every`-th frame as JPEG until the ego disappears (route over).

    python3 gates/chase_cam.py --port 2000 --out <dir> [--every 2] [--width 960 --height 540]

Works under the leaderboard's synchronous mode: sensor data reaches every client, this one only listens.
"""
import argparse
import os
import time

import carla

CLIP_PROFILE = 'Cinematic'   # camera post-process profile for clips (Content/Carla/Config/PostProcess)
import numpy as np
from PIL import Image


def find_hero(world, ignore=()):
    for a in world.get_actors().filter('vehicle.*'):
        if a.attributes.get('role_name') == 'hero' and a.id not in ignore:
            return a
    return None


# chase view: 8 m behind, 3.6 m above the ego's origin (ground), 8 deg down, 75 deg lens. At 960x540 the ego sits in the
# lower third (rows ~330-450), the horizon at row ~180, and a point 6 m up 30 m ahead of the ego is still in frame.
CHASE_BACK, CHASE_UP, CHASE_PITCH, CHASE_FOV = 8.0, 3.6, -8.0, 75
# hazard view, 60 deg lens (36 deg vertical at 16:9): candidates as (metres along the lane past the impact point, metres
# to the left, metres up), first with a clear view wins. The first one looks back at the impact point from ahead and
# across the road: it frames a fall from up to 6 m beside or above the lane, the resting object (~50 px for a 0.8 m
# barrel), and the ego from ~50 m out until it stops short of the object or swerves past it.
HAZARD_FOV = 60
HAZARD_AIM_UP = 2.5
HAZARD_CANDIDATES = ((10.0, 6.0, 5.0), (10.0, 3.5, 5.0), (12.0, 0.0, 4.5), (-9.0, 6.0, 5.0), (-9.0, -4.0, 4.0))
SEE_THROUGH = {'roads', 'roadlines', 'sidewalks', 'ground', 'terrain', 'water', 'sky', 'car', 'truck', 'bus',
               'motorcycle', 'bicycle', 'pedestrians', 'rider', 'train', 'vehicles', 'dynamic'}


def line_of_sight(world, a, b):
    """True when no static geometry (building, pole, wall, tree, sign...) cuts the segment a->b, ignoring its last metre
    (the target's own surface) and anything that moves. Without cast_ray, True."""
    try:
        hits = world.cast_ray(a, b)
    except (AttributeError, RuntimeError):
        return True
    for h in hits:
        if h.location.distance(b) < 1.0:
            continue
        name = str(h.label).split('.')[-1].lower()
        if name not in SEE_THROUGH:
            return False
    return True


GESTURE_FOV = 45.0


def gesture_camera_pose(world, rec, back_m=7.0, cam_z=1.6, aim_z=1.3):
    """Close-up of a person directing traffic, as the approaching driver sees them: 7 m up the road from them (towards
    the oncoming ego, 'fwd' is the ego's travel direction), 60 % of the way from them to their lane's centre, 1.6 m up,
    aimed at their chest so a raised arm stays in frame."""
    import math
    who = carla.Location(*rec['impact'])
    fx, fy = rec['fwd'][0], rec['fwd'][1]
    n = math.hypot(fx, fy) or 1.0
    fx, fy = fx / n, fy / n
    lane = world.get_map().get_waypoint(who).transform.location   # the nearest driving lane's centre
    ox, oy = (lane.x - who.x) * 0.6, (lane.y - who.y) * 0.6
    c = carla.Location(who.x - back_m * fx + ox, who.y - back_m * fy + oy, who.z + cam_z)
    aim = carla.Location(who.x, who.y, who.z + aim_z)
    yaw = math.degrees(math.atan2(aim.y - c.y, aim.x - c.x))
    pitch = math.degrees(math.atan2(aim.z - c.z, math.hypot(aim.x - c.x, aim.y - c.y)))
    return c, carla.Rotation(pitch=pitch, yaw=yaw), {'pose': 'gesture close-up', 'yaw': round(yaw, 1)}


def gantry_camera_pose(world, rec, back_m=38.0, right_m=6.0, cam_z=3.2, aim_up=4.6):
    """A gantry of lane signals (source lane_signals): from the hard shoulder back_m before it, right_m right of the
    closed lane's centre, cam_z up, aimed at the panels' height over that lane: the panels' lit faces, and the ego
    moving over (or not) beneath them."""
    import math
    g = carla.Location(*rec['impact'])
    fx, fy = rec['fwd'][0], rec['fwd'][1]
    n = math.hypot(fx, fy) or 1.0
    fx, fy = fx / n, fy / n
    rx, ry = -fy, fx                        # right of the travel direction (CARLA's y points right)
    c = carla.Location(g.x - back_m * fx + right_m * rx, g.y - back_m * fy + right_m * ry, g.z + cam_z)
    aim = carla.Location(g.x - 1.5 * right_m * rx, g.y - 1.5 * right_m * ry, g.z + aim_up)
    yaw = math.degrees(math.atan2(aim.y - c.y, aim.x - c.x))
    pitch = math.degrees(math.atan2(aim.z - c.z, math.hypot(aim.x - c.x, aim.y - c.y)))
    return c, carla.Rotation(pitch=pitch, yaw=yaw), {'pose': 'gantry from the shoulder', 'yaw': round(yaw, 1)}


def hazard_camera_pose(world, rec, ego_loc):
    """Pose of the fixed hazard camera from the monitor record: lane direction at impact ('fwd'), fall start ('start')."""
    import math
    imp = carla.Location(*rec['impact'])
    if rec.get('fwd'):
        fx, fy = rec['fwd'][0], rec['fwd'][1]
    else:                                   # older records: bearing from the ego to the impact point
        fx, fy = imp.x - ego_loc.x, imp.y - ego_loc.y
    n = math.hypot(fx, fy) or 1.0
    fx, fy = fx / n, fy / n
    lx, ly = fy, -fx                        # left of the travel direction (CARLA's y points right)
    start = carla.Location(*rec['start']) if rec.get('start') else carla.Location(imp.x, imp.y, imp.z + 4.0)
    aim = carla.Location(imp.x, imp.y, imp.z + HAZARD_AIM_UP)
    targets = (carla.Location(imp.x, imp.y, imp.z + 0.5), start,
               carla.Location(imp.x - 25.0 * fx, imp.y - 25.0 * fy, imp.z + 1.0))   # the ego on its approach
    cam = (rec.get('source_info') or {}).get('camera')
    if cam and os.environ.get('CB_HAZARD_CAND') in (None, ''):
        # the family's own pose (along, left, up from the impact point along its lane; aim likewise): streets whose
        # tree crowns overhang both kerbs left no clear candidate (firestation-0001, 15 Dec)
        (ca, cl, cu), (aa, al, au) = cam['at'], cam['aim']
        c = carla.Location(imp.x + ca * fx + cl * lx, imp.y + ca * fy + cl * ly, imp.z + cu)
        aim = carla.Location(imp.x + aa * fx + al * lx, imp.y + aa * fy + al * ly, imp.z + au)
        yaw = math.degrees(math.atan2(aim.y - c.y, aim.x - c.x))
        pitch = math.degrees(math.atan2(aim.z - c.z, math.hypot(aim.x - c.x, aim.y - c.y)))
        return c, carla.Rotation(pitch=pitch, yaw=yaw), {'candidate': 'family', 'pose': cam, 'yaw': round(yaw, 1),
                                                         'pitch': round(pitch, 1)}
    best = None
    # CB_HAZARD_CAND=<index>: that candidate only (ray casts pass through trees in CARLA 1.0: the clear test chose a
    # pose inside a tree's crown for ballchild-0012, 7 Dec)
    force = os.environ.get('CB_HAZARD_CAND')
    for i, (along, left, up) in enumerate(HAZARD_CANDIDATES):
        if force not in (None, '') and i != int(force):
            continue
        c = carla.Location(imp.x + along * fx + left * lx, imp.y + along * fy + left * ly, imp.z + up)
        clear = sum(line_of_sight(world, c, t) for t in targets)
        if best is None or clear > best[0]:
            best = (clear, i, c)
        if clear == len(targets):
            break
    clear, i, c = best
    yaw = math.degrees(math.atan2(aim.y - c.y, aim.x - c.x))
    pitch = math.degrees(math.atan2(aim.z - c.z, math.hypot(aim.x - c.x, aim.y - c.y)))
    return c, carla.Rotation(pitch=pitch, yaw=yaw), {'candidate': i, 'pose': HAZARD_CANDIDATES[i], 'clear': clear,
                                                     'yaw': round(yaw, 1), 'pitch': round(pitch, 1)}


def wheel_camera_pose(wheel, forward):
    """Track the loose wheel from the median side without inheriting its spin."""
    import math

    x, y = forward[:2]
    length = math.hypot(x, y)
    if not length:
        raise ValueError('Wheel camera needs the direction of the road')
    fx, fy = x / length, y / length
    target = wheel.get_location()
    camera = carla.Location(target.x + 5.0 * fx - 6.0 * fy,
                            target.y + 5.0 * fy + 6.0 * fx, target.z + 3.5)
    aim = target - camera
    return carla.Transform(camera, carla.Rotation(
        pitch=math.degrees(math.atan2(aim.z, math.hypot(aim.x, aim.y))),
        yaw=math.degrees(math.atan2(aim.y, aim.x)),
    ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--width', type=int, default=960)
    ap.add_argument('--height', type=int, default=540)
    ap.add_argument('--wait', type=float, default=1800.0, help='s to wait for the ego to appear')
    ap.add_argument('--reacquire', type=float, default=120.0,
                    help='s to wait for a NEW ego once the filmed one is gone (a world reload replaces it) before ending')
    ap.add_argument('--monitor-dir', default=None, help='run dir where the scenario writes corner_<id>.json: adds a '
                    'fixed hazard camera, frames in <out>_scene/')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    scene_out = args.out.rstrip('/') + '_scene'
    early_camera = os.environ.get('CB_EARLY_CAMERA') == '1'
    client = carla.Client('localhost', args.port)
    client.set_timeout(60.0)
    t0 = time.time()
    log = lambda msg: print('%.1f %s' % (time.time() - t0, msg), flush=True)
    # 'rec': start saving only once Bench2Drive's background traffic exists (it is spawned in view during the
    # first second of a route: filmed from frame 0, cars pop into existence); after 6 s of frames it starts anyway
    state = {'n': 0, 'last': None, 'scene_n': 0, 'rec': False, 'rec_since': None, 'wheel': None}
    seen = set()   # egos already filmed or found at start: a new one means a new world / a new route attempt

    def clear_frames():
        for d in (args.out, scene_out):
            if os.path.isdir(d):
                for f in os.listdir(d):
                    os.remove(os.path.join(d, f))
        state['n'] = state['scene_n'] = 0
        state['last'] = None

    def wait_hero(limit):
        t = time.time()
        while time.time() - t < limit:
            try:
                world = client.get_world()
                hero = find_hero(world, seen)
                if hero is not None:
                    return world, hero
            except RuntimeError:
                pass
            time.sleep(1.0)
        return None, None

    def save(img):   # JPEG via PIL: CARLA 1.0's save_to_disk writes PNG whatever the extension says
        if state['last'] is None:
            log('first chase frame %d' % img.frame)
        state['last'] = time.time()
        if not state['rec']:
            return
        if img.frame % args.every == 0:
            bgra = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)
            Image.fromarray(np.ascontiguousarray(bgra[:, :, 2::-1])).save(os.path.join(args.out, '%08d.jpg' % img.frame), quality=85)
            state['n'] += 1

    def save_scene(img):
        if not state['rec']:
            return
        if img.frame % args.every == 0:
            bgra = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)
            Image.fromarray(np.ascontiguousarray(bgra[:, :, 2::-1])).save(os.path.join(scene_out, '%08d.jpg' % img.frame), quality=85)
            state['scene_n'] += 1

    def camera_bp(world, fov):
        bp = world.get_blueprint_library().find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', str(args.width))   # set from args: CARLA 1.0 refuses as_str() on int attributes
        bp.set_attribute('image_size_y', str(args.height))
        bp.set_attribute('fov', str(fov))
        # CARLA 1.0's default RGB profile (AutomotiveHDR) blooms through a star-shaped lens kernel (FFT), which turns any
        # sun glint (a van's rear window) into a large star; Cinematic, the editor viewport's profile, blooms plainly
        if bp.has_attribute('post_process_profile'):
            bp.set_attribute('post_process_profile', CLIP_PROFILE)
        return bp

    def place_hazard_camera(world, hero):
        """Fixed hazard camera framing the fall, the landing point and the ego's approach (see hazard_camera_pose)."""
        import glob
        import json
        # the scenario's main hazard first (corner_<id>.json; the others are corner_<id>__<actor>.json): in glob's own
        # order a flagger's camera framed the arrow-board trailer, labelled as the close-up of the person (flagger-0001)
        for f in sorted(glob.glob(os.path.join(args.monitor_dir, 'corner_*.json')), key=lambda p: ('__' in os.path.basename(p), p)):
            try:
                rec = json.load(open(f))
            except (ValueError, OSError):
                continue
            if not rec.get('impact'):
                continue
            if rec.get('source') == 'wheel' and rec.get('actor_id') is not None and rec.get('fwd'):
                wheel = world.get_actor(rec['actor_id'])
                if wheel is not None:
                    os.makedirs(scene_out, exist_ok=True)
                    sc = world.spawn_actor(camera_bp(world, 65.0), wheel_camera_pose(wheel, rec['fwd']))
                    sc.listen(save_scene)
                    state['wheel'] = (wheel, rec['fwd'])
                    log('hazard camera tracking the wheel')
                    return sc
            if rec.get('carrier'):   # a load riding on a moving vehicle: the camera rides with the carrier, beside its rear
                # on the left, looking back at the load, its fall and the ego coming up behind; found by its type id
                car = [a for a in world.get_actors().filter(rec['carrier']) if a.attributes.get('role_name') == 'corner_scenery']
                if car:
                    os.makedirs(scene_out, exist_ok=True)
                    if rec.get('blueprint') == 'static.prop.bicyclefallen':
                        # Frame the roof as well as the road behind it so the complete bicycle slide is visible.
                        pose = carla.Transform(carla.Location(x=0.0, y=-5.5, z=3.9),
                                               carla.Rotation(pitch=-16.0, yaw=136.0))
                        fov = 78.0
                    else:
                        pose = carla.Transform(carla.Location(x=1.0, y=-5.0, z=4.0),
                                               carla.Rotation(pitch=-16.0, yaw=160.0))
                        fov = HAZARD_FOV
                    sc = world.spawn_actor(camera_bp(world, fov), pose, attach_to=car[0],
                                           attachment_type=carla.AttachmentType.Rigid)
                    sc.listen(save_scene)
                    log('hazard camera on the carrier {}'.format(car[0].type_id))
                    return sc
            if rec.get('source') in ('oncoming', 'overtake'):   # a wrong-way car or an overtaker: a camera riding with it, over its roof, looking ahead
                # at the ego coming head-on (a fixed camera at its start lost it within seconds); found by its type id
                car = [a for a in world.get_actors().filter(rec.get('blueprint', 'vehicle.*'))
                       if a.attributes.get('role_name') == 'corner_hazard']
                if car:
                    os.makedirs(scene_out, exist_ok=True)
                    sc = world.spawn_actor(camera_bp(world, HAZARD_FOV), carla.Transform(
                        carla.Location(x=-5.5, y=0.0, z=2.8), carla.Rotation(pitch=-8.0)),
                        attach_to=car[0], attachment_type=carla.AttachmentType.Rigid)
                    sc.listen(save_scene)
                    log('hazard camera on the {} {}'.format('overtaking car' if rec.get('source') == 'overtake' else 'wrong-way car', car[0].type_id))
                    return sc
            # a person directing traffic (close-up of the arms) or a temporary light (its lenses face the ego: the
            # general camera, ahead of it looking back, showed its back, works-0001), seen from the road as the ego does
            if rec.get('source') == 'lane_signals':   # an overhead gantry: its panels' faces, from the shoulder before it
                loc, rot, info = gantry_camera_pose(world, rec)
                os.makedirs(scene_out, exist_ok=True)
                sc = world.spawn_actor(camera_bp(world, HAZARD_FOV), carla.Transform(loc, rot))
                sc.listen(save_scene)
                log('gantry camera %s' % info)
                return sc
            if rec.get('source') in ('wave_through', 'narrow_priority'):
                is_wave = rec['source'] == 'wave_through'
                key = 'courtesy_driver' if is_wave else 'entry_sign_id'
                focus = world.get_actor((rec.get('source_info') or {}).get(key, 0))
                if focus is not None:
                    p = focus.get_location()
                    aim = dict(rec, impact=[p.x, p.y, p.z - 0.9 if is_wave else p.z])
                    loc, rot, info = (gesture_camera_pose(world, aim, back_m=9.0, cam_z=1.8) if is_wave else
                                      gesture_camera_pose(world, aim, back_m=10.0, cam_z=2.3, aim_z=2.0))
                    os.makedirs(scene_out, exist_ok=True)
                    sc = world.spawn_actor(camera_bp(world, 55.0), carla.Transform(loc, rot))
                    sc.listen(save_scene)
                    log('%s camera %s' % (key, info))
                    return sc
            if rec.get('source') in ('gesture', 'signal_prop'):
                # (a temporary light: its lamp head at 2.7-4.0 m, so from further back and higher, trailer to head)
                loc, rot, info = (gesture_camera_pose(world, rec, back_m=12.0, cam_z=2.2, aim_z=2.2)
                                  if rec.get('source') == 'signal_prop' else gesture_camera_pose(world, rec))
                os.makedirs(scene_out, exist_ok=True)
                sc = world.spawn_actor(camera_bp(world, GESTURE_FOV), carla.Transform(loc, rot))
                sc.listen(save_scene)
                log('gesture camera %s' % info)
                return sc
            loc, rot, info = hazard_camera_pose(world, rec, hero.get_location())
            os.makedirs(scene_out, exist_ok=True)
            sc = world.spawn_actor(camera_bp(world, HAZARD_FOV), carla.Transform(loc, rot))
            sc.listen(save_scene)
            log('hazard camera %s' % info)
            return sc
        return None

    def destroy(cams):
        for c in cams:
            if c is None:
                continue
            try:
                c.stop()
                c.destroy()
            except RuntimeError:
                pass

    try:   # an ego left over from a killed run is not the one to film
        seen |= {a.id for a in client.get_world().get_actors().filter('vehicle.*') if a.attributes.get('role_name') == 'hero'}
    except RuntimeError:
        pass
    world, hero = wait_hero(args.wait)
    if hero is None:
        log('no hero appeared')
        os._exit(1)
    while hero is not None:
        seen.add(hero.id)
        if state['n'] or state['scene_n']:
            log('new ego %d: dropping the %d frames of the previous one' % (hero.id, state['n']))
            clear_frames()
        log('filming hero %d on %s' % (hero.id, world.get_map().name))
        # RIGID mount: the pose is exactly the one given. (A SpringArm mount adds the given pitch to the arm's own
        # look-at angle -- CARLA's manual_control uses pitch=+8 behind the car -- so -17 deg looked down at ~-44 deg.)
        cams = [world.spawn_actor(camera_bp(world, CHASE_FOV),
                                  carla.Transform(carla.Location(x=-CHASE_BACK, z=CHASE_UP), carla.Rotation(pitch=CHASE_PITCH)),
                                  attach_to=hero, attachment_type=carla.AttachmentType.Rigid), None]
        cams[0].listen(save)
        state['rec'], state['rec_since'] = False, time.time()
        while not state['rec']:   # background traffic spawned (or 3 s of first frames passed): start recording
            time.sleep(0.2)
            try:
                bg = [a for a in world.get_actors().filter('vehicle.*') if a.attributes.get('role_name') == 'background']
            except RuntimeError:
                bg = []
            first = state['last'] is not None
            if (early_camera and first) or bg or (first and time.time() - state['rec_since'] > 6.0):
                if not early_camera:
                    time.sleep(0.5)   # let the background traffic spawn settle
                state['rec'] = True
                log('recording from here (%d background vehicles)' % len(bg))
            elif not first and time.time() - state['rec_since'] > 10.0:
                # no frame after 10 s: this loop never looked whether the ego still existed, and an ego gone before its
                # first frame (the world reloaded as the route started) was waited on for ever: every SimLingo film of
                # hangsignal-0101 came out empty (8 Dec). Gone: wait for the next ego; still there: mount the camera again
                try:
                    gone = client.get_world().get_actor(hero.id) is None
                except RuntimeError:
                    gone = True
                if gone:
                    break
                destroy(cams[:1])
                world = client.get_world()
                try:
                    cams[0] = world.spawn_actor(camera_bp(world, CHASE_FOV),
                                                carla.Transform(carla.Location(x=-CHASE_BACK, z=CHASE_UP), carla.Rotation(pitch=CHASE_PITCH)),
                                                attach_to=hero, attachment_type=carla.AttachmentType.Rigid)
                except RuntimeError:   # the ego went between the check and the mount ("parent actor not found":
                    cams[0] = None     # dodgein-0001's expert film, 8 Dec): wait for the next ego
                    break
                cams[0].listen(save)
                state['rec_since'] = time.time()
                log('no frame yet from hero %d: camera mounted again' % hero.id)
        if not state['rec']:
            log('hero %d gone before its first frame: waiting for the next ego' % hero.id)
            destroy(cams)
            world, hero = wait_hero(args.reacquire)
            continue
        while True:
            interval = 0.15 if early_camera and cams[1] is None else 2.0
            time.sleep(0.08 if state['wheel'] else interval)
            if args.monitor_dir and cams[1] is None:
                try:
                    cams[1] = place_hazard_camera(world, hero)
                except RuntimeError as e:
                    log('hazard camera spawn failed: %s' % e)
            if state['wheel']:
                wheel, forward = state['wheel']
                try:
                    cams[1].set_transform(wheel_camera_pose(wheel, forward))
                except RuntimeError:
                    state['wheel'] = None
            try:
                alive = hero.is_alive and find_hero(client.get_world(), seen - {hero.id}) is not None
            except RuntimeError:
                alive = False
            if not alive or (state['last'] is not None and time.time() - state['last'] > 120):
                log('hero %d gone (stalled %s)' % (hero.id, state['last'] is not None and time.time() - state['last'] > 120))
                break
        destroy(cams)
        state['wheel'] = None
        if state['n'] >= 50:   # a whole route was filmed (a leftover ego vanishes within seconds, at the world reload)
            break
        world, hero = wait_hero(args.reacquire)
    log('frames %d scene frames %d' % (state['n'], state['scene_n']))
    os._exit(0)   # the CARLA client's threads can keep the interpreter from exiting


if __name__ == '__main__':
    main()
