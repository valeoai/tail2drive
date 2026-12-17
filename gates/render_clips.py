"""
Audit clips for gates 5-7: the expert and the blind expert drive a compiled spec on a RENDERING CARLA 1.0 server
while gates/chase_cam.py films the ego from behind; frames become clips/<spec id>/<run>.mp4 (10 fps = real time).

    python3 gates/render_clips.py specs/falls_from_environment/fall-0001.yaml [...] --port 2000 [--seed 1] [--runs expert blind]

(--runs simlingo, tfpp or tfv6 films that learned policy instead of the expert.)

Writes clips/<spec id>/<run>.json too (the run's status, infractions and monitor record, as run_gates reports them).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import yaml

from runtime_paths import default_runtime
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'gates'))
import run_gates  # noqa: E402


def _font(size):
    for f in ('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


ONSET_WORDS = {'gesture': ('before the signal', 'signal started'), 'cross': ('before the crossing', 'crossing started'),
               'level_crossing_breach': ('barriers down', 'barrier struck'),
               'junction_cross': ('before the crossing', 'crossing started'),
               'follow_lane': ('before it moves', 'moving'), 'follow': ('before it moves', 'moving'),   # e.g. a pushed car
               'oncoming': ('before it sets off', 'wrong-way car driving'),
               'oncoming_bike': ('before it sets off', 'wrong-way cyclist riding'),
               'door_open': ('before the door opens', 'door opening'),
               'contraflow': ('works ahead', 'oncoming traffic in the lane'),
               'park_ahead': ('car ahead', 'car ahead parking'),
               'moveover': ('traffic stop ahead', 'traffic stop on the shoulder'),
               'lane_signals': ('lane closed ahead', 'lane closed ahead'),
               'static': ('in the lane', 'in the lane'),
               'overtake': ('before it pulls out', 'overtaking'), 'reverse_out': ('before it reverses', 'reversing'),
               'static': ('', 'in the lane'), 'surface': ('', 'patch ahead'),
               'signal_prop': ('temporary light', 'temporary light'),
               'zebra_wait': ('pedestrian waiting', 'pedestrian waiting'),
               'bus_depart': ('bus at its stop', 'bus at its stop'),
               # a dark junction (sig: its lights are off from the start) and a jam past a junction (keep_clear): the
               # clock runs from the scenario's trigger (they captioned 'fall started' until 29 Nov)
               'signal': ('', 'lights out'), 'keep_clear': ('', 'traffic stands past the junction')}   # default: 'fall started'
sys.path.insert(0, os.path.join(HERE, 'scenarios'))
import families  # noqa: E402
ONSET_WORDS.update(families.ONSET_WORDS)   # (scenario families in their own modules)


BICYCLES = ('vehicle.bh.crossbike', 'vehicle.diamondback.century', 'vehicle.gazelle.omafiets')


def onset_source(mon):
    """The monitor's source, a wrong-way cyclist told apart from a wrong-way car (same motion, other words)."""
    s = mon.get('source')
    if s == 'level_crossing' and (mon.get('source_info') or {}).get('variant') == 'breached':
        return 'level_crossing_breach'
    return 'oncoming_bike' if s == 'oncoming' and mon.get('blueprint') in BICYCLES else s


def clock(frame, onset, contact, hz=20.0, source=None):
    """Caption of a frame: time from the hazard's onset (the fall; a hand signal, a crossing: the monitor's `source`;
    simulation at 20 Hz), and CONTACT from that frame on."""
    if not onset:
        return ''
    t = (frame - onset) / hz
    before, after = ONSET_WORDS.get(source, ('before the fall', 'fall started'))
    txt = before if t < 0 else after
    txt = '{}   t {:+.1f} s'.format(txt, t)
    if contact and frame >= contact:
        txt += '   CONTACT'
    return txt


def label(img, title, right):
    """A dark caption bar across the top of a frame: view name left, clock right."""
    d = ImageDraw.Draw(img, 'RGBA')
    d.rectangle([0, 0, img.width, 30], fill=(16, 18, 20, 200))
    fnt = _font(18)
    d.text((10, 5), title, fill=(240, 240, 240), font=fnt)
    if right:
        w = d.textlength(right, font=fnt)
        d.text((img.width - w - 10, 5), right, fill=(255, 120, 100) if 'CONTACT' in right else (240, 240, 240), font=fnt)
    return img


def said_at(run_dir):
    """SimLingo's words per tick (its run's simlingo_text.jsonl), as a function frame -> the sentence it said last, its
    template's 'Follow the route.' and 'Waypoints:' cut off; None without a log."""
    p = os.path.join(run_dir, 'simlingo_text.jsonl')
    if not os.path.exists(p):
        return None
    ticks = []
    for line in open(p):
        try:
            t = json.loads(line)
        except ValueError:
            continue
        txt = t.get('text', '').replace('Waypoints:', '').replace('Follow the route.', '').strip()
        ticks.append((int(t['frame']), txt))
    ticks.sort()
    if not ticks:
        return None
    import bisect
    fs = [f for f, _ in ticks]

    def at(frame):
        k = bisect.bisect_right(fs, frame) - 1
        return ticks[k][1] if k >= 0 else ''
    return at


def subtitle(img, who, text):
    """What the policy says, in a band across the bottom of the frame (wrapped to two lines at most)."""
    if not text:
        return img
    d = ImageDraw.Draw(img, 'RGBA')
    fnt, fb = _font(20), _font(15)
    words, lines, cur = text.split(), [], ''
    for w in words:
        if d.textlength(cur + ' ' + w, font=fnt) > img.width - 40 and cur:
            lines.append(cur); cur = w
        else:
            cur = (cur + ' ' + w).strip()
    lines.append(cur)
    lines = lines[:2]
    h = 30 + 26 * len(lines)
    d.rectangle([0, img.height - h, img.width, img.height], fill=(10, 12, 14, 215))
    d.text((14, img.height - h + 6), who + ' says', fill=(240, 180, 60), font=fb)
    for i, l in enumerate(lines):
        d.text((14, img.height - h + 26 + 26 * i), ('\u201c' if i == 0 else '') + l + ('\u201d' if i == len(lines) - 1 else ''),
               fill=(245, 245, 245), font=fnt)
    return img


def clip(spec_path, run, port, seed, rvla, suffix=''):
    spec = yaml.safe_load(open(spec_path))
    xml = run_gates.route_files(spec)[1 if run == 'twin' else 0]
    xml = xml if os.path.isabs(xml) else os.path.join(HERE, xml)
    out = os.path.join(HERE, 'clips', spec['id'])
    name = run + ('_' + suffix if suffix else '')   # e.g. expert_anim: beside the clip it varies, never over it
    frames = os.path.join(out, name + '_frames')
    shutil.rmtree(frames, ignore_errors=True)
    os.makedirs(frames, exist_ok=True)
    open(os.path.join(out, '.filmed_here'), 'a').close()   # marks a clip filmed here as the newest copy
    run_dir = os.path.join(out, name + '_run')
    shutil.rmtree(run_dir, ignore_errors=True)   # a previous clip's monitor record would place the hazard camera
    shutil.rmtree(frames + '_scene', ignore_errors=True)
    cam_log = open(os.path.join(out, name + '_camera.log'), 'w')
    cam = subprocess.Popen([sys.executable, '-u', os.path.join(HERE, 'gates', 'chase_cam.py'), '--port', str(port),
                            '--out', frames, '--monitor-dir', run_dir], stdout=cam_log, stderr=subprocess.STDOUT)
    # a run named after a learned policy (simlingo, tfpp, tfv6) films that policy driving the corner case
    row = run_gates.run_route(xml, run_dir, port, seed, run == 'blind', rvla, 3600,
                              agent=run if run in ('simlingo', 'tfpp', 'tfv6') else 'expert')
    try:
        cam.wait(timeout=180)
    except subprocess.TimeoutExpired:
        cam.kill()
    mp4 = os.path.join(out, name + '.mp4')
    names = sorted(os.listdir(frames))
    first = int(os.path.splitext(names[0])[0]) if names else None
    mon = row.get('monitor') or {}
    breaches = (mon.get('source_info') or {}).get('broken_arm_frames') or []
    onset = breaches[0] if onset_source(mon) == 'level_crossing_breach' and breaches else mon.get('onset_frame')
    row['onset_in_clip_s'] = round((onset - first) / 20.0, 1) if (first is not None and onset) else None
    scene = frames + '_scene'
    have_scene = os.path.isdir(scene) and os.listdir(scene)
    contact = mon.get('contact_frame')
    # who gives the hand signal, from the spec (the monitor record does not keep it): an officer, a road worker with a
    # paddle (flagger), or a civilian whose raised hand is no signal (a distractor: authorised false)
    g = next((a for a in spec.get('actors') or [] if (a.get('motion') or {}).get('type') == 'gesture'), None) or {}
    who = ('crossing guard' if str(spec.get('id', '')).startswith('guard') else
           'road worker' if (g.get('motion') or {}).get('paddle') else
           'pedestrian' if g.get('authorised') is False else 'officer')
    said = said_at(run_dir) if run == 'simlingo' else None   # SimLingo's words, as subtitles
    for i, f in enumerate(names):   # this ffmpeg has no glob input: number them; chase left, hazard camera right
        src = os.path.join(frames, f)
        fr = int(os.path.splitext(f)[0])
        a = label(Image.open(src).convert('RGB'), 'chase camera', clock(fr, onset, contact, source=onset_source(row.get('monitor') or {})))
        if said is not None:   # under the chase view only: its half crops into a clip of its own
            a = subtitle(a, 'SimLingo', said(fr))
        if have_scene:
            sc = os.path.join(scene, f)
            b = Image.open(sc).convert('RGB') if os.path.exists(sc) else Image.new('RGB', a.size, (18, 20, 22))
            b = label(b, 'camera riding with the wrong-way {}'.format('cyclist' if onset_source(mon) == 'oncoming_bike' else 'car')
                      if mon.get('source') == 'oncoming' else
                      'camera riding with the overtaking car' if mon.get('source') == 'overtake' else
                      'close-up of the {} (fixed)'.format(who) if mon.get('source') == 'gesture' else
                      'close-up of the temporary light (fixed)' if mon.get('source') == 'signal_prop' else
                      'courtesy driver and oncoming lane' if mon.get('source') == 'wave_through' else
                      'priority sign and passage' if mon.get('source') == 'narrow_priority' else
                      'the gantry, from the hard shoulder (fixed)' if mon.get('source') == 'lane_signals' else
                      'camera riding with the {}'.format('truck' if 'carlacola' in str(mon.get('carrier')) else 'vehicle ahead')
                      if mon.get('carrier') else 'hazard camera (fixed)', '')
            both = Image.new('RGB', (a.width + b.width + 4, a.height), (255, 255, 255))
            both.paste(a, (0, 0)); both.paste(b, (a.width + 4, 0))
            a = both
        a.save(os.path.join(frames, 'f%06d.jpg' % i), quality=90)
        os.remove(src)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '10', '-i', os.path.join(frames, 'f%06d.jpg'),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', '-movflags', '+faststart',
                    '-vf', 'scale={}:-2'.format(1600 if have_scene else 960), mp4], check=False)
    row['clip'] = os.path.relpath(mp4, HERE) if os.path.exists(mp4) else None
    row['frames'] = len(os.listdir(frames))
    with open(os.path.join(out, name + '.json'), 'w') as f:
        json.dump(row, f, indent=1, default=str)
    shutil.rmtree(frames, ignore_errors=True)
    shutil.rmtree(scene, ignore_errors=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('specs', nargs='+')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--runs', nargs='+', default=['expert', 'blind'])
    ap.add_argument('--runtime', '--rvla', dest='rvla', metavar='PATH', default=default_runtime())
    ap.add_argument('--animate', action='store_true', help='animated props (CORNER_ANIMATE=1); the clips get the suffix anim')
    ap.add_argument('--suffix', default=None, help='clips/<id>/<run>_<suffix>.mp4 (and .json, _run) beside the usual ones')
    args = ap.parse_args()
    if args.animate:
        os.environ['CORNER_ANIMATE'] = '1'
    suffix = args.suffix if args.suffix is not None else ('anim' if args.animate else '')
    for s in args.specs:
        for r in args.runs:
            row = clip(s, r, args.port, args.seed, args.rvla, suffix)
            print(os.path.basename(s), r, {k: row.get(k) for k in ('status', 'DS', 'hit_hazard', 'clip', 'frames')},
                  flush=True)


if __name__ == '__main__':
    main()
