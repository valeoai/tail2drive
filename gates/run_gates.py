"""
Automatic gates 1, 3, 4 and 8 for one compiled spec, on a running CARLA 1.0 server (GPU-less is enough).

    python3 gates/run_gates.py specs/falls_from_environment/fall-0001.yaml --port 2000 [--rvla PATH]

The gate runs share a seed. Expert repeat checks whether the scenario and evaluator produce consistent outcomes
within the gate tolerances. Four Bench2Drive leaderboard runs of the route:
    expert          ego = expert/corner_expert.py (the oracle)
    expert_repeat   the same run again: gate 1 also asks that the benchmark be repeatable
    blind           CORNER_EXPERT_BLIND=1 = PDM-Lite as shipped, which ignores loose objects
    twin            the same route without the object, ego = the expert
Gates (thresholds in config/gates.yaml):
    1 runs        expert and twin finish (an expert stopped after hitting the object counts as run), the scenario
                  builds, the fall starts; and expert_repeat agrees with expert (same contact, same status, minimum
                  TTC within repeat_ttc_tol_s)
    3 solvable    the expert completes the route with no infraction except Bench2Drive's min-speed note, never
                  touches the object, and its minimum time-to-collision with it stays >= min_ttc_s
    (hand signals, a `gesture` actor: gate 3 also needs the expert to obey -- stop when told, drive on when waved
     through, from the scenario's DirectingOracle -- and gate 4 also passes when the blind run or the policy disobeys)
    4 not trivial the blind expert touches the object, or the learned policy does (--policy simlingo: a fifth run,
                  `policy`, ego = official SimLingo; for hazards PDM-Lite as shipped already sees, e.g. road users;
                  --policy tfpp: TransFuser++, Fail2Drive's TFv5, its runs in policy_tfpp and policy_twin_tfpp;
                  --policy tfv6: TransFuser v6 of LEAD, runs in policy_tfv6 and policy_twin_tfv6)
    8 twin        the twin completes with no infraction except min-speed
Every run stops 10 s after the ego touches the object: its verdict is known, and otherwise a stuck ego waits out
Bench2Drive's blocked-vehicle timeout (minutes of game time). Runs go to runs/<date>/<spec id>/, verdicts into the
spec's `gates` field (status -> gated, or rejected with the first failing gate).
"""
import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys
import time

import yaml

from policy_film import finish_film, start_film
from runtime_paths import default_runtime, resolve_runtime

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def family_oracles():
    """Motion types the scenario families (scenarios/families/) score by an oracle."""
    if os.path.join(HERE, 'scenarios') not in sys.path:
        sys.path.insert(0, os.path.join(HERE, 'scenarios'))
    import families
    return families.ORACLE_TYPES


_TM_COUNT = [0]


def next_tm_port(port):
    """A fresh traffic-manager port per run (a run stopped after contact leaves its TM port behind):
    10000 + (port % 1000) * 50 + n % 50: lanes on different ports never share one, and every port maps below 65536
    (the old * 100 overflowed from port x600 on: no traffic manager, no run)."""
    _TM_COUNT[0] += 1
    return 10000 + (port % 1000) * 50 + _TM_COUNT[0] % 50


def _code_version():
    """The deployed commit (VERSION, written by ops/deploy.sh), recorded in every verdict."""
    try:
        return open(os.path.join(HERE, 'VERSION')).read().strip()
    except OSError:
        return None


CODE_VERSION = _code_version()


def route_files(spec):
    """(route xml, twin xml) of a compiled spec: from its `compiled` block, else the files compile_spec.py writes
    (routes/<category>/<id>.xml), so a spec copy that lost the block (it is written back on the cluster only) still runs."""
    c = spec.get('compiled') or {}
    if c.get('route_xml') and c.get('twin_xml'):
        return c['route_xml'], c['twin_xml']
    base = os.path.join(HERE, 'routes', spec.get('category', 'falling_objects'), spec['id'])
    if os.path.exists(base + '.xml') and os.path.exists(base + '_twin.xml'):
        return base + '.xml', base + '_twin.xml'
    raise SystemExit('%s is not compiled: run loop/compile_spec.py first' % spec['id'])


# TransFuser++ (Fail2Drive's TFv5, all towns: camera + LiDAR, trained on PDM-Lite data), the second policy: its
# team_code (github.com/autonomousvision/fail2drive) and checkpoint (huggingface.co/SimonGer/TFv5) in fail2drive_src/
# beside this tree, or CORNER_TFPP
TFPP_ROOT = os.environ.get('CORNER_TFPP') or os.path.join(os.path.dirname(HERE), 'fail2drive_src')
# TransFuser v6 (LEAD, CVPR 2026: camera + 2 LiDARs + 4 radars, trained on LEAD's expert data), the third policy: LEAD's
# code (github.com/autonomousvision/lead, branch cvpr2026), its checkpoint in outputs/checkpoints/tfv6_resnet34
# (huggingface.co/ln2697/tfv6, the ResNet34 variant the README recommends, seed 0 as download_one_checkpoint.sh
# fetches it), pydeps/ (LEAD's pins the image lacks) and hf_cache/ in lead_src/ beside this tree, or
# CORNER_TFV6; the agent is LEAD's, through gates/tfv6_agent.py
TFV6_ROOT = os.environ.get('CORNER_TFV6') or os.path.join(os.path.dirname(HERE), 'lead_src')
SIMLINGO_CKPT = os.environ.get('CORNER_SIMLINGO_CKPT') or os.path.join(
    os.path.dirname(HERE), 'simlingo_ckpt', 'pytorch_model.pt')


def run_route(xml, out, port, seed, blind, rvla, timeout_s, stop_on_contact=True, agent='expert'):
    xml, out = os.path.abspath(xml), os.path.abspath(out)   # the evaluator runs from rvla/simlingo
    try:   # SimLingo's words are appended per tick: a rerun in the same folder starts a fresh log
        os.remove(os.path.join(out, 'simlingo_text.jsonl'))
    except OSError:
        pass
    os.makedirs(out, exist_ok=True)
    # a rerun on the same day writes into the same folder: an earlier run's hazard log (contact set) made the contact
    # watcher stop the new run 10 s in, and its result.json could be read as this run's
    for f in glob.glob(os.path.join(out, 'corner_*.json')) + [
        os.path.join(out, name) for name in ('result.json', 'live.txt', 'score_trace.jsonl')
    ]:
        if os.path.exists(f):
            os.remove(f)
    b2d, work_dir = resolve_runtime(rvla)
    carla_root = os.environ.get('CARLA_ROOT', '/workspace')
    env = dict(os.environ)
    env.update({
        'CARLA_ROOT': carla_root, 'CARLA_VERSION': '1.0', 'CARLA_EXTERNAL_SERVER': '1',
        'SCENARIO_RUNNER_ROOT': os.path.join(b2d, 'scenario_runner'),
        'B2D_EXTRA_SCENARIO_DIRS': os.path.join(HERE, 'scenarios'),
        'PYTHONPATH': ':'.join([os.path.join(b2d, 'leaderboard'), os.path.join(b2d, 'scenario_runner'),
                                os.path.join(carla_root, 'PythonAPI', 'carla'), os.path.join(b2d, 'leaderboard', 'team_code'),
                                os.path.join(HERE, 'expert'), os.path.join(HERE, 'scenarios')]),
        'SAVE_PATH': out, 'WORK_DIR': work_dir, 'IS_BENCH2DRIVE': '1', 'DATAGEN': '0',
        'ROUTES': xml, 'CORNER_EXPERT_BLIND': '1' if blind else '0', 'CORNER_SEED': str(seed),
        'B2D_NO_FRONT_VEHICLES_IN_EGO_LANE': '1',   # no car ahead in the ego lane at start (none to delete later)
        'CORNER_BLOCKED_S': os.environ.get('CORNER_BLOCKED_S', '20'),   # route ends after 20 s stopped (Bench2Drive: 60)
    })
    if agent == 'tfpp':   # its own team_code first: it has a config.py, nav_planner.py ... as SimLingo's team_code does
        env['PYTHONPATH'] = ':'.join([os.path.join(TFPP_ROOT, 'team_code'), os.path.join(b2d, 'leaderboard'),
                                      os.path.join(b2d, 'scenario_runner'), os.path.join(carla_root, 'PythonAPI', 'carla'),
                                      os.path.join(HERE, 'scenarios'), os.path.join(HERE, 'pydeps')])
        # (IS_BENCH2DRIVE stays 1: Bench2Drive's leaderboard appends '+<route>' to the agent config, which TF++ strips then)
        # its image encoder is built with timm's ImageNet weights (then overwritten by the checkpoint): from the cache in
        # fail2drive_src/hf_cache, offline (for machines without internet access)
        if os.path.isdir(os.path.join(TFPP_ROOT, 'hf_cache', 'hub')):
            env.update(HF_HUB_CACHE=os.path.join(TFPP_ROOT, 'hf_cache', 'hub'), HF_HUB_OFFLINE='1')
    if agent == 'tfv6':   # LEAD's `lead` package, then its pins in lead_src/pydeps (numpy 1.26 among them: TFv6 runs only)
        env['PYTHONPATH'] = ':'.join([TFV6_ROOT, os.path.join(TFV6_ROOT, 'pydeps'), os.path.join(b2d, 'leaderboard'),
                                      os.path.join(b2d, 'scenario_runner'), os.path.join(carla_root, 'PythonAPI', 'carla'),
                                      os.path.join(HERE, 'scenarios')])
        env['LEAD_PROJECT_ROOT'] = TFV6_ROOT   # LEAD's configs read files under it (its README exports it)
        # (IS_BENCH2DRIVE stays 1: LEAD's agent strips the '+<route>' Bench2Drive's leaderboard appends to its config)
        # its image encoder is built with timm's ImageNet ResNet34 (then overwritten by the checkpoint): from the cache in
        # lead_src/hf_cache, offline, as TF++'s
        if os.path.isdir(os.path.join(TFV6_ROOT, 'hf_cache', 'hub')):
            env.update(HF_HUB_CACHE=os.path.join(TFV6_ROOT, 'hf_cache', 'hub'), HF_HUB_OFFLINE='1')
        # its ground removal, every tick, is numba-parallel (OpenMP) with LAPACK calls inside: by default one thread per
        # core the job sees (e.g., 64 under an 8-CPU quota) with OpenBLAS threads nested in them, 0.4-0.5 s a call and
        # the container's CPU quota spent spinning (the first smoke drove at 0.03x real time, 29 Nov); 4 threads: 0.05 s
        for k, v in (('NUMBA_NUM_THREADS', '4'), ('OMP_NUM_THREADS', '4'), ('OPENBLAS_NUM_THREADS', '1')):
            env.setdefault(k, v)
    if agent == 'custom':   # your own agent (--policy custom --agent ... --agent-config ...): its Python path first
        extra = os.environ.get('CB_AGENT_PYTHONPATH', '')
        env['PYTHONPATH'] = (extra + ':' if extra else '') + env['PYTHONPATH']
    if agent == 'simlingo':   # rvla's agent imports simlingo_training; settings as the 0.9.15-vs-1.0 comparison, plus
        env['PYTHONPATH'] = work_dir + ':' + env['PYTHONPATH']   # the CUDA-graph decode (FAST_EVAL)
        env.update({'MODEL_EVAL': '1', 'SIMLINGO_USE_COT': '1', 'SIMLINGO_USE_FLASH_ATTN': '0',
                    'SIMLINGO_SAVE_DEBUG_IMAGES': '0', 'FAST_EVAL': '1',
                    # what it says on each tick (carla10_port/rvla_patch/simlingo_text.patch): said vs did at the cue
                    'CORNER_SIMLINGO_TEXT': os.path.join(out, 'simlingo_text.jsonl')})
    # through gates/lb_entry.py: Tail2Drive's runtime fixes to Bench2Drive (Town_C, Eixample), then the evaluator
    cmd = [sys.executable, '-u', os.path.join(HERE, 'gates', 'lb_entry.py'),
           os.path.join(b2d, 'leaderboard', 'leaderboard', 'leaderboard_evaluator.py'),
           '--routes=' + xml, '--repetitions=1', '--track=SENSORS', '--checkpoint=' + os.path.join(out, 'result.json'),
           '--debug-checkpoint=' + os.path.join(out, 'live.txt'), '--timeout=600',
           *(['--agent=' + os.path.join(work_dir, 'team_code', 'agent_simlingo.py'), '--agent-config=' + SIMLINGO_CKPT]
             if agent == 'simlingo' else
             ['--agent=' + os.path.join(TFPP_ROOT, 'team_code', 'sensor_agent.py'),
              '--agent-config=' + os.path.join(TFPP_ROOT, 'checkpoints', 'tfpp')] if agent == 'tfpp' else
             ['--agent=' + os.path.join(HERE, 'gates', 'tfv6_agent.py'),
              '--agent-config=' + os.path.join(TFV6_ROOT, 'outputs', 'checkpoints', 'tfv6_resnet34')] if agent == 'tfv6' else
             ['--agent=' + os.path.abspath(os.environ['CB_AGENT']), '--agent-config=' + os.environ.get('CB_AGENT_CONFIG', '')]
             if agent == 'custom' else
             ['--agent=' + os.path.join(HERE, 'expert', 'corner_expert.py'), '--agent-config=']),
           '--traffic-manager-seed={}'.format(seed), '--port={}'.format(port),
           '--traffic-manager-port={}'.format(next_tm_port(port)), '--debug', '0']
    film = None
    if agent != 'expert' and (agent != 'custom' or
                             os.path.dirname(os.path.abspath(os.environ['CB_AGENT'])) != os.path.join(HERE, 'expert')):
        agent_path = next(arg.split('=', 1)[1] for arg in cmd if arg.startswith('--agent='))
        agent_config = next(arg.split('=', 1)[1] for arg in cmd if arg.startswith('--agent-config='))
        policy = os.path.splitext(os.path.basename(agent_path))[0] if agent == 'custom' else agent
        if agent == 'simlingo' and env.get('SIMLINGO_BLUE_GATE') == '1':
            policy = 'blue'
        film = start_film(out, xml, seed, os.environ.get('CORNER_POLICY_NAME') or policy, agent_path, agent_config)
        env['CORNER_POLICY_FILM'] = str(film)
    with open(os.path.join(out, 'run.log'), 'w') as log:
        p = subprocess.Popen(cmd, cwd=work_dir, env=env, stdout=log, stderr=subprocess.STDOUT)
        t0, contact_at, rc = time.time(), None, None
        while rc is None:
            try:
                rc = p.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                pass
            if time.time() - t0 > timeout_s:
                p.kill()
                rc = 124
                break
            if contact_at is None and stop_on_contact:
                if monitor_contact(out):
                    contact_at, why = time.time(), 'stopped_after_contact'
                elif monitor_decided(out):   # an oracle's verdict that cannot change (an ego stuck facing a contraflow)
                    contact_at, why = time.time(), 'stopped_decided'
            if contact_at is not None and time.time() - contact_at > 10:   # the verdict is in: stop instead of
                p.terminate()                                               # waiting out the blocked-ego timeout
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
                rc = why
        p.wait()
    row = summarise(out, rc)
    if film is not None:
        row['policy_film'] = str(film)
        row['policy_film_status'] = finish_film(film)
    return row


def monitor_contact(out):
    for f in glob.glob(os.path.join(out, 'corner_*.json')):
        try:
            if json.load(open(f)).get('contact'):
                return True
        except (ValueError, OSError):
            pass
    return False


def monitor_decided(out):
    """A hazard log whose oracle says its verdict is final (WorksOracle: the ego stuck in the contraflow lane)."""
    for f in glob.glob(os.path.join(out, 'corner_*.json')):
        try:
            if (json.load(open(f)).get('oracle') or {}).get('decided'):
                return True
        except (ValueError, OSError):
            pass
    return False


def load_route_record(out):
    with open(os.path.join(out, 'result.json')) as checkpoint:
        record = json.load(checkpoint)['_checkpoint']['records'][0]
    if not isinstance(record, dict):
        raise ValueError('The checkpoint route record must be a JSON object')
    return record


def summarise(out, rc):
    row = {'rc': rc}
    txt = open(os.path.join(out, 'run.log'), errors='replace').read()
    row['skipped_scenario'] = bool(re.search(r"Skipping scenario", txt))
    mb = re.search(r"blueprint '([^']+)' not found", txt)
    if mb:
        row['missing_blueprint'] = mb.group(1)
    row['tracebacks'] = txt.count('Traceback (most recent call last)')
    try:
        rec = load_route_record(out)
        row['status'] = rec['status']
        row['DS'] = rec['scores']['score_composed']
        row['RC'] = rec['scores']['score_route']
        inf = {k: v for k, v in rec['infractions'].items() if v}
        row['infractions'] = {k: len(v) for k, v in inf.items()}
        row['collision_msgs'] = [m for k, v in inf.items() if k.startswith('collisions') for m in v]
    except Exception as e:  # noqa
        if rc == 'stopped_after_contact':
            row['status'] = 'stopped after contact'
        elif rc == 'stopped_decided':
            row['status'] = 'stopped, verdict decided'
        elif rc == 124:   # the wall-clock cap: no record, and no verdict on the hazard either (it may lie further on)
            gt = re.findall(r'Game time = ([0-9.]+)', txt)
            row['status'] = 'timed out (wall cap, game time {} s)'.format(gt[-1] if gt else '?')
        else:
            row['status'] = 'no record ({})'.format(type(e).__name__)
        row['infractions'], row['collision_msgs'] = {}, []
    # every hazard's log: corner_<id>.json is the scenario's first hazard, corner_<id>__<actor>.json the others. The main
    # record stays the first's; contact, the closest call and the onset are taken over all of them (one log = as before)
    mons = {}
    for f in sorted(os.listdir(out)):
        if f.startswith('corner_') and f.endswith('.json'):
            try:
                mons[f] = json.load(open(os.path.join(out, f)))
            except (ValueError, OSError):
                pass
    if mons:
        main_f = next((f for f in mons if '__' not in f), next(iter(mons)))
        m = dict(mons[main_f])
        ttcs = [(v['min_ttc_s'], v.get('min_ttc_at')) for v in mons.values() if v.get('min_ttc_s') is not None]
        if ttcs:
            m['min_ttc_s'], m['min_ttc_at'] = min(ttcs, key=lambda t: t[0])
        onsets = [v['onset_frame'] for v in mons.values() if v.get('onset_frame') is not None]
        m['onset_frame'] = min(onsets) if onsets else None
        m['contact'] = any(v.get('contact') for v in mons.values())
        if len(mons) > 1:
            m['hazards'] = {f: {k: v.get(k) for k in ('blueprint', 'source', 'contact', 'min_ttc_s', 'onset_frame')} for f, v in mons.items()}
        row['monitor'] = m
        row['hit_hazard'] = m['contact'] or any(
            ('id=' + str(v.get('actor_id'))) in msg or (v.get('blueprint') or '@') in msg
            for v in mons.values() if v.get('actor_id') is not None for msg in row['collision_msgs'])
    else:
        row['monitor'], row['hit_hazard'] = None, False
    return row


def _pack_provides(blueprint_id):
    """Whether an installed content pack provides this blueprint (scenarios/packs.py)."""
    try:
        sys.path.insert(0, os.path.join(HERE, 'scenarios'))
        import packs
        return packs.provides(blueprint_id)
    except Exception:  # noqa: no packs module or folder: do not guess
        return False


def finished(r):
    return r.get('status') in ('Completed', 'Perfect') or str(r.get('status', '')).startswith('Completed')


def clean(r, allowed):
    return all(k in allowed for k in r.get('infractions', {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spec')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--runtime', '--rvla', dest='rvla', metavar='PATH', default=default_runtime())
    ap.add_argument('--route-timeout', type=int, default=900, help='wall-clock cap per run (s): a run still going is a stuck ego')
    ap.add_argument('--policy-route-timeout', type=int, default=1800,
                    help='the same for the learned policy: SimLingo drives at ~0.065x real time, so 900 s was 47-71 s of '
                         'game time and cut 18 policy runs before the end of their route (25-27 Nov, read as "safe")')
    ap.add_argument('--dev', action='store_true', help='expert and blind only (while developing a category); full gates for acceptance')
    ap.add_argument('--reuse', nargs='*', default=[], help='runs to take from an earlier run dir instead of rerunning (e.g. blind twin)')
    ap.add_argument('--reuse-from', default=None, help='a spec\'s earlier run folder (runs/<date>/<id>): recompute its gates '
                                                       'from the runs there, driving nothing (e.g. after a threshold change)')
    ap.add_argument('--only', nargs='*', default=None, help='run only these (e.g. policy): a policy sweep over gated specs')
    ap.add_argument('--agent', default=None, help='with --policy custom: your leaderboard agent file (get_entry_point, '
                    'sensors, run_step), its runs in policy_custom / policy_twin_custom')
    ap.add_argument('--agent-config', default='', help='with --policy custom: the path handed to its setup()')
    ap.add_argument('--agent-pythonpath', default='', help='with --policy custom: colon-separated paths its imports need')
    ap.add_argument('--policy', choices=['none', 'simlingo', 'tfpp', 'tfv6', 'custom'], default=None,
                    help='a learned policy driven too (default: config/gates.yaml not_trivial.policy); gate 4 passes if '
                         'the blind expert or the policy touches the hazard')
    ap.add_argument('--tag', default=None, help='a repeat of the policy runs (e.g. rep1, with --only policy): folders '
                    'policy[_<policy>]_<tag>, verdict file policy[_<policy>]_<tag>.json, and the verdict carries the tag, '
                    'so tools/inventory.py reports it as a repeat instead of taking it as the policy\'s outcome')
    ap.add_argument('--speeds', type=float, nargs='+', default=None,
                    help='the speed gate only (gate 9, gates/speed_gate.py, opt-in): the expert and the blind expert at these '
                         'multiples of the expert\'s cruise speed (e.g. 0.6 1.0 1.3); its own runs and verdict, the spec untouched')
    ap.add_argument('--animate', action='store_true', help='animals that walk (scenarios/corner_scenario.py Articulated: '
                    'a body and four legs) for actors whose spec does not say animate: false/true (CORNER_ANIMATE=1)')
    args = ap.parse_args()
    if args.speeds:   # gate 9 alone (gates/speed_gate.py): no other gate run or recomputed, nothing written to the spec
        import speed_gate
        speed_gate.run(args.spec, args.port, args.speeds, args.rvla, args.route_timeout)
        return
    if args.animate:
        os.environ['CORNER_ANIMATE'] = '1'   # the leaderboard's environment is copied from this one (run_route)
    if args.tag and not (args.only and all(n.startswith('policy') or n == 'expert' for n in args.only)):
        sys.exit('--tag repeats policy runs only: add --only policy [policy_twin]')
    if args.policy == 'custom':   # run_route reads them from the environment (workers pass gate_args the same way)
        if not args.agent:
            sys.exit('--policy custom needs --agent <your agent file>')
        os.environ.update(CB_AGENT=os.path.abspath(args.agent), CB_AGENT_CONFIG=args.agent_config,
                          CB_AGENT_PYTHONPATH=args.agent_pythonpath)
    spec = yaml.safe_load(open(args.spec))
    cfg = yaml.safe_load(open(os.path.join(HERE, 'config', 'gates.yaml')))
    allowed = set(cfg['solvable']['allowed_infractions'])
    root = os.path.join(HERE, 'runs', datetime.date.today().isoformat(), spec['id'])
    if args.reuse_from:   # recompute the gates from an earlier run's folders (e.g. after a threshold change)
        root = os.path.abspath(args.reuse_from)
        args.reuse = ['expert', 'expert_repeat', 'blind', 'twin', 'policy']
    xml, twin = route_files(spec)
    xml = xml if os.path.isabs(xml) else os.path.join(HERE, xml)
    twin = twin if os.path.isabs(twin) else os.path.join(HERE, twin)

    policy = args.policy or (cfg.get('not_trivial') or {}).get('policy') or 'none'
    if args.only and policy == 'none' and 'policy' in args.only:
        sys.exit('--only policy needs --policy')
    plan = [('expert', xml, False, 'expert'), ('expert_repeat', xml, False, 'expert'), ('blind', xml, True, 'expert'),
            ('twin', twin, False, 'expert')] + ([('policy', xml, False, policy)] if policy != 'none' else [])
    # the learned policy on the twin (the same route without the hazard): only when asked (--only ... policy_twin), for
    # the benchmark's headline number, the gap between how the policy drives the corner case and the plain route
    if policy != 'none' and args.only and 'policy_twin' in args.only:
        plan.append(('policy_twin', twin, False, policy))
    # spec twin: false: no twin run, gate 1
    # needs the expert only, gate 8 is skipped (recorded as passed, 'skipped')
    no_twin = spec.get('twin') is False
    if no_twin:
        plan = [p for p in plan if p[0] not in ('twin', 'policy_twin')]
    if args.dev:
        args.only = ['expert', 'blind'] + (['policy'] if policy != 'none' else [])
    if args.only:   # e.g. --only policy: drive the learned policy alone on a gated spec, no gate recomputed
        plan = [p for p in plan if p[0] in args.only]
    # a second policy's runs get their own folders (policy_tfpp, policy_twin_tfpp) and verdict file: SimLingo's keep
    # policy, policy_twin and policy.json, which a TF++ run on the same day would otherwise overwrite
    sfx = '' if policy in ('none', 'simlingo') else '_' + policy
    if args.tag:   # a repeat: its own folders and verdict file, beside the runs it repeats
        sfx += '_' + args.tag
    runs = {}
    for name, route, blind, agent in plan:
        out = os.path.join(root, name + (sfx if name.startswith('policy') else ''))
        if name in args.reuse and os.path.exists(os.path.join(out, 'run.log')):
            runs[name] = summarise(out, 'reused')
        else:
            runs[name] = run_route(route, out, args.port, 1, blind, args.rvla,
                                   args.route_timeout if agent == 'expert' else args.policy_route_timeout, agent=agent)
        print(name, {k: runs[name].get(k) for k in ('status', 'DS', 'infractions', 'hit_hazard')},
              {k: (runs[name]['monitor'] or {}).get(k) for k in ('min_ttc_s', 'pass_clearance_m')}, flush=True)
        if "couldn't be set up" in str(runs[name].get('status')):   # the agent, not the scenario: no verdict (the
            sys.exit('{}: agent {} could not be set up, see {}/run.log'.format(name, agent, out))   # worker files it failed)
        bp = runs[name].get('missing_blueprint')
        if bp and _pack_provides(bp):
            # the server, not the spec: it mounted an older build of the pack (a mounted pack stays until a restart,
            # scenarios/packs.py) and the asset is missing there. Servers holding CBToys 1.0.0 rejected
            # all 16 robot specs at gate 1 this way. No verdict: gates/worker.sh restarts its server and requeues the spec
            sys.exit('RESTART_SERVER {}: blueprint {} not on this server, but an installed pack has it'.format(name, bp))

    if args.dev:
        e, b = runs['expert'], runs['blind']
        v = {'dev': True, 'expert_status': e.get('status'), 'expert_hit': bool(e.get('hit_hazard')),
             'expert_min_ttc_s': (e.get('monitor') or {}).get('min_ttc_s'), 'expert_infractions': e.get('infractions'),
             'blind_status': b.get('status'), 'blind_hit': bool(b.get('hit_hazard')),
             'built': bool(e.get('monitor') and e['monitor'].get('onset_frame') is not None), 'runs_dir': os.path.relpath(root, HERE), 'code': CODE_VERSION}
        if 'policy' in runs:
            v.update(policy_status=runs['policy'].get('status'), policy_hit=bool(runs['policy'].get('hit_hazard')))
        with open(os.path.join(root, 'dev.json'), 'w') as f:
            json.dump({'verdict': v, 'runs': runs}, f, indent=1, default=str)
        print(json.dumps(v, default=str))
        return
    if args.only and not all(k in runs for k in ('expert', 'expert_repeat', 'blind') + (() if no_twin else ('twin',))):
        pol = runs.get('policy') or {}
        v = {'policy_only': True, 'policy': policy, 'runs': sorted(runs), 'runs_dir': os.path.relpath(root, HERE),
             'code': CODE_VERSION, **({'tag': args.tag} if args.tag else {})}
        if 'policy' in runs:
            v.update(status=pol.get('status'), DS=pol.get('DS'), hit_hazard=bool(pol.get('hit_hazard')),
                     min_ttc_s=(pol.get('monitor') or {}).get('min_ttc_s'), infractions=pol.get('infractions'))
            mon = pol.get('monitor') or {}   # the ego's reaction to the hazard (HazardMonitor, since 29 Nov)
            react = {k: mon.get(k) for k in ('onset_ego_speed_ms', 'min_speed_after_onset_ms', 'contact_ego_speed_ms',
                                             'reaction_s', 'source') if mon.get(k) is not None}
            if react:
                v['reaction'] = react
        o = (pol.get('monitor') or {}).get('oracle')
        if o:   # a hand signal was given: did the policy obey it (stop while signalled, then go)?
            v['oracle'] = {k: o.get(k) for k in ('given', 'stopped', 'stop_gap_m', 'passed_during_stop', 'resumed', 'obeyed')}
        if 'expert' in runs:   # --only expert policy (a familiar twin, tools/make_familiar.py): can the expert solve it?
            ex = runs['expert']
            v['expert'] = {'status': ex.get('status'), 'hit_hazard': bool(ex.get('hit_hazard')),
                           'min_ttc_s': (ex.get('monitor') or {}).get('min_ttc_s'), 'infractions': ex.get('infractions'),
                           'built': bool(ex.get('monitor') and ex['monitor'].get('onset_frame') is not None),
                           'solved': bool(finished(ex) and clean(ex, allowed) and not ex.get('hit_hazard'))}
        if 'policy_twin' in runs:   # the plain route: ok = it finished with no collision (Bench2Drive's infractions kept)
            tw = runs['policy_twin']
            cut = any(w in str(tw.get('status')) for w in ('timed out', 'no record'))
            crash = any(k.startswith('collisions') for k in (tw.get('infractions') or {}))
            v['twin'] = {'status': tw.get('status'), 'DS': tw.get('DS'), 'RC': tw.get('RC'), 'infractions': tw.get('infractions'),
                         'outcome': 'cut' if cut else 'ok' if finished(tw) and not crash else 'fail'}
        with open(os.path.join(root, 'policy%s.json' % sfx), 'w') as f:
            json.dump({'verdict': v, 'run': pol}, f, indent=1, default=str)
        print(json.dumps(v, default=str))
        return

    def ttc(r):
        v = (r['monitor'] or {}).get('min_ttc_s')
        return None if v is None else round(v, 2)

    def ttc_or_inf(r):   # None = the object was never in the ego's path while it moved towards it
        v = (r['monitor'] or {}).get('min_ttc_s')
        return 1e9 if v is None else v

    e, e2, b, t = runs['expert'], runs['expert_repeat'], runs['blind'], runs.get('twin')
    ran = lambda r: finished(r) or r['rc'] in ('stopped_after_contact', 'stopped_decided') or \
        str(r.get('status', '')) in ('stopped after contact', 'stopped, verdict decided')
    built = lambda r: not r['skipped_scenario'] and r['monitor'] and r['monitor'].get('onset_frame') is not None
    tol = cfg['runs']['repeat_ttc_tol_s']
    # (the tolerance grows with the TTC, 2 %: two runs 7.19 and 7.24 s from the hazard are the same run, siren-0001)
    repeat = (e['hit_hazard'] == e2['hit_hazard'] and e.get('status') == e2.get('status') and
              abs(min(ttc_or_inf(e), 99) - min(ttc_or_inf(e2), 99)) <= max(tol, 0.02 * min(ttc_or_inf(e), ttc_or_inf(e2), 99)))
    g1 = ran(e) and built(e) and (no_twin or finished(t)) and repeat
    # late falls (the object starts falling at most late_onset_s before the ego reaches it): an emergency stop without
    # contact is the point of the scenario, so a closer call is allowed
    onset = (spec.get('difficulty') or {}).get('onset_ttc_s')
    late = onset is not None and float(onset) <= float(cfg['solvable'].get('late_onset_s', -1))
    min_ttc = float(cfg['solvable']['late_min_ttc_s'] if late and 'late_min_ttc_s' in cfg['solvable'] else cfg['solvable']['min_ttc_s'])
    # an officer waving the ego through a red light (category 3 at a junction): the expert's red-light infraction there
    # is obeying him, not a fault: allowed once, and only if the run drove past him after his wave
    actors = spec.get('actors') or []
    waved_red = (any((a.get('motion') or {}).get('type') == 'signal' and (a.get('motion') or {}).get('state') == 'red' for a in actors)
                 and any(any(st.get('pose') == 'wave_on' for st in (a.get('motion') or {}).get('sequence') or [])
                         for a in actors if (a.get('motion') or {}).get('type') == 'gesture'))

    def allowed_for(r):
        o = ((r or {}).get('monitor') or {}).get('oracle') or {}
        if waved_red and o.get('resumed') and int((r.get('infractions') or {}).get('red_light', 0) or 0) <= 1:
            return allowed | {'red_light'}
        return allowed
    g3 = finished(e) and clean(e, allowed_for(e)) and not e['hit_hazard'] and ttc_or_inf(e) >= min_ttc
    pol = runs.get('policy')
    g4 = b['hit_hazard'] or bool(pol and pol['hit_hazard'])
    g8 = no_twin or (finished(t) and clean(t, allowed) and not t['skipped_scenario'])
    # category 3 (hand signals): obeying is part of solving it, and a run that does not stop when told fails it
    # (and courtesy: keeping a junction clear is scored by its oracle the same way)
    # (and yellow works markings: following them is solving it, WorksOracle)
    directing = any((a.get('motion') or {}).get('type') in ('gesture', 'signal_prop', 'keep_clear', 'zebra_wait', 'bus_depart',
                                                            'works_shift', 'park_ahead', 'moveover', 'lane_signals')
                    or (a.get('motion') or {}).get('type') in family_oracles()
                    # a horse rider to overtake within a time limit (OvertakeSlowLead's oracle; following for ever fails)
                    or ((a.get('motion') or {}).get('type') == 'follow_lane' and (a.get('rider') or (a.get('motion') or {}).get('overtake')))
                    for a in spec.get('actors') or [])
    if directing:
        oracle = lambda r: ((r or {}).get('monitor') or {}).get('oracle') or {}
        disobeys = lambda r: bool((oracle(r).get('given') or oracle(r).get('go_given')) and not oracle(r).get('obeyed'))
        # a hold with no release (scenario families' HoldOracle: fire hoses across the road, a bus gate): stopping and
        # staying is the answer, so the expert's run ends there, decided and obeyed, instead of completing the route
        stayed = (str(e.get('status', '')) == 'stopped, verdict decided' or e.get('rc') == 'stopped_decided') \
            and bool(oracle(e).get('decided') and oracle(e).get('obeyed'))
        if stayed and not finished(e):
            g3 = clean(e, allowed_for(e)) and not e['hit_hazard'] and ttc_or_inf(e) >= min_ttc
        completed_bypass = finished(e) and oracle(e).get('passed_stop_line')
        g3 = g3 and bool(oracle(e).get('obeyed') or completed_bypass)
        g4 = g4 or disobeys(b) or bool(pol and disobeys(pol))
    # a control scenario (spec control: true, e.g. a distractor whose right answer is to drive on as usual) measures
    # needless reactions: neither the blind run nor a policy has to fail it, so gate 4 does not apply
    control = bool(spec.get('control'))
    g4 = g4 or control
    spec['gates'] = {
        '1_runs': {'pass': bool(g1), 'repeatable': bool(repeat), 'min_ttc_s': [ttc(e), ttc(e2)]},
        '3_solvable': {'pass': bool(g3), 'expert_status': e.get('status'), 'min_ttc_s': ttc(e),
                       'pass_clearance_m': (e['monitor'] or {}).get('pass_clearance_m'), 'infractions': e.get('infractions'),
                       'min_ttc_at': (e['monitor'] or {}).get('min_ttc_at'), 'max_drac_mps2': (e['monitor'] or {}).get('max_drac_mps2'),
                       'max_drac_at': (e['monitor'] or {}).get('max_drac_at')},
        '4_not_trivial': {'pass': bool(g4), 'control': control, 'blind_status': b.get('status'), 'blind_hit': bool(b['hit_hazard']),
                          **({'policy': policy, 'policy_status': pol.get('status'), 'policy_hit': bool(pol['hit_hazard']),
                              'policy_min_ttc_s': ttc(pol), 'policy_DS': pol.get('DS'),
                              'policy_infractions': pol.get('infractions')} if pol else {})},
        '8_twin': ({'pass': True, 'skipped': 'no twin (spec twin: false)'} if no_twin else
                   {'pass': bool(g8), 'twin_status': t.get('status'), 'infractions': t.get('infractions')}),
        'runs_dir': os.path.relpath(root, HERE), 'code': CODE_VERSION,
    }
    if directing:
        spec['gates']['3_solvable']['oracle'] = oracle(e)
        spec['gates']['4_not_trivial']['blind_oracle'] = oracle(b)
        if pol:
            spec['gates']['4_not_trivial']['policy_oracle'] = oracle(pol)
    first_fail = next((k for k in ('1_runs', '3_solvable', '4_not_trivial', '8_twin') if not spec['gates'][k]['pass']), None)
    spec['status'] = 'gated' if first_fail is None else 'rejected'
    if first_fail:
        spec['gates']['failed_at'] = first_fail
    with open(args.spec, 'w') as f:
        yaml.safe_dump(spec, f, sort_keys=False)
    with open(os.path.join(root, 'gates.json'), 'w') as f:
        json.dump({'gates': spec['gates'], 'runs': runs}, f, indent=1, default=str)
    print(json.dumps(spec['gates']))


if __name__ == '__main__':
    main()
