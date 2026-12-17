"""
Speed gate (opt-in, gate 9): is the scenario hard but solvable whatever the ego's speed? The expert and the blind
expert drive the route at several cruise speeds (expert/speed_scaled_expert.py: CORNER_SPEED_SCALE times the expert's
usual cruise, default 0.6, 1.0, 1.3). It passes when the expert solves it at every speed (gate 3's rules) and the blind
run fails it at every speed (gate 4's: touches the hazard, or disobeys a signal). When the blind run already handles it
at 1.0x (gate 4 then rests on the learned policy: road users PDM-Lite sees), the blind half is not applicable.
An event triggered by distance or time (distance_m, time_s) instead of the ego's time to the conflict (ttc_s, lead_s)
typically fails it: over before a slow ego gets there, or too late for a fast one.

    python3 gates/run_gates.py <spec> --port P --speeds 0.6 1.0 1.3      (or: python3 gates/speed_gate.py <spec> ...)

Runs in runs/<date>/<id>/speed/{expert,blind}_x<scale>/, the verdict in runs/<date>/<id>/speed/speed.json and as the
last output line (a queue's done/ file then holds it). The spec is never written: gates 1-8 and its status
are untouched.
"""
import argparse
import datetime
import json
import os
import sys

import yaml

from runtime_paths import default_runtime

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'gates'))
AGENT = os.path.join(HERE, 'expert', 'speed_scaled_expert.py')


def verdicts(spec, cfg, e, b):
    """Gate 3's 'solved' for the expert run e and gate 4's 'failed' for the blind run b (gates/run_gates.py main(), the
    same rules: late onsets' smaller minimum TTC, an officer's wave through a red light, hand signals and holds scored
    by their oracle, controls)."""
    import run_gates as rg
    allowed = set(cfg['solvable']['allowed_infractions'])
    ttc_or_inf = lambda r: 1e9 if (r.get('monitor') or {}).get('min_ttc_s') is None else r['monitor']['min_ttc_s']
    onset = (spec.get('difficulty') or {}).get('onset_ttc_s')
    late = onset is not None and float(onset) <= float(cfg['solvable'].get('late_onset_s', -1))
    min_ttc = float(cfg['solvable']['late_min_ttc_s'] if late and 'late_min_ttc_s' in cfg['solvable'] else cfg['solvable']['min_ttc_s'])
    actors = spec.get('actors') or []
    waved_red = (any((a.get('motion') or {}).get('type') == 'signal' and (a.get('motion') or {}).get('state') == 'red' for a in actors)
                 and any(any(st.get('pose') == 'wave_on' for st in (a.get('motion') or {}).get('sequence') or [])
                         for a in actors if (a.get('motion') or {}).get('type') == 'gesture'))
    oracle = lambda r: ((r or {}).get('monitor') or {}).get('oracle') or {}

    def allowed_for(r):
        if waved_red and oracle(r).get('resumed') and int((r.get('infractions') or {}).get('red_light', 0) or 0) <= 1:
            return allowed | {'red_light'}
        return allowed
    solved = rg.finished(e) and rg.clean(e, allowed_for(e)) and not e['hit_hazard'] and ttc_or_inf(e) >= min_ttc
    failed = bool(b['hit_hazard'])
    directing = any((a.get('motion') or {}).get('type') in ('gesture', 'signal_prop', 'keep_clear', 'zebra_wait', 'bus_depart',
                                                            'works_shift', 'park_ahead', 'moveover', 'lane_signals')
                    or (a.get('motion') or {}).get('type') in rg.family_oracles()
                    or ((a.get('motion') or {}).get('type') == 'follow_lane' and (a.get('rider') or (a.get('motion') or {}).get('overtake')))
                    for a in actors)
    if directing:
        disobeys = lambda r: bool((oracle(r).get('given') or oracle(r).get('go_given')) and not oracle(r).get('obeyed'))
        stayed = (str(e.get('status', '')) == 'stopped, verdict decided' or e.get('rc') == 'stopped_decided') \
            and bool(oracle(e).get('decided') and oracle(e).get('obeyed'))
        if stayed and not rg.finished(e):
            solved = rg.clean(e, allowed_for(e)) and not e['hit_hazard'] and ttc_or_inf(e) >= min_ttc
        solved = solved and bool(oracle(e).get('obeyed'))
        failed = failed or disobeys(b)
    return bool(solved), bool(failed), bool(spec.get('control'))


def brief(r):
    m = r.get('monitor') or {}
    o = m.get('oracle') or {}
    return {'status': r.get('status'), 'hit': bool(r.get('hit_hazard')), 'fired': m.get('onset_frame') is not None,
            'min_ttc_s': None if m.get('min_ttc_s') is None else round(m['min_ttc_s'], 2),
            'onset_speed_ms': m.get('onset_ego_speed_ms'), 'reaction_s': m.get('reaction_s'),
            'infractions': r.get('infractions'), **({'obeyed': o.get('obeyed')} if o else {})}


def why(scale, e, b, solved, failed, blind_ref):
    out = []
    if not solved:
        if not e['fired']:
            out.append('x%s: the event never fires' % scale)
        elif e['hit']:
            out.append('x%s: the expert hits it (min TTC %s s): fires too late for this speed' % (scale, e['min_ttc_s']))
        elif e.get('obeyed') is False:
            out.append('x%s: the expert disobeys the signal' % scale)
        else:
            out.append('x%s: the expert does not solve it (%s, min TTC %s, %s)' % (scale, e['status'], e['min_ttc_s'], e['infractions']))
    if blind_ref and not failed:
        if not b['fired']:
            out.append('x%s: blind passes, the event never fires' % scale)
        else:
            out.append('x%s: blind passes (%s): %s' % (scale, b['status'], 'over before a slow ego arrives' if float(scale) < 1
                                                     else 'the ego is past before it happens' if float(scale) > 1 else 'not hard'))
    return out


def run(spec_path, port, speeds, rvla, timeout_s):
    import run_gates as rg
    spec = yaml.safe_load(open(spec_path))
    cfg = yaml.safe_load(open(os.path.join(HERE, 'config', 'gates.yaml')))
    xml = rg.route_files(spec)[0]
    xml = xml if os.path.isabs(xml) else os.path.join(HERE, xml)
    root = os.path.join(HERE, 'runs', datetime.date.today().isoformat(), spec['id'], 'speed')
    os.makedirs(root, exist_ok=True)
    os.environ.update(CB_AGENT=AGENT, CB_AGENT_CONFIG='', CB_AGENT_PYTHONPATH='')
    per = {}
    for s in speeds:
        key = '%g' % s
        os.environ['CORNER_SPEED_SCALE'] = key
        runs = {}
        for name, blind in (('expert', False), ('blind', True)):
            runs[name] = rg.run_route(xml, os.path.join(root, '%s_x%s' % (name, key)), port, 1, blind, rvla, timeout_s,
                                      agent='custom')
            print(key, name, {k: runs[name].get(k) for k in ('status', 'hit_hazard')}, flush=True)
            if "couldn't be set up" in str(runs[name].get('status')):
                sys.exit('agent could not be set up: see %s' % os.path.join(root, '%s_x%s' % (name, key), 'run.log'))
        solved, failed, control = verdicts(spec, cfg, runs['expert'], runs['blind'])
        per[key] = {'solved': solved, 'blind_failed': failed, 'expert': brief(runs['expert']), 'blind': brief(runs['blind'])}
    os.environ.pop('CORNER_SPEED_SCALE', None)
    ref = per.get('1') or next(iter(per.values()))
    blind_ref = ref['blind_failed'] and not control
    expert_ok = all(v['solved'] for v in per.values())
    blind_ok = (not blind_ref) or all(v['blind_failed'] for v in per.values())
    reasons = [w for k, v in per.items() for w in why(k, v['expert'], v['blind'], v['solved'], v['blind_failed'], blind_ref)]
    v = {'9_speed': {'pass': bool(expert_ok and blind_ok), 'speeds': [float(s) for s in speeds],
                     'expert_all': expert_ok, 'blind_all': blind_ok if blind_ref else 'n/a (blind handles it at 1.0x)' if not control else 'n/a (control)',
                     'why': reasons,
                     'per_speed': {k: {'solved': x['solved'], 'blind_failed': x['blind_failed'],
                                       'e': {kk: x['expert'][kk] for kk in ('status', 'hit', 'fired', 'min_ttc_s', 'onset_speed_ms')},
                                       'b': {kk: x['blind'][kk] for kk in ('status', 'hit', 'fired', 'onset_speed_ms')}}
                                   for k, x in per.items()}},
         'spec': spec['id'], 'runs_dir': os.path.relpath(root, HERE), 'code': rg.CODE_VERSION}
    with open(os.path.join(root, 'speed.json'), 'w') as f:
        json.dump({'verdict': v, 'per_speed': per}, f, indent=1, default=str)
    print(json.dumps(v, default=str))
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spec')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--speeds', type=float, nargs='+', default=[0.6, 1.0, 1.3])
    ap.add_argument('--runtime', '--rvla', dest='rvla', metavar='PATH', default=default_runtime())
    ap.add_argument('--route-timeout', type=int, default=900)
    args = ap.parse_args()
    run(args.spec, args.port, args.speeds, args.rvla, args.route_timeout)


if __name__ == '__main__':
    main()
