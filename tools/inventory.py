"""
The benchmark's inventory: every spec, its latest gate verdict (accepted or not), and each learned policy's latest
outcome on it (POLICIES: SimLingo, TransFuser++ from Fail2Drive and TFv6 from LEAD, keys 'simlingo', 'tfpp', 'tfv6').
Run from the repository root:

    python3 tools/inventory.py [--tree .] [--json runs/inventory.json] [--by type|group]

Verdicts are scattered: queue workers write runs/queue/<q>/done/<id> (and the spec's own `gates`), verdicts of runs on
another machine are copied to runs/queue/<prefix>_<q>/done/<id>, and a spec gated elsewhere may still read `status: proposed`. For
each spec the latest full-gate verdict (by file time) decides; policy-only verdicts (policy_* queues) and the policy run
inside gate verdicts give SimLingo's outcome, latest first. Withdrawn specs (WITHDRAWN) are listed but never accepted.

A policy's outcome on a scenario (OUTCOMES): 'hit' (touched the hazard or lost control on it), 'disobeyed' (an
instruction it did not follow), 'collided' (missed the hazard but hit something else: a car, a pedestrian, the scenery),
'unfinished' (no contact, but the route was not finished: blocked, standing still past Bench2Drive's limit, or off the
route), 'ok' (it finished the route with none of these: the corner case is handled), and 'cut' (no verdict: the run was
cut short, the simulation crashed, or it did not run). With a twin run (policy_twin), the twin's outcome too: 'ok' when
it completed with no collision, else 'fail'. Until 29 Nov 'ok' meant only no contact and no disobedience: a run that
stood still before the hazard counted as handled (the stall rule).
"""
import argparse
import collections
import glob
import json
import os
import re

import yaml

# the benchmark's groups (battleplan categories 2-6, the slippery patch on its own); not benchmark material: runtime
# tests and the experiment folders
GROUPS = {'falling_objects': '2 falling objects', 'realistic_falls': '2 falling objects', 'forge_falls': '2 falling objects',
          'debris': '2 falling objects', 'directing': '3 directed by people', 'directing_junction': '3 directed by people',
          'animals': '4 animals', 'unusual': '5 unusual road users', 'crossings': '5 unusual road users',
          'signals': '6 broken infrastructure', 'surface': 'road surface', 'slick': 'road surface',
          'courtesy': '1 courtesy', 'anticipation': '7 anticipation', 'emergency': '8 emergency vehicles', 'distractor': '3 directed by people', 'flagger': '3 directed by people', 'guard': '3 directed by people', 'roadworks': '6 broken infrastructure',
          **{d: '5 unusual road users' for d in ('cyclist', 'lanewalk', 'overtake', 'reversing', 'wheelchair', 'wrongway')},
          # 2 Dec families (scenarios/families/)
          'railway': '9 railway crossings', 'events': '10 scenes in progress', 'distractors': '11 distractors',
          'convoys': '12 convoys', 'infrastructure': '13 restricted access'}
SKIP_DIRS = {'runtime_tests', 'falling_objects_exp', 'familiar'}   # familiar twins: tools/familiar.py reports them
# slippery patch batch 1: the patch 100 m from a standing start, the ego still speeding up into it (withdrawn 27 Nov)
WITHDRAWN = {'slick-%04d' % n for n in range(1, 21)}
GATES = ('1_runs', '3_solvable', '4_not_trivial', '8_twin')
POLICIES = ('simlingo', 'tfpp', 'tfv6')   # run_gates.py --policy: SimLingo (CarLLaVA's successor), TransFuser++
# (Fail2Drive's TFv5), TFv6 (LEAD, CVPR 2026); only the first two count for gate 4 (acceptance): TFv6 was added once the
# set was built and must not change it
GATE_POLICIES = ('simlingo', 'tfpp')
# code versions whose reaction fields read the speed 'at contact' a tick late, once the crash had stopped the car
BAD_REACTION_CODES = {'a8dde2b', '374a221'}
OUTCOMES = ('hit', 'disobeyed', 'collided', 'unfinished', 'ok')   # a verdict on the corner case ('cut' and None: none)
# run_gates --tag: rep<n> is a repeat of the policy run (same condition); any other tag (anim: animated animals) a run under
# another condition, kept as <policy>_conditions and never counted in the headline or the repeats
REPEAT_TAG = re.compile(r'^rep\d+$')


def load_json(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (ValueError, OSError):
        return None


def simlingo_outcome(status, hit, oracle, infractions=None):
    """A policy's outcome on a corner case (OUTCOMES, or 'cut'), from its run's status, contact with the hazard, the
    instruction oracle and the run's infractions (None when the verdict did not keep them: gate runs before 29 Nov)."""
    if hit:   # a contact before a run was cut short is still a verdict
        return 'hit'
    if status is None or any(w in str(status) for w in ('timed out', 'no record', 'Simulation crashed')):
        return 'cut'
    if oracle and oracle.get('given') and not oracle.get('obeyed'):
        return 'disobeyed'
    # a verdict the oracle decided as obeyed ends the run early: the right answer given (stopped and stayed at a bus gate
    # or a downed line, off the tracks in time, drove on past a dark crossing); not an unfinished route (2 Dec: those
    # read 'unfinished')
    if str(status) == 'stopped, verdict decided' and oracle and oracle.get('given') and oracle.get('obeyed'):
        return 'ok'
    if not str(status).startswith('Completed'):   # 'Agent got blocked', 'Agent deviated from the route'
        return 'unfinished'
    if any(k.startswith('collisions') for k in (infractions or {})):
        return 'collided'
    return 'ok'


def run_infractions(T, runs_dir, name, remote):
    """The infractions of run `name` in a verdict's runs dir: from its result.json when this tree has it, else
    from runs/remote_infractions.json (`remote`: runs on another machine), else None."""
    try:
        rec = json.load(open(os.path.join(T, runs_dir, name, 'result.json')))['_checkpoint']['records'][0]
        return {k: len(v) for k, v in rec['infractions'].items() if v}
    except Exception:  # noqa: no record here (a remote run), or none written
        return (remote.get(os.path.join(runs_dir, name)) or {}).get('infractions')


def corner_ok(s_, pk, runs_all=False):
    """1 if policy pk handled the corner case, else 0; runs_all: the mean over its runs (the one counted, or the first
    with --prefer-tag, and its repeats)."""
    if not runs_all:
        return float(s_[pk] == 'ok')
    outs = [o for o in [s_.get(pk + '_first', s_.get(pk))] + list((s_.get(pk + '_repeats') or {}).values()) if o in OUTCOMES]
    return sum(o == 'ok' for o in outs) / len(outs) if outs else float(s_[pk] == 'ok')


def headline(specs, key, pk, out_rows=None, runs_all=False):
    """Print policy pk's headline per `key` (and append one dict per row to out_rows, for a chart)."""
    pairs, ctrl = collections.OrderedDict(), collections.Counter()
    for s_ in specs.values():
        if s_['accepted'] and s_[pk] in OUTCOMES and s_[pk + '_twin'] in ('ok', 'fail'):
            r = ctrl if s_['control'] else pairs.setdefault(s_[key], collections.Counter())
            r['n'] += 1   # (control scenarios, the distractors: the right answer is to drive on; reported apart)
            r['corner_ok'] += corner_ok(s_, pk, runs_all)
            r['twin_ok'] += s_[pk + '_twin'] == 'ok'
    if not pairs and not ctrl:
        return
    print()
    print('{:24s} {:>7s} {:>12s} {:>12s} {:>6s}   {}'.format(key, 'paired', 'corner ok %', 'twin ok %', 'gap', pk))
    allp = collections.Counter()
    for k, r in pairs.items():
        print('{:24s} {:7d} {:12.0f} {:12.0f} {:6.0f}'.format(k, r['n'], 100.0 * r['corner_ok'] / r['n'], 100.0 * r['twin_ok'] / r['n'],
                                                         100.0 * (r['twin_ok'] - r['corner_ok']) / r['n']))
        allp.update(r)
        if out_rows is not None:
            out_rows.append({key: k, 'policy': pk, 'paired': r['n'], 'corner_ok': r['corner_ok'], 'twin_ok': r['twin_ok']})
    if out_rows is not None and allp['n']:
        out_rows.append({key: 'all', 'policy': pk, 'paired': allp['n'], 'corner_ok': allp['corner_ok'], 'twin_ok': allp['twin_ok']})
    if out_rows is not None and ctrl['n']:
        out_rows.append({key: 'control', 'policy': pk, 'paired': ctrl['n'], 'corner_ok': ctrl['corner_ok'], 'twin_ok': ctrl['twin_ok']})
    if allp['n']:
        print('{:24s} {:7d} {:12.0f} {:12.0f} {:6.0f}'.format('TOTAL', allp['n'], 100.0 * allp['corner_ok'] / allp['n'],
                                                         100.0 * allp['twin_ok'] / allp['n'],
                                                         100.0 * (allp['twin_ok'] - allp['corner_ok']) / allp['n']))
    if ctrl['n']:
        print('{:24s} {:7d} {:12.0f} {:12.0f}   (control scenarios: no reaction is the right one)'.format(
            'control', ctrl['n'], 100.0 * ctrl['corner_ok'] / ctrl['n'], 100.0 * ctrl['twin_ok'] / ctrl['n']))


def repeatability(specs, pk):
    """How often a repeat of policy pk's corner run (run_gates --tag) gives the same outcome as the run counted."""
    pairs = [(s.get(pk + '_first', s.get(pk)), o) for s in specs.values() if s['accepted']
             and s.get(pk + '_first', s.get(pk)) in OUTCOMES for o in (s.get(pk + '_repeats') or {}).values() if o in OUTCOMES]
    if not pairs:
        return
    same = sum(a == b for a, b in pairs)
    handled = sum((a == 'ok') == (b == 'ok') for a, b in pairs)
    flips = collections.Counter((a, b) for a, b in pairs if a != b)
    print('\n{} repeats: {} runs; same outcome {} ({:.0f} %), same handled / not handled {} ({:.0f} %); changes: {}'.format(
        pk, len(pairs), same, 100.0 * same / len(pairs), handled, 100.0 * handled / len(pairs),
        ', '.join('{}->{} {}'.format(a, b, n) for (a, b), n in flips.most_common()) or 'none'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', default='.')
    ap.add_argument('--json', default=None, help='write the per-spec inventory here (relative to the tree)')
    ap.add_argument('--by', choices=['type', 'group'], default='type')
    ap.add_argument('--headline-json', default=None, help='write the headline rows of every policy here (relative to the tree)')
    ap.add_argument('--runs', choices=['one', 'all'], default='one', help='all: the headline counts each corner case as the '
                    'mean over its runs (the run counted and its repeats)')
    ap.add_argument('--prefer-tag', default=None, help='count a repeat\'s corner outcome (run_gates --tag, e.g. rep1: every '
                    'policy rerun on one code version) where there is one; the first run\'s is kept as <policy>_first. '
                    'Acceptance is unchanged (gate 4 through a policy: a failure in any of its runs)')
    args = ap.parse_args()
    T = args.tree
    allowed = set((yaml.safe_load(open(os.path.join(T, 'config', 'gates.yaml'))) or {}).get('solvable', {}).get('allowed_infractions', []))
    remote = load_json(os.path.join(T, 'runs', 'remote_infractions.json')) or {}   # remote runs' infractions, by run folder

    specs = {}
    for f in sorted(glob.glob(os.path.join(T, 'specs', '*', '*.yaml'))):
        d = os.path.basename(os.path.dirname(f))
        if d in SKIP_DIRS:
            continue
        try:
            s = yaml.safe_load(open(f))
        except yaml.YAMLError:
            continue
        if not isinstance(s, dict) or 'id' not in s:
            continue
        specs[s['id']] = {'id': s['id'], 'type': re.sub(r'-\d+$', '', s['id']), 'dir': d, 'group': GROUPS.get(d, d),
                          'map': s.get('map'), 'weather': s.get('weather') if isinstance(s.get('weather'), str) else 'custom',
                          'status': s.get('status'), 'withdrawn': s['id'] in WITHDRAWN,
                          'start': (s.get('compiled') or {}).get('start'), 'place': None, 'control': bool(s.get('control')),
                          '_spec_gates': s.get('gates') or {},
                          '_spec_mtime': os.path.getmtime(f)}

    gate = {}   # id -> (mtime, verdict, where)
    pol = {k: {} for k in POLICIES}    # policy -> id -> (mtime, outcome, where)
    twin = {k: {} for k in POLICIES}
    rep = {k: {} for k in POLICIES}    # policy -> id -> {tag: outcome}: repeats of the corner run (run_gates --tag)
    rep_react = {k: {} for k in POLICIES}   # policy -> id -> {tag: the run's reaction fields (HazardMonitor)}
    rep_t = {k: {} for k in POLICIES}   # policy -> id -> {tag: file time of the repeat kept}: a rerun (newer) wins
    cond = {k: {} for k in POLICIES}   # policy -> id -> {tag: {outcome, ...}}: runs under another condition (not rep<n>)
    # where verdicts live: the queues' done/ files and each full gate run's runs/<date>/<id>/gates.json, in this tree and
    # in the agent copies beside it (cb_*, whose specs were merged in but whose runs and queues stayed there),
    # and the specs' own gates in this tree
    trees = [T] + sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(T)), 'cb_*')))
    found = []
    for tr in trees:
        tag = os.path.basename(tr)
        for p in glob.glob(os.path.join(tr, 'runs', 'queue', '*', 'done', '*')):
            found.append((p, os.path.basename(p), '{}:{}'.format(tag, p.split(os.sep)[-3]), False))
        for p in glob.glob(os.path.join(tr, 'runs', '20*', '*', 'gates.json')):
            found.append((p, os.path.basename(os.path.dirname(p)), '{}:runs'.format(tag), True))
        # (not the agent copies' specs: copies taken at some point, whose gates can be stale)
    for p, sid, q, kind in found:
        if sid not in specs:
            continue
        if kind == 'spec':
            try:
                v = (yaml.safe_load(open(p)) or {}).get('gates') or {}
            except yaml.YAMLError:
                continue
        else:
            v = load_json(p)
            if kind and isinstance(v, dict):
                v = v.get('gates') or v.get('verdict') or v
        if not isinstance(v, dict):
            continue
        t = os.path.getmtime(p)
        # a verdict whose expert run died on the infrastructure (the simulation crashed, no record written) says nothing
        # about the scenario: it never overrides one that does (sig-0002, cargo-0002 ...: re-gated by a stale worker on
        # 26 Nov, crashed, and counted as rejected until 29 Nov)
        if all(k in v for k in GATES) and any(w in str((v.get('3_solvable') or {}).get('expert_status'))
                                             for w in ('Simulation crashed', 'no record')):
            continue
        if all(k in v for k in GATES):
            if sid not in gate or t > gate[sid][0]:
                gate[sid] = (t, v, q)
            n = v['4_not_trivial']
            pk = n.get('policy')
            if pk in pol and (sid not in pol[pk] or t > pol[pk][sid][0]):
                inf = n.get('policy_infractions')
                name = 'policy' + ('' if pk == 'simlingo' else '_' + pk)
                if inf is None and v.get('runs_dir'):
                    inf = run_infractions(T, v['runs_dir'], name, remote)
                pol[pk][sid] = (t, {'status': n.get('policy_status'), 'hit': n.get('policy_hit'), 'oracle': n.get('policy_oracle'),
                                    'infractions': inf, 'run': os.path.join(v.get('runs_dir') or '?', name)}, q)
        elif v.get('policy_only') and v.get('policy') in pol and v.get('tag') and not REPEAT_TAG.match(v['tag']):
            # a run under another condition (run_gates --tag anim --animate: the animals animated): never a repeat
            if 'policy' in v.get('runs', []):
                cond[v['policy']].setdefault(sid, {})[v['tag']] = {
                    'outcome': simlingo_outcome(v.get('status'), v.get('hit_hazard'), v.get('oracle'), v.get('infractions')),
                    'reaction': v.get('reaction'), 'expert': v.get('expert'), 'code': v.get('code')}
        elif v.get('policy_only') and v.get('policy') in pol and v.get('tag'):   # a repeat (run_gates --tag): kept apart
            # (the newest per tag: a rerun queued under another name came first in the folder order, 2 Dec)
            if 'policy' in v.get('runs', []) and t >= rep_t[v['policy']].setdefault(sid, {}).get(v['tag'], 0.0):
                rep_t[v['policy']][sid][v['tag']] = t
                rep[v['policy']].setdefault(sid, {})[v['tag']] = simlingo_outcome(
                    v.get('status'), v.get('hit_hazard'), v.get('oracle'), v.get('infractions'))
                if v.get('reaction') and v.get('code') not in BAD_REACTION_CODES:
                    rep_react[v['policy']].setdefault(sid, {})[v['tag']] = v['reaction']
        elif v.get('policy_only') and v.get('policy') in pol:
            pk = v['policy']
            if 'policy' in v.get('runs', ['policy']) and (sid not in pol[pk] or t > pol[pk][sid][0]):   # (a twin-only run: no)
                pol[pk][sid] = (t, {'status': v.get('status'), 'hit': v.get('hit_hazard'), 'oracle': v.get('oracle'),
                                    'infractions': v.get('infractions'),
                                    'reaction': v.get('reaction') if v.get('code') not in BAD_REACTION_CODES else None,
                                    'run': os.path.join(v.get('runs_dir') or '?', 'policy' + ('' if pk == 'simlingo' else '_' + pk))}, q)
            if v.get('twin') and (sid not in twin[pk] or t > twin[pk][sid][0]):
                twin[pk][sid] = (t, v['twin'], q)
    for sid, s in specs.items():   # where its hazard is: the clip's monitor (filmed here or remotely), else the route start
        cj = load_json(os.path.join(T, 'clips', sid, 'expert.json'))
        imp = ((cj or {}).get('monitor') or {}).get('impact') if isinstance(cj, dict) else None
        s['place'] = [round(imp[0], 1), round(imp[1], 1)] if imp else s['start'][:2] if s['start'] else None
    for sid, s in specs.items():   # a spec gated by a queue worker carries its verdict too
        g = s.pop('_spec_gates')
        m = s.pop('_spec_mtime')
        if all(k in g for k in GATES) and sid not in gate:
            gate[sid] = (m, g, 'spec')

    for sid, s in specs.items():
        for pk in POLICIES:
            if sid in pol[pk]:
                _, p, q = pol[pk][sid]
                s[pk] = simlingo_outcome(p['status'], p['hit'], p['oracle'], p.get('infractions'))
                s[pk + '_status'] = p['status']
                s[pk + '_collisions'] = sorted(k for k in (p.get('infractions') or {}) if k.startswith('collisions')) \
                    if p.get('infractions') is not None else None   # None: the verdict did not keep them
                s[pk + '_run'] = p.get('run')   # the corner run's folder (runs_dir/policy[_<pk>])
                s[pk + '_reaction'] = p.get('reaction')   # the ego's speeds around the hazard (policy-only runs since 29 Nov)
            else:
                s[pk] = None
            if sid in rep[pk]:   # (after the else above: inside it, every spec without a repeat lost its outcome, 29 Nov)
                s[pk + '_repeats'] = rep[pk][sid]
            if sid in rep_react[pk]:
                s[pk + '_repeat_reactions'] = rep_react[pk][sid]
            if sid in cond[pk]:
                s[pk + '_conditions'] = cond[pk][sid]
            s[pk + '_twin'] = twin[pk][sid][1].get('outcome') if sid in twin[pk] else None
        if sid in gate:
            _, v, q = gate[sid]
            ok = {k: bool((v.get(k) or {}).get('pass')) for k in GATES}
            # gate 4 passes when the blind run fails the scenario OR a learned policy does, in the gate run or in a
            # later policy sweep (a gate run without --policy, then policy_<x>: 'gate 4 through SimLingo')
            ok['4_not_trivial'] = ok['4_not_trivial'] or any(
                o in ('hit', 'disobeyed') for pk in GATE_POLICIES for o in [s[pk]] + list((s.get(pk + '_repeats') or {}).values()))
            s['gated'] = True
            s['passes'] = all(ok.values())
            s['failed_at'] = None if s['passes'] else next(k for k in GATES if not ok[k])
            s['gate_queue'] = q
        else:
            s['gated'], s['passes'], s['failed_at'], s['gate_queue'] = False, False, None, None
        s['accepted'] = s['passes'] and not s['withdrawn']
        if args.prefer_tag:   # (after acceptance: the counted outcome only)
            for pk in POLICIES:
                r = (s.get(pk + '_repeats') or {}).get(args.prefer_tag)
                if r is not None:
                    s[pk + '_first'], s[pk] = s.get(pk), r
                    s[pk + '_reaction'] = (s.get(pk + '_repeat_reactions') or {}).get(args.prefer_tag)

    key = 'type' if args.by == 'type' else 'group'
    rows = collections.OrderedDict()
    for s in sorted(specs.values(), key=lambda s: (s['group'], s['type'])):
        r = rows.setdefault(s[key], collections.Counter())
        r['specs'] += 1
        r['withdrawn'] += s['withdrawn']
        r['gated'] += s['gated'] and not s['withdrawn']
        r['accepted'] += s['accepted']
        if s['accepted'] and s['simlingo']:
            r['sl_' + s['simlingo']] += 1
        if s['accepted'] and s['simlingo_twin']:
            r['tw_' + s['simlingo_twin']] += 1
    cols = ('hit', 'disobeyed', 'collided', 'unfinished', 'ok', 'cut')
    print('{:24s} {:>5s} {:>6s} {:>8s}   SimLingo on accepted: {:>4s} {:>5s} {:>4s} {:>5s} {:>4s} {:>4s} {:>4s}  twin ok/run'.format(
        key, 'specs', 'gated', 'accepted', 'hit', 'disob', 'coll', 'unfin', 'ok', 'cut', 'none'))
    tot = collections.Counter()

    def line(k, r):
        none = r['accepted'] - sum(r['sl_' + c] for c in cols)
        print('{:24s} {:5d} {:6d} {:8d}   {:>24d} {:5d} {:4d} {:5d} {:4d} {:4d} {:4d}  {}/{}'.format(
            k, r['specs'], r['gated'], r['accepted'], *[r['sl_' + c] for c in cols], none, r['tw_ok'], r['tw_ok'] + r['tw_fail']))
    for k, r in rows.items():
        line(k, r)
        tot.update(r)
    line('TOTAL', tot)
    # the headline: per category, how often each policy handles the corner case (no hit, no disobedience) and the same
    # route without the hazard (its twin: completed without a collision), over the accepted scenarios that have both
    # runs; the gap is what the corner case costs it
    rows = []
    for pk in POLICIES:
        headline(specs, key, pk, rows, runs_all=args.runs == 'all')
    for pk in POLICIES:
        repeatability(specs, pk)
    if args.headline_json:   # the headline rows of every policy, for the doc's chart
        with open(os.path.join(T, args.headline_json), 'w') as f:
            json.dump(rows, f, indent=1)
    if args.json:
        with open(os.path.join(T, args.json), 'w') as f:
            json.dump(sorted(specs.values(), key=lambda s: s['id']), f, indent=1, default=str)
        print('wrote', os.path.join(T, args.json))


if __name__ == '__main__':
    main()
