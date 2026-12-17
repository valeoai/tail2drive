"""The validated set and the three policies'
scores on it, from each policy's latest runs: SimLingo and TF++ twice (the first run and its rep1 repeat), TFv6 once.

    python3 tools/validated_set.py --reviews <dir of review docs, one <id>.json each> --out <file.json>

Use --run-evidence with an audit manifest to score recorded runs for a reviewed revision by its video names.

The review docs come from the review page's database (collection "reviews", verdict "ok"); runs/review_fixes.json
holds the changes made after a review: a scenario revised after its OK is left out. A run is any policy-only verdict
in runs/queue/*/done/<id> or runs/<date>/<id>/policy*.json, or the policy run of a full gate verdict. The newest run
per slot (first run, rep1) counts across this tree and agent copies. Version matching is checked separately (spec and
fix dates against run dates). Handled: the corner run's outcome is 'ok' (route finished, no contact, no collision,
every instruction followed); a scenario counts as the mean of its runs; 95 % Wilson interval over scenarios."""
import argparse
import collections
import glob
import json
import math
import os
import re
import sys

import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'tools'))
from inventory import GATES, GROUPS, OUTCOMES, run_infractions, simlingo_outcome  # noqa: E402
from showcase_numbers import CATEGORY  # noqa: E402

SLOTS = {'simlingo': ('', 'rep1'), 'tfpp': ('', 'rep1'), 'tfv6': ('',)}
TITLES = {'xfault': 'Level crossing out of order'}   # types the catalogue has no title for yet
# The validated set's categories: coarser than the catalogue's groups; a type not listed keeps its group
VAL_CATEGORIES = {
    'Objects falling from vehicles': 'cargo debris ladder load logroll rack roof trailerbreak transporter wheel',
    'Objects falling from the environment': 'branch fall haybale overpass pave rockfall slope',
    'Unusual road users': 'animal balloon carriage costume herd paraglider planeland robot turndeer wheelchair',
    "Other road users' mistakes": 'overtake reverse',
    'Oversize vehicles and loads': 'blade crane logtruck wideload',
    'Rail and runway crossings': 'runway tram xbreach xfault xgate xlights xtwo',
    'Police, workers and emergency services': 'corridor cortege flagger guard helicopter hoses police policej',
    'Signals, closures and damaged roads': 'busgate flood hangsignal manhole redx sig wireroad wiresag works',
    'Anticipation and courtesy': 'busstop latewalk multithreat xqueue zebra',
    'Local regional rules': 'schoolbus bikebox narrowpriority'}
TYPE_CATEGORY = {t: c for c, ts in VAL_CATEGORIES.items() for t in ts.split()}
RENAME = {}


def wilson(k, n, z=1.96):
    if not n:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * (c - h) / d, 1), round(100 * (c + h) / d, 1)]


def runs_of(T, ids):
    """Every policy run on these ids: {id: [{t, q, pol, tag, out, ds}]}, oldest first."""
    remote = {}
    rp = os.path.join(T, 'runs', 'remote_infractions.json')
    if os.path.exists(rp):
        remote = json.load(open(rp))
    found = {i: [] for i in ids}
    for tr in [T] + sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(T)), 'cb_*'))):
        qd = os.path.join(tr, 'runs', 'queue')
        for q in (os.listdir(qd) if os.path.isdir(qd) else []):
            try:
                names = set(os.listdir(os.path.join(qd, q, 'done')))
            except OSError:
                continue
            for i in names & ids:
                found[i].append((os.path.join(qd, q, 'done', i), q))
        for i in ids:
            for p in glob.glob(os.path.join(tr, 'runs', '20*', i, 'gates.json')):
                found[i].append((p, 'runs'))
            for p in glob.glob(os.path.join(tr, 'runs', '20*', i, 'policy*.json')):
                found[i].append((p, 'runs'))
    out = {}
    for i, ps in found.items():
        rows = []
        for p, q in ps:
            try:
                v = json.load(open(p))
            except Exception:  # noqa: a verdict being written
                continue
            if not isinstance(v, dict):
                continue
            t = os.path.getmtime(p)
            g = v.get('gates') or v.get('verdict') or v
            if isinstance(g, dict) and all(k in g for k in GATES):
                n = g['4_not_trivial']
                pk = n.get('policy')
                if pk and n.get('policy_status') is not None:
                    inf = n.get('policy_infractions')
                    if inf is None and g.get('runs_dir'):
                        inf = run_infractions(T, g['runs_dir'], 'policy' + ('' if pk == 'simlingo' else '_' + pk), remote)
                    rows.append({'t': t, 'q': q, 'pol': pk, 'tag': '', 'ds': n.get('policy_DS'),
                                 'out': simlingo_outcome(n.get('policy_status'), n.get('policy_hit'), n.get('policy_oracle'), inf)})
            elif isinstance(g, dict) and g.get('policy_only') and 'policy' in g.get('runs', ['policy']):
                run = v.get('run') or {}
                outcome = ('cut' if run.get('skipped_scenario') else
                           simlingo_outcome(g.get('status'), g.get('hit_hazard'), g.get('oracle'), g.get('infractions')))
                rows.append({'t': t, 'q': q, 'pol': g.get('policy'), 'tag': g.get('tag') or '', 'ds': g.get('DS'),
                             'out': outcome})
        out[i] = sorted(rows, key=lambda r: r['t'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', default='.')
    ap.add_argument('--reviews', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--run-evidence', help='use audited runs for scenarios whose review video names match the evidence')
    ap.add_argument('--first-only', action='store_true', help='use one first-slot run per policy and scenario')
    a = ap.parse_args()
    T = a.tree
    fixes = json.load(open(os.path.join(T, 'runs', 'review_fixes.json')))
    cat = yaml.safe_load(open(os.path.join(HERE, 'config', 'catalogue.yaml')))['types']
    evidence = {}
    if a.run_evidence:
        rows = json.load(open(a.run_evidence))['scenarios']
        evidence = {row['id']: row for row in rows if row['score_status'] == 'included'}
    pinned = {}
    val, revised = [], []
    for f in sorted(glob.glob(os.path.join(a.reviews, '*.json'))):
        i = os.path.basename(f)[:-5]
        r = json.load(open(f))
        if r.get('verdict') != 'ok':
            continue
        if (fixes.get(i) or {}).get('at', 0) > r['at']:
            revised.append(i)
            continue
        pattern = os.path.join('specs', '*', i + '.yaml')
        sp = glob.glob(os.path.join(T, pattern)) or glob.glob(os.path.join(HERE, pattern))
        if sp:
            val.append((i, os.path.basename(os.path.dirname(sp[0]))))
            saved = evidence.get(i)
            if saved and saved['review_videos'] == r.get('videos'):
                pinned[i] = [{'pol': v['policy'], 'tag': '' if v['tag'] == 'first' else v['tag'],
                              'out': v['outcome'], 'ds': v['ds']} for v in saved['runs']]
    runs = runs_of(T, {i for i, _ in val} - pinned.keys())
    runs.update(pinned)
    slots = dict.fromkeys(SLOTS, ('',)) if a.first_only else SLOTS
    pols = {pk: {'n': 0, 'handled': 0.0, 'runs': 0, 'outcomes': collections.Counter(), 'categories': {}, 'ds': []} for pk in slots}
    rows = []
    for i, d in val:
        t = re.sub(r'-\d+$', '', i)
        c = TYPE_CATEGORY.get(t) or CATEGORY.get(GROUPS.get(d, d), GROUPS.get(d, d))
        c = RENAME.get(c, c)
        row = {'id': i, 'type': t, 'title': (cat.get(t) or {}).get('title') or TITLES.get(t, t), 'category': c, 'runs': {}}
        for pk, tags in slots.items():
            outs = []
            for tg in tags:
                rs = [r for r in runs[i] if r['pol'] == pk and r['tag'] == tg]
                if rs:
                    outs.append(rs[-1]['out'])
                    if rs[-1]['ds'] is not None:
                        pols[pk]['ds'].append(rs[-1]['ds'])
            row['runs'][pk] = outs
            good = [o for o in outs if o in OUTCOMES]
            if not good:
                continue
            h = sum(o == 'ok' for o in good) / len(good)
            P = pols[pk]
            P['n'] += 1
            P['handled'] += h
            P['runs'] += len(good)
            P['outcomes'].update(good)
            cc = P['categories'].setdefault(c, [0, 0.0])
            cc[0] += 1
            cc[1] += h
        rows.append(row)
    res = {'size': len(val), 'revised_after_ok': revised, 'policies': {}, 'scenarios': rows}
    if a.first_only:
        res['slots'] = {policy: ['first'] for policy in slots}
    for pk, P in pols.items():
        res['policies'][pk] = {'n': P['n'], 'handled': round(P['handled'], 1), 'rate': round(100 * P['handled'] / P['n'], 1) if P['n'] else None,
                               'ci95': wilson(P['handled'], P['n']), 'runs': P['runs'], 'outcomes': dict(P['outcomes']),
                               'mean_ds': round(sum(P['ds']) / len(P['ds']), 1) if P['ds'] else None,
                               'categories': {k: [v[0], round(v[1], 1)] for k, v in sorted(P['categories'].items())}}
    json.dump(res, open(a.out, 'w'), indent=1)
    for pk, P in res['policies'].items():
        print('%-8s %2d scenarios, %d runs: handled %.1f (%s %%, 95 %% %s), %s, mean DS %s' % (
            pk, P['n'], P['runs'], P['handled'], P['rate'], P['ci95'], P['outcomes'], P['mean_ds']))
    print('set', len(val), '; revised after the OK:', revised)


if __name__ == '__main__':
    main()
