"""
The numbers of the showcase page (docs/showcase/index.html), from the inventory (tools/inventory.py --json), per
policy: the headline (corner cases handled, as the mean of each scenario's runs, and twins handled), the same per
category, the controls, the outcome of every corner run, the speed at each hit and whether the car slowed first (as
tools/severity.py: hits whose hazard appeared while the car drove, onset >= 3 m/s), how often the policies fail the same
scenarios, and the benchmark's size. Prints the JSON the page's DATA block takes.

    python3 tools/showcase_numbers.py [--tree .] [--inventory runs/inventory.json] [--out FILE]
"""
import argparse
import collections
import json
import os

POLICIES = [('simlingo', 'SimLingo'), ('tfpp', 'TransFuser++'), ('tfv6', 'TFv6')]
OUTCOMES = ('hit', 'disobeyed', 'collided', 'unfinished', 'ok')
CATEGORY = {'2 falling objects': 'Falling objects', '5 unusual road users': 'Unusual road users',
            '3 directed by people': 'Directed by people', '1 courtesy': 'Courtesy', '4 animals': 'Animals',
            '6 broken infrastructure': 'Broken infrastructure', 'road surface': 'Road surface',
            '7 anticipation': 'Anticipation', '8 emergency vehicles': 'Emergency vehicles',
            '9 railway crossings': 'Railway crossings', '10 scenes in progress': 'Scenes in progress',
            '11 distractors': 'Distractors', '12 convoys': 'Convoys and loads', '13 restricted access': 'Restricted access'}


def capabilities(tree):
    """(type -> capability name, capability names in order) from config/capabilities.yaml."""
    import yaml
    c = yaml.safe_load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config',
                                         'capabilities.yaml')))
    return {t: c['capabilities'][k] for t, k in c['types'].items()}, list(c['capabilities'].values())


def runs(s, pk):
    """The outcomes of policy pk's corner runs of scenario s: the one counted (or the first) and its repeats."""
    return [o for o in [s.get(pk + '_first', s.get(pk))] + list((s.get(pk + '_repeats') or {}).values()) if o in OUTCOMES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tree', default='.')
    ap.add_argument('--inventory', default='runs/inventory.json')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    inv = [s for s in json.load(open(os.path.join(args.tree, args.inventory)))]
    acc = [s for s in inv if s.get('accepted') and not s.get('withdrawn')]
    corner = [s for s in acc if not s.get('control')]
    out = {'size': {'written': len(inv), 'gated': sum(1 for s in inv if s.get('gated')), 'kept': len(acc),
                    'controls': len(acc) - len(corner), 'types': len({s['type'] for s in acc}),
                    'towns': len({s.get('map') for s in acc if s.get('map')}),
                    'rejected': dict(collections.Counter(s.get('failed_at') for s in inv if s.get('gated') and not s.get('passes')))},
           'policies': {}}
    cap_of, cap_names = capabilities(args.tree)
    out['capability_types'] = {k: sorted({s['type'] for s in acc if cap_of.get(s['type']) == k}) for k in cap_names}
    for pk, name in POLICIES:
        p = {'name': name, 'categories': {}, 'all': None, 'controls': None, 'outcomes': collections.Counter(), 'hits': [],
             'runs_per_scenario': 0}
        cats = collections.defaultdict(lambda: [0, 0.0, 0])
        caps = collections.defaultdict(lambda: [0, 0.0, 0])   # the same, by capability (config/capabilities.yaml)
        types = collections.defaultdict(lambda: [0, 0.0, 0])  # and by scenario type (the page's new-type cards)
        nrun = []
        for s in corner:
            rs = runs(s, pk)
            if not rs or s.get(pk + '_twin') not in ('ok', 'fail'):
                continue
            for c in (cats[CATEGORY.get(s['group'], s['group'])], caps[cap_of.get(s['type'], 'Other')], types[s['type']]):
                c[0] += 1
                c[1] += sum(o == 'ok' for o in rs) / len(rs)
                c[2] += s[pk + '_twin'] == 'ok'
            nrun.append(len(rs))
            p['outcomes'].update(rs)
            reacts = [s.get(pk + '_reaction')] + list((s.get(pk + '_repeat_reactions') or {}).values())
            for o, r in zip([s.get(pk + '_first', s.get(pk))] + list((s.get(pk + '_repeats') or {}).values()), reacts):
                r = r or {}
                if o == 'hit' and r.get('contact_ego_speed_ms') is not None and (r.get('onset_ego_speed_ms') or 0.0) >= 3.0:
                    braked = r.get('reaction_s') is not None and r['contact_ego_speed_ms'] < r['onset_ego_speed_ms'] - 1.0
                    p['hits'].append([round(3.6 * r['contact_ego_speed_ms'], 1), int(braked)])
        if not nrun:
            continue
        p['categories'] = {k: [v[0], round(v[1], 1), v[2]] for k, v in cats.items()}
        p['capabilities'] = {k: [caps[k][0], round(caps[k][1], 1), caps[k][2]] for k in cap_names + ['Other'] if k in caps}
        p['types'] = {k: [v[0], round(v[1], 1), v[2]] for k, v in sorted(types.items())}
        n = sum(v[0] for v in cats.values())
        p['all'] = [n, round(sum(v[1] for v in cats.values()), 1), sum(v[2] for v in cats.values())]
        ctrl = [s for s in acc if s.get('control') and runs(s, pk)]
        p['controls'] = [len(ctrl), sum(1 for s in ctrl if s.get(pk) == 'ok')]
        p['runs_per_scenario'] = round(sum(nrun) / len(nrun), 2)
        p['outcomes'] = dict(p['outcomes'])
        out['policies'][pk] = p
    # the same scenarios failed: of the scenarios a policy fails (no run handled), the share the other fails too
    fail = {pk: {s['id'] for s in corner if runs(s, pk) and not any(o == 'ok' for o in runs(s, pk))} for pk, _ in POLICIES}
    both = {pk: {s['id'] for s in corner if runs(s, pk)} for pk, _ in POLICIES}
    out['overlap'] = {}
    for a, _ in POLICIES:
        for b, _ in POLICIES:
            if a < b:
                common = both[a] & both[b]
                fa, fb = fail[a] & common, fail[b] & common
                if fa and fb:
                    out['overlap'][a + '|' + b] = {'common': len(common), 'a_fails': len(fa), 'b_fails': len(fb),
                                                   'both_fail': len(fa & fb), 'both_handle': len(common - fa - fb)}
    txt = json.dumps(out, indent=1)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(txt)
    print(txt)


if __name__ == '__main__':
    main()
