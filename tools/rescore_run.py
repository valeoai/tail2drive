"""Rescore recorded runs with the release scorer, from their files only (no simulation).

A run directory is what run_gates.run_route writes: report.json, corner_*.json, result.json, score_trace.jsonl,
trace.txt, run.log. Rebuilds the raw run exactly as run_single_seed_baseline.py does after its route, then
adjudicates it. Prints one JSON line per run: {run_dir, scenario, policy, issue, outcome, adjusted_ds, completion,
terminal_frame, terminal_kind}.

    python3 tools/rescore_run.py --policy tfpp <run dir> [<run dir> ...]
    python3 tools/rescore_run.py --policy-from-path <run dir> ...   (policy = the directory name two levels above a01)
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'gates'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluation_evidence import activation_evidence, adjudicate, invalid_attempt, load_traces   # noqa: E402
from inventory import simlingo_outcome   # noqa: E402
from run_gates import load_route_record   # noqa: E402


def rescore(run_dir, policy, scenario=None):
    run_dir = Path(run_dir)
    report = json.loads((run_dir / 'report.json').read_text())
    monitors = [json.loads(p.read_text()) for p in sorted(run_dir.glob('corner_*.json'))]
    primary = report.get('monitor') or {}
    oracle = primary.get('oracle')
    try:
        record = load_route_record(str(run_dir))
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        record = None
    scenario = scenario or (monitors[0].get('spec_id') if monitors else None) or primary.get('spec_id')
    raw = dict(scenario=scenario, policy=policy, tag='rep1', seed=1, status=report['status'],
               hit=report.get('hit_hazard', False), oracle=oracle, monitors=monitors,
               record=record, collision_messages=report.get('collision_msgs') or [],
               outcome=simlingo_outcome(report['status'], report.get('hit_hazard'), oracle, report.get('infractions')),
               provenance=dict(run_dir=str(run_dir)))
    samples, trace = load_traces(run_dir)
    raw['activation'] = activation_evidence(raw, samples, run_dir / 'trace.txt')
    issue = invalid_attempt(raw)
    if not issue and (report.get('skipped_scenario') or report.get('tracebacks')):
        issue = f'Evaluator reported an error: {report["status"]}'
    score = None
    if not issue:
        score, violations = adjudicate(raw, samples, trace)
        if violations or score['adjusted_ds'] is None:
            issue = '; '.join(violations) if violations else 'Incomplete Driving Score'
    term = (score or {}).get('terminal') or {}
    return dict(run_dir=str(run_dir), scenario=scenario, policy=policy, issue=issue,
                outcome=(score or {}).get('outcome'), adjusted_ds=(score or {}).get('adjusted_ds'),
                completion=(score or {}).get('completion'), carla_penalty=(score or {}).get('carla_penalty'),
                terminal_frame=term.get('frame'),
                terminal_kind='collided' if term.get('collided') else 'hit' if term.get('hit') else
                'disobeyed' if term.get('disobeyed') else ('hold end' if term else 'route end'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy')
    parser.add_argument('--policy-from-path', action='store_true')
    parser.add_argument('runs', nargs='+')
    args = parser.parse_args()
    for run in args.runs:
        policy = Path(run).resolve().parents[2].name if args.policy_from_path else args.policy
        try:
            print(json.dumps(rescore(run, policy)), flush=True)
        except Exception as error:   # noqa: BLE001 (one bad run must not stop the batch)
            print(json.dumps(dict(run_dir=run, policy=policy, issue='rescore error: %r' % error)), flush=True)


if __name__ == '__main__':
    main()
