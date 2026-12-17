"""Score and film one baseline on a pinned route, using seed 1."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'gates'))

from evaluation_evidence import activation_evidence, adjudicate, invalid_attempt, load_traces
from inventory import simlingo_outcome
from run_gates import load_route_record, run_route
from runtime_paths import default_runtime


AGENTS = dict(simlingo='simlingo', tfpp='tfpp', tfv6='tfv6', blue='simlingo', bridgedrive='custom', custom='custom')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=AGENTS, required=True)
    parser.add_argument('--route', type=Path, required=True)
    parser.add_argument('--route-sha256', required=True)
    parser.add_argument('--scenario-source', type=Path)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    route_hash = hashlib.sha256(args.route.read_bytes()).hexdigest()
    if route_hash != args.route_sha256:
        parser.error(f'Route hash mismatch for {args.route}')
    scenario_hash = (hashlib.sha256(args.scenario_source.read_bytes()).hexdigest()
                     if args.scenario_source else None)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(CORNER_POLICY_NAME=args.policy, CORNER_TRACE='1', CORNER_SCORE_TRACE='1')
    blocked_timeout = float(os.environ.setdefault('CORNER_BLOCKED_S', '60'))
    runtime = default_runtime()
    report = run_route(str(args.route), str(args.output), args.port, 1, False, runtime, args.timeout,
                       agent=AGENTS[args.policy])
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    monitors = [json.loads(p.read_text()) for p in sorted(args.output.glob('corner_*.json'))]
    primary = report.get('monitor') or {}
    oracle = primary.get('oracle')
    try:
        record = load_route_record(args.output)
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        # A stopped evaluator may leave an empty or partially written checkpoint.
        # A terminal hazard frame can still be scored from the frame-level trace.
        record = None
    film_dir = report.get('policy_film')
    film = Path(film_dir) / 'policy.mp4' if film_dir else None
    raw = dict(scenario=args.route.stem, policy=args.policy, tag='rep1', seed=1, status=report['status'],
               hit=report.get('hit_hazard', False), oracle=oracle, monitors=monitors,
               record=record, collision_messages=report.get('collision_msgs') or [],
               outcome=simlingo_outcome(report['status'], report.get('hit_hazard'), oracle, report.get('infractions')),
               provenance=dict(run_dir=str(args.output), route_sha256=route_hash,
                               blocked_timeout_s=blocked_timeout,
                               film=str(film) if film and film.is_file() else None))
    if scenario_hash:
        raw['provenance']['scenario_sha256'] = scenario_hash
    samples, trace = load_traces(args.output)
    raw['activation'] = activation_evidence(raw, samples, args.output / 'trace.txt')
    issue = invalid_attempt(raw)
    if not issue and (report['skipped_scenario'] or report['tracebacks']):
        issue = f'Evaluator reported an error: {report["status"]}'
    score = None
    if not issue:
        score, violations = adjudicate(raw, samples, trace)
        if violations or score['adjusted_ds'] is None:
            issue = '; '.join(violations) if violations else 'Incomplete Driving Score'
    payload = dict(raw=raw, score=score if not issue else None, issue=issue)
    pending = args.output / 'scored.pending'
    pending.write_text(json.dumps(payload, indent=2) + '\n')
    pending.replace(args.output / 'scored.json')
    if issue:
        raise SystemExit(issue)
    print(args.policy, score['outcome'], score['adjusted_ds'], flush=True)


if __name__ == '__main__':
    main()
