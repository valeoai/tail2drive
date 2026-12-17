"""Verify the frozen Tail2Drive routes or evaluate a custom Bench2Drive agent."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'release' / 'tail2drive-75'
RELEASE_SIZE = 75
sys.path.insert(0, str(ROOT / 'gates'))

from runtime_paths import default_runtime, resolve_runtime


def verify_routes():
    manifest = json.loads((BUNDLE / 'manifest.json').read_text())
    entries = manifest['routes']
    if manifest['size'] != RELEASE_SIZE or len(entries) != RELEASE_SIZE or len({entry['id'] for entry in entries}) != RELEASE_SIZE:
        raise ValueError(f'The release manifest must contain {RELEASE_SIZE} unique scenarios')
    if manifest['seed'] != 1:
        raise ValueError('The release seed is 1')
    for entry in entries:
        route = BUNDLE / entry['route']
        if hashlib.sha256(route.read_bytes()).hexdigest() != entry['route_sha256']:
            raise ValueError(f'Route hash mismatch: {route}')
        if source := entry.get('scenario_source'):
            if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != entry['scenario_sha256']:
                raise ValueError(f'Scenario source hash mismatch: {source}')
        parsed, = ET.parse(route).findall('./route')
        (scenario,) = parsed.findall('.//scenario')
        spec = scenario.find('spec')
        spec_id = json.loads(spec.get('value'))['spec_id'] if spec is not None else scenario.find('spec_id').get('value')
        if route.stem != entry['id'] or spec_id != entry['id'] or parsed.get('town') != entry['town']:
            raise ValueError(f'Route identity mismatch: {route}')
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--agent', type=Path)
    parser.add_argument('--agent-config', default='')
    parser.add_argument('--agent-pythonpath', default='')
    parser.add_argument('--runtime', '--rvla', type=Path, default=Path(default_runtime()))
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    routes = verify_routes()
    if args.verify_only:
        print(f'Verified {len(routes)} pinned seed-1 routes')
        return
    if args.agent is None or not args.agent.is_file() or args.output is None:
        parser.error('A custom agent file and --output are required for evaluation')
    try:
        resolve_runtime(args.runtime)
    except ValueError as exc:
        parser.error(str(exc))
    if args.only:
        missing = set(args.only) - {route['id'] for route in routes}
        if missing:
            parser.error(f'Unknown routes: {", ".join(sorted(missing))}')
        routes = [route for route in routes if route['id'] in args.only]
    env = dict(os.environ, CB_AGENT=str(args.agent.resolve()), CB_AGENT_CONFIG=args.agent_config,
               CB_AGENT_PYTHONPATH=args.agent_pythonpath, CORNER_RUNTIME=str(args.runtime.resolve()))
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    fields = ('scenario', 'seed', 'outcome', 'driving_score', 'route_completion_pct', 'detail', 'film')
    with (args.output / 'results.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        for route in routes:
            output = args.output / route['id']
            scenario_args = []
            if source := route.get('scenario_source'):
                scenario_args = ['--scenario-source', str(ROOT / source)]
            process = subprocess.run(
                [sys.executable, str(ROOT / 'tools' / 'run_single_seed_baseline.py'), '--policy', 'custom',
                 '--route', str(BUNDLE / route['route']), '--route-sha256', route['route_sha256'],
                 '--port', str(args.port), '--output', str(output), '--timeout', str(args.timeout),
                 *scenario_args],
                env=env, check=False,
            )
            result = output / 'scored.json'
            row = dict(scenario=route['id'], seed=1)
            if result.is_file():
                payload = json.loads(result.read_text())
                raw, score = payload['raw'], payload['score'] or {}
                row.update(outcome=score.get('outcome', 'unscored'), driving_score=score.get('adjusted_ds'),
                           route_completion_pct=score.get('completion'), detail=payload['issue'],
                           film=raw['provenance']['film'])
            else:
                row.update(outcome='unscored', detail=f'Runner exited with code {process.returncode}')
            writer.writerow(row)
            stream.flush()


if __name__ == '__main__':
    main()
