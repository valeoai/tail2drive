"""Score the fixed reviewed cohort from matched leaderboard and gate records.

Each input run has a scenario, policy, tag, gate outcome, hit flag, oracle and
hazard monitors. The optional record is a single leaderboard checkpoint record.
For a run that hits or disobeys, an optional terminal record carries completion
and the CARLA infraction penalty at the first terminal event, with the collision
messages up to that event. Score every available endpoint and report coverage
when endpoints or penalties are missing.
"""

import argparse
import gzip
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from validated_set import SLOTS


CONTACT_FACTORS = {'vulnerable': 0.50, 'vehicle': 0.60, 'other': 0.65}
VEHICLE_PROPS = {
    'static.prop.boxtrailer', 'static.prop.lorryboxtrailer', 'static.prop.boxtrailerreversing',
    'static.prop.haultractor',
    'static.prop.carriagebuggy', 'static.prop.carriagelandau',
    'static.prop.tramcabfront', 'static.prop.trammiddle', 'static.prop.tramcabrear',
}
ORACLE_FACTOR = 0.70
CONTACT_FRAME_WINDOW = 2
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 57


def hazard_type(blueprint, fallback):
    blueprint = blueprint or fallback or ''
    if blueprint.startswith('walker.'):
        return 'vulnerable'
    if blueprint.startswith('vehicle.') or blueprint in VEHICLE_PROPS:
        return 'vehicle'
    return blueprint if blueprint in CONTACT_FACTORS else 'other'


def collision_events(messages):
    for msg in messages:
        actor_id = re.search(r'\bid\s*=\s*(\d+)\b', msg)
        frame = re.search(r'\bframe\s*=\s*(\d+)\b', msg)
        if actor_id and frame:
            yield int(actor_id[1]), int(frame[1])


def contact_factor(run, collisions):
    if not run['hit']:
        return 1.0, False, False
    fallback = run.get('hazard_actor_type')
    monitors = run.get('monitors') or []
    contacts = [m for m in monitors if m.get('contact')]
    if not contacts:
        # A gate can report a contact without a separate monitor event. An
        # actor ID alone does not establish that it was the same contact.
        possible = [hazard_type(m.get('blueprint') or '', fallback) for m in monitors]
        return min(CONTACT_FACTORS[k] for k in possible or [hazard_type('', fallback)]), False, True
    unmatched = []
    deduplicated = False
    missing_frame = False
    for mon in contacts:
        frame = mon.get('contact_frame')
        actor_ids = mon.get('contact_actor_ids') or [mon.get('actor_id')]
        actor_ids = {int(actor) for actor in actor_ids if actor is not None}
        same_contact = frame is not None and any(
            cid in actor_ids and abs(int(frame) - cf) <= CONTACT_FRAME_WINDOW for cid, cf in collisions
        )
        if same_contact:
            deduplicated = True
        else:
            missing_frame |= frame is None or not actor_ids
            unmatched.append(CONTACT_FACTORS[hazard_type(mon.get('blueprint') or '', fallback)])
    return min(unmatched, default=1.0), deduplicated, missing_frame


def first_other_collision(run, samples):
    """The first trace sample carrying a CARLA collision with an actor that is not the hazard (the paper's rule: the
    first event decides; a collision with anything other than the hazard is 'collided'), or None."""
    hazard = set()
    for mon in run.get('monitors') or []:
        if mon.get('actor_id') is not None:
            hazard.add(int(mon['actor_id']))
        hazard.update(int(a) for a in mon.get('contact_actor_ids') or () if a is not None)
        hazard.update(int(a) for a in mon.get('also_ids') or () if a is not None)
    for sample in samples:
        for actor in sample.get('hazard_actors', ()):
            hazard.add(int(actor['id']))
            hazard.update(int(a) for a in actor.get('related_ids') or ())
    for sample in samples:
        for msg in sample.get('collision_messages', ()):
            actor_id = re.search(r'\bid\s*=\s*(\d+)', msg)
            if actor_id and int(actor_id[1]) not in hazard:
                return sample
    return None


def terminal_from_trace(run, samples, source):
    """Find the first recorded terminal event, or the end of a checkpointless hold. A collision with an actor that is
    not the hazard, before any hazard event, is the terminal event ('collided')."""
    if not samples or any(a['frame'] + 1 != b['frame'] for a, b in zip(samples, samples[1:])):
        return None
    other = first_other_collision(run, samples)
    hazard_terminal = _hazard_terminal(run, samples, source)
    if other is not None and (hazard_terminal is None or other['frame'] < hazard_terminal['frame']):
        return {**other, 'source': source, 'hit': False, 'disobeyed': False, 'collided': True}
    return hazard_terminal


def wall_capped(run):
    """A run the runner stopped at its wall-clock cap without a route record (the policy too slow to finish): scored
    from its trace like a checkpointless hold, as unfinished (or disobeyed if its instruction stood unobeyed)."""
    return not run.get('record') and str(run.get('status') or '').startswith('timed out (wall cap')


def _hazard_terminal(run, samples, source):
    """The first hazard contact or oracle violation, or the end of a checkpointless hold."""
    oracle = run.get('oracle') or {}
    disobeyed = run['outcome'] == 'disobeyed' or ((oracle.get('given') or oracle.get('go_given')) and oracle.get('obeyed') is False)
    if not samples or any(a['frame'] + 1 != b['frame'] for a, b in zip(samples, samples[1:])):
        return None
    contacts = [mon.get('contact_frame') for mon in run.get('monitors') or [] if mon.get('contact')]
    if run['hit'] and (not contacts or None in contacts):
        return None
    contact_frame = min(contacts, default=None)
    violation_frame = next(
        (sample['frame'] for sample in samples if sample['disobeyed'] or any(
            (oracle.get('given') or oracle.get('go_given')) and oracle.get('obeyed') is False and oracle.get('passed_during_stop')
            for oracle in sample.get('oracles', ())
        )),
        None,
    )
    recorded_frame = oracle.get('violation_frame', oracle.get('yield_violation_frame'))
    if disobeyed and recorded_frame is not None and samples[0]['frame'] <= recorded_frame <= samples[-1]['frame']:
        violation_frame = recorded_frame if violation_frame is None else min(violation_frame, recorded_frame)
    if disobeyed and violation_frame is None and (run.get('record') or wall_capped(run)):
        # Some oracles judge whether an instruction was fulfilled only when the route ends.
        violation_frame = samples[-1]['frame']
    if disobeyed and violation_frame is None and contact_frame is None:
        return None
    event_frames = [frame for frame in (contact_frame, violation_frame) if frame is not None]
    if event_frames:
        terminal_frame = min(event_frames)
        endpoint = next((sample for sample in samples if sample['frame'] == terminal_frame), None)
        if endpoint is None:
            return None
    elif not run.get('record') and (run.get('status') == 'stopped, verdict decided' or wall_capped(run)):
        endpoint = samples[-1]
    else:
        return None
    hit = contact_frame == endpoint['frame']
    return {**endpoint, 'source': source, 'hit': hit,
            'disobeyed': not hit and violation_frame == endpoint['frame']}


def score_run(run):
    record = run.get('record') or {}
    scores = record.get('scores') or {}
    infractions = record.get('infractions') or run.get('infractions') or {}
    oracle = run.get('oracle') or {}
    gate_disobeyed = run['outcome'] == 'disobeyed' or ((oracle.get('given') or oracle.get('go_given')) and oracle.get('obeyed') is False)
    disobeyed = gate_disobeyed
    contact_run = run
    success = run['outcome'] == 'ok'
    status = str(record.get('status') or run.get('status') or '')
    stalled = not success and ('blocked' in status.lower() or infractions.get('vehicle_blocked'))
    terminal = run.get('terminal')
    if terminal is not None:
        progress = terminal['completion']
        penalty = terminal.get('carla_penalty')
        messages = terminal['collision_messages'] if penalty is not None else []
        source = terminal['source']
        if 'hit' in terminal:
            contact_run = {**run, 'hit': terminal['hit'], 'monitors': [
                monitor for monitor in run.get('monitors') or []
                if monitor.get('contact_frame') == terminal['frame']
            ]}
            disobeyed = terminal['disobeyed'] and not terminal['hit']
    else:
        messages = [msg for key, entries in infractions.items() if key.startswith('collisions')
                    and isinstance(entries, list) for msg in entries]
        messages += run.get('collision_messages') or []
        if run['hit'] or disobeyed:
            # A final checkpoint can record driving after the terminal event.
            progress = penalty = source = None
        else:
            progress = scores.get('score_route')
            penalty = scores.get('score_penalty')
            source = 'leaderboard_checkpoint' if progress is not None else None

    for value, maximum in ((progress, 100), (penalty, 1)):
        if value is not None and not 0 <= value <= maximum:
            raise ValueError(f'Invalid terminal scores for {run["scenario"]}/{run["policy"]}/{run["tag"]}')
    factor, deduplicated, missing_contact_frame = contact_factor(contact_run, set(collision_events(messages)))
    standard_ds = progress * penalty if progress is not None and penalty is not None else None
    multiplier = ORACLE_FACTOR if disobeyed else factor
    traffic_factor = CONTACT_FACTORS['vehicle'] ** len(run.get('missing_traffic_contacts') or ())
    adjusted_ds = standard_ds * multiplier * traffic_factor if standard_ds is not None else None
    if success and penalty is not None:
        # an ok run counts full completion in the Driving Score, also when it ends early on an obeyed hold (the
        # paper's rule); the completion reported stays the physical one
        adjusted_ds = 100.0 * penalty * multiplier * traffic_factor
    return {
        'scenario': run['scenario'], 'policy': run['policy'], 'tag': run['tag'], 'outcome': run['outcome'],
        'source_run': (run.get('provenance') or {}).get('run_dir'), 'has_route_record': bool(record),
        'completion': progress, 'completion_source': source, 'terminal': terminal, 'carla_penalty': penalty,
        'standard_ds': standard_ds, 'adjusted_ds': adjusted_ds,
        'success': 100.0 if success else 0.0, 'status': status,
        'hit': run['hit'], 'scored_hit': contact_run['hit'], 'gate_disobeyed': bool(gate_disobeyed),
        'added_contact_factor': factor, 'hazard_factor': multiplier, 'deduplicated_contact': deduplicated,
        'traffic_contact_factor': traffic_factor,
        'missing_contact_frame_or_actor': missing_contact_frame, 'disobeyed': bool(disobeyed),
        'stalled': bool(stalled), 'blocked_infraction': bool(infractions.get('vehicle_blocked')),
    }


def outcome_factor_violations(row):
    """Match the outcome to the one extra factor, allowing a deduplicated hit."""
    hit, disobeyed = row['scored_hit'], row['disobeyed']
    factor, outcome = row['hazard_factor'], row['outcome']
    if outcome == 'hit':
        allowed = {1.0} if row['deduplicated_contact'] and row['added_contact_factor'] == 1.0 else set(CONTACT_FACTORS.values())
        valid = hit and not disobeyed and factor in allowed
    elif outcome == 'disobeyed':
        valid = disobeyed and not hit and factor == ORACLE_FACTOR
    else:
        valid = not hit and not disobeyed and factor == 1.0
    return [] if valid else [f'{outcome} conflicts with first-event flags and hazard factor {factor}']



def harmonic_mean(ds, success):
    return 2 * ds * success / (ds + success) if ds + success else 0.0


def aggregate(rows):
    metrics = ('completion', 'standard_ds', 'adjusted_ds', 'success')
    values = {key: fmean(row[key] for row in rows) if all(row[key] is not None for row in rows)
              else None for key in metrics}
    ds, success = values['adjusted_ds'], values['success']
    values['hm'] = harmonic_mean(ds, success) if ds is not None else None
    return values


def report_metrics(scenarios):
    scenario_means = [aggregate(runs) for runs in scenarios]
    observed = aggregate(scenario_means)
    draws = {key: [] for key, mean in observed.items() if mean is not None}
    rng = random.Random(BOOTSTRAP_SEED)
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = aggregate(rng.choices(scenario_means, k=len(scenario_means)))
        for key in draws:
            draws[key].append(sample[key])
    tail = int(0.025 * BOOTSTRAP_RESAMPLES)
    for samples in draws.values():
        samples.sort()
    return {
        key: {'mean': mean, 'bootstrap_95': [draws[key][tail], draws[key][-tail - 1]] if key in draws else None}
        for key, mean in observed.items()
    }


def score_cohort(cohort, runs):
    rows_by_pair = defaultdict(dict)
    for run in runs:
        slot = (run['scenario'], run['policy'])
        if run['tag'] in rows_by_pair[slot]:
            raise ValueError(f'Duplicate slot {slot} {run["tag"]}')
        rows_by_pair[slot][run['tag']] = run
    policies = {}
    detailed_runs = []
    slots = cohort.get('slots') or {policy: [tag or 'first' for tag in tags] for policy, tags in SLOTS.items()}
    for policy, tags in slots.items():
        scenarios = []
        for scenario in cohort['scenarios']:
            sid = scenario['id']
            found = rows_by_pair.pop((sid, policy), {})
            if set(found) != set(tags) or [found[tag]['outcome'] for tag in tags] != scenario['runs'][policy]:
                raise ValueError(f'Run outcomes or slots differ from the frozen cohort for {sid}/{policy}')
            scored = [score_run(found[tag]) for tag in tags]
            scenarios.append(scored)
            detailed_runs.extend(scored)
        policy_runs = [row for rows in scenarios for row in rows]
        policies[policy] = {
            'scenarios': len(scenarios), 'runs': len(policy_runs), 'outcomes': Counter(r['outcome'] for r in policy_runs),
            'metrics': report_metrics(scenarios),
            'audit': {
                'missing_completion': sum(r['completion'] is None for r in policy_runs),
                'missing_standard_ds': sum(r['standard_ds'] is None for r in policy_runs),
                'added_contact_penalties': sum(r['added_contact_factor'] < 1 for r in policy_runs),
                'deduplicated_contacts': sum(r['deduplicated_contact'] for r in policy_runs),
                'contact_identity_or_frame_missing': sum(r['missing_contact_frame_or_actor'] for r in policy_runs),
                'oracle_penalties': sum(r['disobeyed'] for r in policy_runs),
                'stalls_with_carla_infraction': sum(r['stalled'] and r['blocked_infraction'] for r in policy_runs),
                'stalls_without_carla_infraction': sum(r['stalled'] and not r['blocked_infraction'] for r in policy_runs),
            },
        }
    if rows_by_pair:
        raise ValueError(f'Unexpected run slots outside the frozen cohort: {list(rows_by_pair)}')
    return {
        'scenarios': cohort['size'], 'policies': policies,
        'settings': {'contact': CONTACT_FACTORS, 'oracle': ORACLE_FACTOR, 'contact_frame_window': CONTACT_FRAME_WINDOW,
                     'bootstrap_resamples': BOOTSTRAP_RESAMPLES, 'bootstrap_seed': BOOTSTRAP_SEED},
        'runs': detailed_runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', required=True, type=Path)
    parser.add_argument('--runs', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    opener = gzip.open if args.runs.suffix == '.gz' else open
    with opener(args.runs, 'rt') as runs_file:
        report = score_cohort(json.loads(args.cohort.read_text()), json.load(runs_file))
    args.out.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
