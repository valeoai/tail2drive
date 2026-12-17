"""Recover frame-aligned hazard activation and reject invalid evaluation attempts."""

import json
import math
from pathlib import Path
import re

from hazard_driving_score import collision_events, outcome_factor_violations, score_run, terminal_from_trace

EGO_SAMPLE = re.compile(r'\bego=([-\d.]+),([-\d.]+),([-\d.]+),\S*?v([-\d.]+)(?=\s|$)')
INVALID_STATUS = re.compile(r'timed? ?out|timeout|crash|no record|couldn.t be set up|setup error', re.I)
RAW_TRAFFIC_COLLISION = re.compile(r'\[collision\] frame (\d+) with (vehicle\.\S+) id (\d+) role')
COLLISION_ACTOR = re.compile(r'\bid\s*=\s*(\d+)\b')


def matching_monitors(run):
    return [mon for mon in run.get('monitors') or [] if mon.get('spec_id') == run['scenario']]


def activation_evidence(run, samples, actor_trace):
    """Return one record per activated monitor with planar distance to its conflict point."""
    monitors = [mon for mon in matching_monitors(run) if mon.get('onset_frame') is not None]
    frames = {mon['onset_frame'] for mon in monitors}
    observer = {sample['frame']: sample for sample in samples if sample['frame'] in frames}
    actors = {}
    if frames and actor_trace and actor_trace.is_file():
        with actor_trace.open() as handle:
            for line in handle:
                fields = line.split(maxsplit=2)
                if len(fields) != 3 or not fields[0].isdigit() or int(fields[0]) not in frames:
                    continue
                match = EGO_SAMPLE.search(fields[2])
                if match:
                    x, y, z, speed = map(float, match.groups())
                    actors[int(fields[0])] = (float(fields[1]), [x, y, z], max(0.0, speed))
    events = []
    for mon in sorted(monitors, key=lambda x: x['onset_frame']):
        frame = mon['onset_frame']
        sample = observer.get(frame, {})
        seconds, xyz, speed = actors.get(frame, (None, None, None))
        seconds = sample.get('world_time_s', seconds)
        xyz = sample.get('ego_xyz', xyz)
        speed = sample.get('ego_speed_ms', speed)
        impact = mon.get('impact')
        elapsed = sample.get('game_time_s')
        if elapsed is None and samples and frame >= samples[0]['frame']:
            elapsed = (frame - samples[0]['frame']) / 20
        if elapsed is None or xyz is None or speed is None or impact is None:
            continue
        event = {'source': mon.get('source'), 'actor_id': mon.get('actor_id'), 'frame': frame,
                 'elapsed_s': elapsed, 'world_time_s': seconds, 'ego_speed_ms': speed,
                 'ego_distance_m': math.dist(xyz[:2], impact[:2]), 'reference': 'planar distance to monitor impact point'}
        if mon.get('onset_actor_distance_m') is not None:
            event['ego_to_hazard_actor_m'] = mon['onset_actor_distance_m']
        events.append(event)
    return {'triggered': bool(monitors), 'complete': len(events) == len(monitors) and bool(events), 'events': events}


def invalid_attempt(run):
    record = run.get('record') or {}
    infractions = record.get('infractions') or {}
    wall_cap = not record and str(run.get('status') or '').startswith('timed out (wall cap')
    if (INVALID_STATUS.search(str(run.get('status') or 'no record')) and not wall_cap) or infractions.get('route_timeout') or infractions.get('scenario_timeouts'):
        return 'crashed, timed out or missing evaluator result'
    if not (run.get('activation') or {}).get('complete'):
        return 'missing hazard onset or frame-aligned activation telemetry'
    return None


def missing_traffic_contacts(run, samples, trace, terminal):
    """Recover vehicle contacts omitted from CARLA's already-penalized infractions."""
    if not samples:
        return []
    maximum_frame = terminal['frame'] if terminal else samples[-1]['frame']
    if terminal:
        messages = terminal.get('collision_messages', ())
    else:
        record = run.get('record') or {}
        messages = [*(run.get('collision_messages') or ()),
                    *(message for sample in samples for message in sample.get('collision_messages', ())),
                    *(message for key, entries in (record.get('infractions') or {}).items()
                      if key.startswith('collisions') and isinstance(entries, list) for message in entries)]
    penalized_ids = {int(match[1]) for message in messages if (match := COLLISION_ACTOR.search(message))}
    for monitor in matching_monitors(run):
        penalized_ids.update(monitor.get('contact_actor_ids') or ())
    first_frame = samples[0]['frame']
    contacts = [event for sample in samples for event in sample.get('traffic_contacts', ())]
    if trace is not None:
        log = Path(trace).parent / 'run.log'
        if log.is_file():
            with log.open(errors='replace') as handle:
                for line in handle:
                    match = RAW_TRAFFIC_COLLISION.search(line)
                    if match:
                        contacts.append({'frame': int(match[1]), 'type': match[2], 'actor_id': int(match[3]),
                                         'source': 'collision_sensor'})
    verified = {}
    for event in sorted(contacts, key=lambda event: event['frame']):
        if first_frame <= event['frame'] <= maximum_frame and event['actor_id'] not in penalized_ids:
            verified.setdefault(event['actor_id'], event)
    return list(verified.values())


def adjudicate(run, samples, trace):
    """Use only the first terminal hazard event for the outcome and hazard factor."""
    # CARLA may record a physical hit before the hazard monitor can update.
    related = {}
    for sample in samples:
        for actor in sample.get('hazard_actors', []):
            related.setdefault(actor['id'], set()).update(actor['related_ids'])
    collisions = {}
    for actor, frame in sorted(collision_events(run.get('collision_messages') or []), key=lambda event: event[1]):
        collisions.setdefault(actor, frame)
    for monitor in matching_monitors(run):
        actor_id = monitor.get('actor_id')
        ids = sorted(related.get(actor_id, ()) | {actor_id}) if actor_id in related else [actor_id]
        if actor_id is not None:
            monitor['contact_actor_ids'] = ids
        frames = [collisions[actor] for actor in ids if actor in collisions]
        if frames and not monitor.get('contact'):
            monitor['contact'] = True
            monitor['contact_frame'] = min(frames)
    run['hit'] = any(m.get('contact') for m in matching_monitors(run))
    terminal = terminal_from_trace(run, samples, str(trace))
    run.pop('terminal', None)
    if terminal:
        run['terminal'] = terminal
        if terminal.get('collided'):
            run['outcome'] = 'collided'
        elif run['outcome'] == 'cut' and not terminal['hit'] and not terminal['disobeyed']:
            run['outcome'] = 'unfinished'   # stopped at the runner's wall-clock cap, scored from its trace
        elif terminal['hit']:
            run['outcome'] = 'hit'
        elif terminal['disobeyed']:
            run['outcome'] = 'disobeyed'
    run['missing_traffic_contacts'] = missing_traffic_contacts(run, samples, trace, terminal)
    if run['outcome'] in ('ok', 'unfinished', 'collided') and (
        run.get('collision_messages') or (terminal or {}).get('collision_messages') or run['missing_traffic_contacts']
    ):
        run['outcome'] = 'collided'
    score = score_run(run)
    return score, outcome_factor_violations(score)


def load_traces(directory):
    directory = Path(directory)
    trace = directory / 'score_trace.jsonl'
    if not trace.exists():
        return [], trace
    with trace.open() as handle:
        return [json.loads(line) for line in handle if line.strip()], trace
