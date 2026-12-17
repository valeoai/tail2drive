"""Scenario families, each in its own module (scenarios/families/<name>.py): a new kind of scenario is one file, beside
the runtime (scenarios/corner_scenario.py), the expert (expert/corner_expert.py), the compiler (loop/compile_spec.py),
the gate runner and the clip renderer, which all read these registries. A module may define:

    BUILDERS      {motion type: build(scn, cs, a, m, ctx) -> (actor, hazard dict or None, behaviour or None, conflict)}
                  scn: the CornerScenario (its _spawn, _hazard, _extra, ego_vehicles, _route_at, _world, _map ...),
                  cs: its module (its helpers and behaviours, whatever name the leaderboard loaded it under), a: the
                  actor's spec, m: its motion, ctx: {ego_wp, loc, rot, along, fwd} where the runtime placed it. The
                  behaviour (or None) runs once the actor's trigger (spec `start`) fires; behaviours that must run
                  from the start go in scn._extra.
    EXPERT        {hazard source: step(agent, h, route_points, target_speed, brake, reduced) -> None or
                  (target_speed, brake, reduced)}: the expert's handling of such a hazard; None lets the generic logic
                  handle it (a resting obstacle, a directing hazard: stop while h['instruction'] == 'stop').
    SUITABLE      {motion type: test(world, path, a, trig0, reject) -> bool}: compile_spec's place test (path: waypoints
                  2 m apart from the route's start; trig0: metres from the start to the trigger; reject: a Counter of
                  reasons, for the message when nothing fits).
    SPOT          {motion type: spot(a, trig0) -> path index}: where the place is, to pick among distinct places (250 m
                  apart): types with a SPOT pick that way, as the works, the gantries and the traffic stops do.
    VERIFY        {motion type: test(world, path, a, trig0, reject) -> bool}: a costly place test (server queries), run
                  only on the picked place, then the next distinct ones until one passes (types with a SPOT).
    ORACLE_TYPES  motion types scored by an oracle (hazard['oracle'] with given, obeyed, and decided once the verdict
                  cannot change): gate 3 asks the expert to obey it, gate 4 counts a disobeying blind run or policy.
    BLOCKING      motion types that rest in the ego's lane: oncoming background traffic pauses, the wrong-way test is off
                  (passing it in the other lane is legal), as for the falling objects.
    ONSET_WORDS   {hazard source: (before, after)}: gates/render_clips.py's words around the onset.

Loaded once, in name order; a module that fails to import is reported and skipped (the others still load). The runtime
parts import scenario_runner, which compile_spec and the tools do not have: _common makes those imports optional, so the
registries load everywhere."""
import importlib
import os
import pkgutil
import sys

BUILDERS, EXPERT, SUITABLE, SPOT, VERIFY, ONSET_WORDS = {}, {}, {}, {}, {}, {}
ORACLE_TYPES, BLOCKING = set(), set()
LOADED, FAILED = [], {}

for _m in sorted(pkgutil.iter_modules([os.path.dirname(os.path.abspath(__file__))]), key=lambda x: x.name):
    if _m.name.startswith('_'):
        continue
    try:
        _mod = importlib.import_module(__name__ + '.' + _m.name)
    except Exception as _e:   # one broken family must not take the runtime down with it
        FAILED[_m.name] = repr(_e)
        print('[families] {} not loaded: {!r}'.format(_m.name, _e), file=sys.stderr, flush=True)
        continue
    BUILDERS.update(getattr(_mod, 'BUILDERS', {}))
    EXPERT.update(getattr(_mod, 'EXPERT', {}))
    SUITABLE.update(getattr(_mod, 'SUITABLE', {}))
    SPOT.update(getattr(_mod, 'SPOT', {}))
    VERIFY.update(getattr(_mod, 'VERIFY', {}))
    ONSET_WORDS.update(getattr(_mod, 'ONSET_WORDS', {}))
    ORACLE_TYPES.update(getattr(_mod, 'ORACLE_TYPES', ()))
    BLOCKING.update(getattr(_mod, 'BLOCKING', ()))
    LOADED.append(_m.name)
