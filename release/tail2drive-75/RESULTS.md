# Seed-1 baseline results

[Per-route scores](baseline-scores-seed1.csv) and [policy summary](baseline-summary-seed1.csv) cover the 75 routes of revision `2026-12-17-75-routes` and six methods.

| Method | Mean Driving Score | Successes (of 75) |
| --- | ---: | ---: |
| SimLingo | 42.40 | 5 |
| TF++ | 37.92 | 1 |
| TFv6 | 42.29 | 4 |
| BLUE | 42.10 | 6 |
| BridgeDrive | 43.61 | 6 |
| MCL-VLA | 43.83 | 7 |

Every run used the pinned route file of this release (same SHA-256) and the hazard monitor with the separating-axis overlap test. The scores follow the [score definition](../../docs/scoring.md):

- The first event decides the outcome: a hazard contact (`hit`), a broken instruction (`disobeyed`), or a collision with another actor (`collided`, scored with CARLA's own penalty at that frame and no hazard factor).
- A successful run (`ok`) counts 100 % route completion in its Driving Score. `route_completion_pct` stays the physical completion.
- `other_infraction` marks a run whose outcome is not a hazard contact but that still lost Driving Score to another infraction. `other_infraction_kind` names the first one (a collision with another actor, a stop sign, a red light, leaving the lane, or the minimum-speed rule).

`tools/rescore_run.py` rescored every recorded run with the released scorer and reproduced all 450 rows of the per-route file.

The five audited baselines (SimLingo, TF++, TFv6, BLUE, BridgeDrive) used the CARLA 1.0 Bench2Drive evaluator with the same stalled-vehicle criterion as the standalone evaluator here. MCL-VLA ran with the standalone evaluator.

All runs use seed 1. CARLA execution can vary between runs with the same seed. See the [runtime sources](RUNTIME.md).
