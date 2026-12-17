# Scenario specs

One YAML file per scenario, grouped by the ten categories of the paper.

| Folder | Category | Scenarios |
| --- | --- | ---: |
| [`rare_road_users/`](rare_road_users/) | Rare road users | 13 |
| [`road_user_mistakes/`](road_user_mistakes/) | Other road users' mistakes | 4 |
| [`falls_from_vehicles/`](falls_from_vehicles/) | Objects falling from vehicles | 9 |
| [`falls_from_environment/`](falls_from_environment/) | Objects falling from the environment | 7 |
| [`oversize_loads/`](oversize_loads/) | Oversize vehicles and loads | 5 |
| [`crossings/`](crossings/) | Rail and runway crossings | 7 |
| [`police_workers_emergency/`](police_workers_emergency/) | Police, workers and emergency services | 8 |
| [`signals_closures_damage/`](signals_closures_damage/) | Signals, closures and damaged roads | 11 |
| [`anticipation_courtesy/`](anticipation_courtesy/) | Anticipation and courtesy | 5 |
| [`local_rules/`](local_rules/) | Local and regional rules | 6 |

A spec describes the situation, its actors and their motion, and the oracle that judges a run. [`loop/compile_spec.py`](../loop/compile_spec.py) compiles it into a route in the format of Bench2Drive. The pinned routes of the release are in [`release/tail2drive-75/routes/`](../release/tail2drive-75/routes/).
