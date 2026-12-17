"""Resolve the standalone runtime and the legacy layout used by archived runs."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME = ROOT / '.runtime' / 'carla-garage' / 'Bench2Drive'
EVALUATOR = Path('leaderboard/leaderboard/leaderboard_evaluator.py')


def default_runtime():
    return os.environ.get('CORNER_RUNTIME', str(DEFAULT_RUNTIME))


def resolve_runtime(path):
    root = Path(path).expanduser().resolve()
    if (root / EVALUATOR).is_file():
        return str(root), str(root)
    legacy = root / 'simlingo'
    if (legacy / 'Bench2Drive' / EVALUATOR).is_file():
        return str(legacy / 'Bench2Drive'), str(legacy)
    raise ValueError(f'No Tail2Drive evaluator in {root}. Run tools/install_tail2drive_runtime.py first.')
