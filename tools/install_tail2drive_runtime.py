"""Install the public evaluator and PDM-Lite used by Tail2Drive."""

import argparse
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / 'release' / 'tail2drive-75' / 'standalone-runtime.patch'
UPSTREAM = 'https://github.com/autonomousvision/carla_garage.git'
REVISION = '48e6a6dbcb133220333bd65e242fbc2b492bb15b'
RUNTIME_PATHS = (
    '/LICENSE',
    '/Bench2Drive/LICENSE',
    '/Bench2Drive/leaderboard/LICENSE',
    '/Bench2Drive/leaderboard/data/weather.xml',
    '/Bench2Drive/leaderboard/leaderboard/',
    '/Bench2Drive/leaderboard/team_code/',
    '!/Bench2Drive/leaderboard/team_code/birds_eye_view/maps/',
    '/Bench2Drive/scenario_runner/LICENSE',
    '/Bench2Drive/scenario_runner/srunner/',
)


def git(path, *args, **kwargs):
    return subprocess.run(['git', '-C', str(path), *args], check=True, **kwargs)


def verify(path):
    head = git(path, 'rev-parse', 'HEAD', capture_output=True, text=True).stdout.strip()
    if head != REVISION:
        raise ValueError(f'{path} is at {head}. Tail2Drive expects {REVISION}.')
    git(path, 'apply', '--reverse', '--check', str(PATCH))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, default=ROOT / '.runtime' / 'carla-garage')
    args = parser.parse_args()
    destination = args.destination.expanduser().resolve()
    if destination.exists():
        verify(destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.install-', dir=destination.parent) as temp:
            checkout = Path(temp) / 'checkout'
            checkout.mkdir()
            git(checkout, 'init', '--quiet')
            git(checkout, 'remote', 'add', 'origin', UPSTREAM)
            git(checkout, 'config', 'remote.origin.promisor', 'true')
            git(checkout, 'config', 'remote.origin.partialclonefilter', 'blob:none')
            git(checkout, 'sparse-checkout', 'set', '--no-cone', '--stdin',
                input='\n'.join(RUNTIME_PATHS) + '\n', text=True)
            git(checkout, 'fetch', '--depth=1', '--filter=blob:none', 'origin', REVISION)
            git(checkout, 'checkout', '--quiet', '--detach', 'FETCH_HEAD')
            git(checkout, 'apply', '--check', str(PATCH))
            git(checkout, 'apply', str(PATCH))
            verify(checkout)
            checkout.rename(destination)
    print(f'Tail2Drive runtime installed at {destination / "Bench2Drive"}')


if __name__ == '__main__':
    main()
