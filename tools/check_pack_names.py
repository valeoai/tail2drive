"""List prop names that more than one installed content pack defines, and the scenarios that spawn them.

CARLA 1.0 keeps a single blueprint per prop name: when two packs both define one (static.prop.boxtrailer in CBLorry
and CBRunaway, for example), which pack's mesh a scenario gets depends on the server's state, so the scenario may run
with a different object from the one it was built with. Run it on every pack set before a release; it exits non-zero
while any name is defined twice.

    python3 tools/check_pack_names.py [packs dir, default CORNER_PACKS or assets/packs/installed]
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scenarios'))
if len(sys.argv) > 1:
    os.environ['CORNER_PACKS'] = sys.argv[1]
import packs  # noqa: E402


def main():
    dup = packs.duplicates(os.environ.get('CORNER_PACKS') or packs.PACKS_DIR)
    if not dup:
        print('no prop name is defined by more than one pack')
        return 0
    sources = [p for p in (ROOT / 'scenarios').rglob('*.py') if p.name != 'packs.py'] + list((ROOT / 'release').rglob('*.xml'))
    for bp, names in sorted(dup.items()):
        users = sorted({str(p.relative_to(ROOT)) for p in sources
                        if re.search(re.escape(bp) + r'\b', p.read_text(errors='ignore'))})
        print('{}: defined by {}; used in {}'.format(bp, ', '.join(names), ', '.join(users) or 'no scenario'))
    return 1


if __name__ == '__main__':
    sys.exit(main())
