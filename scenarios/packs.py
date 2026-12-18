"""
Tail2Drive's content packs (the asset forge's props) in running CARLA 1.0 servers.

Installed packs live under PACKS_DIR (assets/packs/installed), one folder per build: <Pack> or <Pack>-<version>, each
the extraction of <Pack>-<version>-carla-1.0-Linux.tar.gz (carla-pack.json gives name and version). A new build goes
into a new folder and old folders stay: a server keeps a mounted pack's files open across scenarios, so files are never
replaced under it. sync(client) makes the server mount the newest installed version of every pack, unmounting an older
one first; the runtime calls it before spawning a pack asset.
"""
import glob
import json
import os

PACKS_DIR = os.environ.get('CORNER_PACKS') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                           'assets', 'packs', 'installed')


def _version(v):
    try:
        return tuple(int(x) for x in str(v).split('.'))
    except ValueError:
        return (0,)


def installed(packs_dir=PACKS_DIR):
    """{pack name: (folder, version, {blueprint ids})} for the newest installed build of each pack."""
    best = {}
    for d in sorted(glob.glob(os.path.join(packs_dir, '*'))):
        man = os.path.join(d, 'carla-pack.json')
        if not os.path.isfile(man):
            continue
        try:
            m = json.load(open(man))
        except ValueError:
            continue
        name, ver = m.get('name') or os.path.basename(d), str(m.get('version', '0'))
        if name in best and _version(ver) <= _version(best[name][1]):
            continue
        bps = set()
        for cat in glob.glob(os.path.join(d, 'Content', 'Config', 'PropParameters.json')):
            try:
                bps |= {'static.prop.' + p['Name'].lower() for p in json.load(open(cat)).get('Props', [])}
            except (ValueError, KeyError):
                pass
        best[name] = (d, ver, bps)
    return best


def duplicates(packs_dir=PACKS_DIR):
    """{blueprint id: [pack names]} for every prop name that more than one installed pack defines. CARLA 1.0 keeps one
    blueprint per name, and which pack's mesh it spawns depends on the server's state, not only on the mount order
    (18 Dec: the same mount order gave a fresh server CBLorry's 16 m semi-trailer for static.prop.boxtrailer and the
    evaluation server CBRunaway's car trailer). A scenario using such a name may run with another pack's mesh."""
    owners = {}
    for name, (_, _, bps) in installed(packs_dir).items():
        for bp in bps:
            owners.setdefault(bp, []).append(name)
    return {bp: sorted(names) for bp, names in owners.items() if len(names) > 1}


def provides(blueprint_id, packs_dir=PACKS_DIR):
    """Whether an installed pack provides this blueprint."""
    return any(blueprint_id in bps for _, _, bps in installed(packs_dir).values())


def sync(client, packs_dir=PACKS_DIR, log=print):
    """Mount the newest installed build of every pack the server has not mounted yet. A pack already mounted stays as
    it is, even at an older build: CARLA 1.0's unmount removes the pack's assets but keeps its name registered, so the
    newer build then refuses to mount and the server is left with neither (lost-load scenarios could not spawn their
    props, 26 Nov). A server gets a new build by restarting. Returns the packs mounted."""
    for bp, names in sorted(duplicates(packs_dir).items()):
        log('[packs] WARNING {} is defined by {}: which mesh spawns is not fixed (tools/check_pack_names.py)'.format(
            bp, ' and '.join(names)))
    mounted = {p.name: p for p in client.get_content_packs() if getattr(p, 'mounted', True)}
    done = []
    for name, (d, ver, _) in installed(packs_dir).items():
        m = mounted.get(name)
        if m is not None:
            if str(m.version) != ver:
                log('[packs] {} {} stays mounted (installed: {}; restart the server to load it)'.format(name, m.version, ver))
            continue
        try:
            client.mount_content_pack(d)
        except RuntimeError as e:
            # an older build unmounted earlier still holds the name ('... collides with the plugin at <dir>/<Name>.uplugin'):
            # mount that build again, the only one this server accepts until it restarts
            held = str(e).split('collides with the plugin at ')[-1].strip().strip("'")
            if held.endswith('.uplugin') and os.path.isdir(os.path.dirname(held)):
                try:
                    client.mount_content_pack(os.path.dirname(held))
                    log('[packs] {} {} refused; re-mounted the build this server held: {}'.format(name, ver, os.path.dirname(held)))
                    done.append(name)
                    continue
                except RuntimeError as e2:
                    e = e2
            log('[packs] WARNING {} {} not mounted ({})'.format(name, ver, e))
            continue
        log('[packs] mounted {} {} from {}'.format(name, ver, d))
        done.append(name)
    return done
