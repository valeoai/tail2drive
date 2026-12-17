"""Keep a policy's front camera footage alongside its evaluation output."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import re
import tempfile


FRONT_NAMES = ('rgb_front', 'rgb_0', 'rgb_center', 'CAM_FRONT', 'rgb')
NUMBERED = re.compile(r'rgb_(\d+)$')


def _image(entry):
    image = entry[1] if isinstance(entry, tuple) else entry
    return image if getattr(image, 'ndim', 0) == 3 and image.shape[-1] in (3, 4) else None


def choose_camera(data):
    """The frame to film: never chosen by dict order, which follows sensor arrival and changes every tick.
    Numbered rigs (LEAD's TFv6 and BridgeDrive: rgb_1 left, rgb_2 front, rgb_3 right) are stitched in index
    order, the panorama the policy sees; otherwise a named front camera; otherwise the first RGB sensor by name."""
    import numpy as np

    numbered = sorted((int(NUMBERED.match(key).group(1)), key) for key in data if NUMBERED.match(key))
    images = [_image(data[key]) for _, key in numbered]
    if len(images) > 1 and all(image is not None for image in images) and len({i.shape[0] for i in images}) == 1:
        return np.concatenate([image[:, :, :3] for image in images], axis=1)
    for name in FRONT_NAMES:
        if name in data and _image(data[name]) is not None:
            return _image(data[name])
    for key in sorted(data):
        if _image(data[key]) is not None:
            return _image(data[key])
    return None


def start_film(run_dir, route, seed, policy, agent, config):
    root = Path(run_dir) / 'films'
    root.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='attempt-', dir=root))
    (directory / 'frames').mkdir()
    (directory / 'manifest.json').write_text(json.dumps({
        'route': str(route),
        'route_sha256': hashlib.sha256(Path(route).read_bytes()).hexdigest(),
        'scenario': Path(route).stem,
        'seed': seed,
        'policy': policy,
        'agent': agent,
        'agent_config': config,
        'fps': 10,
    }, indent=2) + '\n')
    return directory


def capture_policy_camera(module):
    destination = os.environ.get('CORNER_POLICY_FILM')
    if not destination:
        return
    import cv2

    frames = Path(destination) / 'frames'
    original = module.SensorInterface.get_data
    index = 0
    last_frame = None

    def get_data(self, frame):
        nonlocal index, last_frame
        data = original(self, frame)
        if frame % 2 or frame == last_frame:
            return data
        camera = choose_camera(data)
        if camera is not None and camera.ndim == 3 and camera.shape[-1] in (3, 4):
            if cv2.imwrite(str(frames / f'{index:08}.jpg'), camera[:, :, :3],
                           [cv2.IMWRITE_JPEG_QUALITY, 90]):
                index += 1
                last_frame = frame
        return data

    module.SensorInterface.get_data = get_data


def finish_film(directory):
    frames = directory / 'frames'
    manifest_path = directory / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['frames'] = sum(1 for _ in frames.glob('*.jpg'))
    status = 'no camera frames'
    if manifest['frames']:
        status = 'stored as original camera frames'
        encoder = os.environ.get('CORNER_FFMPEG') or shutil.which('ffmpeg')
        if encoder:
            pending = directory / 'policy.pending.mp4'
            try:
                with (directory / 'encode.log').open('w') as log:
                    result = subprocess.run(
                        [encoder, '-loglevel', 'error', '-framerate', str(manifest['fps']), '-i',
                         str(frames / '%08d.jpg'), '-c:v', 'libx264', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                         '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(pending)],
                        stdout=log, stderr=subprocess.STDOUT, timeout=600,
                    )
                if result.returncode == 0 and pending.is_file() and pending.stat().st_size > 0:
                    pending.replace(directory / 'policy.mp4')
                    shutil.rmtree(frames)
                    status = 'stored as MP4'
            except (OSError, subprocess.TimeoutExpired) as exc:
                (directory / 'encode-error.txt').write_text(str(exc) + '\n')
            finally:
                pending.unlink(missing_ok=True)
    manifest['status'] = status
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    return status
