"""Fetch pinned official robot-object archive outside git; verify SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import requests

DATASET = 'https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset'
REVISION = '135259130158f1cb1799e4ab9b6566c938285fc9'


def fetch(cache, revision=REVISION, height_geometry=False):
    cache.mkdir(parents=True, exist_ok=True)
    tree = requests.get(DATASET.replace('/datasets/', '/api/datasets/') +
                        '/tree/' + revision + '?recursive=true&limit=1000', timeout=60)
    tree.raise_for_status()
    rows = {r['path']: r for r in tree.json()}
    result = dict(dataset=DATASET, revision=revision, files=[])
    files = ['README.md', 'visualize.py', 'models/g1/g1_29dof.urdf', 'robot-object.zip']
    if height_geometry:
        files.extend(['models/largebox/largebox.urdf', 'models/largebox/largebox.obj'])
    for name in files:
        target = cache / name
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = rows[name].get('lfs', {}).get('oid')
        if not target.exists() or target.stat().st_size != rows[name]['size']:
            temp = target.with_suffix(target.suffix + '.partial')
            with requests.get(DATASET + '/resolve/' + revision + '/' + name,
                              stream=True, timeout=120) as response:
                response.raise_for_status()
                with temp.open('wb') as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            temp.rename(target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        if expected and digest != expected:
            raise ValueError('SHA-256 mismatch: ' + name)
        result['files'].append(dict(file=name, sha256=digest, bytes=target.stat().st_size,
                                    url=DATASET + '/resolve/' + revision + '/' + name))
        print(name, digest, flush=True)
    with zipfile.ZipFile(cache / 'robot-object.zip') as archive:
        for info in archive.infolist():
            if not info.filename.endswith('.npz'):
                continue
            target = (cache / info.filename).resolve()
            if cache.resolve() not in target.parents:
                raise ValueError('Unsafe archive path')
            if not target.exists():
                archive.extract(info, cache)
    (cache / 'download_manifest.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--revision', default=REVISION)
    parser.add_argument('--height-geometry', action='store_true',
                        help='Include the source collision mesh for the refined height audit')
    args = parser.parse_args()
    fetch(args.cache, args.revision, args.height_geometry)
