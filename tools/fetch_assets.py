"""Fetch exact licensed glTF sources and verify provider and local digests."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ASSETS = {'binder_notebook': 'book', 'bleach_bottle': 'bottle'}
USER_AGENT = 'SpatialCourseProject/1.0 (academic evaluation)'


def fetch(url, limit):
    if urlparse(url).hostname not in {'api.polyhaven.com', 'dl.polyhaven.org'}:
        raise ValueError(f'Unexpected host: {url}')
    with urlopen(Request(url, headers={'User-Agent': USER_AGENT}), timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f'Download exceeded limit: {url}')
    return data


def safe_path(filename):
    path = PurePosixPath(filename)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(filename)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--manifest', type=Path, default=Path('assets/manifest.jsonl'))
    parser.add_argument('--lock', action='store_true', help='Record a new source lock')
    args = parser.parse_args()
    locked = {} if args.lock else {
        row['asset_id']: row for row in map(json.loads, args.manifest.read_text().splitlines())
    }
    records = []
    for asset, category in ASSETS.items():
        folder = args.cache / asset
        if args.lock:
            api = json.loads(fetch(f'https://api.polyhaven.com/files/{asset}', 2_000_000))
            entry = api['gltf']['1k']['gltf']
            files = {f'{asset}.gltf': entry, **entry['include']}
        else:
            files = locked[asset]['files']
        result = {}
        for name, source in files.items():
            target = folder / safe_path(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            data = target.read_bytes() if target.exists() else fetch(source['url'], 10_000_000)
            sha = hashlib.sha256(data).hexdigest()
            if hashlib.md5(data).hexdigest() != source['md5'] or (
                not args.lock and sha != source['sha256']
            ):
                raise ValueError(f'Hash mismatch for {target}')
            tmp = target.with_suffix(target.suffix + '.tmp')
            tmp.write_bytes(data)
            tmp.replace(target)
            result[name] = {key: source[key] for key in ('url', 'md5')}
            result[name]['sha256'] = sha
        records.append(dict(
            asset_id=asset, semantic_category=category,
            source_url=f'https://polyhaven.com/a/{asset}', source_license='CC0-1.0',
            attribution_requirements='None under CC0. Source credited to Poly Haven.',
            files=result, import_format='glTF 2.0', canonical_orientation='glTF converted to Z-up by Blender',
            native_scale='Source meter convention. Exact imported bounds recorded by prepare_assets.',
            normalized_scale='Uniform factor: 1 / largest imported bounding-box side.',
        ))
    if args.lock:
        args.manifest.write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in records))


if __name__ == '__main__':
    main()
