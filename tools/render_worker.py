"""Run from Blender. Each completed directory is an atomic scene checkpoint."""
import argparse
import json
import pathlib
import shutil
import sys
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from examiner.mesh import asset_table
from examiner.render import render_view
from examiner.storage import read_rows, sha256, write_json


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('batch', type=pathlib.Path)
parser.add_argument('root', type=pathlib.Path)
parser.add_argument('cache', type=pathlib.Path)
parser.add_argument('--threads', type=int, default=2)
args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
assets = asset_table(args.cache)
for job in read_rows(args.batch):
    recipe, config, signature = (job[key] for key in ('recipe', 'config', 'signature'))
    view = recipe['view_id']
    published = args.root / 'private_truth' / 'views' / view
    progress = published.with_name(f'.{view}.staging')
    if shutil.disk_usage(args.root).used / shutil.disk_usage(args.root).total >= config['max_disk_fraction']:
        print(json.dumps(dict(event='disk_guard', view=view)), flush=True)
        break
    if progress.exists():
        shutil.rmtree(progress)
    progress.mkdir(parents=True)
    try:
        record = render_view(recipe, progress, assets, config, args.threads)
        record['checkpoint'] = dict(
            signature=signature,
            outputs={name: sha256(progress / name) for name in ('rgb.png', 'buffers.npz', 'mesh.npz')},
        )
        write_json(progress / 'view.json', record)
        if published.exists():
            raise FileExistsError(published)
        progress.rename(published)
        print(json.dumps(dict(event='rendered', view=view, seconds=record['render']['seconds'],
                              errors=record['verification']['errors'], diagnostics=record['diagnostics'])), flush=True)
    except Exception as error:
        write_json(args.root / 'failures' / f'{view}.json',
                   dict(view=view, error=repr(error), traceback=traceback.format_exc()))
        shutil.rmtree(progress, ignore_errors=True)
        print(json.dumps(dict(event='render_failure', view=view, reason=repr(error))), flush=True)
