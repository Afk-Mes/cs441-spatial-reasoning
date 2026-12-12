"""Build or resume the private renders for a tagged generation run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from examiner import world
from examiner.storage import read_json, sha256, write_json, write_rows

REPO = Path(__file__).resolve().parents[1]
RENDER_SOURCES = ('examiner/world.py', 'examiner/mesh.py', 'examiner/render.py',
                  'examiner/geometry.py', 'examiner/storage.py', 'tools/render_worker.py')


def checkpoint_ok(folder, signature):
    try:
        cp = read_json(folder / 'view.json')['checkpoint']
        return (cp['signature'] == signature and set(cp['outputs']) == {'rgb.png', 'buffers.npz', 'mesh.npz'}
                and all(sha256(folder / name) == value for name, value in cp['outputs'].items()))
    except (OSError, KeyError, ValueError):
        return False


def setup(args):
    from secrets import randbits

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    config = read_json(args.config)
    version = subprocess.check_output([args.blender, '--version'], text=True).splitlines()[0]
    source_files = {name: sha256(REPO / name) for name in RENDER_SOURCES}
    prepared = {f.parent.name: sha256(f) for f in args.cache.glob('*/prepared.npz')}
    if set(prepared) != set(world.ASSET_IDS.values()):
        raise ValueError('Prepare both locked meshes before rendering')
    revision = world.digest([config, version, source_files, prepared, args.threads])
    run_path = root / 'private_truth' / 'run.json'
    if run_path.exists():
        run = read_json(run_path)
        if (run['revision'] != revision or args.pilot != run['pilot']
            or (args.seed is not None and args.seed != run['seed'])):
            raise ValueError('Resume requires the same renderer, sources, assets, protocol, seed, and thread count')
    else:
        run = dict(revision=revision, seed=args.seed if args.seed is not None else randbits(63),
                   pilot=args.pilot, renderer=version, sources=source_files, prepared=prepared,
                   config=config, threads=args.threads)
        write_json(run_path, run)
    jobs, recipes = [], list(world.families(config, run['seed'], pilot=args.pilot))
    write_rows(root / 'private_truth' / 'families.jsonl', recipes)
    for family in recipes:
        for variant in ('base', 'intervention'):
            recipe = world.view_recipe(family, variant)
            signature = world.digest([revision, recipe])
            folder = root / 'private_truth' / 'views' / recipe['view_id']
            if folder.exists() and not checkpoint_ok(folder, signature):
                quarantine = root / 'failures' / f"{recipe['view_id']}-{os.stat(folder).st_mtime_ns}"
                quarantine.parent.mkdir(exist_ok=True)
                folder.rename(quarantine)
            if not folder.exists():
                jobs.append(dict(recipe=recipe, config=config, signature=signature))
    return root, jobs, len(recipes) * 2


def dispatch(args, root, jobs):
    work = root / 'checkpoints'
    work.mkdir(exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS=str(args.threads))
    # Limit a worker's lifetime so a hang cannot consume an entire dataset budget.
    batches = [jobs[i:i+args.chunk] for i in range(0, len(jobs), args.chunk)]

    def run(item):
        index, batch = item
        batch_id = world.digest([job['recipe']['view_id'] for job in batch])[:18]
        batch_path = work / f'{batch_id}.jsonl'
        write_rows(batch_path, batch)
        log = work / f'{batch_id}.log'
        command = [args.blender, '-b', '-t', str(args.threads), '--factory-startup',
                   '--python-exit-code', '2', '--python', str(REPO / 'tools/render_worker.py'), '--',
                   str(batch_path), str(root), str(args.cache.resolve()), '--threads', str(args.threads)]
        with log.open('a') as stream:
            try:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                        env=env, timeout=args.timeout, check=False)
                status = result.returncode
            except subprocess.TimeoutExpired:
                status = 'timeout'
        print(f'batch {index+1}/{len(batches)}: {len(batch)} requested, status={status}', flush=True)
        return status

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        return list(pool.map(run, enumerate(batches)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--seed', type=int)
    p.add_argument('--blender', default='blender')
    p.add_argument('--config', type=Path, default=REPO / 'configs/study.json')
    p.add_argument('--cache', type=Path, default=REPO / 'var/assets_cache')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--chunk', type=int, default=12)
    p.add_argument('--timeout', type=int, default=180)
    args = p.parse_args()
    if min(args.workers, args.threads, args.chunk, args.timeout) < 1:
        p.error('Workers, threads, chunk and timeout must be positive')
    args.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (args.root / '.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate(args)


def generate(args):
    start = perf_counter()
    root, jobs, total = setup(args)
    if shutil.disk_usage(root).used / shutil.disk_usage(root).total >= .75 and jobs:
        raise RuntimeError('Disk utilization is at least 75%')
    statuses = dispatch(args, root, jobs) if jobs else []
    present = sum((root / 'private_truth' / 'views' / j['recipe']['view_id'] / 'view.json').exists()
                  for j in jobs)
    summary = dict(expected_views=total, resumed_views=total-len(jobs), rendered_views=present,
                   missing_views=len(jobs)-present, wall_seconds=perf_counter()-start, worker_statuses=statuses)
    name = 'resume_summary.json' if not jobs else 'render_summary.json'
    write_json(root / name, summary)
    print(summary)
    if summary['missing_views']:
        sys.exit(2)


if __name__ == '__main__':
    main()
