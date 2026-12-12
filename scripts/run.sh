#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 HF_HOME="$PWD/var/hf"
unset PYTHONPATH
case "${1:-pilot}" in
    pilot) mode=pilot; seed=(--seed 441026) ;;
    study) mode=study; seed=() ;;
    *) echo 'Choose pilot or study' >&2; exit 2 ;;
esac
root="var/$mode"
python tools/fetch_assets.py var/assets_cache
blender -b -t 2 --factory-startup --python-exit-code 1 --python tools/prepare_assets.py -- "$PWD/var/assets_cache"
python -m examiner.generate "$root" --config "configs/$mode.json" "${seed[@]}"
python -m examiner.dataset "$root"
python -m experiments.run "$mode"
