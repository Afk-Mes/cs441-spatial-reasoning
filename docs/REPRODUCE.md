# Reproduction levels

Run from the repository root. Use Linux x86-64, Python 3.12.14, Blender 4.3.2 with Cycles CPU, curl, bash and internet access to PyPI, the CPU wheel index, Hugging Face and Poly Haven. The verified host had four CPU cores and 16 GiB RAM. Blender runs its own Python. Native Windows was not tested. The generation coordinator uses POSIX file locks.

## 1. Recalculate historical results

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5
python -m experiments.statistical_analysis
```

Checks all 23 released conditions against both task and family tables. Expect U 1398, B2 1483 and +5.58 pp [4.08, 7.14]. This requires no render or fitted model.

## 2. Run a small RGB experiment

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements.txt
python -m pip check
bash scripts/run.sh pilot
python -m unittest discover -s tests -v
```

The script uses a new public Pilot seed 441026 with 16 training, four validation and four test families. It downloads checksum-pinned glTF inputs and the Small checkpoint, creates two views per family and runs all core methods without curriculum sampling. It prints a bar chart. Inspect `var/pilot/metrics.json`, `var/pilot/reliability.json` and `var/pilot/training/fit.json`. The integration test skips before the first run. Run `python -m experiments.plot` to regenerate the historical counting chart from the CSV.

In the release check, 48 renders produced 780 accepted questions. Training used 171 matched regions, 343 pairs and 44 separate calibration matches. U scored 108/126 and B2 116/126 on this **Pilot only**. The small test has only four families. Machines and Blender builds can vary. Preserve the ignored run folder for checkpoint reuse. Never load a joblib file from an untrusted source.

## 3. Generate a new study at the original scale

```bash
bash scripts/run.sh study
```

The first execution draws a fresh master seed. Resuming in the same directory uses that seed and checks the renderer signature. The configuration requests 192 families, 384 images and the original training, calibration and test split sizes. The study also runs the three sampling policies. The exact number of accepted questions varies. If any fit lacks a vocabulary class, it fails explicitly. Preserve the failure and investigate the training split without borrowing held-out examples. Use a fresh checkout for another independent draw. The disk guard stops rendering at 75% utilization. Outputs stay in `var/study/`. No full new study was launched during release preparation.

## 4. Exact historical replay

The original sample, trained weights, held-out answers and master seed remain outside this repository. Exact replay requires access to the privately preserved run and original execution environment. Fresh regeneration tests the protocol. Historical NYU transfer can be checked arithmetically from the CSV only. Raw NYU data, the separate historical detection pipeline and unrelated experiments are outside the release.
