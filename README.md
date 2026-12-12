# Depth-Aware Spatial Relation Modeling for Vision-Language Understanding

UIUC CS441 Applied Machine Learning · Fall 2026 · Final project

An image search system might need to answer “Which object is closer?” or “How many cups are on the left?” We study which information an RGB image representation should retain for a **deterministic English question solver**. The learned targets are object categories and relative depth order. No vision-language model was trained or evaluated.

## Start here

Recalculate the historical scores and paired confidence interval with Python 3.12 and NumPy. No GPU, images, private repository or model download is needed for this check.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.5
python -m experiments.statistical_analysis
```

For a real RGB Pilot, use Linux with Blender 4.3.2 on PATH and curl. Continue in the activated environment.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements.txt
bash scripts/run.sh pilot
python -m unittest discover -s tests -v
```

The Pilot downloads pinned resources from their providers, renders 48 images, extracts features, fits and calibrates classifiers, learns a pairwise ranker, and prints exact scores and a bar chart. The new output lives under `var/pilot/`. [Reproduction modes](docs/REPRODUCE.md) include independent full-scale regeneration.

## What the experiment measured

We generated 192 three-dimensional scene families in Blender. Each family has two related views and belongs to exactly one partition. The split is 120 training, 24 calibration and 48 held-out families. Independent geometric checks retained 6,208 questions overall and 1,522 for testing.

The image encoder detects colored regions and pools 384-dimensional frozen Depth Anything V2 Small features. Standardized logistic regression predicts 12 categories. Temperature scaling adjusts probabilities. A separate logistic model predicts depth order from pairwise feature differences. We compared hard labels, calibrated probabilities, contextual features, depth and compact representations.

| Historical condition | Exact answers | Accuracy |
|---|---:|---:|
| Question prior | 677/1,522 | 44.48% |
| Uniform category prior (U) | 1,398/1,522 | 91.85% |
| Supervised hard labels | 1,484/1,522 | 97.50% |
| Calibrated distribution (B2) | 1,483/1,522 | 97.44% |
| Local context | 1,482/1,522 | 97.37% |
| Local and global context | 1,479/1,522 | 97.17% |
| B2 with learned depth ranking | 1,495/1,522 | 98.23% |
| Top-three compression | 1,485/1,522 | 97.57% |

**Primary result.** B2 gained 5.58 percentage points over U (paired family bootstrap 95% interval +4.08 to +7.14). The same detector, colors, frozen depth and solver were used in both arms. Category counts gained 91 correct answers. Other tasks lost six overall.

![Count questions improve while other tasks decline slightly](results/counting.png)

**Distribution shift.** On historical NYU Depth V2 validation images, learned ranking reduced pair accuracy from 93.72% to 79.36%. This supplementary check used reference masks. Synthetic colors, shared layouts and camera cues limit generalization.

## Review guide

- [Data card](docs/DATA_CARD.md) · [Method](docs/METHOD.md) · [Protocol](docs/EXPERIMENT_PROTOCOL.md)
- [Results](docs/RESULTS.md) · [Limitations](docs/LIMITATIONS.md) · [Family counts](results/family_counts.csv)
- [File index](docs/FILES.md) · [Third-party sources](docs/THIRD_PARTY_NOTICES.md) · [Course checklist](docs/COMPLIANCE.md)

This snapshot adapts existing project code for image processing, procedural generation, learning and evaluation. AI assistance was used for software development, experiments and release preparation. The [attribution record](docs/THIRD_PARTY_NOTICES.md) distinguishes previous project work, new release code and external dependencies. Personal contributions and reuse permissions require confirmation before submission.
