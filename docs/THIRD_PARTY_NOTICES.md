# Sources and third-party notices

**Review status.** Private review candidate only. No project-wide license is granted. No external model weights, third-party library implementations, textures, downloaded meshes, or NYU images are bundled. Acquisition is separate from the source snapshot. Check course rules and contributor permissions before sharing. Published license labels alone do not determine the rights to training data.

## Project attribution

The image pipeline, learning code and solver adapt existing Spatial Token Mining project work. The generator, geometric checks, question programs and grader adapt existing Spatial Examiner project work. The course extraction narrows dependencies, adds a runner, tests and aggregate reproducibility tools, and retains parameter settings. Ownership, individual contributions, reuse of prior work and permission to redistribute require confirmation. No third-party benchmark questions or benchmark implementations were intentionally imported. AI assistance was used in prior development and in release preparation.

## External inputs

| Resource | Use and license review | Release treatment |
|---|---|---|
| [Depth Anything V2 Small HF, pinned card](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/blob/5426e4f0f36572d16453bbda7a8389317b1bef99/README.md) | Apache-2.0 per the exact card. Both relative depth and the 384 features come from this model. | Fetched directly and SHA-256 verified in [weights.py](../joint/weights.py). Keep license, applicable NOTICE and change notices if redistributing. Other sizes require separate review. |
| [Blender](https://www.blender.org/about/license/) | GPL, installed separately for CPU rendering. | No binary included. Review GPL implications for Python scripts using bpy before public distribution. |
| [Binder notebook](https://polyhaven.com/a/binder_notebook) and [bleach bottle](https://polyhaven.com/a/bleach_bottle) | Poly Haven, [CC0](https://polyhaven.com/license). Decimated, normalized and recolored locally. Credit voluntarily retained. | [Source lock](../assets/manifest.jsonl) lists URLs and hashes. Observe [API terms](https://polyhaven.com/our-api) for retrieval. CC0 applies only to these assets. |
| [Python dependencies](../requirements.txt) | Scikit-learn and joblib BSD-3-Clause, SciPy BSD with bundled notices, NumPy BSD and bundled licenses, Pillow 13 MIT-CMU, PyTorch and torchvision BSD family, Transformers, Hub, Tokenizers and Safetensors Apache-2.0 family. | Installed separately. Preserve copyright and license notices and inspect bundled components and transitive dependencies before any redistribution. |
| [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) | Silberman et al., 2012. Historical validation totals only. Redistribution of source data has not been cleared. | No NYU inputs or download code. Obtain authorization for new uses. |
| [Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny), [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny), [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) | Historical or optional checkpoints. Audited cards indicated Apache-2.0. | Excluded. No dependency or performance claim here. Check the exact revision and accompanying notices before considering future use. |

## Research references

- Yang et al., [Depth Anything V2](https://arxiv.org/abs/2406.09414), 2024.
- Oquab et al., [DINOv2](https://arxiv.org/abs/2304.07193), 2023. Background on visual features.
- Johnson et al., [CLEVR](https://cs.stanford.edu/people/jcjohns/clevr/), 2017. Inspiration for functional programs.
- [3DSRBench](https://3dsrbench.github.io/). Inspiration for controlled interventions.
- Guo et al., [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html), 2017. Background on temperature scaling.

These notes document sources and review limits. They do not establish instructor approval or independent legal clearance.
