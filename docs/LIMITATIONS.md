# What can go wrong

- The generator usually assigns distinct colors. A color match outweighs any class probability in the solver. This explains why many questions can be answered without learning categories. The measured aggregate gain concentrates on Q7.
- The detector keeps one component per color and can merge or discard same-color objects. The 63 missed objects and 71 false positives limit the attainable end-to-end score.
- A lower image position often signals proximity. Of 989 matched eligible pairs, 983 followed that trend. The strong y-only baseline and negative transfer argue against deploying this ranker on photographs.
- Shared meshes, templates, backgrounds and rendering settings persist across family splits. Only 15 occlusion questions survived in the held-out set. Geometric verification cannot certify human readability. No human validity rate is available.
- The solver handles a fixed English grammar. It sometimes resolves ties by ordering. No VLM experiment, free-form language evaluation, or independent real-world confirmation was performed.
- Anonymized counts support recalculation of accuracy and paired confidence intervals. They cannot recover individual scenes, adjudicate specific errors or establish data ownership. Contact the project team for any authorized private review.
