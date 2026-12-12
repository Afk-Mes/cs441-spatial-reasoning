# Evaluation protocol

The primary contrast is B2 minus U on all accepted held-out questions. Both use the same RGB regions, palette, predicted depth and deterministic solver. The category rule changes from uniform mass to a supervised calibrated classifier. The joint difference cannot isolate the contribution of calibration alone. The uncalibrated classifier is a separate control.

Each family contributes a numerator per method and one shared denominator. [Family counts](../results/family_counts.csv) are anonymous rows in the original aggregation order. Draw 48 families with replacement 5,000 times using NumPy default_rng(73) and equal-probability multinomial weights. In each draw divide the weighted sum of paired correct-count differences by the weighted sum of question counts. Take percentiles 2.5 and 97.5. This weights questions equally within each draw. Missing, invalid and abstained predictions contribute zero correct answers. A broken execution stops before a score is reported.

## Conditions

- prior returns the first option, listed order or zero. U retains colors and depth with a uniform category vector.
- B1 and B2 consume the same classifier as hard labels and full calibrated probabilities. uncal sets T to one. B3 adds local context. B4 adds local and global context.
- rank substitutes the learned rank score into B2. B5 substitutes it into B4. Both train only from development labels.
- vertical, size, flat and shuffle replace depth with negative center y, negative log area, zero or a fixed within-image permutation. B7 keeps three unrenormalized candidates and rounds to three decimals. B2 uses six decimals.
- For each seed 73, 149 and 281, random, fixed and adaptive policies share a 1,297-instance warmup draw. Each adds another 1,297 draws before refitting. Fixed balances tiers. Adaptive mixes 25% uniform sampling with tier weights proportional to warmup training error plus 0.05. Solver iteration counts can vary.

All contrasts except B2 versus U are exploratory. Task breakdowns are post hoc. Repeated seeds use the same scene pool. No multiple-comparison claims are made. The model and conditions were frozen before grading. A first attempt stopped before grading because a curriculum classifier received context features. The correction restored its 384-dimensional input with unchanged weights and conditions.
