# Historical findings

[Method totals](../results/main_results.csv) · [Task totals](../results/question_type_results.csv) · [Paired rows](../results/family_counts.csv) · [Transfer](../results/depth_transfer_results.csv)

Across 1,522 accepted questions, B2 corrected 98 errors and damaged 13 previously correct answers relative to U. The net gain was 85 (+5.58 percentage points, 95% paired interval +4.08 to +7.14). B2 had 39 incorrect answers and no missing or invalid answers or abstentions.

| Task group | U | B2 | Difference in correct answers |
|---|---:|---:|---:|
| Q7 category count | 90/187 | 181/187 | +91 |
| All other tasks | 1,308/1,335 | 1,302/1,335 | −6 |

The calibrated distribution scored 1,483 versus 1,484 for hard labels. Local and global-context variants scored 1,482 and 1,479. Adaptive sampling scored 1,482, 1,484 and 1,484 across three seeds. Fixed sampling scored 1,483, 1,483 and 1,484. Random sampling scored 1,482, 1,483 and 1,484. These comparisons provide no stable advantage for soft categories, contextual features or adaptive sampling.

The **rank** condition obtained 1,495 correct. **B5** combined context and ranking and obtained 1,491. A simple y-position control scored 1,492. The gap between these models is small relative to the change in performance under distribution shift.

## Supplementary object diagnostics

Across 96 held-out images, 504 of 567 eligible objects matched 575 detections. Of those 504 matches, 493 had correct categories. Both objects were detected in 989 of 1,266 eligible depth pairs. Frozen depth got 977 right and learned ranking got 989. Requiring correct categories as well gives 929 and 941 out of 1,266. These historical diagnostics use all images, including two without accepted questions. The released CSV audit targets question scores and transfer counts.

## Historical transfer only

Using reference masks on 159 historical NYU Depth V2 validation images, frozen depth scored 30,870/32,938 (93.72%). Synthetic ranking fell to 26,138/32,938 (79.36%). Eligibility required 64 valid sensor pixels, coverage at least 25% and a gap of at least 0.10 m. This check uses different masks and thresholds from the main study. It does not establish independent real-world performance.
