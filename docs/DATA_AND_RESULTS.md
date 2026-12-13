# Data, methods, and recorded results

## Collection census

The source census reported 28,159 records assigned to The Met's Egyptian Art department. The earlier run reconciled 28,159 API IDs with 28,159 unique Egyptian Art CSV object IDs, with no missing IDs in that comparison.

The historical cutoff was 343 BCE, represented as -343 in The Met's machine-readable date fields. The original run reported 25,055 records before that cutoff. A separate geographic analysis of the full Egyptian Art department reported Egypt, Sudan/Nubia/Kush, mixed Egypt/Sudan-Nubia, other recorded geography, and unrecorded geography. Within the pre-343 subset, the reported breakdown was 25,025 confirmed Egypt/Sudan/Nubia records, 9 with geography not recorded, and 21 with other recorded geography.

An alternative cutoff at 332 BCE yielded 25,310 objects in the original run. The difference between the two cutoffs must be preserved as a research design choice, not treated as an error.

## Temporal and reproduction audit

The pre-343 subset was screened for modern creation dates, explicit facsimile language, reproduction-related terms, and ancient replication descriptions. Reported classification:
- 24,514 reference candidates with no automatic flag.
- 401 explicit facsimiles placed in a separate class.
- 138 reproduction-term records requiring manual review.
- 1 modern-dated record requiring review.
- 1 ancient replication record retained as a separate class.

No record was deleted by the audit. The acquisition script supplied in this repository is a reconstructed, rule-based screen. Its output counts may differ from the historical run because terminology rules and CSV/API values can change.

## Image inventory and URL extraction

Historical API attempts reported:
- 14,523 image-bearing Egyptian Art objects in an early broad query.
- The legacy endpoint retrieval returned at most 10,000 IDs and was incomplete.
- A pre-343 broad query reported 12,490 results.
- Historical partitions returned 10,950 IDs in one run, and a root/partition merge returned 12,319 unique IDs against a root total of 12,490. Reconciliation failed by 171, so that inventory was not considered complete.
- The direct object metadata checkpoint later contained 12,715 processed records. A report identified 1,000 records as not found; keep the status audit when using those results.

The URL extraction phase reported 25,264 object-image links, 24,439 unique URLs, 18,343 full-resolution references, and 17,643 unique full-resolution URLs. Preview and original URLs are distinct categories. These figures must not be conflated.

## Download and image QC

The downloader reported 10,615 successfully downloaded and verified image files. The subsequent QC pass reported:
- 10,615 discovered image files.
- 10,615 valid images.
- 10,503 training-ready images.
- 112 images requiring review.
- 0 corrupted/unreadable images.
- 0 exact duplicate files.
- 1,733 potential near-duplicate pairs, flagged only.

Only the downloaded images were processed. The original source images were not altered or deleted.

## Segmentation and master dataset

The segmentation manifests contained 2,021 entries. Four duplicate filename groups were reconciled, leaving 2,017 unique images. Corrected validation reported that all 2,017 original images, masks, and previews were readable and dimension-matched.

Master Dataset Reconstruction V2 reported:
- 2,017 unique image records.
- 1,997 ready images.
- 20 review images.
- 2,092 image-object relationships.
- 617 unique linked object IDs in the reconstructed master object table.
- 0 images without an object mapping.

The subsequent graph audit reported 630 linked object IDs across the graph data. This is a stage-specific graph count, not a replacement for the 617-record master object table.

## DINOv2 feature extraction

The feature extraction stage used pretrained DINOv2 ViT-B/14 without fine-tuning:
- 1,997 input images and 1,997 successful feature records.
- Global CLS features: shape (1997, 768).
- Spatial features: shape (1997, 16, 16, 768).
- FP16 storage, approximately 0.7342 GiB total.
- Foreground mask and crop applied before feature extraction.
- Every feature value passed finite-value validation in the reported run.

## Leakage-safe split

Image-object links were treated as a graph. Connected components were assigned wholly to one split using GroupShuffleSplit. The recorded split was:
- Train: 1,460 images (73.11%).
- Validation: 284 images (14.22%).
- Test: 253 images (12.67%).
- 563 connected components.
- Largest component: 42 images.
- Train/validation, train/test, validation/test component and object-ID overlap: zero.

The splits are intentionally not forced to exactly 70/15/15 because group isolation takes priority over exact percentages.

## PatchCore-style anomaly baseline

The implementation sampled 32 spatial patches per training image, producing 46,720 normalized 768-dimensional reference vectors. Each query's 256 spatial locations were compared against the bank by cosine nearest-neighbour distance. The image score was the mean of the top 5% patch distances (13 patches).

The 95th percentile of validation scores produced a recorded threshold of approximately 0.468002. Reported counts:
- Validation above threshold: 15 / 284.
- Test above threshold: 16 / 253.

This is a PatchCore-style nearest-neighbour baseline. It is not trained with forgery labels and does not generate authenticity probabilities.

## New-artifact inference examples

Two reported example inspections produced:
- Score 0.322895; validation percentile 42.61; below threshold.
- Score 0.244796; validation percentile 10.21; below threshold.

These outcomes mean only that the observed visual distances were below the selected validation cutoff. They do not confirm archaeological authenticity.
