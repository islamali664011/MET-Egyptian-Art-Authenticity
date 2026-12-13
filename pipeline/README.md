# Pipeline Source Code

This directory reorganizes the accepted Kaggle implementation into stage-specific scripts. Original execution logic is preserved; scripts are not silently rewritten into untested abstractions.

## Execution order

| Order | File | Purpose |
|---|---|---|
| 1 | pipeline/01_segmentation/segment_objects_001_500.py | Segment first 500 distinct objects |
| 2 | pipeline/01_segmentation/segment_objects_501_600.py | Continue with objects 501–600 |
| 3 | pipeline/02_dataset/validate_masks_and_object_ids.py | Validate masks, images, dimensions and IDs |
| 4 | pipeline/02_dataset/build_master_dataset_v2.py | Build validated master image/object datasets |
| 5 | pipeline/03_features/extract_dinov2_features.py | Extract global and spatial DINOv2 features |
| 6 | pipeline/04_validation/leakage_safe_split_v2.py | Split by connected image-object components |
| 7 | pipeline/05_anomaly_detection/patchcore.py | Build memory bank and calculate anomaly scores/maps |
| 8 | pipeline/05_anomaly_detection/visualize_patchcore_results.py | Inspect anomaly maps visually |
| 9 | pipeline/06_inference/inspect_new_artifact.py | Inspect one new artifact and create its report |

The 20-image pilot is retained under 01_segmentation/experiments/ for reference.

## Important

- These scripts preserve the approved/reported Kaggle executions and their original path assumptions.
- They are organized by stage, but are not yet a reusable importable application package.
- Do not run all scripts blindly: they are sequential pipeline stages and expect outputs from previous stages.
- DINOv2 is used as a frozen pretrained feature extractor; PatchCore is the anomaly detector.
- Anomaly score is visual deviation, not an authenticity probability.

## Source recovery boundary

The active Kaggle history recovered 20 cells. Several were duplicates, failed earlier iterations, or GitHub backup utilities and were excluded from the active pipeline. The initial collection census, temporal classification, API image inventory, metadata pagination/downloader, and image-QC cells were not present in that recovered 20-cell history. Their outputs/manifests are in the backup Release, but their original source code must be recovered from the original notebook/version history before being added here. No replacement code has been invented.