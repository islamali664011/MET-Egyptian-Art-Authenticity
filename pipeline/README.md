# Pipeline source code and execution order

The code is separated by project stage. Files under 00_data_acquisition are reconstructed, maintainable acquisition/QC utilities based on the observed project outputs and current Met API documentation. Later stages were recovered from the approved Kaggle execution cells and organized into stage-specific files.

## Stage 00 — acquisition and dataset QC

1. `01_met_egyptian_census.py` — fetch official MetObjects.csv, discover Egyptian Art department ID, filter the department, reconcile API/CSV IDs, calculate date and geography subsets.
2. `02_temporal_reproduction_audit.py` — flag explicit facsimiles, modern date references, reproduction terms, and ancient replication descriptions. It never deletes records.
3. `03_met_image_inventory.py` — current Met API v1.1 image inventory with offset/limit and recursive date partitioning for queries over 10,000. Root/partition mismatches remain visible as audit flags.
4. `04_extract_object_metadata.py` — sequential object-record retrieval with JSONL checkpoint recovery, batch sizing, and immediate stop on HTTP 403.
5. `05_extract_image_urls.py` — derive original and preview URLs from existing JSONL metadata. No API requests.
6. `06_download_public_domain_images.py` — resumable batched downloader for unique `/original/` public-domain URLs.
7. `07_image_quality_control.py` — image readability, dimensions, SHA-256 exact duplicates, and 64-bit dHash near-duplicate candidate audit. No source images are deleted.

## Stage 01 — foreground segmentation

- `segment_objects_001_500.py` — first 500 distinct objects.
- `segment_objects_501_600.py` — next 100 distinct objects, preserving previous results.
- `experiments/pilot_20_images.py` — initial visual pilot.

## Stages 02–06 — modelling

- `02_dataset/validate_masks_and_object_ids.py` — corrected mask and object relationship validation.
- `02_dataset/build_master_dataset_v2.py` — duplicate reconciliation and master image/object/link tables.
- `03_features/extract_dinov2_features.py` — frozen DINOv2 ViT-B/14 global and 16×16 spatial feature extraction.
- `04_validation/leakage_safe_split_v2.py` — connected-component split by object associations.
- `05_anomaly_detection/patchcore.py` — training-only memory bank, validation threshold, test scores, and anomaly maps.
- `05_anomaly_detection/visualize_patchcore_results.py` — visual panels for test anomalies and controls.
- `06_inference/inspect_new_artifact.py` — end-to-end single-image inspection and report.

## Execution and prerequisites

See the root `README.md` and `docs/REPRODUCIBILITY.md` for commands, expected inputs, counts, and validation requirements. These scripts are sequential stages; they are not designed to all run at import time. Most paths in the modelling scripts retain their Kaggle layout and must be adapted for a different environment.

## Scientific wording

The detector measures visual deviation from the training reference memory. It is not a forgery classifier and does not provide authenticity probabilities.