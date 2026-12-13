# Reproducibility and operational guide

## Runtime

The recorded runs used Kaggle Notebook with an NVIDIA Tesla T4 GPU (14.56 GB reported memory). CSV census, API requests, image downloads, and image QC are CPU/network workloads. BiRefNet-HR segmentation and DINOv2/PatchCore inference use the GPU.

## Environment

Install the repository requirements:

```bash
python -m pip install -r requirements.txt
```

The original scripts contain Kaggle-oriented absolute paths because they were recovered from a Kaggle workflow. Before executing outside Kaggle, update the paths or provide the supported command-line arguments.

## Recommended staged execution

### Acquisition
1. Run `01_met_egyptian_census.py` to download and filter the official Met CSV, discover the Egyptian Art department, and produce census/reconciliation tables.
2. Run `02_temporal_reproduction_audit.py` on the pre-343 BCE output.
3. Run `03_met_image_inventory.py` to create image-bearing IDs. Inspect the partition and root reconciliation reports; do not continue under an assumption of completeness if they differ.
4. Run `04_extract_object_metadata.py` in modest batches. It uses append-only JSONL checkpoint recovery and stops on HTTP 403.
5. Run `05_extract_image_urls.py` against the checkpoint; no API requests are made at this step.
6. Run `06_download_public_domain_images.py` in batches and preserve the success checkpoint.
7. Run `07_image_quality_control.py`; near duplicates are review candidates only.

### Segmentation and master data
Run the BiRefNet-HR segmentation scripts in the documented batch order, then run corrected mask validation and Master Dataset Reconstruction V2. Do not run the master builder until both segmentation manifests are available.

### Features and anomaly baseline
Run DINOv2 feature extraction once. Reuse the resulting arrays when splitting or changing PatchCore thresholds. The leakage-safe split must be created from the master image/object relationship graph. PatchCore uses the training split for the reference bank, validation for threshold calibration, and test only for evaluation.

### New artifact inspection
The inference script requires the saved BiRefNet-HR and DINOv2 weights (or the ability to download the model repositories), the PatchCore memory bank, and validation-derived threshold summary. It saves the input-specific mask, cutout, feature arrays, anomaly map, overlay, and reports into a timestamped output folder.

## Checkpointing and stop conditions

- Keep all JSONL checkpoints and manifests.
- A request that receives HTTP 403 stops metadata extraction. Retry later; do not attempt to bypass restrictions.
- Failed image downloads are not marked as successful; reruns can retry them.
- Keep disk free-space checks conservative. Do not copy a full 10+ GB image directory into a second Kaggle folder.
- Never overwrite or delete the original images, masks, or master manifests during a QC or inference run.
- Preserve a separate run output directory for each new-artifact inspection.

## Verification checklist

Before reporting a dataset or model as complete, verify:
- API root count and deduplicated IDs reconcile.
- All expected input IDs have a terminal status (success, explicitly not found, or documented failure).
- Image URLs are deduplicated and original/full-resolution URLs are distinguished from previews.
- Download manifest and checkpoint agree.
- Images/masks are readable and dimensions match.
- Object IDs and linked object components do not cross data splits.
- Feature arrays have expected shapes and finite values.
- Validation threshold comes from validation only.
- Test metrics are not used to tune the threshold.

## What the current model can and cannot do

It can rank visual deviation relative to the reference training memory. It cannot establish genuineness, detect all forgeries, read inscriptions, date a material scientifically, or distinguish a forgery from restoration, damage, or photographic variation without additional evidence.
