# The MET — Egyptian Artifact Authenticity

Research prototype for **visual anomaly inspection of Egyptian archaeological objects**, using a reference collection derived from The Metropolitan Museum of Art Open Access collection.

> **Scientific scope:** this is a visual anomaly-detection system, not a scientifically validated authenticity/forgery classifier. Anomaly scores are not probabilities of forgery. Archaeological conclusions require independent typological, chronological, material, inscriptional, conservation, provenance, and expert examination.

---

## 1. Project purpose

The project creates an end-to-end research pipeline to compare a newly submitted artifact photograph against a reference set of Egyptian objects. It covers the collection census, date/geography audit, image URL acquisition, downloading, quality control, foreground segmentation, feature extraction, leakage-safe data splitting, anomaly detection, heatmap visualization, and new-artifact reporting.

The repository is independent of The Met and does not imply Museum endorsement.

## 2. Repository structure

```text
.
├── README.md
├── requirements.txt
├── config/project.yaml
├── docs/
│   ├── PROJECT_PIPELINE.md
│   ├── DATA_AND_RESULTS.md
│   └── REPRODUCIBILITY.md
├── models/
│   ├── README.md
│   └── download_pretrained_weights.py
├── pipeline/
│   ├── 00_data_acquisition/
│   │   ├── 01_met_egyptian_census.py
│   │   ├── 02_temporal_reproduction_audit.py
│   │   ├── 03_met_image_inventory.py
│   │   ├── 04_extract_object_metadata.py
│   │   ├── 05_extract_image_urls.py
│   │   ├── 06_download_public_domain_images.py
│   │   └── 07_image_quality_control.py
│   ├── 01_segmentation/
│   │   ├── experiments/pilot_20_images.py
│   │   ├── segment_objects_001_500.py
│   │   └── segment_objects_501_600.py
│   ├── 02_dataset/
│   │   ├── validate_masks_and_object_ids.py
│   │   └── build_master_dataset_v2.py
│   ├── 03_features/extract_dinov2_features.py
│   ├── 04_validation/leakage_safe_split_v2.py
│   ├── 05_anomaly_detection/
│   │   ├── patchcore.py
│   │   └── visualize_patchcore_results.py
│   └── 06_inference/inspect_new_artifact.py
├── deploy/
│   ├── README.md
│   ├── upload_space_from_kaggle.py
│   └── huggingface_space/
│       ├── README.md
│       ├── app.py
│       ├── inference_worker.py
│       └── requirements.txt
└── source/
    ├── recovered_kaggle_project.ipynb
    ├── recovered_kaggle_project.py
    └── README.md
```

The preferred research source is the stage-specific code under `pipeline/`. The Gradio deployment package is under `deploy/huggingface_space/`; `deploy/upload_space_from_kaggle.py` creates a separate Hugging Face Space and uploads only those four files. The monolithic files in `source/` are historical exports retained for traceability; they are not the main application entry point.

## 3. Source provenance: recovered vs. reconstructed

### Recovered pipeline stages

The currently available Kaggle execution history contained accepted code for segmentation, corrected mask validation, Master Dataset Reconstruction V2, DINOv2 feature extraction, leakage-safe splitting, PatchCore-style anomaly detection, anomaly visualization, and new-artifact inspection. These stages were organized into their own source files.

### Reconstructed acquisition stages

The original source cells for the earliest census, temporal audit, API image inventory, object metadata retrieval, URL extraction, image downloading, and initial QC were not present in the recovered 20-cell execution history. The seven files in `pipeline/00_data_acquisition/` are maintainable reconstructions based on the observed run outputs, data schemas, and The Met's current API documentation. They are **not represented as byte-for-byte copies of the missing original cells**. Re-run them separately and compare audit outputs before replacing historical data.

## 4. Dataset census and recorded project results

The figures below are run outputs shared during development. They come from different stages and are not interchangeable totals.

| Stage | Reported result |
|---|---:|
| Egyptian Art CSV records | 28,159 |
| API/CSV matching IDs | 28,159 |
| Pre-343 BCE records | 25,055 |
| Egypt/Sudan/Nubia confirmed in pre-343 BCE subset | 25,025 |
| Geography not recorded in that subset | 9 |
| Other geography requiring review in that subset | 21 |
| Alternative cutoff, pre-332 BCE | 25,310 |
| Temporal candidates with no automatic flag | 24,514 |
| Explicit facsimiles separated | 401 |
| Other reproduction-term records for review | 138 |
| Modern-dated record for review | 1 |
| Ancient replication retained separately | 1 |
| Unique image URL links extracted | 24,439 |
| Unique full-resolution image URLs | 17,643 |
| Downloaded and verified image files | 10,615 |
| QC-valid image files | 10,615 |
| QC training-ready images | 10,503 |
| QC review images | 112 |
| Unique segmented image records | 2,017 |
| Segmentation-ready images | 1,997 |
| Segmentation review images | 20 |
| DINOv2 feature records | 1,997 |
| Train / validation / test images | 1,460 / 284 / 253 |
| PatchCore reference vectors | 46,720 |
| Validation-derived anomaly threshold | ≈ 0.468002 |
| Test images above threshold | 16 / 253 |

### Important data reconciliation notes

- An early broad API query reported 14,523 image-bearing objects, but the legacy retrieval was capped at 10,000 and was incomplete.
- A historical pre-343 query reported 12,490 objects; date partitions returned 10,950 IDs in one run and the merged root/partition inventory returned 12,319 unique IDs. The 171-ID root mismatch was not considered complete coverage.
- The object metadata checkpoint contained 12,715 processed records. The final URL report listed 6,922 objects with full-resolution public-domain images and 4,793 processed objects without such images; a separate 1,000 not-found count was reported. Preserve the source audit files when reconciling terminal statuses.
- URL links, unique URLs, original/full-resolution URLs, preview URLs, objects, and downloaded files are different counting units.
- The 1,733 near-duplicate QC pairs were flagged for review and not automatically excluded.
- The 2,021 segmentation manifest entries contained four duplicate filename groups; after reconciliation there were 2,017 unique image records.
- Master Dataset Reconstruction V2 reported 2,092 image-object relationships and 617 unique linked object IDs. The later graph audit reported 630 linked IDs across the graph representation; these are stage-specific counts from different relationship sets.

More detail: [docs/DATA_AND_RESULTS.md](docs/DATA_AND_RESULTS.md).

## 5. Model architecture

### BiRefNet-HR foreground segmentation

- Model: [ZhengPeng7/BiRefNet_HR](https://huggingface.co/ZhengPeng7/BiRefNet_HR)
- Project inference size: 1024.
- FP16 inference on an NVIDIA Tesla T4 in the recorded Kaggle runs.
- Soft masks and foreground cutouts are retained.
- Original downloaded images are not modified.

### DINOv2 ViT-B/14 feature extraction

- Model: [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2)
- Model identifier: `dinov2_vitb14`.
- Input: 518 × 518.
- Global CLS vector: 768 dimensions.
- Spatial representation: 16 × 16 × 768 (256 spatial cells).
- Feature storage: FP16.
- Foreground mask and crop applied.
- The pretrained DINOv2 backbone was frozen; no fine-tuning was reported.

### PatchCore-style anomaly detection

The project builds a memory bank from the training split only. It samples 32 spatial patches per training image, yielding 46,720 reference vectors of 768 dimensions. Each query patch is compared with the reference memory using cosine nearest-neighbour distance.

The image-level score is the mean distance of the highest-scoring 5% of the 256 spatial cells (13 cells). The 95th percentile of validation image scores supplied the reported threshold of approximately 0.468002.

This is the project's **PatchCore-style cosine nearest-neighbour implementation**, not a claim that every component of the original PatchCore paper, including its coreset procedure, is implemented identically.

## 6. Leakage-safe validation

Images and object IDs are connected through a graph built from the master image-object relationship table. Connected components are assigned to a single split. This prevents different photos or linked views of the same object from appearing in separate training, validation, and test sets.

Reported final split:
- Train: 1,460 (73.11%).
- Validation: 284 (14.22%).
- Test: 253 (12.67%).
- Connected components: 563; largest component: 42 images.
- Component overlap: zero.
- Object-ID overlap between splits: zero.

The percentages are not forced to exactly 70/15/15 because component separation takes priority over exact proportions.

## 7. New artifact inspection

The single-image pipeline executes:

1. BiRefNet-HR foreground segmentation.
2. DINOv2 global and spatial feature extraction.
3. PatchCore reference-memory comparison.
4. 16 × 16 anomaly-map generation and overlay projection.
5. JSON, CSV, TXT, mask, cutout, heatmap, and inspection-panel export.

Two reported new-image examples returned scores of 0.322895 (validation percentile 42.61) and 0.244796 (percentile 10.21), both below the recorded threshold. These are examples of pipeline execution, not evidence that the artifacts are authentic.

## 8. Installation and execution

Install Python dependencies:

```bash
python -m pip install -r requirements.txt
```

The original modelling scripts retain Kaggle-oriented absolute paths. Adapt paths or use the acquisition scripts' command-line arguments when running elsewhere.

Recommended execution order:

1. Census: `01_met_egyptian_census.py`.
2. Temporal/reproduction audit: `02_temporal_reproduction_audit.py`.
3. Image inventory: `03_met_image_inventory.py`.
4. Object metadata checkpoint retrieval: `04_extract_object_metadata.py`.
5. URL extraction from JSONL: `05_extract_image_urls.py`.
6. Batched full-resolution image downloads: `06_download_public_domain_images.py`.
7. Image QC: `07_image_quality_control.py`.
8. BiRefNet-HR segmentation.
9. Corrected mask validation and Master Dataset Reconstruction V2.
10. DINOv2 feature extraction.
11. Leakage-safe split.
12. PatchCore anomaly detection and visual review.
13. New-artifact inspection.

Detailed commands and verification steps are in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and [pipeline/README.md](pipeline/README.md).

### API pagination and access safety

The Met retired the old `/public/collection/v1/search` endpoint on 2026-10-01. Current acquisition code uses `/public/collection/v1.1/search`. Its maximum page size is 500 and the sum of offset and limit may not exceed 10,000 for a single query. Large queries are therefore recursively partitioned by date, deduplicated, and checked against root totals. A reconciliation mismatch remains an explicit warning and must not be called complete.

Metadata retrieval is sequential and checkpointed. It stops immediately on HTTP 403; it never attempts to bypass access restrictions. The public API does not require an API key for standard object access. Do not put personal tokens into acquisition scripts.

## 9. Open Access, image rights, and attribution

The Met's Open Access CSV is released under CC0 as described by the Museum. The CSV does not contain image binaries. Image availability and public-domain status must be checked object by object. Preserve the `isPublicDomain`, object ID, accession number, source URL, and rights metadata when moving image files.

Official sources:
- [The Met Collection API](https://metmuseum.github.io/)
- [The Met Open Access repository](https://github.com/metmuseum/openaccess)
- [The Met Open Access guidance](https://github.com/metmuseum/openaccess/blob/master/README.md)

The project is not affiliated with or endorsed by The Met.

## 10. Full project backup

The 14.89 GB Kaggle project directory was uploaded as ten sequential TAR assets in this [GitHub Release](https://github.com/islamali664011/MET-Egyptian-Art-Authenticity/releases/tag/complete-backup-20261213-183142).

The Release archives are a full backup, not individual files visible in the Code tab. Download all ten parts in numerical order, concatenate, and extract them to restore the original Kaggle project directory. Commands are documented in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).


## 11. Hugging Face application deployment

### Free ZeroGPU deployment

The deployment package is configured for Hugging Face ZeroGPU (hardware identifier `zero-a10g`), not a paid T4. The inference callback uses `@spaces.GPU`, so the shared GPU is allocated only while a new artifact is inspected. The package uses Python 3.12.12 and PyTorch 2.8.0+, as required by the current ZeroGPU compatibility guide.

Eligible free personal accounts can host up to two ZeroGPU Spaces and receive 5 minutes of GPU quota per day. See [the ZeroGPU deployment guide](deploy/README.md) and [the current readiness audit](docs/HUGGINGFACE_DEPLOYMENT_READINESS.md).

Run `deploy/upload_space_from_kaggle.py` in Kaggle with a Hugging Face write token entered only in the `HF_TOKEN` variable. The uploader explicitly creates/configures the Space on `zero-a10g` and does not fall back to CPU Basic or paid hardware.


A separate Gradio Space package is prepared under [deploy/huggingface_space](deploy/huggingface_space/). It runs the existing inference worker, downloads and SHA-256 verifies the four PatchCore reference assets from the dedicated GitHub Release, and fetches the official pretrained DINOv2 and BiRefNet-HR weights at runtime. It does not upload the museum image collection or the full project archive.

To create and upload the Space from Kaggle, follow [deploy/README.md](deploy/README.md) and run [deploy/upload_space_from_kaggle.py](deploy/upload_space_from_kaggle.py) after adding a Hugging Face write token to the HF_TOKEN variable in the Kaggle cell only.

**Hardware and billing:** the inference code requires CUDA. Select NVIDIA T4 Small or better in Space Settings → Hardware. Hugging Face currently lists T4 Small at $0.40/hour. The suggested_hardware metadata does not automatically assign paid hardware. Pause or downgrade the Space when it is not being used. Regular Gradio compute Spaces require PRO for personal accounts on CPU Basic; eligible free personal accounts have a separate ZeroGPU allowance, but this T4 deployment package is not ZeroGPU-enabled.

The source files are prepared and syntax-checked. The Space itself is not yet created in the user's Hugging Face account; that final upload requires the user's Hugging Face write token in Kaggle.

## 12. Limitations

- The reference data is not a labeled corpus of authentic and forged objects.
- High anomaly score means visual deviation from the training memory, not forgery.
- Low anomaly score does not prove authenticity.
- Lighting, angle, camera, scale, restoration, damage, material, age, photographic background, and collection imbalance can affect anomaly scores.
- Inscriptions, material composition, patina chemistry, tool marks, provenance, and historical chronology are not independently authenticated by this model.
- Threshold calibration uses validation anomaly scores, not ground-truth forgery labels.
- The project remains a research prototype pending independent archaeological evaluation, documented known-forgery validation, automated tests, and application hardening.
