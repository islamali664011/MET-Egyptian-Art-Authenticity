# Hugging Face deployment readiness audit

Audit date: 2026-12-13

## Decision

**The GitHub research repository is organized and its Python files pass a syntax-compilation check, but it is not yet a deployable Hugging Face Space.** Do not upload the entire repository or the 14.89 GB backup archive as the Space application.

## What is present in GitHub

- Stage-organized acquisition, segmentation, dataset, feature, leakage-safe split, PatchCore, and single-image inference scripts.
- Root requirements and project configuration.
- Model provenance documentation and a script that can re-download public pretrained weights.
- A 14.89 GB full-project backup in the GitHub Release, split into ten sequential TAR assets.
- A GitHub Actions syntax check. The current `main` head `8fe3ea8ebd45246ed2ba9ffd6d2d1aad912a41e4` passed `python -m compileall -q pipeline models`.

The compile workflow checks Python syntax only. It does not run inference, check the availability of model weights, load the PatchCore memory bank, or test a web interface.

## Model-weight status

**The actual pretrained weight files are not committed in the GitHub repository's `models/` directory.** That directory contains `README.md` and `download_pretrained_weights.py`. The latter is a downloader, not a copy of the model weights.

The project used:
- DINOv2 ViT-B/14 checkpoint (the Kaggle run log showed a 330 MB download).
- BiRefNet-HR checkpoint from `ZhengPeng7/BiRefNet_HR`.

The Kaggle backup was made from `MET_EGYPTIAN_CENSUS_BULK`. Torch Hub and Hugging Face model caches normally live outside that folder. Therefore do not assume those caches are contained in the ten Release TAR parts. The official public model repositories can be used to download the weights at Space startup, or the checkpoint downloader can be used to create a separate, versioned model bundle.

## Inference assets needed at runtime

The current Kaggle inference script expects the following files under the original project root:

- `140_PATCHCORE_ANOMALY_DETECTION/141_PATCHCORE_MEMORY_BANK_FP16.npy` — reference memory bank (reported about 68.44 MB).
- `140_PATCHCORE_ANOMALY_DETECTION/146_PATCHCORE_SUMMARY.json` — reference memory count and validation-derived threshold.
- `140_PATCHCORE_ANOMALY_DETECTION/143_PATCHCORE_ANOMALY_SCORES.csv` — validation score distribution used for percentile reporting.
- `140_PATCHCORE_ANOMALY_DETECTION/144_PATCHCORE_ANOMALY_MAPS_16X16_FP16.npy` — used to set heatmap colour scaling.
- `120_DINOV2_FEATURE_EXTRACTION/120_DINOV2_GLOBAL_FEATURES_FP16.npy` — currently required by the script's file-existence check, although the new-image anomaly score does not use its contents.

These files are in the project backup area, not as normal, individually addressable files in the GitHub Code tree. For Hugging Face deployment, place only the required compact inference assets in a dedicated Hugging Face Dataset or Model repository, rather than downloading and extracting the complete image archive inside the Space.

## Why the current inference script is not directly deployable

File: `pipeline/06_inference/inspect_new_artifact.py`

1. It contains Kaggle-only absolute paths under `/kaggle/working` and a fixed test input path under `/kaggle/input`.
2. It creates outputs under the Kaggle project directory.
3. It executes at module import; inference is not exposed as a reusable callable function for a web interface.
4. It deliberately raises an error when CUDA is unavailable.
5. It uses CUDA autocast unconditionally.
6. It expects the memory bank, summary, validation-score file, reference anomaly maps, and an unused global-feature file at fixed locations.
7. The current GitHub repository does not contain a root-level `app.py` or Hugging Face Space README YAML metadata.

Therefore the inference logic must be refactored into a reusable engine with configurable asset paths and a function such as `inspect_artifact(image)`. A separate `app.py` should provide the Gradio interface.

## Required Hugging Face Space structure

The deployment repository should be a small, separate Space repository containing:

- `README.md` with the Space YAML front matter (`sdk: gradio`, `app_file: app.py`, title/metadata).
- `app.py` — upload UI, model initialisation, callback, output display and report download.
- `inference.py` — reusable segmentation, feature extraction, PatchCore scoring and report generation functions.
- `requirements.txt` — compatible pinned dependencies, including the app UI and model/runtime requirements.
- Small configuration file for asset-repository ID, model IDs, image resolution and threshold source.

Keep the research pipeline and training scripts in this GitHub repository. The Space only needs the inference engine, UI, model access, and reference assets.

## Hardware note

The current inference script requires a GPU. It cannot run on a CPU-only Space without modification. The official Hugging Face Spaces GPU documentation currently lists T4 small with 16 GB GPU memory; its published rate is $0.40 per hour. The Kaggle test used a Tesla T4 with 14.56 GB reported GPU memory. Check current billing and hardware availability before enabling a paid GPU.

## Remaining work before deployment

1. Re-download or export the DINOv2 and BiRefNet-HR weight files and record SHA-256 hashes.
2. Extract only the required PatchCore memory, summary, validation scores, and reference anomaly maps from the project backup and upload them to a dedicated Hugging Face Dataset/Model repository.
3. Refactor the inference script to be import-safe and path-configurable.
4. Add a Gradio `app.py` and Space README metadata.
5. Pin and verify compatible dependencies/hardware.
6. Run an end-to-end test on the Space with a new image, compare the score with the Kaggle result, and verify report/heatmap outputs.

## Scientific limitation

Even after deployment, the application reports visual anomaly relative to the reference collection. It does not establish authenticity or forgery and does not output an authenticity probability.
