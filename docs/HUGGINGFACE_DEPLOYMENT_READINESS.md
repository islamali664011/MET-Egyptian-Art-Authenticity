# Hugging Face deployment readiness audit

Audit date: 2026-12-13

## Current status

**The Gradio Space source package is now prepared in GitHub and passed Python syntax validation. The Space has not yet been created or uploaded to the user's Hugging Face account.** That final action requires the user's Hugging Face write token to be entered in Kaggle.

## Prepared deployment package

Location: `deploy/huggingface_space/`

- `README.md` — Hugging Face Space metadata, runtime and scientific limitations.
- `app.py` — Gradio upload interface, PatchCore asset download/verification, worker invocation, image outputs and downloadable report bundle.
- `inference_worker.py` — copy of the Kaggle-tested single-artifact inspection pipeline, using environment variables for the input image, PatchCore asset directory and output folder.
- `requirements.txt` — CUDA PyTorch 2.5.1 / torchvision 0.20.1, Gradio, Transformers and BiRefNet dependencies.

The Kaggle upload helper is `deploy/upload_space_from_kaggle.py`. It clones this public GitHub repository, creates a Gradio Space, uploads only the four Space source files and verifies their remote presence. The Hugging Face token is a placeholder in the committed helper; the user must paste the real token into the Kaggle cell only.

## Project-specific inference assets

The public GitHub Release `patchcore-inference-assets-20261213-193229` contains and previously verified:

1. `141_PATCHCORE_MEMORY_BANK_FP16.npy` — 46,720 × 768 FP16 PatchCore reference vectors (~68.44 MB).
2. `146_PATCHCORE_SUMMARY.json` — validation threshold and memory summary.
3. `143_PATCHCORE_ANOMALY_SCORES.csv` — validation-score distribution.
4. `144_PATCHCORE_ANOMALY_MAPS_16X16_FP16.npy` — reference maps for heatmap colour calibration.
5. `INFERENCE_ASSET_MANIFEST.json` — file URLs, sizes and SHA-256 hashes.

At Space startup, `app.py` downloads these four files plus the manifest from the public Release and verifies file size and SHA-256. It checks the memory-bank shape/dtype and validation-score columns before enabling inference.

The unused DINOv2 global feature matrix is no longer required by the inference worker and is not transferred.

## Official pretrained model weights

The app does not include the source model checkpoints in its Space repository. The existing inference worker loads:

- DINOv2 ViT-B/14 through `torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")`.
- BiRefNet-HR through `AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet_HR", trust_remote_code=True)`.

Their official public repositories provide the pretrained weights at first inference, and the runtime cache is reused during the active Space container lifetime.

Sources:
- https://github.com/facebookresearch/dinov2
- https://huggingface.co/ZhengPeng7/BiRefNet_HR

## Inference execution

The Gradio callback:
1. Receives an uploaded image.
2. Checks that CUDA is available.
3. Sets `MET_INPUT_IMAGE`, `MET_PATCHCORE_DIR`, and `MET_OUTPUT_DIR`.
4. Runs `inference_worker.py` with the same Kaggle inference logic.
5. Displays the foreground mask, cutout, heatmap, overlay and final inspection panel.
6. Returns the JSON report and a ZIP bundle with the inspection outputs.

The worker still intentionally requires CUDA, as did the Kaggle inference run. A CPU Space will display the app but cannot process artifact images.

## Hardware and pricing

The deployment README requests `suggested_hardware: t4-small`; this is only a suggestion and does not assign hardware automatically.

The user must select **NVIDIA T4 Small** in Space Settings → Hardware after uploading the code. The current published rate is $0.40/hour, with 4 vCPU, 15 GB host RAM and 16 GB GPU memory. A payment method/prepaid credits or community grant is required for dedicated GPU hardware.

Important account-plan constraint: current Hugging Face docs state that ordinary Gradio/Docker compute Spaces require PRO for personal accounts on CPU Basic; eligible free personal accounts in good standing can host up to two ZeroGPU Spaces. This package is designed for a dedicated T4 and is not ZeroGPU-enabled. Check current plan eligibility before running the Kaggle create/upload cell.

An upgraded GPU Space may continue running when idle. Pause it when not using it, or configure a short sleep policy, to avoid unnecessary billing.

## Remaining user-side actions

1. Create a Hugging Face access token with write permission for repositories/Spaces.
2. Paste it only into `HF_TOKEN` in the Kaggle cell or helper script. Do not commit it or share the notebook with the token exposed.
3. Run `deploy/upload_space_from_kaggle.py` from Kaggle with Internet enabled.
4. Open the printed Space URL and wait for the Gradio build.
5. In Space Settings → Hardware, select NVIDIA T4 Small (paid) or obtain a suitable grant.
6. Wait for the Space restart, then upload a previously tested Kaggle artifact and compare score, threshold, validation percentile, mask and heatmap.
7. Download the generated ZIP and check the JSON/CSV/TXT reports.

## Validation boundary

GitHub Actions compiles the Python source files for syntax. This is not an end-to-end model test. The Space has not yet been deployed, and inference has not been tested on Hugging Face hardware. The first live upload and artifact test remain necessary.

## Scientific limitation

The application reports visual deviation relative to the PatchCore reference memory. It does not establish authenticity or forgery and does not output an authenticity probability.
