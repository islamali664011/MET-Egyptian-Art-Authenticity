# Hugging Face ZeroGPU deployment readiness audit

Audit date: 2026-12-13

## Current deployment choice

The intended deployment is a **free Gradio ZeroGPU Space**, not CPU Basic and not a paid T4.

The previous Kaggle uploader attempted to create the Space without a hardware argument. Hugging Face therefore requested CPU Basic for a Gradio Space and rejected creation with HTTP 402 because ordinary Gradio compute Spaces on CPU Basic require PRO for personal accounts.

The corrected uploader explicitly requests the legacy ZeroGPU hardware identifier:

`space_hardware="zero-a10g"`

ZeroGPU currently uses shared NVIDIA RTX Pro 6000 Blackwell hardware and dynamically allocates the GPU only for a decorated callback.

## Current Space package

Location: `deploy/huggingface_space/`

- `README.md` — Gradio Space metadata, Python 3.12.12 and ZeroGPU hardware declaration.
- `app.py` — Gradio interface, downloads and verifies the four PatchCore assets, caches official model weights, and invokes the inference worker inside a ZeroGPU-decorated function.
- `inference_worker.py` — the project's Kaggle-tested single-artifact inspection pipeline with environment-configurable input, assets, output, and BiRefNet cache paths.
- `requirements.txt` — ZeroGPU-compatible PyTorch 2.8.0 / torchvision 0.23.0 CUDA 12.8 stack, Gradio 6, Transformers 5, Hub 1.x, and the `spaces` package.

The Kaggle upload helper is `deploy/upload_space_from_kaggle.py`. It does not downgrade `huggingface_hub`; it creates or configures the Space on `zero-a10g`, uploads only the four Space source files, and verifies the files remotely. The Hugging Face write token is entered only in the Kaggle runtime.

## ZeroGPU eligibility and quota

Hugging Face documentation currently states:

- Eligible personal free accounts in good standing (verified email and account older than 30 days) can host up to two ZeroGPU Spaces.
- Gradio is the supported SDK for ZeroGPU.
- Supported Python versions include 3.12.12 and 3.10.13.
- Supported PyTorch versions start at 2.8.0.
- Use `import spaces` and decorate GPU-dependent work with `@spaces.GPU`.
- Free accounts receive 5 minutes of daily GPU quota. PRO users receive 40 minutes and higher queue priority.

The Space requests a 240-second maximum GPU allocation per inspection. First-time model weights are downloaded to the CPU-side cache at Space startup so that model downloads do not consume the ZeroGPU callback time.

Source: https://huggingface.co/docs/hub/main/spaces-zerogpu

## Why the previous attempt failed

### HTTP 402

The old `create_repo` call used `space_sdk="gradio"` but omitted `space_hardware`. That selected CPU Basic. The free Gradio CPU Basic restriction triggered HTTP 402. The corrected code explicitly asks for `zero-a10g`; it does not fall back to CPU Basic.

If the corrected request is still rejected, inspect the returned error and verify account age/email, account good standing, and whether the account has reached the free two-ZeroGPU-Space limit. Do not silently create a paid CPU/GPU Space.

### Kaggle dependency resolver warnings

The old helper installed `huggingface_hub>=0.26,<1.0`, which downgraded the Hub client to 0.36.x and conflicted with the current Kaggle Transformers/Gradio packages. The new uploader no longer installs or downgrades packages. The Space has its own ZeroGPU-compatible requirements file.

## Project-specific inference assets

The public GitHub Release `patchcore-inference-assets-20261213-193229` contains:

1. `141_PATCHCORE_MEMORY_BANK_FP16.npy` — 46,720 × 768 FP16 reference vectors (~68.44 MB).
2. `146_PATCHCORE_SUMMARY.json` — validation threshold and memory metadata.
3. `143_PATCHCORE_ANOMALY_SCORES.csv` — validation score distribution.
4. `144_PATCHCORE_ANOMALY_MAPS_16X16_FP16.npy` — reference maps.
5. `INFERENCE_ASSET_MANIFEST.json` — URLs, sizes and SHA-256 hashes.

At Space startup, the app downloads and verifies the assets. No MET image dataset is copied into the Space.

## Official pretrained model weights

At Space startup, the app caches:

- BiRefNet-HR from `ZhengPeng7/BiRefNet_HR` using the Hugging Face Hub.
- DINOv2 ViT-B/14 from the official Facebook Research Torch Hub repository.

The inference worker then loads the cached models only when the ZeroGPU callback is active. These are source-model pretrained weights, not project-trained weights.

## Inference execution

1. User uploads one artifact photograph.
2. Gradio calls the function decorated with `@spaces.GPU(duration=240)`.
3. The callback checks that the ZeroGPU CUDA device is available.
4. It sets `MET_INPUT_IMAGE`, `MET_PATCHCORE_DIR`, `MET_OUTPUT_DIR`, and the BiRefNet local cache path.
5. It executes the existing Kaggle worker in the same Python process using `runpy`, so CUDA operations stay inside the ZeroGPU allocation scope.
6. It displays the mask, cutout, anomaly heatmap, overlay, final panel, JSON report, and ZIP report bundle.
7. The GPU allocation is released when the callback ends.

## User-side upload actions still required

1. Run `deploy/upload_space_from_kaggle.py` in Kaggle with Internet enabled.
2. Enter a Hugging Face write token in `HF_TOKEN` only.
3. Confirm the log says the target hardware is `zero-a10g`.
4. Open the Space, wait for its first build and model-cache startup.
5. Upload an artifact previously tested in Kaggle and compare score, threshold, percentile, mask and heatmap.

## Validation boundary

GitHub Actions checks Python syntax. It does not prove the live ZeroGPU Space builds or that the model inference succeeds under Hugging Face's runtime. The first remote image test remains necessary.

## Scientific limitation

The app reports visual deviation relative to the PatchCore reference memory. It does not establish authenticity or forgery and does not output an authenticity probability.
