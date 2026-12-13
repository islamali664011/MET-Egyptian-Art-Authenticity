# Hugging Face Space deployment

The Space source package is in `deploy/huggingface_space/`. It contains:

- `README.md`: Hugging Face Space metadata and model/science notes.
- `app.py`: Gradio UI, public GitHub Release asset downloader, integrity checks, and report downloads.
- `inference_worker.py`: the project's existing tested single-artifact inspection pipeline, run with configurable paths.
- `requirements.txt`: CUDA PyTorch, BiRefNet-HR and Gradio runtime dependencies.

## Create and upload from Kaggle

1. In Hugging Face Settings → Access Tokens, create a token with write permission for repositories/Spaces.
2. Open a Kaggle notebook with Internet enabled.
3. Paste the token only into `HF_TOKEN` in `upload_space_from_kaggle.py`. Do not commit the token to GitHub or share the notebook with the token inside it.
4. Run the script. It clones this public GitHub repository, creates a public Gradio Space, uploads exactly the four Space source files, and verifies the remote file listing.
5. Open the printed Space link and wait for the Space build.

The transfer script does not upload the museum image collection or the 14.89 GB backup.

## Hardware and cost — read before enabling GPU

The app requires CUDA and will refuse inference on CPU. Select NVIDIA T4 Small in Space Settings → Hardware after the Space code is uploaded. The current published price is $0.40/hour, and a payment method plus prepaid credits (or a community GPU grant) are required for dedicated GPU hardware.

A public Gradio Space running on CPU Basic also requires a Hugging Face PRO subscription for personal accounts. Free personal accounts in good standing can create up to two ZeroGPU Spaces, but this deployment package targets a dedicated T4 and is not ZeroGPU-enabled.

An upgraded Space may continue running and billing when idle. Pause it when you are not using it, or configure a short sleep/timeout policy after checking Hugging Face's current controls.

## What is downloaded at runtime

On Space startup, `app.py` downloads the five small public GitHub Release files (four PatchCore reference assets plus the manifest) and verifies file size and SHA-256.

On the first inference call, the worker downloads official pretrained model weights if they are not already cached:

- DINOv2 ViT-B/14 from the official Facebook Research Torch Hub repository.
- BiRefNet-HR from `ZhengPeng7/BiRefNet_HR` on the Hugging Face Hub.

The Space does not contain the full training dataset or museum image collection.

## First-run verification

1. Confirm the Space runtime reports an NVIDIA T4 GPU.
2. Wait for the Space to finish installing requirements and starting Gradio.
3. Upload a test image previously inspected in Kaggle.
4. Compare the score, threshold, validation percentile, mask, and heatmap with the Kaggle report. Small numeric differences can occur due to framework/runtime versions; investigate material differences.
5. Download and retain the ZIP report bundle.

The app does not certify authenticity. It reports visual deviation relative to the reference memory only.
