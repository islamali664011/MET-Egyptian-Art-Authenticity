# Free Hugging Face ZeroGPU deployment

This project is configured for **ZeroGPU**, not CPU Basic and not a paid T4.

## Why the previous attempt returned HTTP 402

The previous uploader omitted \`space_hardware\`, so Hugging Face attempted to create the Gradio Space on \`cpu-basic\`. Current Hugging Face policy requires PRO for personal accounts to create ordinary Gradio Spaces on CPU Basic.

The current uploader explicitly requests \`space_hardware="zero-a10g"\`, the hardware identifier used for ZeroGPU.

## Eligibility for free ZeroGPU

Hugging Face currently allows eligible personal free accounts in good standing to host up to two ZeroGPU Spaces. Account requirements include a verified email address and an account older than 30 days.

Free accounts currently receive 5 minutes of ZeroGPU time per day. The shared GPU is allocated only while a function decorated with \`@spaces.GPU\` is running; the app itself remains on ordinary Space hosting. Queue time and daily quota can limit usage.

## Critical ZeroGPU runtime requirements

- Space SDK: Gradio.
- Python: 3.12.12.
- PyTorch: 2.8.0 or newer.
- Use \`import spaces\` and decorate GPU work with \`@spaces.GPU\`.
- Hardware: \`zero-a10g\`.

The previous package was using PyTorch 2.5.1 and Python 3.11, which are not in the currently documented ZeroGPU supported runtime matrix. Those are changed in the new deployment package.

## Kaggle uploader

Run \`upload_space_from_kaggle.py\`. Paste a Hugging Face write token only into \`HF_TOKEN\` in the Kaggle session. The script:
1. Clones this public GitHub source repository.
2. Creates the Gradio Space explicitly on ZeroGPU.
3. Uploads only the four files under \`deploy/huggingface_space/\`.
4. Verifies the remote files and prints the runtime status.

It never falls back to CPU Basic and never copies the MET image dataset.

## App startup and inference

At startup:
- Downloads and verifies the four PatchCore project assets from the dedicated GitHub Release.
- Downloads official BiRefNet-HR and DINOv2 model files into temporary caches on CPU.

When the user clicks Inspect:
- The decorated callback requests ZeroGPU for up to 240 seconds.
- The existing Kaggle inspection pipeline executes inside that decorated function.
- The GPU is released when inference finishes.

This is designed to keep source-model downloads outside the daily GPU quota. First app startup can take longer because source model files must be cached.

## Scientific scope

The app reports visual anomaly relative to the PatchCore reference memory. It does not prove authenticity or forgery and does not output an authenticity probability.
