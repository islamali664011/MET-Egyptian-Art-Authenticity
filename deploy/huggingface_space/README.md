---
title: The MET - Egyptian Artifact Visual Inspection
emoji: 🏺
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: 6.30.0
python_version: "3.12.12"
app_file: app.py
hardware: zero-a10g
startup_duration_timeout: 60m
short_description: Egyptian artifact visual anomaly inspection using free ZeroGPU.
tags:
  - archaeology
  - cultural-heritage
  - computer-vision
  - dinov2
  - patchcore
  - birefnet
---

# The MET — Egyptian Artifact Visual Inspection

This Space is configured for **Hugging Face ZeroGPU**. The GPU is allocated only during the artifact inspection callback by the \`@spaces.GPU\` decorator.

## Pipeline

1. BiRefNet-HR foreground segmentation.
2. DINOv2 ViT-B/14 global and 16×16 spatial feature extraction.
3. PatchCore-style cosine nearest-neighbour comparison against the project's reference memory.
4. Anomaly heatmap, overlay and downloadable report.

## Reference assets

The four project-specific PatchCore files are downloaded from the public GitHub Release and verified against SHA-256 hashes in its manifest:

https://github.com/islamali664011/MET-Egyptian-Art-Authenticity/releases/tag/patchcore-inference-assets-20261213-193229

The official pretrained model weights are fetched from:

- DINOv2: https://github.com/facebookresearch/dinov2
- BiRefNet-HR: https://huggingface.co/ZhengPeng7/BiRefNet_HR

The complete MET image collection is not copied into the Space.

## ZeroGPU

ZeroGPU dynamically allocates a shared NVIDIA RTX Pro 6000 Blackwell GPU only while the inspection function runs. Free personal accounts in good standing can host up to two ZeroGPU Spaces and currently receive 5 minutes of GPU quota per day. Queue time and quota availability can affect response time.

## Scientific limitation

Anomaly scores quantify visual deviation relative to the training reference memory. They are not authenticity probabilities and do not prove authenticity or forgery. Independent archaeological, conservation, material and provenance examination is required.
