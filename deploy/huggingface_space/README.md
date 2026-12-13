---
title: The MET - Egyptian Artifact Visual Inspection
emoji: 🏺
colorFrom: yellow
colorTo: green
sdk: gradio
python_version: "3.11"
app_file: app.py
startup_duration_timeout: 45m
suggested_hardware: t4-small
short_description: Foreground segmentation and visual anomaly inspection of Egyptian artifacts.
tags:
  - archaeology
  - cultural-heritage
  - computer-vision
  - dinov2
  - patchcore
  - birefnet
---

# The MET — Egyptian Artifact Visual Inspection

This Space runs the project's existing single-image inspection pipeline:

1. BiRefNet-HR foreground segmentation.
2. DINOv2 ViT-B/14 global and 16×16 spatial feature extraction.
3. PatchCore-style cosine nearest-neighbour comparison against the project's reference memory.
4. Anomaly heatmap, overlay and downloadable inspection report.

## Reference assets

The four compact project-specific PatchCore assets are downloaded from the public GitHub Release and verified against SHA-256 values in its manifest:

https://github.com/islamali664011/MET-Egyptian-Art-Authenticity/releases/tag/patchcore-inference-assets-20261213-193229

Official pretrained weights are downloaded at runtime from:

- DINOv2: https://github.com/facebookresearch/dinov2
- BiRefNet-HR: https://huggingface.co/ZhengPeng7/BiRefNet_HR

No full MET image collection is copied into this Space.

## Hardware

CUDA is required. Select NVIDIA T4 Small or better in Space Settings → Hardware. The suggested_hardware field is a recommendation only and does not assign hardware automatically.

Hugging Face currently lists T4 Small at $0.40/hour. Pause or downgrade the Space when it is not in use to avoid ongoing GPU charges.

## Scientific limitation

Anomaly scores quantify visual deviation relative to the training reference memory. They are not authenticity probabilities and do not prove authenticity or forgery. Independent archaeological, conservation, material and provenance examination is required.
