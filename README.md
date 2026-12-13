# The MET — Egyptian Artifact Authenticity

Research prototype for visual anomaly inspection of Egyptian archaeological objects.

## Current pipeline

1. The MET Egyptian collection census and metadata classification.
2. Image availability inventory and image download.
3. Image quality control.
4. Foreground segmentation with BiRefNet-HR.
5. DINOv2 ViT-B/14 global and spatial feature extraction.
6. Leakage-safe image/object grouping.
7. PatchCore-style anomaly scoring and heatmap generation.
8. New-artifact inference and inspection reports.

## Complete Kaggle backup

The 14.89 GB project directory was uploaded as ten sequential TAR stream parts in this GitHub Release:

[Complete Project Backup — 10 parts](https://github.com/islamali664011/MET-Egyptian-Art-Authenticity/releases/tag/complete-backup-20261213-183142)

These are release attachments, not individually browsable repository files. To reconstruct the backup, download parts 001–010, concatenate them in numerical order, and extract the resulting TAR archive.

## Source code

The release was built from the project directory under Kaggle `/kaggle/working/MET_EGYPTIAN_CENSUS_BULK`. Executed notebook cells are separate from that folder and were not included automatically. Export the current Kaggle notebook source cells and commit them under `source/` to make the code directly browsable in the Code tab.

## Scientific limitations

Anomaly scores measure visual deviation from the reference memory bank. They are not probabilities of forgery and do not establish authenticity. Independent archaeological, material, inscription, and conservation evidence is required.

## Models

- DINOv2 ViT-B/14: https://github.com/facebookresearch/dinov2
- BiRefNet-HR: https://huggingface.co/ZhengPeng7/BiRefNet_HR
