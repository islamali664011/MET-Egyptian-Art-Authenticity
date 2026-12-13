# Model artifacts and provenance

## Foreground segmentation
- Model: `ZhengPeng7/BiRefNet_HR`
- Source: https://huggingface.co/ZhengPeng7/BiRefNet_HR
- Project inference resolution: 1024 pixels, FP16 on the Kaggle Tesla T4 runs.

## Feature extractor
- Model: `dinov2_vitb14`
- Source: https://github.com/facebookresearch/dinov2
- Project input resolution: 518 × 518.
- Global representation: 768 dimensions.
- Spatial representation: 16 × 16 × 768.
- The pretrained backbone was frozen; no DINOv2 fine-tuning was performed.

## Anomaly detector
- PatchCore-style cosine nearest-neighbour distance over spatial DINOv2 features.
- Reference bank: 46,720 vectors, 768 dimensions, FP16 in saved outputs.
- The implementation uses a balanced 32-patch-per-training-image memory sample and the mean of the top 5% patch distances as the image score.

Model cache/checkpoint binaries and full numerical arrays were included in the 14.89 GB GitHub Release backup, not all stored as normal browseable Git files. Reconstruct the Release archive to restore the exact Kaggle data directory. Official source repositories above provide canonical model definitions and license details.

Anomaly scores express visual deviation from the reference collection, not probability of forgery.