# Model artifacts and provenance

## Foreground segmentation
- Model: `ZhengPeng7/BiRefNet_HR`
- Source: https://huggingface.co/ZhengPeng7/BiRefNet_HR
- Project inference resolution: 1024; FP16 on the Kaggle Tesla T4 runs.

## Feature extractor
- Model: `facebookresearch/dinov2_vitb14`
- Source: https://github.com/facebookresearch/dinov2
- Project input resolution: 518 × 518.
- Global CLS representation: 768 dimensions.
- Spatial representation: 16 × 16 × 768.
- The pretrained backbone remained frozen.

## Anomaly detector
- Project implementation: PatchCore-style cosine nearest-neighbour comparison.
- Reference memory: 46,720 vectors of 768 dimensions, saved in the project backup.
- 32 sampled spatial patches per training image; image score is the mean of the top 5% patch distances.

## Are the pretrained checkpoint binaries in the Release?

The 14.89 GB Release was created by archiving `/kaggle/working/MET_EGYPTIAN_CENSUS_BULK`. The DINOv2 Torch Hub cache and the BiRefNet-HR Hugging Face cache normally live outside that directory (under the user's home cache directories). Therefore **do not assume that the actual pretrained .pth/.safetensors checkpoint files are included in the Release archive**. The project feature arrays and PatchCore memory are in the project folder; the model definitions and weights can be re-fetched from the official model repositories.

If exact checkpoint preservation is required, export the cached weights as a separate backup asset and record their SHA-256 hashes. Do not copy the 14.89 GB image directory again just to save model weights.

No model weights are committed to ordinary Git history here.


## Re-fetching pretrained checkpoints

The checkpoint files are not assumed to be part of the Kaggle project Release because Torch Hub and Hugging Face caches typically live outside the project root. Restore them separately when needed:

```bash
python models/download_pretrained_weights.py \
  --output-dir /path/to/MET-model-weights
```

The script downloads the DINOv2 ViT-B/14 checkpoint from the official DINOv2 model file host and the BiRefNet-HR repository snapshot from Hugging Face. It writes `MODEL_CHECKPOINT_MANIFEST.json` with file sizes and SHA-256 hashes. Check available storage before running, and preserve the manifest with the model files.
