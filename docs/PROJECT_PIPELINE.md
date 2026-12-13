# Project documentation

## Implemented pipeline

BiRefNet-HR foreground segmentation → validated master dataset → DINOv2 ViT-B/14 feature extraction → leakage-safe split by connected object components → PatchCore memory bank and anomaly maps → new-artifact inspection report.

## Current reference configuration

- Segmented source images in final master: 2,017 (1,997 ready; 20 review records at master reconstruction stage).
- Successfully extracted DINOv2 feature records: 1,997.
- Global vector: 768 dimensions.
- Spatial feature map: 16 × 16 × 768.
- Train/validation/test: 1,460 / 284 / 253 feature images.
- PatchCore memory bank: 46,720 patch vectors.
- Validation threshold reported by the executed run: approximately 0.468002.

These are recorded run outputs, not a claim of archaeologically validated authenticity classification. The detector reports visual anomaly relative to its reference collection only.