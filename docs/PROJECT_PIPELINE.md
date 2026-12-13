# Project pipeline overview

This project is an experimental visual anomaly-inspection workflow for Egyptian archaeological object photographs.

## Processing stages

1. **Collection census** — official Met Open Access CSV filtered to the Egyptian Art department; API/CSV ID reconciliation.
2. **Temporal and geographical screening** — pre-343 BCE and alternative pre-332 BCE date filters; geography categories; reproduction/facsimile audit.
3. **Image inventory** — image-bearing Object IDs from The Met Collection API; paginated current v1.1 endpoint with date partitioning and reconciliation.
4. **Object metadata and image URLs** — resumable JSONL object metadata retrieval, then original/preview URL extraction and public-domain filtering.
5. **Image download and QC** — batch/resumable full-resolution downloader; integrity checks; exact duplicate and potential near-duplicate review.
6. **Foreground segmentation** — BiRefNet-HR soft masks and neutral-background cutouts.
7. **Master dataset** — deduplicated image master, object master, and image-object relationships.
8. **Feature extraction** — pretrained DINOv2 ViT-B/14, 768-dimensional global CLS feature and 16×16×768 spatial feature map.
9. **Leakage-safe split** — connected image-object components assigned as groups to train/validation/test.
10. **Anomaly detection** — training-only patch memory, cosine nearest-neighbour patch distance, top-5%-patch image score, validation-derived threshold.
11. **Visual review and inference** — anomaly heatmaps/overlays, single-new-artifact report.

## Reported reference run

- 28,159 Egyptian Art CSV records; 25,055 records reported before 343 BCE.
- 24,514 temporal candidates without an automatic flag.
- 10,615 downloaded/verified image files; 10,503 QC-ready.
- 2,017 unique segmentation records; 1,997 feature records.
- Train/validation/test = 1,460/284/253 images.
- 46,720 PatchCore reference vectors.
- Validation-derived threshold ≈ 0.468002.
- 16/253 test images above that threshold.

See [DATA_AND_RESULTS.md](DATA_AND_RESULTS.md) for definitions, audit discrepancies, and limitations. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the execution order and operational checklist.

## Interpretation

The model measures visual deviation from the reference collection. It does not make an authenticity or forgery determination.