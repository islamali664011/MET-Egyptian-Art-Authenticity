# The MET — Egyptian Artifact Authenticity

Research prototype for visual anomaly inspection of Egyptian archaeological objects.

## Source code — organized by pipeline stage

The accepted Kaggle implementation is organized under pipeline/:

- Foreground segmentation (BiRefNet-HR)
- Mask and object-ID validation
- Master dataset reconstruction
- DINOv2 feature extraction
- Leakage-safe data splitting
- PatchCore anomaly detection and visualization
- New-artifact inspection and reporting

Start with pipeline/README.md for execution order and dependencies.

## Complete Kaggle backup

The 14.89 GB backup is stored as ten sequential TAR assets in the GitHub Release: https://github.com/islamali664011/MET-Egyptian-Art-Authenticity/releases/tag/complete-backup-20261213-183142

## Source recovery limitation

The original code for the initial collection census, temporal classification, API image retrieval, metadata extraction, batched image downloader and initial QC was not present in the 20 recovered active Kaggle cells. Their generated outputs are in the backup archive; source code will be added when recovered from the original notebook history. No substitute code has been fabricated.

## Scientific limitations

Anomaly scores measure visual deviation from the reference memory bank. They are not probabilities of forgery and do not establish authenticity. Independent archaeological, material, inscription, and conservation evidence is required.