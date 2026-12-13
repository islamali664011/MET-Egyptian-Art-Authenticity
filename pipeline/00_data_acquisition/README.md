# Acquisition source and reproducibility notes

The earliest source cells were absent from the recovered 20-cell Kaggle execution history. The following files are therefore explicit reconstructions based on the provided run outputs, dataset schemas, and The Met's currently published API documentation:

- `01_met_egyptian_census.py`
- `02_temporal_reproduction_audit.py`
- `03_met_image_inventory.py`
- `04_extract_object_metadata.py`
- `05_extract_image_urls.py`
- `06_download_public_domain_images.py`
- `07_image_quality_control.py`

They are now included as actual, stage-specific source files. They are not claimed to be byte-for-byte copies of the missing historical cells. Validate output counts and reconciliation tables before substituting them for the archived run outputs.

The API inventory script uses `/public/collection/v1.1/search`. The old `/v1/search` endpoint was retired on 2026-10-01. The v1.1 search API supports paging but the `offset + limit` window is capped at 10,000 per query. Recursive date partitions are used for larger sets, and all partition/root mismatches remain explicitly reported.

Object metadata extraction is sequential and checkpointed. It stops immediately on HTTP 403. Do not attempt to bypass Met access controls. The URL extractor makes no API calls. The downloader filters to full-resolution original image URLs and expects the public-domain URL inventory.