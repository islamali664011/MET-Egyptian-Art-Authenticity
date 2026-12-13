# Historical Kaggle exports

`recovered_kaggle_project.ipynb` and `recovered_kaggle_project.py` are preserved as historical execution-history exports. They contain a mixture of accepted pipeline cells, duplicate cells, diagnostic iterations, and backup utility cells.

Do not use these monolithic exports as the main application entry point. The preferred source is organized under `pipeline/`, with each stage in a separate file.

The original code for the initial census, temporal classification, API image inventory, object metadata retrieval, image URL extraction, image downloader, and initial image QC was not present in the recovered active history. Reconstructed implementations for those missing stages are in `pipeline/00_data_acquisition/` and are labelled as reconstructed in the root README.