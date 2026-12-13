# =====================================================================
# THE MET - MODULAR PROJECT SOURCE
# File: pipeline/02_dataset/build_master_dataset_v2.py
# Recovered from accepted Kaggle execution cell 11.
# Purpose: Successful Master Dataset Reconstruction V2.
# Original execution logic preserved; paths/settings may be Kaggle-specific.
# =====================================================================
# ======================================================================

# =====================================================================
# THE MET - EGYPTIAN ART AUTHENTICITY PROJECT
# PHASE 4.1 - MASTER DATASET RECONSTRUCTION V2
#
# Corrected:
# - Does not depend on diagnostic audit column names.
# - Reads actual segmentation manifests directly.
# - Resolves original images using QC full_path.
# - Resolves masks and previews using their actual paths.
# - Merges duplicate filenames without losing object associations.
# - Keeps QC object ID separate from segmentation object associations.
# - Separates file validity from archaeological mapping validity.
#
# No image downloads.
# No segmentation inference.
# No original image deletion or modification.
# No GPU required.
# =====================================================================

import os
import re
import json
import ast
import gc
import hashlib
import warnings

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from PIL import Image
from tqdm.auto import tqdm


# =====================================================================
# 1. CONFIGURATION
# =====================================================================

ROOT = Path(
    "/kaggle/working/MET_EGYPTIAN_CENSUS_BULK"
)

IMAGE_DIR = ROOT / "DOWNLOADED_IMAGES"

QC_DIR = ROOT / "70_DATASET_QUALITY_CONTROL"

SEG_DIR = ROOT / "72_BIREFNET_HR_500_FAST"

MASK_DIR = SEG_DIR / "01_SOFT_MASKS"

PREVIEW_DIR = SEG_DIR / "02_GRAY_BACKGROUND_PREVIEWS"

QC_FILE = QC_DIR / "71_TRAINING_READY_IMAGES.csv"

DOWNLOAD_FILE = ROOT / "69_COMPLETE_IMAGE_DOWNLOAD_MANIFEST.csv"

OBJECT_CHECKPOINT = ROOT / "43_OBJECT_IMAGE_METADATA.jsonl"

SEGMENTATION_MANIFESTS = [
    SEG_DIR / "FINAL_SEGMENTATION_MANIFEST.csv",
    SEG_DIR / "86_BIREFNET_BATCH_501_600_MANIFEST.csv"
]

OUTPUT_DIR = ROOT / "90_MASTER_DATASET"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# New output filenames preserve earlier files.

IMAGE_OUTPUT = (
    OUTPUT_DIR / "112_MASTER_IMAGE_DATASET_V2.csv"
)

OBJECT_OUTPUT = (
    OUTPUT_DIR / "113_MASTER_OBJECT_DATASET_V2.csv"
)

LINK_OUTPUT = (
    OUTPUT_DIR / "114_IMAGE_OBJECT_LINKS_V2.csv"
)

REVIEW_OUTPUT = (
    OUTPUT_DIR / "115_MASTER_REVIEW_V2.csv"
)

TRAINING_OUTPUT = (
    OUTPUT_DIR / "116_TRAINING_READY_MASTER_V2.csv"
)

DUPLICATE_OUTPUT = (
    OUTPUT_DIR / "117_DUPLICATE_RECONCILIATION_V2.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR / "118_MASTER_DATASET_SUMMARY_V2.json"
)

warnings.filterwarnings(
    "ignore",
    category=Image.DecompressionBombWarning
)


# =====================================================================
# 2. BASIC UTILITIES
# =====================================================================

def normalize_column(name):

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(name).strip().lower()
    ).strip("_")


def find_column(df, aliases):

    lookup = {
        normalize_column(col): col
        for col in df.columns
    }

    for alias in aliases:

        key = normalize_column(alias)

        if key in lookup:
            return lookup[key]

    return None


def safe_text(value):

    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass

    return str(value).strip()


def parse_object_ids(value):

    if value is None:
        return []

    if isinstance(value, (list, tuple, set, np.ndarray)):

        result = []

        for item in value:
            result.extend(parse_object_ids(item))

        return sorted(set(result))

    try:
        if pd.isna(value):
            return []
    except Exception:
        pass

    text = str(value).strip()

    if not text or text.lower() in {
        "nan", "none", "null"
    }:
        return []

    # JSON
    try:

        parsed = json.loads(text)

        if isinstance(parsed, dict):

            for key in [
                "objectIDs",
                "object_ids",
                "objectID",
                "object_id"
            ]:

                if key in parsed:
                    return parse_object_ids(parsed[key])

        if isinstance(parsed, (list, tuple, set)):

            return parse_object_ids(parsed)

        if isinstance(parsed, (int, float)):

            return [str(int(parsed))]

    except Exception:
        pass

    # Python list representation
    try:

        parsed = ast.literal_eval(text)

        if isinstance(parsed, (list, tuple, set)):
            return parse_object_ids(parsed)

    except Exception:
        pass

    # Numeric object IDs
    result = re.findall(
        r"(?<!\d)\d{4,}(?!\d)",
        text
    )

    return sorted(set(result))


def image_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


# =====================================================================
# 3. INPUT VALIDATION
# =====================================================================

print("=" * 75)
print("THE MET - MASTER DATASET RECONSTRUCTION V2")
print("=" * 75)

required = [
    IMAGE_DIR,
    MASK_DIR,
    PREVIEW_DIR,
    QC_FILE,
    DOWNLOAD_FILE,
    OBJECT_CHECKPOINT
]

for path in required:

    if not path.exists():
        raise FileNotFoundError(path)

for path in SEGMENTATION_MANIFESTS:

    if not path.exists():
        raise FileNotFoundError(path)

print("Original images: FOUND")
print("QC manifest: FOUND")
print("Download manifest: FOUND")
print("Segmentation masks: FOUND")
print("Segmentation previews: FOUND")
print("Object metadata checkpoint: FOUND")


# =====================================================================
# 4. LOAD QC DATA
# =====================================================================

print("\nPHASE 1 - LOADING QC DATA")

qc = pd.read_csv(
    QC_FILE,
    low_memory=False
)

qc_filename_col = find_column(
    qc,
    ["filename", "file_name"]
)

qc_full_path_col = find_column(
    qc,
    ["full_path", "absolute_path"]
)

qc_relative_path_col = find_column(
    qc,
    ["relative_path"]
)

qc_object_col = find_column(
    qc,
    ["objectID", "object_id"]
)

if qc_filename_col is None:
    raise RuntimeError("QC filename column not found.")

qc_lookup = {}

for _, row in qc.iterrows():

    filename = Path(
        safe_text(row.get(qc_filename_col)).replace("\\", "/")
    ).name

    if filename:
        qc_lookup[filename] = row.to_dict()

print("QC records:", f"{len(qc):,}")
print("QC filename column:", qc_filename_col)
print("QC full path column:", qc_full_path_col)


# =====================================================================
# 5. LOAD DOWNLOAD MANIFEST
# =====================================================================

print("\nPHASE 2 - LOADING DOWNLOAD DATA")

downloads = pd.read_csv(
    DOWNLOAD_FILE,
    low_memory=False
)

download_path_col = find_column(
    downloads,
    ["file_path", "local_path", "filename"]
)

download_object_col = find_column(
    downloads,
    ["objectIDs", "object_ids"]
)

if download_path_col is None or download_object_col is None:
    raise RuntimeError(
        "Download manifest is missing file_path or objectIDs."
    )

download_lookup = defaultdict(set)

for _, row in downloads.iterrows():

    filename = Path(
        safe_text(
            row.get(download_path_col)
        ).replace("\\", "/")
    ).name

    if not filename:
        continue

    ids = parse_object_ids(
        row.get(download_object_col)
    )

    download_lookup[filename].update(ids)

print("Download records:", f"{len(downloads):,}")


# =====================================================================
# 6. LOAD OBJECT METADATA
# =====================================================================

print("\nPHASE 3 - LOADING OBJECT METADATA")

object_metadata = {}

with open(
    OBJECT_CHECKPOINT,
    "r",
    encoding="utf-8"
) as f:

    for line in f:

        try:

            record = json.loads(line)

            object_id = safe_text(
                record.get("objectID")
            )

            if object_id:
                object_metadata[object_id] = record

        except Exception:
            continue

print(
    "Object metadata records:",
    f"{len(object_metadata):,}"
)


# =====================================================================
# 7. INDEX ORIGINAL IMAGES, MASKS AND PREVIEWS
# =====================================================================

print("\nPHASE 4 - BUILDING FILE INDEXES")


def create_file_index(directory, extensions):

    index = defaultdict(list)

    for path in directory.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in extensions:
            continue

        index[path.name].append(
            path.resolve()
        )

    for name in index:
        index[name].sort()

    return index


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".tif", ".tiff", ".webp", ".bmp"
}

image_index = create_file_index(
    IMAGE_DIR,
    IMAGE_EXTENSIONS
)

mask_index = create_file_index(
    MASK_DIR,
    {".png"}
)

preview_index = create_file_index(
    PREVIEW_DIR,
    {".jpg", ".jpeg", ".png"}
)

print("Original image files:", sum(len(v) for v in image_index.values()))

print("Mask files:", sum(len(v) for v in mask_index.values()))

print("Preview files:", sum(len(v) for v in preview_index.values()))


# =====================================================================
# 8. RESOLVE ACTUAL PATHS
# =====================================================================

def resolve_path(value, directory, index):

    raw = safe_text(value)

    if not raw:
        return None

    p = Path(
        raw.replace("\\", "/")
    )

    possible = []

    if p.is_absolute():
        possible.append(p)
    else:
        possible.extend([
            ROOT / p,
            directory / p,
            Path("/kaggle/working") / p
        ])

    for candidate in possible:

        try:
            if candidate.is_file():
                return candidate.resolve()
        except Exception:
            continue

    matches = index.get(p.name, [])

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:

        # All matching paths are still recorded in the duplicate report.
        return matches[0]

    # Filename stem fallback.
    stem_matches = []

    for name, paths in index.items():

        if Path(name).stem == p.stem:
            stem_matches.extend(paths)

    stem_matches = sorted(
        set(stem_matches)
    )

    if len(stem_matches) == 1:
        return stem_matches[0]

    return None


# =====================================================================
# 9. READ BOTH SEGMENTATION MANIFESTS
# =====================================================================

print("\nPHASE 5 - LOADING SEGMENTATION MANIFESTS")

raw_records = []

for manifest_path in SEGMENTATION_MANIFESTS:

    df = pd.read_csv(
        manifest_path,
        low_memory=False
    )

    filename_col = find_column(
        df,
        ["filename", "file_name"]
    )

    image_path_col = find_column(
        df,
        [
            "image_path",
            "source_image",
            "original_image_path"
        ]
    )

    mask_col = find_column(
        df,
        ["mask_path", "soft_mask"]
    )

    preview_col = find_column(
        df,
        [
            "preview_path",
            "gray_preview_path",
            "gray_background_preview"
        ]
    )

    object_col = find_column(
        df,
        ["object_ids", "objectIDs"]
    )

    status_col = find_column(
        df,
        ["status", "segmentation_status"]
    )

    if filename_col is None:
        raise RuntimeError(
            f"Filename column missing: {manifest_path.name}"
        )

    print(
        manifest_path.name,
        "| Rows:",
        len(df),
        "| Image:",
        image_path_col,
        "| Mask:",
        mask_col,
        "| Preview:",
        preview_col
    )

    for _, row in df.iterrows():

        filename = safe_text(
            row.get(filename_col)
        )

        if not filename:
            continue

        filename = Path(
            filename.replace("\\", "/")
        ).name

        raw_records.append({

            "filename": filename,

            "raw_image_path": (
                safe_text(row.get(image_path_col))
                if image_path_col else ""
            ),

            "raw_mask_path": (
                safe_text(row.get(mask_col))
                if mask_col else ""
            ),

            "raw_preview_path": (
                safe_text(row.get(preview_col))
                if preview_col else ""
            ),

            "object_ids": parse_object_ids(
                row.get(object_col)
            ) if object_col else [],

            "segmentation_status": (
                safe_text(row.get(status_col))
                if status_col else ""
            ),

            "source_manifest": manifest_path.name

        })


raw_df = pd.DataFrame(raw_records)

print("\nTotal segmentation manifest rows:", len(raw_df))

print(
    "Unique image filenames:",
    raw_df["filename"].nunique()
)


# =====================================================================
# 10. MERGE REPEATED IMAGE FILENAMES
# =====================================================================

print("\nPHASE 6 - DUPLICATE RECONCILIATION")

records_by_filename = {}

duplicate_report = []

for filename, group in raw_df.groupby(
    "filename",
    sort=False
):

    entries = group.to_dict("records")

    all_ids = set()

    for entry in entries:
        all_ids.update(entry["object_ids"])

    # ---------------------------------------------------------
    # Original image: prefer exact QC full_path.
    # ---------------------------------------------------------

    qc_record = qc_lookup.get(
        filename,
        {}
    )

    original_path = None

    if qc_full_path_col:

        original_path = resolve_path(
            qc_record.get(qc_full_path_col),
            IMAGE_DIR,
            image_index
        )

    if original_path is None and qc_relative_path_col:

        original_path = resolve_path(
            qc_record.get(qc_relative_path_col),
            IMAGE_DIR,
            image_index
        )

    if original_path is None:

        for entry in entries:

            original_path = resolve_path(
                entry["raw_image_path"],
                IMAGE_DIR,
                image_index
            )

            if original_path:
                break

    if original_path is None:

        original_path = resolve_path(
            filename,
            IMAGE_DIR,
            image_index
        )

    # ---------------------------------------------------------
    # Mask and preview paths.
    # ---------------------------------------------------------

    selected_mask = None
    selected_preview = None

    candidate_masks = set()
    candidate_previews = set()
    candidate_originals = set()

    for entry in entries:

        p = resolve_path(
            entry["raw_mask_path"],
            MASK_DIR,
            mask_index
        )

        if p:
            candidate_masks.add(p)

        p = resolve_path(
            entry["raw_preview_path"],
            PREVIEW_DIR,
            preview_index
        )

        if p:
            candidate_previews.add(p)

        p = resolve_path(
            entry["raw_image_path"],
            IMAGE_DIR,
            image_index
        )

        if p:
            candidate_originals.add(p)

    if candidate_masks:
        selected_mask = sorted(candidate_masks)[0]

    if candidate_previews:
        selected_preview = sorted(candidate_previews)[0]

    # Fallback from original filename stem.
    stem = Path(filename).stem

    if selected_mask is None:

        selected_mask = resolve_path(
            f"{stem}.png",
            MASK_DIR,
            mask_index
        )

    if selected_preview is None:

        for extension in [".jpg", ".jpeg", ".png"]:

            selected_preview = resolve_path(
                f"{stem}{extension}",
                PREVIEW_DIR,
                preview_index
            )

            if selected_preview:
                break

    # ---------------------------------------------------------
    # Preserve QC object ID separately.
    # ---------------------------------------------------------

    qc_object_ids = []

    if qc_object_col:

        qc_object_ids = parse_object_ids(
            qc_record.get(qc_object_col)
        )

    # Download manifest fallback only if segmentation has no IDs.
    mapping_source = "SEGMENTATION_MANIFEST"

    if not all_ids:

        all_ids.update(
            download_lookup.get(filename, set())
        )

        if all_ids:
            mapping_source = "DOWNLOAD_MANIFEST"

    # Last fallback: use QC object ID, clearly marked as such.
    if not all_ids and qc_object_ids:

        all_ids.update(qc_object_ids)

        mapping_source = "QC_MANIFEST_FALLBACK"

    if not all_ids:

        mapping_source = "UNMAPPED"

    records_by_filename[filename] = {

        "filename": filename,

        "original_image_path": (
            str(original_path)
            if original_path else ""
        ),

        "mask_path": (
            str(selected_mask)
            if selected_mask else ""
        ),

        "preview_path": (
            str(selected_preview)
            if selected_preview else ""
        ),

        "object_ids": sorted(all_ids),

        "qc_object_ids": qc_object_ids,

        "object_mapping_source": mapping_source,

        "segmentation_manifest_records": len(entries),

        "source_manifests": sorted(
            set(
                entry["source_manifest"]
                for entry in entries
            )
        ),

        "duplicate_mask_path_count": len(candidate_masks),

        "duplicate_preview_path_count": len(candidate_previews),

        "duplicate_original_path_count": len(candidate_originals)

    }

    if len(entries) > 1:

        duplicate_report.append({

            "filename": filename,

            "manifest_rows": len(entries),

            "merged_object_ids": json.dumps(
                sorted(all_ids)
            ),

            "mask_paths_found": len(candidate_masks),

            "preview_paths_found": len(candidate_previews),

            "original_paths_found": len(candidate_originals),

            "object_mapping_source": mapping_source

        })


print("Manifest rows:", len(raw_df))

print("Unique image records:", len(records_by_filename))

print("Duplicate groups merged:", len(duplicate_report))

print(
    "Rows removed by grouping:",
    len(raw_df) - len(records_by_filename)
)


# =====================================================================
# 11. VALIDATE ORIGINAL / MASK / PREVIEW
# =====================================================================

print("\nPHASE 7 - VALIDATING MASTER IMAGE RECORDS")


def inspect_file(path):

    if not path:
        return {"valid": False, "error": "PATH_NOT_FOUND"}

    p = Path(path)

    if not p.is_file():
        return {"valid": False, "error": "FILE_NOT_FOUND"}

    try:

        with Image.open(p) as img:

            width, height = img.size

            fmt = img.format or ""

            img.load()

        return {

            "valid": width > 0 and height > 0,

            "width": width,

            "height": height,

            "format": fmt,

            "file_size_bytes": p.stat().st_size,

            "error": ""

        }

    except Exception as exc:

        return {

            "valid": False,

            "error": str(exc)[:300]

        }


image_rows = []
review_rows = []

for filename, record in tqdm(
    records_by_filename.items(),
    desc="Validating unique image records"
):

    original_info = inspect_file(
        record["original_image_path"]
    )

    mask_info = inspect_file(
        record["mask_path"]
    )

    preview_info = inspect_file(
        record["preview_path"]
    )

    flags = []

    if not original_info["valid"]:
        flags.append("ORIGINAL_IMAGE_INVALID")

    if not mask_info["valid"]:
        flags.append("MASK_INVALID")

    if not preview_info["valid"]:
        flags.append("PREVIEW_INVALID")

    dimensions_match = False

    if original_info["valid"] and mask_info["valid"]:

        dimensions_match = (

            original_info["width"] == mask_info["width"]

            and

            original_info["height"] == mask_info["height"]

        )

        if not dimensions_match:
            flags.append("IMAGE_MASK_DIMENSION_MISMATCH")

    mask_foreground_ratio = None

    if mask_info["valid"]:

        try:

            with Image.open(record["mask_path"]) as mask_img:

                mask_array = np.asarray(
                    mask_img.convert("L")
                )

            mask_foreground_ratio = float(
                (mask_array >= 128).mean()
            )

            # Flag extreme cases for manual review.
            if mask_foreground_ratio < 0.002:
                flags.append("MASK_ALMOST_EMPTY")

            elif mask_foreground_ratio > 0.995:
                flags.append("MASK_ALMOST_FULL")

        except Exception:

            flags.append("MASK_PIXEL_INSPECTION_FAILED")

    if not record["object_ids"]:

        object_mapping_status = "MISSING"

    else:

        object_mapping_status = "MAPPED"

    # Image processing validity is independent of object mapping.
    if flags:

        status = "REVIEW"

    else:

        status = "READY"

    qc_record = qc_lookup.get(
        filename,
        {}
    )

    image_sha = safe_text(
        qc_record.get("sha256")
    )

    if (
        not image_sha
        and original_info["valid"]
    ):

        image_sha = image_hash(
            record["original_image_path"]
        )

    image_id = hashlib.sha256(
        f"{filename}|{image_sha}".encode("utf-8")
    ).hexdigest()[:24]

    qc_object_id = (
        record["qc_object_ids"][0]
        if record["qc_object_ids"]
        else ""
    )

    row = {

        "image_id": image_id,

        "filename": filename,

        "original_image_path": record["original_image_path"],

        "mask_path": record["mask_path"],

        "preview_path": record["preview_path"],

        "object_ids_json": json.dumps(
            record["object_ids"],
            ensure_ascii=False
        ),

        "primary_object_id": qc_object_id,

        "qc_object_id": qc_object_id,

        "object_count": len(record["object_ids"]),

        "object_mapping_source": record["object_mapping_source"],

        "object_mapping_status": object_mapping_status,

        "original_width": original_info.get("width"),

        "original_height": original_info.get("height"),

        "mask_width": mask_info.get("width"),

        "mask_height": mask_info.get("height"),

        "preview_width": preview_info.get("width"),

        "preview_height": preview_info.get("height"),

        "mask_foreground_ratio": (
            round(mask_foreground_ratio, 6)
            if mask_foreground_ratio is not None
            else None
        ),

        "image_file_size_bytes": original_info.get(
            "file_size_bytes"
        ),

        "mask_file_size_bytes": mask_info.get(
            "file_size_bytes"
        ),

        "preview_file_size_bytes": preview_info.get(
            "file_size_bytes"
        ),

        "image_sha256": image_sha,

        "image_format": original_info.get("format", ""),

        "segmentation_model": "ZhengPeng7/BiRefNet_HR",

        "source_manifests": json.dumps(
            record["source_manifests"],
            ensure_ascii=False
        ),

        "segmentation_manifest_records": (
            record["segmentation_manifest_records"]
        ),

        "duplicate_mask_path_count": (
            record["duplicate_mask_path_count"]
        ),

        "duplicate_preview_path_count": (
            record["duplicate_preview_path_count"]
        ),

        "dimension_match": dimensions_match,

        "master_status": status,

        "review_flags": " | ".join(flags)

    }

    image_rows.append(row)

    if status != "READY":
        review_rows.append(row)


# =====================================================================
# 12. CREATE IMAGE MASTER DATASET
# =====================================================================

print("\nPHASE 8 - BUILDING IMAGE MASTER")

image_master = pd.DataFrame(
    image_rows
)

image_master = image_master.drop_duplicates(
    subset=["image_id"],
    keep="first"
).reset_index(drop=True)

ready_images = image_master[
    image_master["master_status"] == "READY"
].copy()

review_images = image_master[
    image_master["master_status"] == "REVIEW"
].copy()

print("Unique image records:", len(image_master))

print("Ready images:", len(ready_images))

print("Images requiring review:", len(review_images))


# =====================================================================
# 13. BUILD IMAGE-OBJECT RELATIONSHIPS
# =====================================================================

print("\nPHASE 9 - IMAGE / OBJECT LINKS")

link_rows = []

for _, row in image_master.iterrows():

    ids = parse_object_ids(
        row["object_ids_json"]
    )

    for object_id in ids:

        link_rows.append({

            "image_id": row["image_id"],

            "filename": row["filename"],

            "objectID": object_id,

            "original_image_path": row["original_image_path"],

            "mask_path": row["mask_path"],

            "preview_path": row["preview_path"],

            "master_status": row["master_status"]

        })


links = pd.DataFrame(link_rows)

if not links.empty:

    links = links.drop_duplicates(
        subset=["image_id", "objectID"]
    ).reset_index(drop=True)

else:

    links = pd.DataFrame(columns=[
        "image_id",
        "filename",
        "objectID",
        "original_image_path",
        "mask_path",
        "preview_path",
        "master_status"
    ])


# =====================================================================
# 14. BUILD UNIQUE OBJECT MASTER DATASET
# =====================================================================

print("\nPHASE 10 - OBJECT MASTER DATASET")

object_groups = defaultdict(list)

for _, row in image_master.iterrows():

    for object_id in parse_object_ids(
        row["object_ids_json"]
    ):

        object_groups[object_id].append(row)


metadata_fields = [
    "title",
    "objectName",
    "accessionNumber",
    "accessionYear",
    "objectDate",
    "objectBeginDate",
    "objectEndDate",
    "period",
    "dynasty",
    "reign",
    "medium",
    "classification",
    "country",
    "region",
    "locale",
    "objectURL"
]

object_rows = []

for object_id, records in object_groups.items():

    metadata = object_metadata.get(
        str(object_id),
        {}
    )

    object_record = {
        "objectID": object_id
    }

    for field in metadata_fields:
        object_record[field] = metadata.get(field, "")

    object_record["image_count"] = len(records)

    object_record["ready_image_count"] = sum(
        r["master_status"] == "READY"
        for r in records
    )

    object_record["review_image_count"] = sum(
        r["master_status"] != "READY"
        for r in records
    )

    object_record["image_ids_json"] = json.dumps(
        [r["image_id"] for r in records]
    )

    object_record["image_filenames_json"] = json.dumps(
        [r["filename"] for r in records],
        ensure_ascii=False
    )

    object_record["has_archaeological_metadata"] = bool(
        metadata
    )

    object_rows.append(object_record)


object_master = pd.DataFrame(
    object_rows
)


# =====================================================================
# 15. BUILD TRAINING-READY MASTER
# =====================================================================

print("\nPHASE 11 - TRAINING CANDIDATES")

training_candidates = image_master[
    (image_master["master_status"] == "READY")
    &
    (image_master["object_mapping_status"] == "MAPPED")
].copy()

# Future train/test splitting must happen by objectID.
# No random image-level split is created here.


# =====================================================================
# 16. DUPLICATE RECONCILIATION REPORT
# =====================================================================

duplicate_df = pd.DataFrame(
    duplicate_report
)


# =====================================================================
# 17. SAVE OUTPUT FILES
# =====================================================================

print("\nPHASE 12 - SAVING MASTER DATASETS")


def save_table(df, path):

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        "Saved:",
        path.name,
        "| Records:",
        f"{len(df):,}"
    )


save_table(
    image_master,
    IMAGE_OUTPUT
)

save_table(
    object_master,
    OBJECT_OUTPUT
)

save_table(
    links,
    LINK_OUTPUT
)

save_table(
    review_images,
    REVIEW_OUTPUT
)

save_table(
    training_candidates,
    TRAINING_OUTPUT
)

save_table(
    duplicate_df,
    DUPLICATE_OUTPUT
)


# =====================================================================
# 18. RECONCILIATION STATISTICS
# =====================================================================

print("\nPHASE 13 - FINAL RECONCILIATION")

segmentation_object_ids = set(
    links["objectID"].astype(str).tolist()
)

qc_object_ids = set()

if qc_object_col:

    for _, row in qc.iterrows():

        qc_object_ids.update(
            parse_object_ids(
                row.get(qc_object_col)
            )
        )

summary = {

    "phase": "MASTER DATASET RECONSTRUCTION V2",

    "segmentation_manifest_rows":
        len(raw_df),

    "unique_images":
        len(image_master),

    "duplicate_manifest_records_merged":
        len(raw_df) - len(image_master),

    "ready_images":
        len(ready_images),

    "review_images":
        len(review_images),

    "images_with_verified_object_mapping":
        int(
            (image_master["object_mapping_status"] == "MAPPED").sum()
        ),

    "images_without_object_mapping":
        int(
            (image_master["object_mapping_status"] == "MISSING").sum()
        ),

    "distinct_segmentation_linked_object_ids":
        len(segmentation_object_ids),

    "distinct_QC_object_ids":
        len(qc_object_ids),

    "image_object_relationships":
        len(links),

    "unique_object_master_records":
        len(object_master),

    "training_candidate_images":
        len(training_candidates),

    "valid_original_images":
        int(
            image_master["original_image_path"].ne("").sum()
        ),

    "valid_mask_paths":
        int(
            image_master["mask_path"].ne("").sum()
        ),

    "valid_preview_paths":
        int(
            image_master["preview_path"].ne("").sum()
        ),

    "dimension_matches":
        int(image_master["dimension_match"].sum()),

    "original_images_modified":
        False,

    "original_images_deleted":
        False,

    "masks_modified":
        False,

    "new_segmentation_performed":
        False,

    "new_images_downloaded":
        False,

    "future_split_grouping":
        "OBJECT_ID",

    "master_directory":
        str(OUTPUT_DIR)

}

with open(
    SUMMARY_OUTPUT,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        ensure_ascii=False,
        indent=4
    )


# =====================================================================
# 19. FINAL REPORT
# =====================================================================

print("\n" + "=" * 75)

print("THE MET - MASTER DATASET V2 COMPLETED")

print("=" * 75)

for key, value in summary.items():

    print(f"{key}: {value}")


print("\nMASTER DATASET FILES:")

print(IMAGE_OUTPUT)

print(OBJECT_OUTPUT)

print(LINK_OUTPUT)

print(REVIEW_OUTPUT)

print(TRAINING_OUTPUT)

print(DUPLICATE_OUTPUT)

print(SUMMARY_OUTPUT)


print("\nIMPORTANT:")

print("- Duplicate filenames were merged, not deleted from source.")

print("- All associated object IDs were preserved.")

print("- QC object IDs were kept separate from linked associations.")

print("- Valid masks were retained.")

print("- Original images were not modified.")

print("- No segmentation was repeated.")

print("- No new images were downloaded.")

print("- Training splits must be made by objectID.")

print("=" * 75)

gc.collect()

# ======================================================================
