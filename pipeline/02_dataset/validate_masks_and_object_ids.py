# =====================================================================
# THE MET - MODULAR PROJECT SOURCE
# File: pipeline/02_dataset/validate_masks_and_object_ids.py
# Recovered from accepted Kaggle execution cell 9.
# Purpose: Corrected independent validation of images, masks, previews, dimensions, and object IDs.
# Original execution logic preserved; paths/settings may be Kaggle-specific.
# =====================================================================
# ======================================================================

# ============================================================
# THE MET - MASK VALIDATION & OBJECT ID RECONCILIATION
# Corrected independent audit
# No deletion, no modification of source files
# ============================================================

import os
import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image, ImageFile
from collections import defaultdict

ImageFile.LOAD_TRUNCATED_IMAGES = False

ROOT = Path("/kaggle/working/MET_EGYPTIAN_CENSUS_BULK")

MASTER_PATH = ROOT / "90_MASTER_DATASET" / "90_MASTER_IMAGE_DATASET.csv"

MANIFESTS = [
    ROOT / "72_BIREFNET_HR_500_FAST" / "FINAL_SEGMENTATION_MANIFEST.csv",
    ROOT / "72_BIREFNET_HR_500_FAST" / "86_BIREFNET_BATCH_501_600_MANIFEST.csv"
]

OUT = ROOT / "96_MASTER_DIAGNOSTIC_AUDIT_V2"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 75)
print("THE MET - CORRECTED MASK VALIDATION")
print("=" * 75)

# ------------------------------------------------------------
# 1. Correct object ID parser
# ------------------------------------------------------------

def parse_ids_for_audit(value):

    if value is None:
        return []

    if isinstance(value, (list, tuple, set)):
        return list(dict.fromkeys(str(x).strip() for x in value if str(x).strip()))

    if isinstance(value, float) and np.isnan(value):
        return []

    text = str(value).strip()

    if not text or text.lower() in {"nan", "none", "null"}:
        return []

    try:
        parsed = json.loads(text)

        if isinstance(parsed, list):
            return list(dict.fromkeys(str(x).strip() for x in parsed if str(x).strip()))

        if isinstance(parsed, dict):
            return list(dict.fromkeys(str(x).strip() for x in parsed.values() if str(x).strip()))

        if parsed is not None:
            return [str(parsed).strip()]

    except Exception:
        pass

    return list(dict.fromkeys(
        x.strip() for x in re.split(r"[,;|]", text.strip("[](){}'\" ")) if x.strip()
    ))


# ------------------------------------------------------------
# 2. Load master dataset
# ------------------------------------------------------------

if not MASTER_PATH.exists():
    raise FileNotFoundError(f"Master dataset not found: {MASTER_PATH}")

master = pd.read_csv(MASTER_PATH, dtype=str).fillna("")

print("\nPHASE 1 - MASTER DATASET")
print("Master records:", len(master))
print("Unique filenames:", master["filename"].nunique())

master_by_filename = {}

for _, row in master.iterrows():
    master_by_filename[row["filename"]] = row.to_dict()


# ------------------------------------------------------------
# 3. Build file index
# ------------------------------------------------------------

print("\nPHASE 2 - INDEXING EXISTING FILES")

files_by_name = defaultdict(list)

for current_root, _, filenames in os.walk(ROOT):
    for filename in filenames:
        path = Path(current_root) / filename
        files_by_name[filename].append(path)

print("Indexed files:", sum(len(v) for v in files_by_name.values()))


# ------------------------------------------------------------
# 4. Robust path resolver
# ------------------------------------------------------------

def resolve_file(value):

    if value is None:
        return None

    raw = str(value).strip()

    if not raw or raw.lower() in {"nan", "none", "null"}:
        return None

    p = Path(raw)

    candidates = [
        p,
        ROOT / p,
        Path("/kaggle/working") / p
    ]

    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except Exception:
            pass

    matches = files_by_name.get(p.name, [])

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        return matches[0]

    return None


# ------------------------------------------------------------
# 5. Safe image inspection
# Important: do not call verify() after loading/converting.
# ------------------------------------------------------------

def inspect_image(path, grayscale=False):

    result = {
        "readable": False,
        "width": None,
        "height": None,
        "format": None,
        "min_pixel": None,
        "max_pixel": None,
        "mean_pixel": None,
        "foreground_ratio": None,
        "error": ""
    }

    if path is None:
        result["error"] = "FILE_NOT_FOUND"
        return result

    try:
        with Image.open(path) as img:

            result["format"] = img.format

            # Fully decode the image
            img.load()

            result["width"], result["height"] = img.size

            if grayscale:
                array = np.asarray(img.convert("L"), dtype=np.uint8)

                result["min_pixel"] = int(array.min())
                result["max_pixel"] = int(array.max())
                result["mean_pixel"] = round(float(array.mean()), 4)

                # Soft-mask foreground estimate
                result["foreground_ratio"] = round(
                    float((array > 127).mean()), 6
                )

            result["readable"] = (
                result["width"] > 0 and result["height"] > 0
            )

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {str(e)[:250]}"

    return result


# ------------------------------------------------------------
# 6. Load both segmentation manifests
# ------------------------------------------------------------

print("\nPHASE 3 - LOADING SEGMENTATION MANIFESTS")

all_records = []

for manifest_path in MANIFESTS:

    if not manifest_path.exists():
        print("WARNING - Missing:", manifest_path.name)
        continue

    df = pd.read_csv(manifest_path, dtype=str).fillna("")

    print(manifest_path.name, "| rows:", len(df))

    for _, row in df.iterrows():

        record = row.to_dict()
        record["source_manifest"] = manifest_path.name

        all_records.append(record)

print("Total manifest records:", len(all_records))


# ------------------------------------------------------------
# 7. Validate originals, masks and previews
# ------------------------------------------------------------

print("\nPHASE 4 - VALIDATING ALL FILES")

audit_rows = []

for i, record in enumerate(all_records, start=1):

    filename = record.get("filename", "")

    mask_raw = record.get("mask_path", "")

    preview_raw = (
        record.get("preview_path", "")
        or record.get("gray_preview_path", "")
    )

    master_record = master_by_filename.get(filename, {})

    original_raw = master_record.get("original_image_path", "")

    original_path = resolve_file(original_raw)
    mask_path = resolve_file(mask_raw)
    preview_path = resolve_file(preview_raw)

    # Fallback for original image path
    if original_path is None:
        candidates = files_by_name.get(filename, [])

        for candidate in candidates:
            if "DOWNLOADED_IMAGES" in str(candidate):
                original_path = candidate
                break

    original = inspect_image(original_path)
    mask = inspect_image(mask_path, grayscale=True)
    preview = inspect_image(preview_path)

    dimensions_match = None

    if (
        original["readable"]
        and mask["readable"]
    ):
        dimensions_match = (
            original["width"] == mask["width"]
            and original["height"] == mask["height"]
        )

    ids = parse_ids_for_audit(
        record.get("object_ids", "")
        or master_record.get("object_ids_json", "")
    )

    audit_rows.append({
        "filename": filename,
        "source_manifest": record["source_manifest"],
        "object_ids": json.dumps(ids, ensure_ascii=False),
        "object_id_count": len(ids),

        "original_path_found": original_path is not None,
        "original_readable": original["readable"],
        "original_width": original["width"],
        "original_height": original["height"],

        "mask_path_found": mask_path is not None,
        "mask_readable": mask["readable"],
        "mask_width": mask["width"],
        "mask_height": mask["height"],
        "mask_min_pixel": mask["min_pixel"],
        "mask_max_pixel": mask["max_pixel"],
        "mask_mean_pixel": mask["mean_pixel"],
        "mask_foreground_ratio": mask["foreground_ratio"],
        "dimensions_match": dimensions_match,
        "mask_error": mask["error"],

        "preview_path_found": preview_path is not None,
        "preview_readable": preview["readable"],
        "preview_width": preview["width"],
        "preview_height": preview["height"],
        "preview_error": preview["error"]
    })

    if i % 250 == 0:
        print(f"Validated {i:,} / {len(all_records):,}")


# ------------------------------------------------------------
# 8. DataFrame and duplicate analysis
# ------------------------------------------------------------

audit = pd.DataFrame(audit_rows)

duplicate_groups = (
    audit.groupby("filename")
    .size()
    .reset_index(name="record_count")
)

duplicate_groups = duplicate_groups[
    duplicate_groups["record_count"] > 1
]

all_object_ids = set()

for value in audit["object_ids"]:
    all_object_ids.update(parse_ids_for_audit(value))

# ------------------------------------------------------------
# 9. Save reports
# ------------------------------------------------------------

audit_path = OUT / "102_CORRECTED_MASK_VALIDATION.csv"
duplicates_path = OUT / "103_DUPLICATE_FILENAME_GROUPS.csv"
summary_path = OUT / "104_CORRECTED_DIAGNOSTIC_SUMMARY.json"

audit.to_csv(audit_path, index=False)
duplicate_groups.to_csv(duplicates_path, index=False)

summary = {
    "manifest_records": len(audit),
    "unique_filenames": int(audit["filename"].nunique()),
    "duplicate_filename_groups": len(duplicate_groups),

    "original_files_found": int(audit["original_path_found"].sum()),
    "original_files_readable": int(audit["original_readable"].sum()),

    "mask_files_found": int(audit["mask_path_found"].sum()),
    "masks_readable": int(audit["mask_readable"].sum()),
    "masks_unreadable": int((~audit["mask_readable"]).sum()),

    "previews_found": int(audit["preview_path_found"].sum()),
    "previews_readable": int(audit["preview_readable"].sum()),

    "dimension_matches": int(
        (audit["dimensions_match"] == True).sum()
    ),
    "dimension_mismatches": int(
        (audit["dimensions_match"] == False).sum()
    ),

    "unique_object_ids": len(all_object_ids),

    "mask_errors": audit.loc[
        ~audit["mask_readable"], "mask_error"
    ].value_counts().to_dict()
}

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)


# ------------------------------------------------------------
# 10. Final report
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("CORRECTED DIAGNOSTIC RESULTS")
print("=" * 75)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nFILES SAVED:")
print(audit_path)
print(duplicates_path)
print(summary_path)

print("\nNo source images, masks, previews or manifests were modified.")
print("=" * 75)

# ======================================================================
