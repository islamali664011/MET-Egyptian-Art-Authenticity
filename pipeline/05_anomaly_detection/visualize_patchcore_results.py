# =====================================================================
# THE MET - MODULAR PROJECT SOURCE
# File: pipeline/05_anomaly_detection/visualize_patchcore_results.py
# Recovered from accepted Kaggle execution cell 16.
# Purpose: Visual inspection of original artifacts, masks, anomaly maps, and overlays.
# Original execution logic preserved; paths/settings may be Kaggle-specific.
# =====================================================================
# ======================================================================

# =====================================================================
# THE MET - PHASE 7
# PATCHCORE VISUAL ANOMALY INSPECTION
#
# Inputs:
#   Original images
#   BiRefNet masks
#   DINOv2 crop metadata
#   PatchCore anomaly scores
#   PatchCore 16x16 anomaly maps
#
# Displays:
#   1. Original artifact
#   2. Foreground segmentation mask
#   3. Spatial anomaly heatmap
#   4. Heatmap projected onto original artifact
#
# Cases:
#   All flagged TEST images
#   8 non-flagged TEST control images
#
# NO NEW INFERENCE
# NO IMAGE DOWNLOADS
# NO SOURCE FILE MODIFICATION
# =====================================================================

import os
import json
import gc
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image, ImageOps
from tqdm.auto import tqdm


# =====================================================================
# 1. PATHS
# =====================================================================

ROOT = Path(
    "/kaggle/working/MET_EGYPTIAN_CENSUS_BULK"
)

MASTER_DIR = ROOT / "90_MASTER_DATASET"

FEATURE_DIR = ROOT / "120_DINOV2_FEATURE_EXTRACTION"

PATCHCORE_DIR = ROOT / "140_PATCHCORE_ANOMALY_DETECTION"

OUTPUT_DIR = ROOT / "150_PATCHCORE_VISUAL_REVIEW"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MASTER_FILE = (
    MASTER_DIR / "112_MASTER_IMAGE_DATASET_V2.csv"
)

SCORES_FILE = (
    PATCHCORE_DIR / "143_PATCHCORE_ANOMALY_SCORES.csv"
)

MAPS_FILE = (
    PATCHCORE_DIR / "144_PATCHCORE_ANOMALY_MAPS_16X16_FP16.npy"
)

MAP_INDEX_FILE = (
    PATCHCORE_DIR / "145_PATCHCORE_MAP_INDEX.csv"
)

FEATURE_INDEX_FILE = (
    FEATURE_DIR / "122_DINOV2_FEATURE_INDEX.csv"
)

SUMMARY_FILE = (
    PATCHCORE_DIR / "146_PATCHCORE_SUMMARY.json"
)

REVIEW_BATCH_SIZE = 4

CONTROL_COUNT = 8

INPUT_RESOLUTION = 518

GRID_SIZE = 16


# =====================================================================
# 2. VALIDATE INPUTS
# =====================================================================

print("=" * 75)
print("THE MET - PATCHCORE VISUAL ANOMALY INSPECTION")
print("=" * 75)

required_files = [

    MASTER_FILE,

    SCORES_FILE,

    MAPS_FILE,

    MAP_INDEX_FILE,

    FEATURE_INDEX_FILE,

    SUMMARY_FILE

]

for path in required_files:

    if not path.exists():

        raise FileNotFoundError(
            f"Required file missing: {path}"
        )

print("All required files found.")


# =====================================================================
# 3. LOAD DATA
# =====================================================================

print("\nPHASE 1 - LOADING ANOMALY RESULTS")

master = pd.read_csv(
    MASTER_FILE,
    low_memory=False,
    keep_default_na=False
)

scores = pd.read_csv(
    SCORES_FILE,
    low_memory=False
)

maps = np.load(
    MAPS_FILE,
    mmap_mode="r"
)

map_index = pd.read_csv(
    MAP_INDEX_FILE,
    low_memory=False
)

feature_index = pd.read_csv(
    FEATURE_INDEX_FILE,
    low_memory=False,
    keep_default_na=False
)

with open(
    SUMMARY_FILE,
    "r",
    encoding="utf-8"
) as f:

    patchcore_summary = json.load(f)

print("Master image records:", len(master))
print("Anomaly score records:", len(scores))
print("Anomaly map shape:", maps.shape)
print("Map index records:", len(map_index))
print("Feature index records:", len(feature_index))


# =====================================================================
# 4. VALIDATE ARRAY ALIGNMENT
# =====================================================================

print("\nPHASE 2 - ARRAY ALIGNMENT")

if maps.ndim != 3:

    raise RuntimeError(
        f"Unexpected anomaly map shape: {maps.shape}"
    )

if maps.shape[1:] != (GRID_SIZE, GRID_SIZE):

    raise RuntimeError(
        "Anomaly maps are not 16x16."
    )

if len(scores) != maps.shape[0]:

    raise RuntimeError(
        "Anomaly score count does not match map count."
    )

if len(map_index) != maps.shape[0]:

    raise RuntimeError(
        "Map index count does not match anomaly map count."
    )

if not np.isfinite(
    np.asarray(maps[:], dtype=np.float32)
).all():

    raise RuntimeError(
        "Anomaly maps contain invalid numerical values."
    )

if not np.isfinite(
    scores["anomaly_score"].to_numpy(
        dtype=np.float64
    )
).all():

    raise RuntimeError(
        "Anomaly scores contain invalid values."
    )

print("Map/score alignment: PASSED")


# =====================================================================
# 5. RECOVER VALIDATION THRESHOLD
# =====================================================================

print("\nPHASE 3 - ANOMALY THRESHOLD")

threshold = float(
    patchcore_summary["anomaly_detection"][
        "validation_threshold"
    ]
)

print("Validation threshold:", threshold)

scores["anomaly_score"] = pd.to_numeric(
    scores["anomaly_score"],
    errors="raise"
)

scores["anomaly_map_row"] = pd.to_numeric(
    scores["anomaly_map_row"],
    errors="raise"
).astype(int)

scores["feature_row"] = pd.to_numeric(
    scores["feature_row"],
    errors="raise"
).astype(int)

if not scores["anomaly_map_row"].between(
    0, len(maps) - 1
).all():

    raise RuntimeError(
        "Anomaly map indices are outside the map array."
    )

# Recompute flags using the saved validation threshold.
scores["above_validation_threshold"] = (
    scores["anomaly_score"] > threshold
)


# =====================================================================
# 6. BUILD IMAGE LOOKUPS
# =====================================================================

print("\nPHASE 4 - BUILDING IMAGE LOOKUPS")


def normalize_id(value):

    if value is None:
        return ""

    text = str(value).strip()

    if text.lower() in {"nan", "none", "null"}:
        return ""

    return text


def normalize_filename(value):

    return Path(
        str(value).replace("\\", "/")
    ).name.casefold()


master_by_id = {}

master_by_filename = {}

for _, row in master.iterrows():

    image_id = normalize_id(
        row.get("image_id")
    )

    filename = normalize_filename(
        row.get("filename")
    )

    if image_id:
        master_by_id[image_id] = row.to_dict()

    if filename:
        master_by_filename[filename] = row.to_dict()


def resolve_existing(value):

    if value is None:
        return None

    try:

        if pd.isna(value):
            return None

    except Exception:
        pass

    p = Path(
        str(value).strip().replace("\\", "/")
    )

    if p.is_file():
        return p.resolve()

    candidate = ROOT / p

    if candidate.is_file():
        return candidate.resolve()

    # Exact filename search inside project.
    matches = list(
        ROOT.rglob(p.name)
    )

    matches = [
        x for x in matches
        if x.is_file()
    ]

    if len(matches) == 1:
        return matches[0].resolve()

    return None


# Feature index metadata keyed by feature row.
feature_index["feature_row"] = pd.to_numeric(
    feature_index["feature_row"],
    errors="raise"
).astype(int)

feature_lookup = {}

for _, row in feature_index.iterrows():

    feature_lookup[
        int(row["feature_row"])
    ] = row.to_dict()


# =====================================================================
# 7. SELECT FLAGGED TEST IMAGES
# =====================================================================

print("\nPHASE 5 - SELECTING TEST ANOMALIES")

test_scores = scores[
    scores["split"].astype(str).str.lower() == "test"
].copy()

flagged = test_scores[
    test_scores["above_validation_threshold"]
].copy()

flagged = flagged.sort_values(
    "anomaly_score",
    ascending=False
).reset_index(drop=True)

print("TEST images:", len(test_scores))

print("Flagged test images:", len(flagged))

print("Highest anomaly score:", flagged["anomaly_score"].max())

print("Lowest flagged score:", flagged["anomaly_score"].min())


# =====================================================================
# 8. SELECT NORMAL CONTROL IMAGES
# =====================================================================

print("\nPHASE 6 - SELECTING CONTROL IMAGES")

normal_controls = test_scores[
    ~test_scores["above_validation_threshold"]
].copy()

normal_controls = normal_controls.sort_values(
    "anomaly_score"
).reset_index(drop=True)

# Prefer controls from different connected components
# than the flagged test cases.

flagged_components = set(
    flagged["component_id"].astype(str)
)

independent_controls = normal_controls[
    ~normal_controls["component_id"].astype(str).isin(
        flagged_components
    )
].copy()

if len(independent_controls) >= CONTROL_COUNT:

    control_pool = independent_controls

else:

    control_pool = normal_controls

# Select controls distributed across the score range.
positions = np.linspace(
    0,
    len(control_pool) - 1,
    min(CONTROL_COUNT, len(control_pool))
).round().astype(int)

controls = (
    control_pool.iloc[positions]
    .drop_duplicates(subset=["image_id"])
    .copy()
)

print("Selected normal controls:", len(controls))


# =====================================================================
# 9. BUILD REVIEW SELECTION
# =====================================================================

print("\nPHASE 7 - PREPARING REVIEW CASES")

flagged["review_category"] = "TEST_ANOMALY"

controls["review_category"] = "TEST_CONTROL"

flagged["review_rank"] = np.arange(
    1, len(flagged) + 1
)

controls["review_rank"] = 0

review_cases = pd.concat(
    [flagged, controls],
    ignore_index=True
)

review_cases = review_cases.sort_values(
    ["review_category", "review_rank"],
    ascending=[True, True]
).reset_index(drop=True)

print("Total visual review cases:", len(review_cases))


# =====================================================================
# 10. GET PREPROCESSING CROP METADATA
# =====================================================================

print("\nPHASE 8 - RECOVERING FEATURE CROP METADATA")

crop_columns = [
    "crop_left",
    "crop_top",
    "crop_right",
    "crop_bottom"
]

for col in crop_columns:

    if col not in feature_index.columns:

        raise RuntimeError(
            f"Missing DINOv2 crop metadata: {col}"
        )

def numeric_crop_value(record, field, fallback):

    value = record.get(field, fallback)

    try:

        if pd.isna(value) or str(value).strip() == "":
            return fallback

        return int(float(value))

    except Exception:

        return fallback


# =====================================================================
# 11. HEATMAP GLOBAL NORMALIZATION
# =====================================================================

print("\nPHASE 9 - HEATMAP NORMALIZATION")

# Use one color scale across all validation and test maps.
# Do not normalize every image independently.

evaluation_maps = np.asarray(
    maps[:],
    dtype=np.float32
)

global_vmin = float(
    np.quantile(
        evaluation_maps,
        0.02
    )
)

global_vmax = float(
    np.quantile(
        evaluation_maps,
        0.99
    )
)

if global_vmax <= global_vmin:

    global_vmax = global_vmin + 1e-6

print("Heatmap minimum:", global_vmin)

print("Heatmap maximum:", global_vmax)

del evaluation_maps


# =====================================================================
# 12. IMAGE / MASK / MAP GENERATION
# =====================================================================

print("\nPHASE 10 - GENERATING VISUAL COMPARISONS")


def create_case_visuals(row):

    image_id = normalize_id(
        row["image_id"]
    )

    filename = normalize_filename(
        row["filename"]
    )

    master_record = master_by_id.get(
        image_id
    )

    if master_record is None:

        master_record = master_by_filename.get(
            filename
        )

    if master_record is None:

        raise RuntimeError(
            f"Master image not found: {filename}"
        )

    original_path = resolve_existing(
        master_record.get("original_image_path")
    )

    mask_path = resolve_existing(
        master_record.get("mask_path")
    )

    if original_path is None:

        raise FileNotFoundError(
            f"Original image missing: {filename}"
        )

    if mask_path is None:

        raise FileNotFoundError(
            f"Mask missing: {filename}"
        )

    with Image.open(original_path) as image:

        original = ImageOps.exif_transpose(
            image
        ).convert("RGB").copy()

    with Image.open(mask_path) as image:

        mask = image.convert("L").copy()

    if mask.size != original.size:

        raise RuntimeError(
            f"Image/mask dimensions differ: {filename}"
        )

    original_array = np.asarray(
        original,
        dtype=np.float32
    )

    mask_array = np.asarray(
        mask,
        dtype=np.float32
    ) / 255.0

    # ---------------------------------------------------------
    # A. GET ANOMALY MAP
    # ---------------------------------------------------------

    map_row = int(
        row["anomaly_map_row"]
    )

    anomaly_map = np.asarray(
        maps[map_row],
        dtype=np.float32
    )

    # Global normalization.
    normalized = (
        anomaly_map - global_vmin
    ) / (
        global_vmax - global_vmin
    )

    normalized = np.clip(
        normalized,
        0,
        1
    )

    # ---------------------------------------------------------
    # B. PROJECT MAP ONTO ORIGINAL IMAGE
    # ---------------------------------------------------------

    feature_row = int(
        row["feature_row"]
    )

    crop_record = feature_lookup.get(
        feature_row,
        {}
    )

    left = numeric_crop_value(
        crop_record,
        "crop_left",
        0
    )

    top = numeric_crop_value(
        crop_record,
        "crop_top",
        0
    )

    right = numeric_crop_value(
        crop_record,
        "crop_right",
        original.width
    )

    bottom = numeric_crop_value(
        crop_record,
        "crop_bottom",
        original.height
    )

    # Keep crop coordinates within image boundaries.
    left = max(0, min(left, original.width - 1))

    top = max(0, min(top, original.height - 1))

    right = max(left + 1, min(right, original.width))

    bottom = max(top + 1, min(bottom, original.height))

    crop_width = right - left
    crop_height = bottom - top

    # Recreate the exact ImageOps.contain geometry.
    dummy = Image.new(
        "RGB",
        (crop_width, crop_height),
        (128, 128, 128)
    )

    resized_dummy = ImageOps.contain(
        dummy,
        (INPUT_RESOLUTION, INPUT_RESOLUTION),
        method=Image.Resampling.LANCZOS
    )

    resized_width, resized_height = resized_dummy.size

    paste_x = (
        INPUT_RESOLUTION - resized_width
    ) // 2

    paste_y = (
        INPUT_RESOLUTION - resized_height
    ) // 2

    # Resize 16x16 heatmap to DINOv2 518x518 input canvas.
    heat_image = Image.fromarray(
        np.clip(
            normalized * 255,
            0,
            255
        ).astype(np.uint8),
        mode="L"
    )

    heat_canvas = heat_image.resize(
        (INPUT_RESOLUTION, INPUT_RESOLUTION),
        Image.Resampling.BILINEAR
    )

    # Remove the padded neutral regions.
    heat_crop = heat_canvas.crop(
        (
            paste_x,
            paste_y,
            paste_x + resized_width,
            paste_y + resized_height
        )
    )

    # Project heatmap back to the artifact crop dimensions.
    heat_crop = heat_crop.resize(
        (crop_width, crop_height),
        Image.Resampling.BILINEAR
    )

    projected_heat = np.zeros(
        (original.height, original.width),
        dtype=np.float32
    )

    projected_heat[
        top:bottom,
        left:right
    ] = (
        np.asarray(
            heat_crop,
            dtype=np.float32
        ) / 255.0
    )

    # ---------------------------------------------------------
    # C. RESTRICT VISUALIZATION TO FOREGROUND
    # ---------------------------------------------------------

    # The DINOv2 feature map was produced from the masked crop.
    # Here, the overlay is restricted to the segmented foreground.
    foreground = np.clip(
        mask_array,
        0,
        1
    )

    # Inferno heatmap.
    colored_heat = plt.get_cmap("inferno")(
        np.clip(projected_heat, 0, 1)
    )[:, :, :3]

    # Constant foreground opacity. Heat intensity is shown by color.
    alpha = (
        foreground[:, :, None] * 0.58
    )

    overlay = (
        original_array * (1 - alpha)
        + colored_heat * 255 * alpha
    )

    overlay = np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)

    # ---------------------------------------------------------
    # D. RETURN VISUALS
    # ---------------------------------------------------------

    return {

        "original": original,

        "mask": mask,

        "anomaly_map": anomaly_map,

        "overlay": Image.fromarray(overlay),

        "original_path": str(original_path),

        "mask_path": str(mask_path)

    }


# =====================================================================
# 13. SAVE SELECTION TABLE
# =====================================================================

print("\nPHASE 11 - SAVING REVIEW CASES")

selection_rows = []

visual_cache = {}

for _, row in tqdm(
    review_cases.iterrows(),
    total=len(review_cases),
    desc="Preparing review images"
):

    try:

        visuals = create_case_visuals(row)

        key = normalize_id(
            row["image_id"]
        )

        visual_cache[key] = visuals

        selection_rows.append({

            "image_id": row["image_id"],

            "filename": row["filename"],

            "review_category": row["review_category"],

            "split": row["split"],

            "anomaly_score": float(row["anomaly_score"]),

            "validation_threshold": threshold,

            "above_threshold": bool(
                row["above_validation_threshold"]
            ),

            "component_id": row["component_id"],

            "primary_object_id": row.get(
                "primary_object_id",
                ""
            ),

            "feature_row": int(row["feature_row"]),

            "anomaly_map_row": int(row["anomaly_map_row"]),

            "original_path": visuals["original_path"],

            "mask_path": visuals["mask_path"],

            "visual_status": "READY"

        })

    except Exception as exc:

        selection_rows.append({

            "image_id": row["image_id"],

            "filename": row["filename"],

            "review_category": row["review_category"],

            "split": row["split"],

            "anomaly_score": float(row["anomaly_score"]),

            "validation_threshold": threshold,

            "visual_status": "ERROR",

            "visual_error": str(exc)[:300]

        })


selection_df = pd.DataFrame(
    selection_rows
)

SELECTION_FILE = (
    OUTPUT_DIR / "150_VISUAL_REVIEW_SELECTION.csv"
)

selection_df.to_csv(
    SELECTION_FILE,
    index=False,
    encoding="utf-8-sig"
)

print(
    "Successfully prepared:",
    len(visual_cache)
)

print(
    "Visual failures:",
    len(selection_df) - len(visual_cache)
)


# =====================================================================
# 14. DISPLAY CONTACT SHEETS
# =====================================================================

print("\nPHASE 12 - DISPLAYING ANOMALY CASES")

def display_contact_sheets(
    cases,
    title_prefix,
    page_size=REVIEW_BATCH_SIZE
):

    for start in range(
        0,
        len(cases),
        page_size
    ):

        page = cases[
            start:start + page_size
        ]

        fig, axes = plt.subplots(
            len(page),
            4,
            figsize=(22, 5.2 * len(page))
        )

        if len(page) == 1:

            axes = np.expand_dims(
                axes,
                axis=0
            )

        for index, case in enumerate(page):

            row = case["row"]

            visuals = case["visuals"]

            score = float(
                row["anomaly_score"]
            )

            category = row["review_category"]

            filename = row["filename"]

            panels = [

                visuals["original"],

                visuals["mask"],

                visuals["anomaly_map"],

                visuals["overlay"]

            ]

            panel_titles = [

                "ORIGINAL ARTIFACT",

                "BIRE FNET SEGMENTATION MASK",

                "PATCHCORE 16x16 ANOMALY MAP",

                "ANOMALY OVERLAY ON ARTIFACT"

            ]

            for col in range(4):

                ax = axes[index, col]

                if col == 1:

                    ax.imshow(
                        panels[col],
                        cmap="gray",
                        vmin=0,
                        vmax=255
                    )

                elif col == 2:

                    im = ax.imshow(
                        panels[col],
                        cmap="inferno",
                        interpolation="nearest",
                        vmin=global_vmin,
                        vmax=global_vmax
                    )

                else:

                    ax.imshow(
                        panels[col]
                    )

                ax.set_title(
                    panel_titles[col],
                    fontsize=10
                )

                ax.axis("off")

            label = (
                f"{category} | "
                f"Score: {score:.5f} | "
                f"Threshold: {threshold:.5f}\n"
                f"{filename}"
            )

            axes[index, 0].set_ylabel(
                label,
                fontsize=9,
                rotation=90,
                labelpad=12
            )

        fig.suptitle(
            f"{title_prefix} "
            f"| Cases {start + 1}–{start + len(page)}",
            fontsize=16,
            fontweight="bold"
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.97]
        )

        page_number = (
            start // page_size + 1
        )

        safe_prefix = re.sub(
            r"[^A-Za-z0-9_]+",
            "_",
            title_prefix
        )

        save_path = (
            OUTPUT_DIR /
            f"151_{safe_prefix}_PAGE_{page_number:02d}.png"
        )

        fig.savefig(
            save_path,
            dpi=130,
            bbox_inches="tight"
        )

        plt.show()

        plt.close(fig)

        print("Saved:", save_path.name)


# Build presentation records.
flagged_cases = []

control_cases = []

for _, row in review_cases.iterrows():

    key = normalize_id(
        row["image_id"]
    )

    if key not in visual_cache:
        continue

    item = {

        "row": row,

        "visuals": visual_cache[key]

    }

    if row["review_category"] == "TEST_ANOMALY":

        flagged_cases.append(item)

    else:

        control_cases.append(item)


# Display all flagged test anomalies.
display_contact_sheets(
    flagged_cases,
    "TEST_ANOMALIES"
)

# Display normal controls.
display_contact_sheets(
    control_cases,
    "TEST_CONTROL_IMAGES"
)


# =====================================================================
# 15. EXPORT RANKED TEST CASES
# =====================================================================

print("\nPHASE 13 - FULL TEST SCORE RANKING")

ranked_test = test_scores.sort_values(
    "anomaly_score",
    ascending=False
).copy()

ranked_test.insert(
    0,
    "test_anomaly_rank",
    np.arange(1, len(ranked_test) + 1)
)

ranked_test["validation_threshold"] = threshold

ranked_test["anomaly_decision"] = np.where(
    ranked_test["anomaly_score"] > threshold,
    "REVIEW_REQUIRED",
    "BELOW_THRESHOLD"
)

RANKING_FILE = (
    OUTPUT_DIR / "152_COMPLETE_TEST_ANOMALY_RANKING.csv"
)

ranked_test.to_csv(
    RANKING_FILE,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================================
# 16. FINAL SUMMARY
# =====================================================================

summary = {

    "phase": "PATCHCORE VISUAL ANOMALY INSPECTION",

    "backbone": "DINOv2 ViT-B/14",

    "test_images": len(test_scores),

    "validation_threshold": threshold,

    "flagged_test_images": len(flagged),

    "selected_normal_controls": len(controls),

    "visuals_successfully_prepared": len(visual_cache),

    "visual_preparation_failures": (
        len(review_cases) - len(visual_cache)
    ),

    "flagged_case_scores": [
        float(x["row"]["anomaly_score"])
        for x in flagged_cases
    ],

    "normal_control_scores": [
        float(x["row"]["anomaly_score"])
        for x in control_cases
    ],

    "global_heatmap_min": global_vmin,

    "global_heatmap_max": global_vmax,

    "heatmap_projected_using_dinov2_crop_metadata": True,

    "foreground_overlay_applied": True,

    "source_images_modified": False,

    "source_masks_modified": False,

    "new_inference_performed": False,

    "output_directory": str(OUTPUT_DIR)

}

SUMMARY_OUTPUT = (
    OUTPUT_DIR / "153_VISUAL_REVIEW_SUMMARY.json"
)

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
# 17. FINAL REPORT
# =====================================================================

print("\n" + "=" * 75)
print("THE MET - VISUAL ANOMALY INSPECTION COMPLETED")
print("=" * 75)

for key, value in summary.items():

    print(f"{key}: {value}")

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nREVIEW SELECTION:")
print(SELECTION_FILE)

print("\nTEST ANOMALY RANKING:")
print(RANKING_FILE)

print("\nVISUAL REVIEW SUMMARY:")
print(SUMMARY_OUTPUT)

print("\nNo original image was modified.")
print("No mask was modified.")
print("No new model inference was performed.")

print("=" * 75)

gc.collect()

# ======================================================================
