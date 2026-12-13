# =====================================================================
# THE MET - MODULAR PROJECT SOURCE
# File: pipeline/05_anomaly_detection/patchcore.py
# Recovered from accepted Kaggle execution cell 15.
# Purpose: PatchCore memory bank, validation threshold, test scoring, and anomaly maps.
# Original execution logic preserved; paths/settings may be Kaggle-specific.
# =====================================================================
# ======================================================================

# =====================================================================
# THE MET - EGYPTIAN ART AUTHENTICITY PROJECT
# PHASE 6 - PATCHCORE-STYLE ANOMALY DETECTION
#
# Backbone: DINOv2 ViT-B/14 (Already Extracted)
# Input: Spatial features 16x16x768
#
# Training: 1,460 images
# Validation: 284 images
# Test: 253 images
#
# Method:
# Balanced random patch memory bank
# GPU cosine nearest-neighbor distance
# Image-level anomaly scoring
# 16x16 anomaly maps
#
# No new images.
# No DINOv2 extraction.
# No supervised forgery classification.
# =====================================================================

import os
import gc
import json
import time
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

from tqdm.auto import tqdm


# =====================================================================
# 1. CONFIGURATION
# =====================================================================

ROOT = Path(
    "/kaggle/working/MET_EGYPTIAN_CENSUS_BULK"
)

FEATURE_DIR = (
    ROOT / "120_DINOV2_FEATURE_EXTRACTION"
)

SPLIT_DIR = (
    ROOT / "130_LEAKAGE_SAFE_SPLIT"
)

SPLIT_FILE = (
    SPLIT_DIR / "130_DINOV2_LEAKAGE_SAFE_SPLIT_V2.csv"
)

SPATIAL_FILE = (
    FEATURE_DIR / "121_DINOV2_SPATIAL_FEATURES_16X16_FP16.npy"
)

GLOBAL_FILE = (
    FEATURE_DIR / "120_DINOV2_GLOBAL_FEATURES_FP16.npy"
)

OUTPUT_DIR = (
    ROOT / "140_PATCHCORE_ANOMALY_DETECTION"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MEMORY_BANK_FILE = (
    OUTPUT_DIR / "141_PATCHCORE_MEMORY_BANK_FP16.npy"
)

MEMORY_METADATA_FILE = (
    OUTPUT_DIR / "142_PATCHCORE_MEMORY_METADATA.csv"
)

SCORES_FILE = (
    OUTPUT_DIR / "143_PATCHCORE_ANOMALY_SCORES.csv"
)

MAPS_FILE = (
    OUTPUT_DIR / "144_PATCHCORE_ANOMALY_MAPS_16X16_FP16.npy"
)

MAP_INDEX_FILE = (
    OUTPUT_DIR / "145_PATCHCORE_MAP_INDEX.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR / "146_PATCHCORE_SUMMARY.json"
)


# ---------------- MODEL SETTINGS ----------------

GRID_SIZE = 16

FEATURE_DIM = 768

PATCHES_PER_IMAGE = 32

RANDOM_SEED = 42

TOP_PATCH_PERCENTAGE = 0.05

VALIDATION_THRESHOLD_PERCENTILE = 95

QUERY_BATCH_IMAGES = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

warnings.filterwarnings("ignore")


# =====================================================================
# 2. ENVIRONMENT VALIDATION
# =====================================================================

print("=" * 75)
print("THE MET - PATCHCORE ANOMALY DETECTION")
print("=" * 75)

if DEVICE.type != "cuda":

    raise RuntimeError(
        "GPU is required for this stage. "
        "Activate GPU in Kaggle."
    )

print("GPU:", torch.cuda.get_device_name(0))

print(
    "GPU Memory:",
    round(
        torch.cuda.get_device_properties(0).total_memory
        / (1024 ** 3),
        2
    ),
    "GB"
)

for path in [
    SPLIT_FILE,
    SPATIAL_FILE,
    GLOBAL_FILE
]:

    if not path.exists():
        raise FileNotFoundError(path)


# =====================================================================
# 3. LOAD SPLIT MANIFEST
# =====================================================================

print("\nPHASE 1 - DATASET LOADING")

split_df = pd.read_csv(
    SPLIT_FILE,
    low_memory=False,
    keep_default_na=False
)

required_columns = [

    "image_id",
    "filename",
    "feature_row",
    "component_id",
    "object_ids_json",
    "split"

]

for col in required_columns:

    if col not in split_df.columns:

        raise RuntimeError(
            f"Missing column in split manifest: {col}"
        )

split_df["feature_row"] = pd.to_numeric(
    split_df["feature_row"],
    errors="raise"
).astype(int)

split_df["split"] = (
    split_df["split"].astype(str).str.lower()
)

if split_df["feature_row"].duplicated().any():

    raise RuntimeError(
        "Duplicate feature_row values detected."
    )

if len(split_df) != 1997:

    raise RuntimeError(
        f"Expected 1,997 feature records; found {len(split_df)}."
    )

print("Total images:", len(split_df))

for name in ["train", "validation", "test"]:

    count = int(
        (split_df["split"] == name).sum()
    )

    print(f"{name.upper()} images:", count)


# =====================================================================
# 4. LOAD FEATURE ARRAYS
# =====================================================================

print("\nPHASE 2 - LOADING DINOV2 FEATURES")

spatial_features = np.load(
    SPATIAL_FILE,
    mmap_mode="r"
)

global_features = np.load(
    GLOBAL_FILE,
    mmap_mode="r"
)

print("Spatial feature shape:", spatial_features.shape)

print("Global feature shape:", global_features.shape)

EXPECTED_SHAPE = (
    1997,
    GRID_SIZE,
    GRID_SIZE,
    FEATURE_DIM
)

if spatial_features.shape != EXPECTED_SHAPE:

    raise RuntimeError(
        f"Unexpected spatial shape: {spatial_features.shape}"
    )

if global_features.shape != (1997, FEATURE_DIM):

    raise RuntimeError(
        "Global feature dimensions are incorrect."
    )

if not np.isfinite(
    np.asarray(spatial_features[0], dtype=np.float32)
).all():

    raise RuntimeError(
        "Invalid spatial feature values detected."
    )


# =====================================================================
# 5. VERIFY GROUP SPLIT
# =====================================================================

print("\nPHASE 3 - LEAKAGE VERIFICATION")


def get_object_ids(value):

    try:

        parsed = json.loads(value)

    except Exception:

        return []

    if not isinstance(parsed, list):
        return []

    return sorted(
        set(
            str(x).strip()
            for x in parsed
            if str(x).strip()
        )
    )


split_groups = {}

split_objects = {}

for name in ["train", "validation", "test"]:

    subset = split_df[
        split_df["split"] == name
    ]

    split_groups[name] = set(
        subset["component_id"]
    )

    object_ids = set()

    for value in subset["object_ids_json"]:

        object_ids.update(
            get_object_ids(value)
        )

    if "primary_object_id" in subset.columns:

        object_ids.update(
            str(x).strip()
            for x in subset["primary_object_id"]
            if str(x).strip()
        )

    split_objects[name] = object_ids


assert split_groups["train"].isdisjoint(
    split_groups["validation"]
)

assert split_groups["train"].isdisjoint(
    split_groups["test"]
)

assert split_groups["validation"].isdisjoint(
    split_groups["test"]
)

assert split_objects["train"].isdisjoint(
    split_objects["validation"]
)

assert split_objects["train"].isdisjoint(
    split_objects["test"]
)

assert split_objects["validation"].isdisjoint(
    split_objects["test"]
)

print("Connected component separation: PASSED")
print("Object identity separation: PASSED")


# =====================================================================
# 6. BUILD BALANCED PATCH MEMORY BANK
# =====================================================================

print("\nPHASE 4 - BUILDING REFERENCE MEMORY BANK")

train_df = split_df[
    split_df["split"] == "train"
].copy()

rng = np.random.default_rng(
    RANDOM_SEED
)

memory_vectors = []

memory_records = []

for _, row in tqdm(

    train_df.iterrows(),

    total=len(train_df),

    desc="Selecting reference patches"

):

    feature_row = int(
        row["feature_row"]
    )

    # Spatial map: 16 x 16 x 768
    image_features = np.asarray(
        spatial_features[feature_row],
        dtype=np.float32
    ).reshape(
        GRID_SIZE * GRID_SIZE,
        FEATURE_DIM
    )

    # Sample equal number of spatial patches
    # from every training image.

    selected_positions = rng.choice(

        GRID_SIZE * GRID_SIZE,

        size=PATCHES_PER_IMAGE,

        replace=False

    )

    selected_vectors = image_features[
        selected_positions
    ]

    memory_vectors.append(
        selected_vectors.astype(np.float16)
    )

    for position in selected_positions:

        memory_records.append({

            "memory_index": len(memory_records),

            "source_image_id": row["image_id"],

            "source_filename": row["filename"],

            "source_feature_row": feature_row,

            "patch_position": int(position),

            "patch_y": int(position // GRID_SIZE),

            "patch_x": int(position % GRID_SIZE)

        })


memory_bank = np.concatenate(
    memory_vectors,
    axis=0
).astype(np.float16)

expected_memory_size = (
    len(train_df) * PATCHES_PER_IMAGE
)

if memory_bank.shape != (
    expected_memory_size,
    FEATURE_DIM
):

    raise RuntimeError(
        "Memory bank shape validation failed."
    )

# Normalize for cosine similarity.
memory_bank = (
    memory_bank.astype(np.float32)
)

memory_norms = np.linalg.norm(
    memory_bank,
    axis=1,
    keepdims=True
)

memory_bank /= np.maximum(
    memory_norms,
    1e-12
)

memory_bank = memory_bank.astype(
    np.float16
)

np.save(
    MEMORY_BANK_FILE,
    memory_bank
)

memory_metadata = pd.DataFrame(
    memory_records
)

memory_metadata.to_csv(
    MEMORY_METADATA_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("Training images:", len(train_df))

print("Patches per training image:", PATCHES_PER_IMAGE)

print("Memory bank vectors:", len(memory_bank))

print("Memory bank shape:", memory_bank.shape)

print(
    "Memory bank storage MB:",
    round(
        MEMORY_BANK_FILE.stat().st_size / (1024 ** 2),
        2
    )
)


# =====================================================================
# 7. TRANSFER REFERENCE MEMORY TO GPU
# =====================================================================

print("\nPHASE 5 - GPU MEMORY BANK")

torch.backends.cuda.matmul.allow_tf32 = True

bank_tensor = torch.from_numpy(
    memory_bank.astype(np.float32)
).to(DEVICE)

bank_tensor = F.normalize(
    bank_tensor,
    p=2,
    dim=1
)

bank_transposed = bank_tensor.T.contiguous()

print("Memory bank transferred to GPU.")

print(
    "GPU memory allocated:",
    round(
        torch.cuda.memory_allocated(0)
        / (1024 ** 3),
        3
    ),
    "GB"
)


# =====================================================================
# 8. NEAREST-NEIGHBOR ANOMALY SCORING
# =====================================================================

print("\nPHASE 6 - ANOMALY DETECTION")


def score_image_batch(feature_rows):

    feature_blocks = []

    for feature_row in feature_rows:

        block = np.asarray(
            spatial_features[feature_row],
            dtype=np.float32
        )

        feature_blocks.append(block)

    # B x 16 x 16 x 768
    feature_batch = np.stack(
        feature_blocks,
        axis=0
    )

    batch_count = len(feature_rows)

    # B x 256 x 768
    query_numpy = feature_batch.reshape(
        batch_count,
        GRID_SIZE * GRID_SIZE,
        FEATURE_DIM
    )

    query = torch.from_numpy(
        query_numpy.reshape(-1, FEATURE_DIM)
    ).to(
        DEVICE,
        non_blocking=True
    )

    query = F.normalize(
        query,
        p=2,
        dim=1
    )

    # ---------------------------------------------------------
    # Cosine nearest-neighbor similarity.
    # Higher distance = more unusual relative to training bank.
    # ---------------------------------------------------------

    with torch.inference_mode():

        similarities = torch.mm(
            query,
            bank_transposed
        )

        nearest_similarity = similarities.max(
            dim=1
        ).values

        nearest_similarity = nearest_similarity.clamp(
            min=-1.0,
            max=1.0
        )

        patch_distances = (
            1.0 - nearest_similarity
        ).clamp(
            min=0.0,
            max=2.0
        )

        patch_distances = patch_distances.reshape(
            batch_count,
            GRID_SIZE * GRID_SIZE
        )

        # Mean of the most anomalous 5% of patches.
        top_k = max(
            1,
            int(
                np.ceil(
                    GRID_SIZE
                    * GRID_SIZE
                    * TOP_PATCH_PERCENTAGE
                )
            )
        )

        top_distances = torch.topk(
            patch_distances,
            k=top_k,
            dim=1
        ).values

        image_scores = top_distances.mean(
            dim=1
        )

        anomaly_maps = patch_distances.reshape(
            batch_count,
            GRID_SIZE,
            GRID_SIZE
        )

    scores = image_scores.cpu().numpy()

    maps = anomaly_maps.cpu().numpy()

    del query
    del similarities
    del nearest_similarity
    del patch_distances
    del top_distances

    return scores, maps


# =====================================================================
# 9. SCORE VALIDATION AND TEST SETS
# =====================================================================

evaluation_df = split_df[
    split_df["split"].isin(
        ["validation", "test"]
    )
].copy()

evaluation_df = evaluation_df.sort_values(
    ["split", "feature_row"]
).reset_index(drop=True)

print("Evaluation images:", len(evaluation_df))

print(
    "Validation images:",
    int(
        (evaluation_df["split"] == "validation").sum()
    )
)

print(
    "Test images:",
    int(
        (evaluation_df["split"] == "test").sum()
    )
)


score_records = []

all_anomaly_maps = []

current_batch_size = QUERY_BATCH_IMAGES

position = 0

start_time = time.time()

progress = tqdm(
    total=len(evaluation_df),
    desc="Scoring validation/test images",
    unit="image"
)

while position < len(evaluation_df):

    batch = evaluation_df.iloc[
        position:position + current_batch_size
    ]

    rows = (
        batch["feature_row"]
        .astype(int)
        .tolist()
    )

    try:

        scores, maps = score_image_batch(
            rows
        )

    except RuntimeError as exc:

        is_oom = (
            "out of memory" in str(exc).lower()
        )

        if is_oom and current_batch_size > 1:

            current_batch_size = max(
                1,
                current_batch_size // 2
            )

            torch.cuda.empty_cache()

            gc.collect()

            print(
                "\nGPU batch reduced to:",
                current_batch_size
            )

            continue

        raise

    # ---------------------------------------------------------
    # Save image-level records.
    # ---------------------------------------------------------

    for local_idx, (_, row) in enumerate(
        batch.iterrows()
    ):

        map_row = len(all_anomaly_maps)

        all_anomaly_maps.append(
            maps[local_idx].astype(np.float16)
        )

        score_records.append({

            "image_id": row["image_id"],

            "filename": row["filename"],

            "feature_row": int(row["feature_row"]),

            "component_id": row["component_id"],

            "primary_object_id": row.get(
                "primary_object_id",
                ""
            ),

            "object_ids_json": row["object_ids_json"],

            "split": row["split"],

            "anomaly_score": float(
                scores[local_idx]
            ),

            "anomaly_map_row": map_row,

            "patch_count": GRID_SIZE * GRID_SIZE,

            "top_patch_fraction": TOP_PATCH_PERCENTAGE,

            "top_patch_count": int(
                np.ceil(
                    GRID_SIZE
                    * GRID_SIZE
                    * TOP_PATCH_PERCENTAGE
                )
            )

        })

    position += len(batch)

    progress.update(
        len(batch)
    )

    elapsed = time.time() - start_time

    rate = position / max(elapsed, 1)

    progress.set_postfix({

        "images/sec": round(rate, 2),

        "batch": current_batch_size

    })

progress.close()


# =====================================================================
# 10. SAVE RAW MAPS AND SCORES
# =====================================================================

print("\nPHASE 7 - SAVING ANOMALY MAPS")

scores_df = pd.DataFrame(
    score_records
)

maps_array = np.stack(
    all_anomaly_maps,
    axis=0
).astype(np.float16)

np.save(
    MAPS_FILE,
    maps_array
)

scores_df.to_csv(
    SCORES_FILE,
    index=False,
    encoding="utf-8-sig"
)

map_index = scores_df[[
    "anomaly_map_row",
    "image_id",
    "filename",
    "feature_row",
    "split"
]].copy()

map_index.to_csv(
    MAP_INDEX_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("Score records:", len(scores_df))

print("Anomaly map shape:", maps_array.shape)


# =====================================================================
# 11. VALIDATION THRESHOLD
# =====================================================================

print("\nPHASE 8 - VALIDATION CALIBRATION")

validation_scores = scores_df.loc[
    scores_df["split"] == "validation",
    "anomaly_score"
].to_numpy(dtype=np.float64)

test_scores = scores_df.loc[
    scores_df["split"] == "test",
    "anomaly_score"
].to_numpy(dtype=np.float64)

if len(validation_scores) == 0 or len(test_scores) == 0:

    raise RuntimeError(
        "Validation or test score records are missing."
    )

# Threshold is estimated only from validation data.
threshold = float(
    np.quantile(
        validation_scores,
        VALIDATION_THRESHOLD_PERCENTILE / 100.0
    )
)

scores_df["validation_threshold"] = threshold

scores_df["above_validation_threshold"] = (
    scores_df["anomaly_score"] > threshold
)

scores_df.to_csv(
    SCORES_FILE,
    index=False,
    encoding="utf-8-sig"
)

validation_flagged = int(
    (
        validation_scores > threshold
    ).sum()
)

test_flagged = int(
    (
        test_scores > threshold
    ).sum()
)

print(
    "Validation percentile:",
    VALIDATION_THRESHOLD_PERCENTILE
)

print(
    "Validation-derived threshold:",
    threshold
)

print(
    "Validation above threshold:",
    f"{validation_flagged}/{len(validation_scores)}"
)

print(
    "Test above threshold:",
    f"{test_flagged}/{len(test_scores)}"
)


# =====================================================================
# 12. SCORE DISTRIBUTION
# =====================================================================

def score_statistics(values):

    return {

        "count": int(len(values)),

        "minimum": float(np.min(values)),

        "maximum": float(np.max(values)),

        "mean": float(np.mean(values)),

        "median": float(np.median(values)),

        "std": float(np.std(values)),

        "p90": float(np.quantile(values, 0.90)),

        "p95": float(np.quantile(values, 0.95)),

        "p99": float(np.quantile(values, 0.99))

    }


# =====================================================================
# 13. SAVE FINAL SUMMARY
# =====================================================================

print("\nPHASE 9 - FINAL VALIDATION")

all_scores_finite = bool(
    np.isfinite(
        scores_df["anomaly_score"].to_numpy()
    ).all()
)

all_maps_finite = bool(
    np.isfinite(maps_array).all()
)

memory_size_gb = (
    MEMORY_BANK_FILE.stat().st_size
    / (1024 ** 3)
)

maps_size_gb = (
    MAPS_FILE.stat().st_size
    / (1024 ** 3)
)

elapsed_minutes = (
    time.time() - start_time
) / 60


summary = {

    "project":
        "THE MET EGYPTIAN ART ANOMALY DETECTION",

    "phase":
        "PATCHCORE-STYLE ANOMALY DETECTION",

    "backbone":
        "DINOv2 ViT-B/14",

    "feature_source":
        "121_DINOV2_SPATIAL_FEATURES_16X16_FP16.npy",

    "training_images":
        int(len(train_df)),

    "validation_images":
        int(len(validation_scores)),

    "test_images":
        int(len(test_scores)),

    "memory_bank": {

        "sampling_method":
            "Balanced random spatial patch sampling",

        "patches_per_training_image":
            PATCHES_PER_IMAGE,

        "total_reference_patches":
            int(len(memory_bank)),

        "feature_dimension":
            FEATURE_DIM,

        "shape":
            list(memory_bank.shape),

        "storage_GB":
            round(memory_size_gb, 5)

    },

    "anomaly_detection": {

        "distance_metric":
            "Cosine nearest-neighbor distance",

        "scored_patch_count":
            GRID_SIZE * GRID_SIZE,

        "image_score":
            "Mean of top 5% highest patch distances",

        "anomaly_map_shape":
            [GRID_SIZE, GRID_SIZE],

        "validation_threshold_percentile":
            VALIDATION_THRESHOLD_PERCENTILE,

        "validation_threshold":
            threshold,

        "validation_above_threshold":
            validation_flagged,

        "test_above_threshold":
            test_flagged

    },

    "validation_score_statistics":
        score_statistics(validation_scores),

    "test_score_statistics":
        score_statistics(test_scores),

    "all_scores_finite":
        all_scores_finite,

    "all_anomaly_maps_finite":
        all_maps_finite,

    "elapsed_minutes":
        round(elapsed_minutes, 2),

    "supervised_authenticity_training":
        False,

    "forgery_ground_truth_available":
        False,

    "interpretation":
        "Higher scores indicate greater visual deviation "
        "from the reference training memory bank. "
        "Scores are anomaly indicators, not forgery probabilities.",

    "output_directory":
        str(OUTPUT_DIR)

}

with open(
    SUMMARY_FILE,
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
# 14. FINAL REPORT
# =====================================================================

print("\n" + "=" * 75)

print("THE MET - PATCHCORE ANOMALY DETECTION COMPLETED")

print("=" * 75)

print("Backbone: DINOv2 ViT-B/14")

print("Training images:", len(train_df))

print("Memory bank vectors:", len(memory_bank))

print("Validation images:", len(validation_scores))

print("Test images:", len(test_scores))

print("Validation threshold:", threshold)

print("Validation anomalies:", validation_flagged)

print("Test anomalies:", test_flagged)

print(
    "All scores finite:",
    all_scores_finite
)

print(
    "All maps finite:",
    all_maps_finite
)

print(
    "Elapsed minutes:",
    round(elapsed_minutes, 2)
)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nOUTPUT FILES:")

print(MEMORY_BANK_FILE)

print(MEMORY_METADATA_FILE)

print(SCORES_FILE)

print(MAPS_FILE)

print(MAP_INDEX_FILE)

print(SUMMARY_FILE)

print("\nIMPORTANT:")

print("- Training patches alone built the reference memory.")

print("- Validation data calibrated the initial threshold.")

print("- Test data was not used to set the threshold.")

print("- No image was downloaded.")

print("- No DINOv2 feature extraction was repeated.")

print("- Anomaly scores are not authenticity probabilities.")

print("=" * 75)

gc.collect()

torch.cuda.empty_cache()

# ======================================================================
