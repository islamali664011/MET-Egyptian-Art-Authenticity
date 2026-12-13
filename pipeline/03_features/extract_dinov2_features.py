# =====================================================================
# THE MET - MODULAR PROJECT SOURCE
# File: pipeline/03_features/extract_dinov2_features.py
# Recovered from accepted Kaggle execution cell 12.
# Purpose: DINOv2 ViT-B/14 global and spatial feature extraction.
# Original execution logic preserved; paths/settings may be Kaggle-specific.
# =====================================================================
# ======================================================================

# =====================================================================
# THE MET - EGYPTIAN ART AUTHENTICITY PROJECT
# PHASE 5 - DINOV2 ADVANCED FEATURE EXTRACTION
#
# Backbone: DINOv2 ViT-B/14 (Pretrained)
# Input: 1,997 verified foreground-segmented images
# Input preparation: Original image + BiRefNet soft mask
#
# FEATURES:
#   1. Global CLS embeddings: 768 dimensions
#   2. Spatial patch embeddings: 16 x 16 x 768
#   3. Foreground cropping and neutral background
#   4. FP16 storage
#   5. Automatic checkpoint recovery
#   6. GPU batch inference
#   7. Object ID association
#
# NO NEW IMAGE DOWNLOADS
# NO NEW SEGMENTATION
# NO ORIGINAL IMAGE MODIFICATION
# NO ORIGINAL IMAGE DELETION
# =====================================================================

import os
import gc
import re
import json
import time
import hashlib
import warnings
import shutil

from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F

from PIL import Image, ImageOps

from torch.utils.data import (
    Dataset,
    DataLoader,
    Subset
)

from tqdm.auto import tqdm


# =====================================================================
# 1. CONFIGURATION
# =====================================================================

ROOT = Path(
    "/kaggle/working/MET_EGYPTIAN_CENSUS_BULK"
)

MASTER_DIR = ROOT / "90_MASTER_DATASET"

MASTER_FILE = (
    MASTER_DIR / "116_TRAINING_READY_MASTER_V2.csv"
)

OUTPUT_DIR = (
    ROOT / "120_DINOV2_FEATURE_EXTRACTION"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Output arrays

CLS_PATH = (
    OUTPUT_DIR / "120_DINOV2_GLOBAL_FEATURES_FP16.npy"
)

SPATIAL_PATH = (
    OUTPUT_DIR / "121_DINOV2_SPATIAL_FEATURES_16X16_FP16.npy"
)

INDEX_PATH = (
    OUTPUT_DIR / "122_DINOV2_FEATURE_INDEX.csv"
)

CHECKPOINT_PATH = (
    OUTPUT_DIR / "123_DINOV2_EXTRACTION_CHECKPOINT.json"
)

ERROR_PATH = (
    OUTPUT_DIR / "124_DINOV2_EXTRACTION_ERRORS.csv"
)

READY_INDEX_PATH = (
    OUTPUT_DIR / "125_DINOV2_SUCCESSFUL_FEATURES.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR / "126_DINOV2_EXTRACTION_SUMMARY.json"
)


# Model configuration

MODEL_NAME = "dinov2_vitb14"

IMAGE_SIZE = 518

PATCH_GRID_SIZE = 16

FEATURE_DIM = 768

PATCH_SIZE = 14

# Processing configuration

NUM_WORKERS = 2

CHECKPOINT_EVERY = 100

# Image foreground processing

FOREGROUND_THRESHOLD = 16

CROP_PADDING_RATIO = 0.08

NEUTRAL_BACKGROUND = (128, 128, 128)

# FP16 is used for stored features.
FEATURE_DTYPE = np.float16

warnings.filterwarnings(
    "ignore",
    category=Image.DecompressionBombWarning
)


# =====================================================================
# 2. INITIAL ENVIRONMENT
# =====================================================================

print("=" * 75)
print("THE MET - DINOV2 FEATURE EXTRACTION")
print("=" * 75)

if not MASTER_FILE.exists():

    raise FileNotFoundError(
        f"Training master dataset not found: {MASTER_FILE}"
    )

if not torch.cuda.is_available():

    raise RuntimeError(
        "GPU is not available. Activate GPU in Kaggle."
    )

device = torch.device("cuda")

gpu = torch.cuda.get_device_properties(0)

gpu_name = torch.cuda.get_device_name(0)

gpu_memory = gpu.total_memory / (1024 ** 3)

print("GPU:", gpu_name)

print("GPU memory:", round(gpu_memory, 2), "GB")

if gpu_memory >= 24:
    BATCH_SIZE = 8
elif gpu_memory >= 14:
    BATCH_SIZE = 4
else:
    BATCH_SIZE = 2

print("Initial batch size:", BATCH_SIZE)

print("Image resolution:", IMAGE_SIZE)

print(
    "Spatial grid:",
    f"{PATCH_GRID_SIZE} x {PATCH_GRID_SIZE}"
)


# =====================================================================
# 3. LOAD TRAINING-READY MASTER DATASET
# =====================================================================

print("\nPHASE 1 - DATASET LOADING")

master = pd.read_csv(
    MASTER_FILE,
    low_memory=False,
    keep_default_na=False
)

if master.empty:

    raise RuntimeError(
        "Training master dataset is empty."
    )

required_columns = [
    "filename",
    "image_id",
    "original_image_path",
    "mask_path",
    "object_ids_json",
    "master_status"
]

for column in required_columns:

    if column not in master.columns:

        raise RuntimeError(
            f"Required master column missing: {column}"
        )

# Only READY records are eligible.
master = master[
    master["master_status"].astype(str) == "READY"
].copy()

master = master.reset_index(drop=True)

if master.empty:

    raise RuntimeError(
        "There are no READY images in the master dataset."
    )

if master["image_id"].duplicated().any():

    raise RuntimeError(
        "Duplicate image IDs found in the training master."
    )

print("Ready images:", f"{len(master):,}")

print(
    "Distinct primary object IDs:",
    master["primary_object_id"].nunique()
)


# =====================================================================
# 4. RESOLVE IMAGE AND MASK PATHS
# =====================================================================

print("\nPHASE 2 - PATH VALIDATION")

def resolve_path(value):

    raw = str(value).strip()

    if not raw:
        return None

    p = Path(
        raw.replace("\\", "/")
    )

    if p.is_file():
        return str(p.resolve())

    candidate = ROOT / p

    if candidate.is_file():
        return str(candidate.resolve())

    return None


image_paths = []
mask_paths = []

for _, row in master.iterrows():

    original_path = resolve_path(
        row["original_image_path"]
    )

    mask_path = resolve_path(
        row["mask_path"]
    )

    if original_path is None:

        raise FileNotFoundError(
            f"Original image missing: {row['filename']}"
        )

    if mask_path is None:

        raise FileNotFoundError(
            f"Segmentation mask missing: {row['filename']}"
        )

    image_paths.append(original_path)

    mask_paths.append(mask_path)

print("Resolved original images:", len(image_paths))

print("Resolved masks:", len(mask_paths))

master["resolved_image_path"] = image_paths

master["resolved_mask_path"] = mask_paths


# =====================================================================
# 5. DATASET FINGERPRINT
# =====================================================================

print("\nPHASE 3 - DATASET FINGERPRINT")

fingerprint_items = []

for index in range(len(master)):

    original_path = image_paths[index]

    mask_path = mask_paths[index]

    item = (

        str(master.iloc[index]["image_id"])

        + "|"

        + str(Path(original_path).stat().st_size)

        + "|"

        + str(Path(mask_path).stat().st_size)

        + "|"

        + str(master.iloc[index]["object_ids_json"])

    )

    fingerprint_items.append(item)


dataset_fingerprint = hashlib.sha256(

    "\n".join(fingerprint_items).encode("utf-8")

).hexdigest()

TOTAL_IMAGES = len(master)

print("Dataset fingerprint:", dataset_fingerprint[:20])

print("Total input images:", TOTAL_IMAGES)


# =====================================================================
# 6. FOREGROUND-ONLY DATASET
# =====================================================================

print("\nPHASE 4 - FOREGROUND PREPROCESSING")


IMAGE_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

IMAGE_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


class EgyptianArtifactDataset(Dataset):

    def __init__(
        self,
        original_paths,
        mask_paths
    ):

        self.original_paths = original_paths

        self.mask_paths = mask_paths

    def __len__(self):

        return len(self.original_paths)

    def __getitem__(self, index):

        original_path = self.original_paths[index]

        mask_path = self.mask_paths[index]

        try:

            # ---------------------------------------------------------
            # LOAD ORIGINAL
            # ---------------------------------------------------------

            with Image.open(original_path) as source:

                original = source.convert("RGB").copy()

            # ---------------------------------------------------------
            # LOAD BIRE FNET SOFT MASK
            # ---------------------------------------------------------

            with Image.open(mask_path) as source_mask:

                mask = source_mask.convert("L").copy()

            if original.size != mask.size:

                raise ValueError(
                    "Original image and mask dimensions do not match."
                )

            original_width, original_height = original.size

            mask_array = np.asarray(
                mask,
                dtype=np.uint8
            )

            # ---------------------------------------------------------
            # FOREGROUND BOUNDING BOX
            # ---------------------------------------------------------

            foreground = (
                mask_array >= FOREGROUND_THRESHOLD
            )

            ys, xs = np.where(foreground)

            if len(xs) == 0:

                raise ValueError(
                    "Foreground mask is empty."
                )

            x_min = int(xs.min())

            x_max = int(xs.max()) + 1

            y_min = int(ys.min())

            y_max = int(ys.max()) + 1

            box_width = x_max - x_min

            box_height = y_max - y_min

            padding = max(

                8,

                int(
                    max(box_width, box_height)
                    * CROP_PADDING_RATIO
                )

            )

            left = max(
                0,
                x_min - padding
            )

            top = max(
                0,
                y_min - padding
            )

            right = min(
                original_width,
                x_max + padding
            )

            bottom = min(
                original_height,
                y_max + padding
            )

            crop_box = (
                left,
                top,
                right,
                bottom
            )

            # ---------------------------------------------------------
            # APPLY SOFT MASK TO ORIGINAL IMAGE
            # ---------------------------------------------------------

            object_crop = original.crop(
                crop_box
            )

            mask_crop = mask.crop(
                crop_box
            )

            neutral_background = Image.new(
                "RGB",
                object_crop.size,
                NEUTRAL_BACKGROUND
            )

            foreground_image = Image.composite(

                object_crop,

                neutral_background,

                mask_crop

            )

            # ---------------------------------------------------------
            # RESIZE WITHOUT DISTORTING OBJECT PROPORTIONS
            # ---------------------------------------------------------

            resized = ImageOps.contain(

                foreground_image,

                (IMAGE_SIZE, IMAGE_SIZE),

                method=Image.Resampling.LANCZOS

            )

            canvas = Image.new(

                "RGB",

                (IMAGE_SIZE, IMAGE_SIZE),

                NEUTRAL_BACKGROUND

            )

            paste_x = (
                IMAGE_SIZE - resized.width
            ) // 2

            paste_y = (
                IMAGE_SIZE - resized.height
            ) // 2

            canvas.paste(
                resized,
                (paste_x, paste_y)
            )

            # ---------------------------------------------------------
            # NORMALIZATION
            # ---------------------------------------------------------

            array = np.asarray(
                canvas,
                dtype=np.float32
            ) / 255.0

            array = (
                array - IMAGE_MEAN
            ) / IMAGE_STD

            tensor = torch.from_numpy(

                np.ascontiguousarray(
                    array.transpose(2, 0, 1)
                )

            )

            foreground_ratio = float(
                foreground.mean()
            )

            metadata = {

                "crop_left": left,

                "crop_top": top,

                "crop_right": right,

                "crop_bottom": bottom,

                "original_width": original_width,

                "original_height": original_height,

                "foreground_ratio": foreground_ratio

            }

            return index, tensor, metadata, ""

        except Exception as exc:

            return (
                index,
                None,
                {},
                str(exc)[:500]
            )


dataset = EgyptianArtifactDataset(
    image_paths,
    mask_paths
)


# =====================================================================
# 7. CUSTOM BATCH COLLATION
# =====================================================================

def safe_collate(samples):

    all_indices = [
        sample[0]
        for sample in samples
    ]

    valid_samples = [
        sample
        for sample in samples
        if sample[1] is not None
    ]

    failed_samples = [
        sample
        for sample in samples
        if sample[1] is None
    ]

    if valid_samples:

        valid_indices = [
            sample[0]
            for sample in valid_samples
        ]

        images = torch.stack([
            sample[1]
            for sample in valid_samples
        ])

        metadata = [
            sample[2]
            for sample in valid_samples
        ]

    else:

        valid_indices = []

        images = None

        metadata = []

    errors = [

        {
            "index": sample[0],

            "error": sample[3]

        }

        for sample in failed_samples

    ]

    return (
        all_indices,
        valid_indices,
        images,
        metadata,
        errors
    )


# =====================================================================
# 8. LOAD PRETRAINED DINOV2
# =====================================================================

print("\nPHASE 5 - LOADING DINOV2")

print("Model:", MODEL_NAME)

print(
    "Loading official Meta DINOv2 backbone..."
)

try:

    model = torch.hub.load(

        "facebookresearch/dinov2",

        MODEL_NAME

    )

except Exception as exc:

    raise RuntimeError(

        "DINOv2 loading failed. "

        "Enable Kaggle Internet and retry.\n"

        f"Original error: {exc}"

    ) from exc


model = model.to(device)

model.eval()

actual_feature_dim = int(
    model.num_features
)

if actual_feature_dim != FEATURE_DIM:

    raise RuntimeError(

        f"Unexpected feature dimension: {actual_feature_dim}"

    )

print("Model loaded successfully.")

print("Feature dimension:", actual_feature_dim)

print("Model parameters are frozen.")

print(
    "Note: this stage extracts pretrained features; "
    "it does not fine-tune the backbone."
)


# =====================================================================
# 9. CHECKPOINT VALIDATION
# =====================================================================

print("\nPHASE 6 - CHECKPOINT RECOVERY")

settings = {

    "dataset_fingerprint": dataset_fingerprint,

    "model_name": MODEL_NAME,

    "image_size": IMAGE_SIZE,

    "patch_grid_size": PATCH_GRID_SIZE,

    "feature_dimension": FEATURE_DIM,

    "dtype": "float16",

    "total_images": TOTAL_IMAGES

}

start_index = 0


if CHECKPOINT_PATH.exists():

    with open(
        CHECKPOINT_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        saved_checkpoint = json.load(f)

    for key, expected in settings.items():

        if saved_checkpoint.get(key) != expected:

            raise RuntimeError(
                f"Checkpoint mismatch: {key}. "
                "Existing features were preserved."
            )

    start_index = int(
        saved_checkpoint["next_index"]
    )

    print(
        "Resuming from image index:",
        start_index
    )

else:

    existing_files = [
        CLS_PATH,
        SPATIAL_PATH
    ]

    if any(path.exists() for path in existing_files):

        raise RuntimeError(
            "Feature arrays already exist without a matching checkpoint. "
            "Stopping to prevent accidental overwrite."
        )

    print("Starting a new feature extraction run.")


if not 0 <= start_index <= TOTAL_IMAGES:

    raise RuntimeError(
        "Invalid checkpoint index."
    )


# =====================================================================
# 10. FEATURE STORAGE
# =====================================================================

print("\nPHASE 7 - FEATURE ARRAY INITIALIZATION")


CLS_SHAPE = (
    TOTAL_IMAGES,
    FEATURE_DIM
)

SPATIAL_SHAPE = (
    TOTAL_IMAGES,
    PATCH_GRID_SIZE,
    PATCH_GRID_SIZE,
    FEATURE_DIM
)


def create_feature_array(path, shape, mode):

    if mode == "r+":

        array = np.load(
            path,
            mmap_mode="r+"
        )

        if array.shape != shape:
            raise RuntimeError(
                f"Incorrect feature array shape: {path}"
            )

        if array.dtype != np.float16:
            raise RuntimeError(
                f"Incorrect feature array dtype: {path}"
            )

        return array

    array = np.lib.format.open_memmap(

        path,

        mode="w+",

        dtype=np.float16,

        shape=shape

    )

    array[:] = 0

    array.flush()

    return array


available_disk = shutil.disk_usage(
    "/kaggle/working"
).free / (1024 ** 3)

estimated_storage = (

    np.prod(CLS_SHAPE)

    +

    np.prod(SPATIAL_SHAPE)

) * 2 / (1024 ** 3)

print("Expected feature storage:", round(estimated_storage, 3), "GiB")

print("Available disk:", round(available_disk, 2), "GiB")

if available_disk < estimated_storage + 1:

    raise RuntimeError(
        "Insufficient free disk space for feature extraction."
    )


array_mode = (
    "r+" if CHECKPOINT_PATH.exists()
    else "w+"
)

cls_array = create_feature_array(
    CLS_PATH,
    CLS_SHAPE,
    array_mode
)

spatial_array = create_feature_array(
    SPATIAL_PATH,
    SPATIAL_SHAPE,
    array_mode
)


# =====================================================================
# 11. FEATURE INDEX
# =====================================================================

print("\nPHASE 8 - BUILDING FEATURE INDEX")


INDEX_METADATA_COLUMNS = [

    "image_id",

    "filename",

    "original_image_path",

    "mask_path",

    "object_ids_json",

    "primary_object_id",

    "object_count",

    "object_mapping_source"

]

for col in INDEX_METADATA_COLUMNS:

    if col not in master.columns:

        master[col] = ""


if INDEX_PATH.exists() and CHECKPOINT_PATH.exists():

    index_df = pd.read_csv(
        INDEX_PATH,
        low_memory=False,
        keep_default_na=False
    )

    if len(index_df) != TOTAL_IMAGES:

        raise RuntimeError(
            "Existing feature index row count does not match dataset."
        )

else:

    index_df = master[
        INDEX_METADATA_COLUMNS
    ].copy()

    index_df.insert(
        0,
        "feature_row",
        np.arange(TOTAL_IMAGES)
    )

    index_df["feature_status"] = "PENDING"

    index_df["crop_left"] = ""

    index_df["crop_top"] = ""

    index_df["crop_right"] = ""

    index_df["crop_bottom"] = ""

    index_df["foreground_ratio"] = ""

    index_df["feature_error"] = ""


# Preserve exact index order.
if not np.array_equal(
    index_df["image_id"].astype(str).values,
    master["image_id"].astype(str).values
):

    raise RuntimeError(
        "Feature index order does not match source master dataset."
    )


# =====================================================================
# 12. CHECKPOINT WRITER
# =====================================================================

def save_checkpoint(next_index):

    cls_array.flush()

    spatial_array.flush()

    # Save current feature index atomically.
    temporary_index = INDEX_PATH.with_suffix(
        ".tmp.csv"
    )

    index_df.to_csv(
        temporary_index,
        index=False,
        encoding="utf-8-sig"
    )

    os.replace(
        temporary_index,
        INDEX_PATH
    )

    # Save errors table.
    errors_df = index_df[
        index_df["feature_status"].astype(str).str.startswith("ERROR")
    ].copy()

    errors_df.to_csv(
        ERROR_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    checkpoint = {

        **settings,

        "next_index": int(next_index),

        "updated_at": time.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    }

    temporary_checkpoint = CHECKPOINT_PATH.with_suffix(
        ".tmp"
    )

    with open(
        temporary_checkpoint,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            checkpoint,
            f,
            ensure_ascii=False,
            indent=4
        )

    os.replace(
        temporary_checkpoint,
        CHECKPOINT_PATH
    )


# =====================================================================
# 13. DINOV2 FEATURE EXTRACTION FUNCTION
# =====================================================================

def extract_features(batch):

    with torch.inference_mode():

        if device.type == "cuda":

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                output = model.forward_features(
                    batch
                )

        else:

            output = model.forward_features(
                batch
            )

        if not isinstance(output, dict):

            raise RuntimeError(
                "Unexpected DINOv2 forward_features output."
            )

        if (
            "x_norm_clstoken" not in output
            or "x_norm_patchtokens" not in output
        ):

            raise RuntimeError(
                "Required DINOv2 feature tokens are missing."
            )

        # ---------------------------------------------------------
        # A. GLOBAL CLS FEATURES
        # ---------------------------------------------------------

        cls_features = output[
            "x_norm_clstoken"
        ].float()

        cls_features = F.normalize(
            cls_features,
            p=2,
            dim=-1
        )

        # ---------------------------------------------------------
        # B. SPATIAL PATCH TOKENS
        # ---------------------------------------------------------

        patch_tokens = output["x_norm_patchtokens"].float()

        batch_size, number_of_patches, dimension = (
            patch_tokens.shape
        )

        if dimension != FEATURE_DIM:

            raise RuntimeError(
                f"Unexpected patch dimension: {dimension}"
            )

        grid_side = int(
            round(number_of_patches ** 0.5)
        )

        if grid_side * grid_side != number_of_patches:

            raise RuntimeError(
                f"Unexpected patch token count: {number_of_patches}"
            )

        # Preserve the pretrained DINOv2 normalized patch descriptors.
        patch_tokens = output["x_norm_patchtokens"].float()

        patch_tokens = F.normalize(
            patch_tokens,
            p=2,
            dim=-1
        )

        patch_map = patch_tokens.transpose(
            1,
            2
        ).reshape(

            batch_size,

            FEATURE_DIM,

            grid_side,

            grid_side

        )

        # Spatial reduction:
        # 37 x 37 patch map -> 16 x 16 spatial map.
        # Keeps local regions instead of averaging the whole image.

        spatial = F.adaptive_avg_pool2d(

            patch_map,

            output_size=(

                PATCH_GRID_SIZE,

                PATCH_GRID_SIZE

            )

        )

        spatial = F.normalize(
            spatial,
            p=2,
            dim=1
        )

        spatial = spatial.permute(
            0,
            2,
            3,
            1
        ).contiguous()

    return (
        cls_features,
        spatial
    )


# =====================================================================
# 14. WRITE FEATURES AND HANDLE GPU MEMORY
# =====================================================================

def process_feature_batch(indices, images):

    if len(indices) == 0:
        return

    images = images.to(
        device,
        non_blocking=True
    )

    try:

        cls_features, spatial_features = extract_features(
            images
        )

        cls_numpy = (
            cls_features.cpu()
            .numpy()
            .astype(np.float16)
        )

        spatial_numpy = (
            spatial_features.cpu()
            .numpy()
            .astype(np.float16)
        )

        for local_index, global_index in enumerate(indices):

            cls_array[global_index] = cls_numpy[local_index]

            spatial_array[global_index] = spatial_numpy[local_index]

            index_df.at[
                global_index,
                "feature_status"
            ] = "OK"

        del cls_features
        del spatial_features
        del cls_numpy
        del spatial_numpy

    except RuntimeError as exc:

        error_text = str(exc).lower()

        is_oom = (
            "out of memory" in error_text
            or "cuda error" in error_text
        )

        if not is_oom:
            raise

        if device.type == "cuda":
            torch.cuda.empty_cache()

        gc.collect()

        if len(indices) > 1:

            # Automatically divide the current batch.
            midpoint = len(indices) // 2

            process_feature_batch(
                indices[:midpoint],
                images[:midpoint]
            )

            process_feature_batch(
                indices[midpoint:],
                images[midpoint:]
            )

        else:

            global_index = indices[0]

            index_df.at[
                global_index,
                "feature_status"
            ] = "ERROR_GPU_MEMORY"

            index_df.at[
                global_index,
                "feature_error"
            ] = str(exc)[:500]

    finally:

        del images


# =====================================================================
# 15. CREATE RESUMABLE DATA LOADER
# =====================================================================

print("\nPHASE 9 - PREPARING DATALOADER")

remaining_indices = list(
    range(start_index, TOTAL_IMAGES)
)

remaining_subset = Subset(
    dataset,
    remaining_indices
)

loader = DataLoader(

    remaining_subset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=NUM_WORKERS,

    pin_memory=True,

    persistent_workers=(NUM_WORKERS > 0),

    collate_fn=safe_collate

)

print("Remaining images:", len(remaining_indices))

print("Batch size:", BATCH_SIZE)

print("Number of batches:", len(loader))


# =====================================================================
# 16. EXECUTE FEATURE EXTRACTION
# =====================================================================

print("\nPHASE 10 - EXTRACTING GLOBAL AND SPATIAL FEATURES")

started_at = time.time()

last_checkpoint = start_index

processed_batches = 0

successful_this_run = 0

failed_this_run = 0


if start_index < TOTAL_IMAGES:

    progress = tqdm(
        loader,
        total=len(loader),
        desc="DINOv2 feature extraction"
    )

    for (
        all_indices,
        valid_indices,
        images,
        metadata,
        preprocessing_errors
    ) in progress:

        # ---------------------------------------------------------
        # A. LOG PREPROCESSING ERRORS
        # ---------------------------------------------------------

        for error in preprocessing_errors:

            idx = error["index"]

            index_df.at[
                idx,
                "feature_status"
            ] = "ERROR_PREPROCESSING"

            index_df.at[
                idx,
                "feature_error"
            ] = error["error"]

            failed_this_run += 1

        # ---------------------------------------------------------
        # B. SAVE CROP METADATA
        # ---------------------------------------------------------

        for idx, meta in zip(
            valid_indices,
            metadata
        ):

            for source_key, destination_key in [

                ("crop_left", "crop_left"),

                ("crop_top", "crop_top"),

                ("crop_right", "crop_right"),

                ("crop_bottom", "crop_bottom"),

                ("foreground_ratio", "foreground_ratio")

            ]:

                index_df.at[
                    idx,
                    destination_key
                ] = meta[source_key]

        # ---------------------------------------------------------
        # C. EXTRACT DINOv2 FEATURES
        # ---------------------------------------------------------

        if images is not None and len(valid_indices) > 0:

            process_feature_batch(
                valid_indices,
                images
            )

            successful_now = sum(

                index_df.loc[
                    valid_indices,
                    "feature_status"
                ].astype(str).eq("OK")

            )

            successful_this_run += successful_now

            failed_now = sum(

                index_df.loc[
                    valid_indices,
                    "feature_status"
                ].astype(str).str.startswith("ERROR")

            )

            failed_this_run += failed_now

        processed_batches += 1

        # ---------------------------------------------------------
        # D. GLOBAL PROGRESS
        # ---------------------------------------------------------

        next_index = max(all_indices) + 1

        completed_count = int(
            index_df["feature_status"].isin(
                ["OK", "ERROR_PREPROCESSING", "ERROR_GPU_MEMORY"]
            ).sum()
        )

        elapsed = time.time() - started_at

        speed = (
            completed_count - start_index
        ) / max(elapsed, 1)

        remaining = TOTAL_IMAGES - completed_count

        eta_minutes = (
            remaining / max(speed, 0.001) / 60
        )

        progress.set_postfix({

            "completed": completed_count,

            "success": int(
                index_df["feature_status"].eq("OK").sum()
            ),

            "errors": int(
                index_df["feature_status"].astype(str).str.startswith("ERROR").sum()
            ),

            "images/sec": round(speed, 2),

            "ETA_min": round(eta_minutes, 1)

        })

        # ---------------------------------------------------------
        # E. SAVE CHECKPOINT
        # ---------------------------------------------------------

        if (

            next_index - last_checkpoint
            >= CHECKPOINT_EVERY

            or next_index == TOTAL_IMAGES

        ):

            save_checkpoint(
                next_index
            )

            last_checkpoint = next_index

        del images

        if (
            device.type == "cuda"
            and processed_batches % 30 == 0
        ):

            torch.cuda.empty_cache()

else:

    print("Feature extraction was already completed.")


# =====================================================================
# 17. FINAL CHECKPOINT
# =====================================================================

print("\nPHASE 11 - FINALIZING OUTPUT")

save_checkpoint(
    TOTAL_IMAGES
)

gc.collect()

if device.type == "cuda":
    torch.cuda.empty_cache()


# =====================================================================
# 18. VALIDATE FEATURE ARRAYS
# =====================================================================

print("\nPHASE 12 - FEATURE VALIDATION")

del cls_array
del spatial_array

gc.collect()

cls_check = np.load(
    CLS_PATH,
    mmap_mode="r"
)

spatial_check = np.load(
    SPATIAL_PATH,
    mmap_mode="r"
)

if cls_check.shape != CLS_SHAPE:
    raise RuntimeError("CLS array shape mismatch.")

if spatial_check.shape != SPATIAL_SHAPE:
    raise RuntimeError("Spatial array shape mismatch.")

if cls_check.dtype != np.float16:
    raise RuntimeError("CLS array dtype mismatch.")

if spatial_check.dtype != np.float16:
    raise RuntimeError("Spatial array dtype mismatch.")

successful_rows = index_df[
    index_df["feature_status"] == "OK"
]["feature_row"].astype(int).to_numpy()

finite_features = True

cls_norm_values = []

for start in range(
    0,
    len(successful_rows),
    100
):

    indices = successful_rows[
        start:start + 100
    ]

    cls_block = np.asarray(
        cls_check[indices],
        dtype=np.float32
    )

    spatial_block = np.asarray(
        spatial_check[indices],
        dtype=np.float32
    )

    if (

        not np.isfinite(cls_block).all()

        or

        not np.isfinite(spatial_block).all()

    ):

        finite_features = False

        break

    if len(cls_block):

        cls_norm_values.extend(
            np.linalg.norm(
                cls_block,
                axis=1
            ).tolist()
        )


if not finite_features:

    raise RuntimeError(
        "Feature validation detected invalid numeric values."
    )


# =====================================================================
# 19. FINAL SUCCESSFUL FEATURE INDEX
# =====================================================================

print("\nPHASE 13 - BUILDING FINAL INDEX")

ready_index = index_df[
    index_df["feature_status"] == "OK"
].copy()

error_index = index_df[
    index_df["feature_status"].astype(str).str.startswith("ERROR")
].copy()

ready_index.to_csv(
    READY_INDEX_PATH,
    index=False,
    encoding="utf-8-sig"
)

error_index.to_csv(
    ERROR_PATH,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================================
# 20. STORAGE STATISTICS
# =====================================================================

cls_size = (
    CLS_PATH.stat().st_size
    / (1024 ** 3)
)

spatial_size = (
    SPATIAL_PATH.stat().st_size
    / (1024 ** 3)
)

total_feature_size = (
    cls_size + spatial_size
)


# =====================================================================
# 21. SUMMARY
# =====================================================================

elapsed_total = time.time() - started_at

summary = {

    "project":
        "THE MET EGYPTIAN ART AUTHENTICITY",

    "phase":
        "DINOV2 FEATURE EXTRACTION",

    "model":
        MODEL_NAME,

    "model_type":
        "PRETRAINED SELF-SUPERVISED FEATURE EXTRACTOR",

    "device":
        str(device),

    "gpu":
        gpu_name,

    "total_input_images":
        TOTAL_IMAGES,

    "successfully_extracted_images":
        len(ready_index),

    "failed_images":
        len(error_index),

    "input_resolution":
        IMAGE_SIZE,

    "feature_dimension":
        FEATURE_DIM,

    "global_cls_shape":
        list(CLS_SHAPE),

    "spatial_feature_shape":
        list(SPATIAL_SHAPE),

    "spatial_grid":
        f"{PATCH_GRID_SIZE}x{PATCH_GRID_SIZE}",

    "spatial_cells_per_image":
        PATCH_GRID_SIZE * PATCH_GRID_SIZE,

    "dtype":
        "float16",

    "foreground_mask_applied":
        True,

    "foreground_cropping_applied":
        True,

    "neutral_background":
        NEUTRAL_BACKGROUND,

    "all_features_finite":
        finite_features,

    "average_cls_norm":
        (
            float(np.mean(cls_norm_values))
            if cls_norm_values else None
        ),

    "cls_storage_GB":
        round(cls_size, 4),

    "spatial_storage_GB":
        round(spatial_size, 4),

    "total_feature_storage_GB":
        round(total_feature_size, 4),

    "elapsed_minutes":
        round(elapsed_total / 60, 2),

    "source_images_modified":
        False,

    "source_masks_modified":
        False,

    "new_images_downloaded":
        False,

    "backbone_finetuned":
        False,

    "feature_checkpoint":
        str(CHECKPOINT_PATH),

    "feature_index":
        str(INDEX_PATH),

    "successful_feature_index":
        str(READY_INDEX_PATH)

}

with open(
    SUMMARY_PATH,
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
# 22. FINAL REPORT
# =====================================================================

print("\n")

print("#" * 75)

print("THE MET - DINOV2 FEATURE EXTRACTION COMPLETED")

print("#" * 75)

for key, value in summary.items():

    print(f"{key}: {value}")


print("\nFEATURE OUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nFEATURE ARRAYS:")

print(CLS_PATH.name)

print(SPATIAL_PATH.name)

print("\nMETADATA:")

print(INDEX_PATH.name)

print(READY_INDEX_PATH.name)

print(ERROR_PATH.name)

print(SUMMARY_PATH.name)

print("\nIMPORTANT:")

print("- Features were extracted from foreground-masked images.")

print("- Global and spatial representations were retained.")

print("- Spatial locations were preserved in a 16x16 grid.")

print("- Images were grouped by their source master index.")

print("- No image was downloaded or modified.")

print("- No supervised authenticity classification was performed.")

print("- Future validation must be grouped by connected object IDs.")

print("#" * 75)

gc.collect()

# ======================================================================
