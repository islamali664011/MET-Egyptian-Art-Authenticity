# =====================================================================
# THE MET - MODULAR PROJECT SOURCE
# File: pipeline/01_segmentation/segment_objects_501_600.py
# Recovered from accepted Kaggle execution cell 4.
# Purpose: BiRefNet-HR continuation for objects 501–600, preserving earlier results.
# Original execution logic preserved; paths/settings may be Kaggle-specific.
# =====================================================================
# ======================================================================

# ================================================================
# BiRefNet_HR — CONTINUATION BATCH
# Objects 501–600 ONLY
# 100 DISTINCT OBJECTS | ALL ASSOCIATED IMAGES
# Preserve previous 500-object results
# GPU: FP16 | Batch inference: 2 images
# ================================================================

import os
import re
import json
import ast
import time
import hashlib
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageSegmentation
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

# ================================================================
# 1. SETTINGS
# ================================================================

ROOT = Path("/kaggle/working/MET_EGYPTIAN_CENSUS_BULK")

MODEL_NAME = "ZhengPeng7/BiRefNet_HR"

# First 500 objects were already processed.
# This batch selects objects 501–600.
OBJECT_BATCH_START = 500
MAX_OBJECTS = 500

INPUT_RESOLUTION = 1024
INFERENCE_BATCH_SIZE = 2

# Preserve the same output directory used by the previous run.
OUTPUT_DIR = ROOT / "72_BIREFNET_HR_500_FAST"

MASK_DIR = OUTPUT_DIR / "01_SOFT_MASKS"
PREVIEW_DIR = OUTPUT_DIR / "02_GRAY_BACKGROUND_PREVIEWS"
LOG_DIR = OUTPUT_DIR / "03_BATCH_LOGS"

for folder in [MASK_DIR, PREVIEW_DIR, LOG_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

BATCH_LABEL = "501_600"

# ================================================================
# 2. FIND INPUT MANIFESTS
# ================================================================

QC_FILENAME = "71_TRAINING_READY_IMAGES.csv"
DOWNLOAD_FILENAME = "69_COMPLETE_IMAGE_DOWNLOAD_MANIFEST.csv"

def find_file(filename, search_roots):
    for base in search_roots:
        if not base.exists():
            continue

        direct = base / filename
        if direct.exists():
            return direct

        matches = list(base.rglob(filename))
        if matches:
            return matches[0]

    return None


qc_manifest = find_file(
    QC_FILENAME,
    [ROOT / "70_DATASET_QUALITY_CONTROL", ROOT]
)

download_manifest = find_file(
    DOWNLOAD_FILENAME,
    [ROOT]
)

if qc_manifest is None:
    raise FileNotFoundError(
        f"Could not find {QC_FILENAME} inside {ROOT}"
    )

print("QC manifest:", qc_manifest)

if download_manifest:
    print("Download manifest:", download_manifest)
else:
    print("Download manifest not found; checking whether QC manifest contains object IDs.")

qc_df = pd.read_csv(qc_manifest, low_memory=False)

download_df = None
if download_manifest:
    download_df = pd.read_csv(download_manifest, low_memory=False)

print("\nQC rows:", len(qc_df))
print("QC columns:", list(qc_df.columns))

if download_df is not None:
    print("Download manifest rows:", len(download_df))
    print("Download columns:", list(download_df.columns))


# ================================================================
# 3. IDENTIFY IMAGE-PATH AND OBJECT-ID COLUMNS
# ================================================================

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"
}

def normalize_column_name(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def find_image_column(df):
    preferred = [
        "local_path",
        "image_path",
        "file_path",
        "filepath",
        "saved_path",
        "download_path",
        "downloaded_path",
        "image_file",
        "file_name",
        "filename",
        "image_filename",
        "path"
    ]

    normalized = {
        normalize_column_name(c): c
        for c in df.columns
    }

    for candidate in preferred:
        if candidate in normalized:
            col = normalized[candidate]
            values = df[col].dropna().astype(str).head(100)

            if any(
                Path(v.replace("\\", "/")).suffix.lower() in IMAGE_EXTENSIONS
                for v in values
            ):
                return col

    # Fallback: inspect columns for image filenames.
    for col in df.columns:
        values = df[col].dropna().astype(str).head(100)

        if any(
            Path(v.replace("\\", "/")).suffix.lower() in IMAGE_EXTENSIONS
            for v in values
        ):
            return col

    return None


def find_object_id_columns(df):
    selected = []

    for col in df.columns:
        name = normalize_column_name(col)

        if "object" in name and "id" in name:
            if any(x in name for x in [
                "name", "title", "url", "image", "number"
            ]):
                continue
            selected.append(col)

    # Prefer common Met object-ID column names.
    priority = [
        "object_id",
        "object_ids",
        "objectid",
        "met_object_id",
        "met_object_ids"
    ]

    selected = sorted(
        selected,
        key=lambda c: (
            normalize_column_name(c) not in priority,
            priority.index(normalize_column_name(c))
            if normalize_column_name(c) in priority
            else 999
        )
    )

    return selected


def parse_object_ids(value):
    """Convert object ID fields into a list of distinct string IDs."""

    if value is None:
        return []

    try:
        if pd.isna(value):
            return []
    except Exception:
        pass

    if isinstance(value, (list, tuple, set, np.ndarray)):
        result = []
        for item in value:
            result.extend(parse_object_ids(item))
        return list(dict.fromkeys(result))

    text_value = str(value).strip()

    if not text_value or text_value.lower() in {
        "nan", "none", "null", "na"
    }:
        return []

    # Try JSON or Python list representation first.
    if text_value.startswith(("[", "(", "{")):
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text_value)

                if isinstance(parsed, dict):
                    parsed = list(parsed.values())

                if isinstance(parsed, (list, tuple, set)):
                    result = []
                    for item in parsed:
                        result.extend(parse_object_ids(item))
                    return list(dict.fromkeys(result))
            except Exception:
                pass

    # Handle numeric values such as 12345.0.
    if re.fullmatch(r"\d+\.0+", text_value):
        text_value = text_value.split(".")[0]

    # IDs in this dataset are numeric Met object IDs.
    found = re.findall(r"(?<!\d)\d+(?!\d)", text_value)

    return list(dict.fromkeys(found))


qc_image_col = find_image_column(qc_df)
qc_id_cols = find_object_id_columns(qc_df)

download_image_col = (
    find_image_column(download_df)
    if download_df is not None else None
)

download_id_cols = (
    find_object_id_columns(download_df)
    if download_df is not None else []
)

print("\nDetected columns:")
print("QC image column:", qc_image_col)
print("QC object ID columns:", qc_id_cols)
print("Download image column:", download_image_col)
print("Download object ID columns:", download_id_cols)

if qc_image_col is None:
    raise ValueError("Could not identify the image filename/path column in the QC manifest.")

# ================================================================
# 4. BUILD FILENAME → OBJECT IDs MAPPING
# ================================================================

filename_to_ids = defaultdict(set)

if download_df is not None and download_image_col and download_id_cols:

    for _, row in tqdm(
        download_df.iterrows(),
        total=len(download_df),
        desc="Building image/object mapping"
    ):
        image_value = row.get(download_image_col)

        if pd.isna(image_value):
            continue

        image_name = Path(
            str(image_value).replace("\\", "/")
        ).name

        object_ids = set()

        for col in download_id_cols:
            object_ids.update(parse_object_ids(row.get(col)))

        if image_name and object_ids:
            filename_to_ids[image_name].update(object_ids)


# ================================================================
# 5. LOCATE DOWNLOADED IMAGES
# ================================================================

DOWNLOAD_DIR = ROOT / "DOWNLOADED_IMAGES"

if not DOWNLOAD_DIR.exists():
    raise FileNotFoundError(
        f"Downloaded images directory not found: {DOWNLOAD_DIR}"
    )

print("\nIndexing existing downloaded images...")

image_file_index = {}

for p in DOWNLOAD_DIR.rglob("*"):
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
        image_file_index.setdefault(p.name, p)

print("Indexed image files:", len(image_file_index))


def resolve_image_path(value):
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    raw = str(value).strip().replace("\\", "/")

    if not raw:
        return None

    candidate = Path(raw)

    if candidate.is_file():
        return candidate

    # Try relative path from project root.
    candidate = ROOT / raw

    if candidate.is_file():
        return candidate

    # Try basename in indexed download directory.
    basename = Path(raw).name

    if basename in image_file_index:
        return image_file_index[basename]

    return None


# ================================================================
# 6. RECONSTRUCT THE SAME OBJECT ORDER
# ================================================================

qc_items = []

for _, row in tqdm(
    qc_df.iterrows(),
    total=len(qc_df),
    desc="Reading QC image records"
):
    image_value = row.get(qc_image_col)

    if pd.isna(image_value):
        continue

    image_name = Path(
        str(image_value).replace("\\", "/")
    ).name

    if not image_name:
        continue

    object_ids = set()

    # First, take IDs directly from QC manifest if available.
    for col in qc_id_cols:
        object_ids.update(parse_object_ids(row.get(col)))

    # Otherwise, recover IDs through download manifest mapping.
    if not object_ids:
        object_ids.update(filename_to_ids.get(image_name, set()))

    if not object_ids:
        continue

    image_path = resolve_image_path(image_value)

    if image_path is None:
        image_path = image_file_index.get(image_name)

    qc_items.append({
        "filename": image_name,
        "image_path": image_path,
        "object_ids": sorted(object_ids)
    })


if not qc_items:
    raise RuntimeError(
        "No QC image records with associated object IDs were found. "
        "Processing stopped to avoid selecting the wrong objects."
    )

# Preserve first-appearance ordering, as in the original 500-object batch.
object_order = []
seen_object_ids = set()

for item in qc_items:
    for object_id in item["object_ids"]:
        if object_id not in seen_object_ids:
            seen_object_ids.add(object_id)
            object_order.append(object_id)

print("\nDistinct objects represented in QC manifest:", len(object_order))

required_objects = OBJECT_BATCH_START + MAX_OBJECTS

if len(object_order) < required_objects:
    raise RuntimeError(
        f"Only {len(object_order)} distinct objects were found. "
        f"This batch requires at least {required_objects} objects "
        f"to select objects {OBJECT_BATCH_START + 1}–{required_objects}."
    )

# Exact slice: indices 500 through 599 = objects 501 through 600.
selected_object_ids = object_order[
    OBJECT_BATCH_START:OBJECT_BATCH_START + MAX_OBJECTS
]

selected_object_set = set(selected_object_ids)

if len(selected_object_ids) != 100:
    raise RuntimeError(
        f"Expected exactly 100 distinct objects, got {len(selected_object_ids)}."
    )

print("\nSelected object range:")
print("First selected object ID:", selected_object_ids[0])
print("Last selected object ID:", selected_object_ids[-1])
print("Distinct selected objects:", len(selected_object_ids))


# ================================================================
# 7. SELECT ALL IMAGES ASSOCIATED WITH OBJECTS 501–600
# ================================================================

selected_items = []
seen_image_names = set()

for item in qc_items:

    if not selected_object_set.intersection(item["object_ids"]):
        continue

    image_name = item["filename"]

    # Avoid processing the same image more than once.
    if image_name in seen_image_names:
        continue

    seen_image_names.add(image_name)

    image_path = item["image_path"]

    if image_path is None or not Path(image_path).is_file():
        image_path = image_file_index.get(image_name)

    selected_items.append({
        **item,
        "image_path": image_path
    })


print("\nSelected images for objects 501–600:", len(selected_items))

if not selected_items:
    raise RuntimeError(
        "No images were found for the selected 100 objects. "
        "No processing was started."
    )

missing_files = [
    item["filename"]
    for item in selected_items
    if item["image_path"] is None or not Path(item["image_path"]).is_file()
]

if missing_files:
    print("Warning: missing image files:", len(missing_files))
    print("First missing filenames:", missing_files[:10])


# ================================================================
# 8. PREPARE OUTPUT PATHS AND SKIP COMPLETED IMAGES
# ================================================================

def output_token(filename):
    return Path(filename).stem


# Detect filename-stem collisions in this batch.
stem_counts = defaultdict(int)

for item in selected_items:
    stem_counts[output_token(item["filename"])] += 1


def get_output_paths(item):
    token = output_token(item["filename"])

    if stem_counts[token] > 1:
        suffix = hashlib.md5(
            item["filename"].encode("utf-8")
        ).hexdigest()[:8]
        token = f"{token}_{suffix}"

    return (
        MASK_DIR / f"{token}.png",
        PREVIEW_DIR / f"{token}.jpg"
    )


pending_items = []
existing_items = []
batch_records = []

for item in selected_items:

    mask_path, preview_path = get_output_paths(item)

    record = {
        "filename": item["filename"],
        "image_path": str(item["image_path"]) if item["image_path"] else "",
        "object_ids": json.dumps(item["object_ids"]),
        "mask_path": str(mask_path),
        "preview_path": str(preview_path)
    }

    if mask_path.is_file() and preview_path.is_file():
        record["status"] = "already_completed"
        existing_items.append(item)
        batch_records.append(record)
    else:
        pending_items.append({
            **item,
            "mask_path": mask_path,
            "preview_path": preview_path
        })

print("\nImages already completed:", len(existing_items))
print("Images still requiring processing:", len(pending_items))

# Existing results are preserved and reused.
# No previous mask or preview will be deleted or overwritten.


# ================================================================
# 9. LOAD BiRefNet_HR
# ================================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

use_fp16 = device.type == "cuda"

print("\nDevice:", device)
print("Precision:", "FP16" if use_fp16 else "FP32")

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

print("\nLoading model:", MODEL_NAME)

model = AutoModelForImageSegmentation.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    torch_dtype=torch.float16 if use_fp16 else torch.float32
)

model = model.to(device)
model.eval()

print("BiRefNet_HR loaded successfully.")


# ================================================================
# 10. IMAGE PREPROCESSING
# ================================================================

MEAN = torch.tensor(
    [0.485, 0.456, 0.406],
    dtype=torch.float32
).view(3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225],
    dtype=torch.float32
).view(3, 1, 1)


def preprocess_image(image):
    resized = image.resize(
        (INPUT_RESOLUTION, INPUT_RESOLUTION),
        Image.Resampling.BILINEAR
    )

    arr = np.asarray(resized, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(arr).permute(2, 0, 1)

    tensor = (tensor - MEAN) / STD

    return tensor


# ================================================================
# 11. EXTRACT FINAL MODEL PREDICTION
# ================================================================

def get_final_prediction(output):
    """
    BiRefNet may return a tensor, list, tuple, or dictionary.
    Select the final prediction tensor.
    """

    if isinstance(output, dict):
        preferred_keys = [
            "logits",
            "pred",
            "prediction",
            "out"
        ]

        selected = None

        for key in preferred_keys:
            if key in output:
                selected = output[key]
                break

        if selected is None:
            tensor_values = [
                v for v in output.values()
                if torch.is_tensor(v)
            ]

            if not tensor_values:
                raise RuntimeError(
                    "Could not find a prediction tensor in model output."
                )

            selected = tensor_values[-1]

        output = selected

    if isinstance(output, (list, tuple)):
        output = output[-1]

    if not torch.is_tensor(output):
        raise RuntimeError(
            f"Unexpected model output type: {type(output)}"
        )

    if output.ndim == 2:
        output = output.unsqueeze(0).unsqueeze(0)

    elif output.ndim == 3:
        output = output.unsqueeze(1)

    if output.ndim != 4:
        raise RuntimeError(
            f"Unexpected prediction shape: {tuple(output.shape)}"
        )

    # BiRefNet returns segmentation logits.
    return torch.sigmoid(output.float())


# ================================================================
# 12. SAVE MASK AND GRAY-BACKGROUND PREVIEW
# ================================================================

def save_segmentation(original_image, probability_mask, item):

    original_image = original_image.convert("RGB")

    original_width, original_height = original_image.size

    probability_mask = F.interpolate(
        probability_mask.unsqueeze(0).unsqueeze(0),
        size=(original_height, original_width),
        mode="bilinear",
        align_corners=False
    )[0, 0]

    mask_array = (
        probability_mask.detach()
        .cpu()
        .numpy()
        .clip(0, 1) * 255
    ).astype(np.uint8)

    mask_image = Image.fromarray(mask_array, mode="L")

    # Save the soft mask.
    mask_image.save(
        item["mask_path"],
        format="PNG",
        optimize=True
    )

    # Compose the object over a neutral gray background.
    original_array = np.asarray(
        original_image,
        dtype=np.float32
    )

    alpha = mask_array.astype(np.float32) / 255.0
    alpha = alpha[:, :, None]

    gray_background = np.full_like(
        original_array,
        128,
        dtype=np.float32
    )

    preview_array = (
        original_array * alpha
        + gray_background * (1.0 - alpha)
    )

    preview_array = np.clip(
        preview_array,
        0,
        255
    ).astype(np.uint8)

    preview_image = Image.fromarray(
        preview_array,
        mode="RGB"
    )

    preview_image.save(
        item["preview_path"],
        format="JPEG",
        quality=92,
        optimize=True
    )


# ================================================================
# 13. PROCESS THE REMAINING IMAGES IN BATCHES OF 2
# ================================================================

start_time = time.time()

error_records = []

progress_file = (
    LOG_DIR / f"BIREFNET_BATCH_{BATCH_LABEL}_PROGRESS.jsonl"
)

progress_file.parent.mkdir(parents=True, exist_ok=True)


def process_loaded_batch(batch_images, batch_tensors):

    tensor_batch = torch.stack(batch_tensors).to(device)

    with torch.inference_mode():

        if use_fp16:
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                raw_output = model(tensor_batch)
        else:
            raw_output = model(tensor_batch)

        predictions = get_final_prediction(raw_output)

    if predictions.shape[0] != len(batch_images):
        raise RuntimeError(
            "Prediction batch size does not match input batch size."
        )

    for index, (item, original_image) in enumerate(batch_images):

        mask = predictions[index, 0]

        save_segmentation(
            original_image,
            mask,
            item
        )

        batch_records.append({
            "filename": item["filename"],
            "image_path": str(item["image_path"]),
            "object_ids": json.dumps(item["object_ids"]),
            "mask_path": str(item["mask_path"]),
            "preview_path": str(item["preview_path"]),
            "status": "completed"
        })

        with open(progress_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "filename": item["filename"],
                "object_ids": item["object_ids"],
                "status": "completed"
            }, ensure_ascii=False) + "\n")


if pending_items:

    progress_bar = tqdm(
        range(0, len(pending_items), INFERENCE_BATCH_SIZE),
        desc=f"BiRefNet objects 501–600",
        unit="batch"
    )

    for batch_start in progress_bar:

        batch_items = pending_items[
            batch_start:batch_start + INFERENCE_BATCH_SIZE
        ]

        batch_images = []
        batch_tensors = []

        # Load images and prepare tensors.
        for item in batch_items:

            try:
                with Image.open(item["image_path"]) as im:
                    original = im.convert("RGB")

                tensor = preprocess_image(original)

                batch_images.append({
                    **item,
                    "_original_image": original
                })

                batch_tensors.append(tensor)

            except Exception as e:

                error_records.append({
                    "filename": item["filename"],
                    "object_ids": json.dumps(item["object_ids"]),
                    "error": str(e)
                })

        if not batch_images:
            continue

        # Normal batch inference. If GPU memory is insufficient,
        # retry the images individually without losing progress.
        try:

            inference_items = [
                {
                    **item,
                    "image_path": item["image_path"]
                }
                for item in batch_images
            ]

            originals = [
                item["_original_image"]
                for item in batch_images
            ]

            tensor_batch = torch.stack(batch_tensors).to(device)

            with torch.inference_mode():

                if use_fp16:
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16
                    ):
                        raw_output = model(tensor_batch)
                else:
                    raw_output = model(tensor_batch)

                predictions = get_final_prediction(raw_output)

            if predictions.shape[0] != len(batch_images):
                raise RuntimeError("Invalid output batch size.")

            for index, item in enumerate(batch_images):

                save_segmentation(
                    originals[index],
                    predictions[index, 0],
                    item
                )

                record = {
                    "filename": item["filename"],
                    "image_path": str(item["image_path"]),
                    "object_ids": json.dumps(item["object_ids"]),
                    "mask_path": str(item["mask_path"]),
                    "preview_path": str(item["preview_path"]),
                    "status": "completed"
                }

                batch_records.append(record)

                with open(progress_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "filename": item["filename"],
                        "object_ids": item["object_ids"],
                        "status": "completed"
                    }, ensure_ascii=False) + "\n")

        except RuntimeError as batch_error:

            if device.type == "cuda":
                torch.cuda.empty_cache()

            print(
                "\nBatch inference failed; retrying images individually:",
                str(batch_error)[:250]
            )

            for item in batch_images:

                try:
                    tensor = preprocess_image(
                        item["_original_image"]
                    ).unsqueeze(0).to(device)

                    with torch.inference_mode():

                        if use_fp16:
                            with torch.autocast(
                                device_type="cuda",
                                dtype=torch.float16
                            ):
                                raw_output = model(tensor)
                        else:
                            raw_output = model(tensor)

                        prediction = get_final_prediction(raw_output)[0, 0]

                    save_segmentation(
                        item["_original_image"],
                        prediction,
                        item
                    )

                    record = {
                        "filename": item["filename"],
                        "image_path": str(item["image_path"]),
                        "object_ids": json.dumps(item["object_ids"]),
                        "mask_path": str(item["mask_path"]),
                        "preview_path": str(item["preview_path"]),
                        "status": "completed_individual_retry"
                    }

                    batch_records.append(record)

                    with open(progress_file, "a", encoding="utf-8") as f:
                        f.write(json.dumps({
                            "filename": item["filename"],
                            "object_ids": item["object_ids"],
                            "status": "completed_individual_retry"
                        }, ensure_ascii=False) + "\n")

                except Exception as single_error:

                    error_records.append({
                        "filename": item["filename"],
                        "object_ids": json.dumps(item["object_ids"]),
                        "error": str(single_error)
                    })

                finally:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

        progress_bar.set_postfix({
            "completed": sum(
                r.get("status", "").startswith("completed")
                for r in batch_records
            ),
            "errors": len(error_records)
        })


# ================================================================
# 14. SAVE BATCH-SPECIFIC MANIFEST AND SUMMARY
# ================================================================

elapsed_seconds = time.time() - start_time

batch_manifest = (
    OUTPUT_DIR / f"86_BIREFNET_BATCH_{BATCH_LABEL}_MANIFEST.csv"
)

summary_file = (
    OUTPUT_DIR / f"87_BIREFNET_BATCH_{BATCH_LABEL}_SUMMARY.json"
)

error_file = (
    LOG_DIR / f"BIREFNET_BATCH_{BATCH_LABEL}_ERRORS.csv"
)

manifest_df = pd.DataFrame(batch_records)

if not manifest_df.empty:
    manifest_df.to_csv(
        batch_manifest,
        index=False,
        encoding="utf-8-sig"
    )

if error_records:
    pd.DataFrame(error_records).to_csv(
        error_file,
        index=False,
        encoding="utf-8-sig"
    )

# Count completed outputs by checking the actual files.
completed_images = 0

for item in selected_items:

    mask_path, preview_path = get_output_paths(item)

    if mask_path.is_file() and preview_path.is_file():
        completed_images += 1

summary = {
    "model": MODEL_NAME,
    "batch": BATCH_LABEL,
    "object_batch_start_index": OBJECT_BATCH_START,
    "object_batch_end_index": OBJECT_BATCH_START + MAX_OBJECTS,
    "selected_distinct_objects": len(selected_object_ids),
    "first_selected_object_id": selected_object_ids[0],
    "last_selected_object_id": selected_object_ids[-1],
    "selected_images": len(selected_items),
    "previously_completed_images_reused": len(existing_items),
    "new_images_attempted": len(pending_items),
    "completed_images": completed_images,
    "failed_images": len(error_records),
    "input_resolution": INPUT_RESOLUTION,
    "precision": "FP16" if use_fp16 else "FP32",
    "inference_batch_size": INFERENCE_BATCH_SIZE,
    "gpu": (
        torch.cuda.get_device_name(0)
        if device.type == "cuda" else "CPU"
    ),
    "elapsed_minutes": round(elapsed_seconds / 60, 2),
    "output_directory": str(OUTPUT_DIR),
    "mask_directory": str(MASK_DIR),
    "preview_directory": str(PREVIEW_DIR),
    "batch_manifest": str(batch_manifest),
    "errors_file": str(error_file) if error_records else None
}

with open(summary_file, "w", encoding="utf-8") as f:
    json.dump(
        summary,
        f,
        ensure_ascii=False,
        indent=4
    )


# ================================================================
# 15. FINAL REPORT
# ================================================================

print("\n" + "=" * 65)
print("BiRefNet_HR — BATCH 501–600 FINISHED")
print("=" * 65)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nSelected object IDs:")
print(selected_object_ids)

print("\nPrevious 500-object results were preserved.")
print("No original images were deleted.")
print("No new images were downloaded.")

print("\nBatch manifest:")
print(batch_manifest)

print("\nBatch summary:")
print(summary_file)

print("=" * 65)

# ======================================================================
