# =====================================================================
# THE MET - MODULAR PROJECT SOURCE
# File: pipeline/01_segmentation/segment_objects_001_500.py
# Recovered from accepted Kaggle execution cell 3.
# Purpose: BiRefNet-HR batch segmentation for the first 500 distinct objects.
# Original execution logic preserved; paths/settings may be Kaggle-specific.
# =====================================================================
# ======================================================================

# ================================================================
# THE MET - BIREFNET HR
# FIRST 500 DISTINCT OBJECTS | FAST BATCH INFERENCE
#
# Optimizations:
# 1. GPU + FP16
# 2. Batch inference
# 3. 1024x1024 input instead of 2048x2048
# 4. Automatic batch reduction if GPU runs out of memory
# 5. Resume support
# 6. No new downloads and no deletion of original images
# ================================================================

import os
import sys
import json
import time
import re
import gc
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw

import torch
import torch.nn.functional as F

# ------------------------------------------------
# 1. PATHS
# ------------------------------------------------

BASE_DIR = Path("/kaggle/working/MET_EGYPTIAN_CENSUS_BULK")

IMAGE_DIR = BASE_DIR / "DOWNLOADED_IMAGES"

QC_FILE = (
    BASE_DIR /
    "70_DATASET_QUALITY_CONTROL" /
    "71_TRAINING_READY_IMAGES.csv"
)

DOWNLOAD_MANIFEST = (
    BASE_DIR /
    "69_COMPLETE_IMAGE_DOWNLOAD_MANIFEST.csv"
)

OUTPUT_DIR = BASE_DIR / "72_BIREFNET_HR_500_FAST"

MASK_DIR = OUTPUT_DIR / "01_SOFT_MASKS"
PREVIEW_DIR = OUTPUT_DIR / "02_GRAY_BACKGROUND_PREVIEWS"

for folder in [OUTPUT_DIR, MASK_DIR, PREVIEW_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

CHECKPOINT_FILE = OUTPUT_DIR / "PROCESSING_CHECKPOINT.jsonl"
MANIFEST_FILE = OUTPUT_DIR / "FINAL_SEGMENTATION_MANIFEST.csv"
SUMMARY_FILE = OUTPUT_DIR / "FINAL_SEGMENTATION_SUMMARY.json"

# ------------------------------------------------
# 2. SPEED SETTINGS
# ------------------------------------------------

MODEL_ID = "ZhengPeng7/BiRefNet_HR"

# 1024 بدل 2048 لتسريع المعالجة
INPUT_SIZE = 1024

# سيحدد الكود حجم الدفعة تلقائياً حسب ذاكرة GPU
BATCH_SIZE_OVERRIDE = None

# خلفية رمادية محايدة
GRAY_BACKGROUND = (220, 220, 220)

# حد القطع المستهدفة
MAX_OBJECTS = 100

# ------------------------------------------------
# 3. CHECK GPU
# ------------------------------------------------

if not torch.cuda.is_available():
    raise RuntimeError(
        "لم يتم اكتشاف GPU. فعّل GPU من إعدادات Kaggle "
        "ولا تشغّل معالجة 500 قطعة على CPU."
    )

DEVICE = torch.device("cuda")

gpu = torch.cuda.get_device_properties(0)
gpu_memory_gb = gpu.total_memory / (1024 ** 3)

if BATCH_SIZE_OVERRIDE is not None:
    BATCH_SIZE = int(BATCH_SIZE_OVERRIDE)
else:
    if gpu_memory_gb >= 24:
        BATCH_SIZE = 4
    elif gpu_memory_gb >= 14:
        BATCH_SIZE = 2
    else:
        BATCH_SIZE = 1

print("=" * 70)
print("BIREFNET HR - FAST SEGMENTATION")
print("=" * 70)
print("GPU:", gpu.name)
print(f"GPU Memory: {gpu_memory_gb:.1f} GB")
print("Input resolution:", INPUT_SIZE)
print("Initial batch size:", BATCH_SIZE)
print("Precision: FP16")
print("=" * 70)

# تحسينات CUDA
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True

try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

# ------------------------------------------------
# 4. VERIFY INPUT FILES
# ------------------------------------------------

for required_file in [QC_FILE, DOWNLOAD_MANIFEST]:
    if not required_file.exists():
        raise FileNotFoundError(f"Missing file: {required_file}")

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Missing image directory: {IMAGE_DIR}")

qc_df = pd.read_csv(QC_FILE)
download_df = pd.read_csv(DOWNLOAD_MANIFEST)

print("\nQC records:", len(qc_df))
print("Download manifest records:", len(download_df))


# ------------------------------------------------
# 5. AUTOMATIC COLUMN DETECTION
# ------------------------------------------------

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}

def normalize_column_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_image_column(df, description):
    best_column = None
    best_score = -1

    for column in df.columns:
        values = df[column].dropna().astype(str).head(2000)

        extension_count = sum(
            Path(v.replace("\\", "/")).suffix.lower() in IMAGE_EXTENSIONS
            for v in values
        )

        normalized = normalize_column_name(column)

        score = extension_count

        if any(x in normalized for x in [
            "filename", "filepath", "imagepath",
            "localpath", "localfile", "imagefile",
            "imagename", "file"
        ]):
            score += 10

        if score > best_score:
            best_score = score
            best_column = column

    if best_column is None or best_score <= 0:
        raise RuntimeError(
            f"لم أستطع تحديد عمود أسماء الصور في {description}. "
            f"الأعمدة الموجودة: {list(df.columns)}"
        )

    print(f"{description} image column:", best_column)
    return best_column


def find_object_id_column(df):
    candidates = []

    for column in df.columns:
        name = normalize_column_name(column)

        if name in ("objectids", "objectid", "object_id"):
            candidates.append(column)
        elif "objectid" in name:
            candidates.append(column)

    if not candidates:
        raise RuntimeError(
            "لم أجد عمود objectIDs في ملف Download Manifest. "
            f"الأعمدة الموجودة: {list(df.columns)}"
        )

    # إعطاء الأولوية لعمود objectIDs الذي قد يحتوي عدة معرفات
    candidates.sort(
        key=lambda c: (
            normalize_column_name(c) != "objectids",
            len(str(c))
        )
    )

    chosen = candidates[0]
    print("Object ID column:", chosen)
    return chosen


QC_IMAGE_COLUMN = find_image_column(qc_df, "QC file")
MANIFEST_IMAGE_COLUMN = find_image_column(
    download_df, "Download manifest"
)
OBJECT_ID_COLUMN = find_object_id_column(download_df)


# ------------------------------------------------
# 6. PARSE OBJECT IDS
# ------------------------------------------------

def parse_object_ids(value):
    if value is None or pd.isna(value):
        return []

    if isinstance(value, (int, np.integer)):
        return [str(int(value))]

    if isinstance(value, float) and value.is_integer():
        return [str(int(value))]

    if isinstance(value, (list, tuple, set)):
        result = []
        for item in value:
            result.extend(parse_object_ids(item))
        return list(dict.fromkeys(result))

    text_value = str(value).strip()

    if not text_value or text_value.lower() in ("nan", "none", "null"):
        return []

    # JSON list / dictionary
    try:
        parsed = json.loads(text_value)

        if isinstance(parsed, (list, tuple, set)):
            return parse_object_ids(parsed)

        if isinstance(parsed, dict):
            for key in ["objectIDs", "objectIds", "objectID", "object_id"]:
                if key in parsed:
                    return parse_object_ids(parsed[key])

    except Exception:
        pass

    # The Met Object IDs are numeric
    ids = re.findall(r"\d+", text_value)

    return list(dict.fromkeys(ids))


# ------------------------------------------------
# 7. BUILD IMAGE -> OBJECT ID MAPPING
# ------------------------------------------------

manifest_mapping = {}

for _, row in download_df.iterrows():

    raw_filename = row.get(MANIFEST_IMAGE_COLUMN)

    if pd.isna(raw_filename):
        continue

    filename = Path(
        str(raw_filename).replace("\\", "/")
    ).name

    object_ids = parse_object_ids(row.get(OBJECT_ID_COLUMN))

    if not filename or not object_ids:
        continue

    manifest_mapping[filename] = list(
        dict.fromkeys(
            manifest_mapping.get(filename, []) + object_ids
        )
    )

print("\nMapped image files:", len(manifest_mapping))


# ------------------------------------------------
# 8. MATCH QC IMAGES WITH DOWNLOADED FILES
# ------------------------------------------------

qc_items = []
seen_files = set()

for _, row in qc_df.iterrows():

    raw_value = row.get(QC_IMAGE_COLUMN)

    if pd.isna(raw_value):
        continue

    raw_path = Path(str(raw_value).replace("\\", "/"))

    # Prefer the exact existing path
    if raw_path.exists() and raw_path.is_file():
        image_path = raw_path
    else:
        image_path = IMAGE_DIR / raw_path.name

    if not image_path.exists():
        continue

    filename = image_path.name

    if filename in seen_files:
        continue

    seen_files.add(filename)

    object_ids = manifest_mapping.get(filename, [])

    if not object_ids:
        # Try matching by stem if the extension differs
        stem = image_path.stem

        for manifest_name, ids in manifest_mapping.items():
            if Path(manifest_name).stem == stem:
                object_ids = ids
                break

    if not object_ids:
        continue

    qc_items.append({
        "path": image_path,
        "filename": filename,
        "object_ids": object_ids
    })

print("QC images matched to object IDs:", len(qc_items))

if not qc_items:
    raise RuntimeError(
        "لم أستطع ربط صور QC بمعرفات القطع في Manifest. "
        "توقفت حتى لا أختار 500 قطعة بطريقة غير دقيقة."
    )


# ------------------------------------------------
# 9. SELECT FIRST 500 DISTINCT OBJECTS
# ------------------------------------------------

selected_object_ids = []
selected_object_set = set()

for item in qc_items:

    for object_id in item["object_ids"]:

        if object_id not in selected_object_set:

            selected_object_set.add(object_id)
            selected_object_ids.append(object_id)

            if len(selected_object_ids) >= MAX_OBJECTS:
                break

    if len(selected_object_ids) >= MAX_OBJECTS:
        break


if len(selected_object_ids) < MAX_OBJECTS:
    print(
        f"\nتنبيه: المتاح في قائمة الصور الجاهزة "
        f"{len(selected_object_ids)} قطعة فقط."
    )

selected_object_set = set(selected_object_ids)

# Include every QC-ready image belonging to the selected objects
selected_items = []

for item in qc_items:

    matched_ids = [
        oid for oid in item["object_ids"]
        if oid in selected_object_set
    ]

    if matched_ids:
        selected_items.append({
            "path": item["path"],
            "filename": item["filename"],
            "object_ids": matched_ids
        })


print("\n" + "=" * 70)
print("SELECTION COMPLETE")
print("=" * 70)
print("Distinct objects selected:", len(selected_object_set))
print("Images to process:", len(selected_items))
print("=" * 70)

if not selected_items:
    raise RuntimeError("لا توجد صور قابلة للمعالجة.")


# ------------------------------------------------
# 10. OUTPUT FILENAMES + RESUME SUPPORT
# ------------------------------------------------

def output_paths(item):

    # Keep original filename in output name to avoid collisions
    token = item["filename"]

    mask_path = MASK_DIR / f"{token}.png"
    preview_path = PREVIEW_DIR / f"{token}.jpg"

    return mask_path, preview_path


pending_items = []

for item in selected_items:

    mask_path, preview_path = output_paths(item)

    if mask_path.exists() and preview_path.exists():
        continue

    pending_items.append(item)


print("\nAlready completed:", len(selected_items) - len(pending_items))
print("Remaining to process:", len(pending_items))


# ------------------------------------------------
# 11. LOAD MODEL ONCE
# ------------------------------------------------

if pending_items:

    try:
        from transformers import AutoModelForImageSegmentation
        import timm
    except ImportError:
        print("\nInstalling missing packages...")
        subprocess.check_call([
            sys.executable, "-m", "pip",
            "install", "-q", "transformers", "timm"
        ])

        from transformers import AutoModelForImageSegmentation
        import timm

    print("\nLoading BiRefNet-HR...")

    model = AutoModelForImageSegmentation.from_pretrained(
        MODEL_ID,
        trust_remote_code=True
    )

    model.to(DEVICE)
    model.eval()
    model.half()

    print("Model loaded successfully.")
    print("Model precision: FP16")


# ------------------------------------------------
# 12. PREPROCESSING
# Preserve aspect ratio and pad to square
# ------------------------------------------------

RESAMPLING = getattr(Image, "Resampling", Image)
LANCZOS = RESAMPLING.LANCZOS

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
).reshape(1, 1, 3)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
).reshape(1, 1, 3)


def prepare_image(image_path):

    image = Image.open(image_path)
    image = ImageOps.exif_transpose(image).convert("RGB")

    original_width, original_height = image.size

    # Preserve proportions
    resized = ImageOps.contain(
        image,
        (INPUT_SIZE, INPUT_SIZE),
        method=LANCZOS
    )

    new_width, new_height = resized.size

    # Neutral padding
    canvas = Image.new(
        "RGB",
        (INPUT_SIZE, INPUT_SIZE),
        (127, 127, 127)
    )

    left = (INPUT_SIZE - new_width) // 2
    top = (INPUT_SIZE - new_height) // 2

    canvas.paste(resized, (left, top))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD

    tensor = torch.from_numpy(
        np.ascontiguousarray(array.transpose(2, 0, 1))
    )

    metadata = {
        "image": image,
        "original_size": (original_width, original_height),
        "crop_box": (
            left,
            top,
            left + new_width,
            top + new_height
        )
    }

    return tensor, metadata


# ------------------------------------------------
# 13. INFERENCE
# ------------------------------------------------

def run_model_batch(batch_tensors):

    batch = torch.stack(batch_tensors).to(
        DEVICE,
        dtype=torch.float16,
        non_blocking=True
    )

    with torch.inference_mode():

        output = model(batch)

        # Official BiRefNet output convention
        prediction = (
            output[-1]
            if isinstance(output, (list, tuple))
            else output
        )

        prediction = prediction.sigmoid()

        if prediction.ndim == 3:
            prediction = prediction.unsqueeze(1)

        if prediction.shape[-2:] != (INPUT_SIZE, INPUT_SIZE):
            prediction = F.interpolate(
                prediction.float(),
                size=(INPUT_SIZE, INPUT_SIZE),
                mode="bilinear",
                align_corners=False
            )

        prediction = (
            prediction[:, 0]
            .float()
            .clamp(0, 1)
            .cpu()
            .numpy()
        )

    return prediction


# ------------------------------------------------
# 14. SAVE RESULTS
# ------------------------------------------------

def save_result(item, prediction, metadata):

    original = metadata["image"]
    original_width, original_height = metadata["original_size"]
    crop_box = metadata["crop_box"]

    # Convert probability map to grayscale mask
    mask_array = np.clip(
        prediction * 255.0, 0, 255
    ).astype(np.uint8)

    mask_canvas = Image.fromarray(mask_array, mode="L")

    # Remove padding from the prediction
    mask_cropped = mask_canvas.crop(crop_box)

    # Restore original image dimensions
    mask = mask_cropped.resize(
        (original_width, original_height),
        LANCZOS
    )

    # Foreground over neutral gray background
    gray = Image.new(
        "RGB",
        (original_width, original_height),
        GRAY_BACKGROUND
    )

    preview = Image.composite(
        original,
        gray,
        mask
    )

    mask_path, preview_path = output_paths(item)

    # Soft mask keeps boundary information
    mask.save(mask_path, optimize=True)

    preview.save(
        preview_path,
        "JPEG",
        quality=94,
        optimize=True
    )

    return {
        "filename": item["filename"],
        "object_ids": json.dumps(item["object_ids"]),
        "original_width": original_width,
        "original_height": original_height,
        "input_resolution": INPUT_SIZE,
        "mask_path": str(mask_path),
        "gray_preview_path": str(preview_path)
    }


# ------------------------------------------------
# 15. PROCESS IN BATCHES + AUTOMATIC OOM FALLBACK
# ------------------------------------------------

start_time = time.time()

completed_rows = []
current_batch_size = BATCH_SIZE

if CHECKPOINT_FILE.exists():
    CHECKPOINT_FILE.unlink()

total_pending = len(pending_items)
position = 0

while position < total_pending:

    current_items = pending_items[
        position:position + current_batch_size
    ]

    prepared_tensors = []
    prepared_metadata = []

    try:

        # CPU image loading and preprocessing
        for item in current_items:

            tensor, metadata = prepare_image(item["path"])

            prepared_tensors.append(tensor)
            prepared_metadata.append(metadata)

        # GPU inference
        predictions = run_model_batch(prepared_tensors)

        # Save each result immediately
        for item, prediction, metadata in zip(
            current_items,
            predictions,
            prepared_metadata
        ):

            row = save_result(
                item,
                prediction,
                metadata
            )

            completed_rows.append(row)

            # Checkpoint after every processed image
            with open(CHECKPOINT_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        position += len(current_items)

        # Save progress manifest after each batch
        pd.DataFrame(completed_rows).to_csv(
            MANIFEST_FILE,
            index=False,
            encoding="utf-8-sig"
        )

        elapsed = time.time() - start_time
        done = position
        rate = done / max(elapsed, 0.001)
        remaining = total_pending - done
        eta_minutes = remaining / max(rate, 0.001) / 60

        print(
            f"Processed {done}/{total_pending} | "
            f"Batch={current_batch_size} | "
            f"Speed={rate:.2f} images/sec | "
            f"Elapsed={elapsed/60:.1f} min | "
            f"Estimated remaining={eta_minutes:.1f} min"
        )

        del prepared_tensors, prepared_metadata, predictions
        gc.collect()

    except RuntimeError as error:

        error_text = str(error).lower()

        if (
            "out of memory" in error_text
            and current_batch_size > 1
        ):

            print(
                "\nGPU memory limit reached. "
                "Reducing batch size and retrying..."
            )

            current_batch_size = max(
                1,
                current_batch_size // 2
            )

            del prepared_tensors, prepared_metadata
            gc.collect()
            torch.cuda.empty_cache()

            # Do not advance position; retry same images
            continue

        raise


# ------------------------------------------------
# 16. BUILD FINAL MANIFEST INCLUDING RESUMED FILES
# ------------------------------------------------

final_rows = []

for item in selected_items:

    mask_path, preview_path = output_paths(item)

    if mask_path.exists() and preview_path.exists():

        final_rows.append({
            "filename": item["filename"],
            "object_ids": json.dumps(item["object_ids"]),
            "mask_path": str(mask_path),
            "gray_preview_path": str(preview_path),
            "status": "completed"
        })


final_df = pd.DataFrame(final_rows)

final_df.to_csv(
    MANIFEST_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ------------------------------------------------
# 17. CREATE VISUAL COMPARISON OF FIRST 12 IMAGES
# ------------------------------------------------

sample_items = [
    item for item in selected_items
    if output_paths(item)[0].exists()
    and output_paths(item)[1].exists()
][:12]

if sample_items:

    cell_w = 300
    cell_h = 300
    label_h = 30

    sheet = Image.new(
        "RGB",
        (cell_w * 3, (cell_h + label_h) * len(sample_items)),
        (245, 245, 245)
    )

    draw = ImageDraw.Draw(sheet)

    for index, item in enumerate(sample_items):

        mask_path, preview_path = output_paths(item)

        original = Image.open(item["path"]).convert("RGB")
        mask = Image.open(mask_path).convert("RGB")
        preview = Image.open(preview_path).convert("RGB")

        images = [original, mask, preview]
        labels = ["ORIGINAL", "SOFT MASK", "GRAY FOREGROUND"]

        y = index * (cell_h + label_h)

        for col, (image, label) in enumerate(zip(images, labels)):

            x = col * cell_w

            image.thumbnail((cell_w - 10, cell_h - 10), LANCZOS)

            tile = Image.new(
                "RGB",
                (cell_w, cell_h),
                (255, 255, 255)
            )

            px = (cell_w - image.width) // 2
            py = (cell_h - image.height) // 2

            tile.paste(image, (px, py))

            sheet.paste(tile, (x, y))

            draw.text(
                (x + 8, y + cell_h + 5),
                label,
                fill=(0, 0, 0)
            )

    comparison_path = OUTPUT_DIR / "FIRST_12_COMPARISON.jpg"

    sheet.save(
        comparison_path,
        "JPEG",
        quality=92
    )

    print("\nVisual comparison:", comparison_path)


# ------------------------------------------------
# 18. FINAL SUMMARY
# ------------------------------------------------

elapsed_total = time.time() - start_time

summary = {
    "model": MODEL_ID,
    "selected_distinct_objects": len(selected_object_set),
    "selected_images": len(selected_items),
    "completed_images": len(final_rows),
    "input_resolution": INPUT_SIZE,
    "precision": "FP16",
    "initial_batch_size": BATCH_SIZE,
    "final_batch_size": current_batch_size,
    "gpu": gpu.name,
    "elapsed_minutes": round(elapsed_total / 60, 2),
    "mask_directory": str(MASK_DIR),
    "gray_preview_directory": str(PREVIEW_DIR),
    "manifest": str(MANIFEST_FILE)
}

with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 70)
print("BIREFNET HR - PROCESSING FINISHED")
print("=" * 70)

for key, value in summary.items():
    print(f"{key}: {value}")

print("=" * 70)

# ======================================================================
