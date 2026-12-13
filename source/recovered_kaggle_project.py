# THE MET - EGYPTIAN ART AUTHENTICITY PROJECT
# Recovered Kaggle execution cells.
# Each section represents an independently executed cell.
# Some sections require earlier pipeline outputs.
# Credentials have been redacted.



# ======================================================================
# PROJECT CELL 1 | ORIGINAL HISTORY INDEX 3
# ======================================================================

import os
import shutil
from pathlib import Path

SOURCE = Path(
    "/kaggle/input/datasets/islamali23/met-egyptian-census-archive"
)

DEST = Path(
    "/kaggle/working/MET_EGYPTIAN_CENSUS_BULK"
)

# Calculate source size
total_size = sum(
    os.path.getsize(os.path.join(root, f))
    for root, _, files in os.walk(SOURCE)
    for f in files
)

# Check available disk space
free_space = shutil.disk_usage("/kaggle/working").free

print(f"Source size: {total_size / 1024**3:.2f} GB")
print(f"Available space: {free_space / 1024**3:.2f} GB")

if free_space < total_size + 1024**3:
    raise RuntimeError(
        "Insufficient free space. No copying was started."
    )

# Create destination
DEST.mkdir(parents=True, exist_ok=True)

# Copy everything, resuming already completed files
copied = 0
skipped = 0

for root, dirs, files in os.walk(SOURCE):

    relative = Path(root).relative_to(SOURCE)
    target_dir = DEST / relative
    target_dir.mkdir(parents=True, exist_ok=True)

    for filename in files:

        src = Path(root) / filename
        dst = target_dir / filename

        if dst.exists() and dst.stat().st_size == src.stat().st_size:
            skipped += 1
            continue

        shutil.copy2(src, dst)
        copied += 1

        if copied % 500 == 0:
            print(f"Copied files: {copied}")

print("\nCOPY COMPLETED")
print("New files copied:", copied)
print("Existing files skipped:", skipped)
print("Destination:", DEST)
print(f"Images: {len(list((DEST / 'DOWNLOADED_IMAGES').glob('*')))}")

# ======================================================================
# PROJECT CELL 2 | ORIGINAL HISTORY INDEX 4
# ======================================================================

# ================================================================
# THE MET - PILOT 20 IMAGES
# BiRefNet-HR | Artifact / Background Separation
# لا تدريب - لا حذف - لا تعديل على الصور الأصلية
# ================================================================

import os
import sys
import gc
import warnings
import subprocess
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image, ImageOps, ImageDraw, ImageFont

# ------------------------------------------------
# 1. PATHS AND SETTINGS
# ------------------------------------------------

ROOT = Path("/kaggle/working/MET_EGYPTIAN_CENSUS_BULK")
IMAGE_DIR = ROOT / "DOWNLOADED_IMAGES"

OUTPUT_DIR = ROOT / "72_PILOT_20_BIREFNET_HR"

MASK_DIR = OUTPUT_DIR / "01_SOFT_MASKS"
BINARY_DIR = OUTPUT_DIR / "02_BINARY_MASKS"
CUTOUT_DIR = OUTPUT_DIR / "03_TRANSPARENT_CUTOUTS"
PREVIEW_DIR = OUTPUT_DIR / "04_GRAY_BACKGROUND_PREVIEWS"

for folder in [MASK_DIR, BINARY_DIR, CUTOUT_DIR, PREVIEW_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

MODEL_ID = "ZhengPeng7/BiRefNet_HR"

MAX_IMAGES = 20
MODEL_SIZE = 2048
BINARY_THRESHOLD = 127

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}

print("=" * 70)
print("THE MET - BIREFNET HR PILOT TEST")
print("=" * 70)

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

# ------------------------------------------------
# 2. COLLECT FIRST 20 IMAGES
# ------------------------------------------------

all_image_paths = sorted(
    p for p in IMAGE_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
)

if not all_image_paths:
    raise RuntimeError("No images were found in DOWNLOADED_IMAGES.")

# Select first 20 readable images in sorted order
selected_images = []

for path in all_image_paths:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path) as im:
                im.verify()

        selected_images.append(path)

    except Exception as e:
        print(f"Skipped unreadable image: {path.name} | {e}")

    if len(selected_images) >= MAX_IMAGES:
        break

if not selected_images:
    raise RuntimeError("No readable images found.")

print(f"\nImages found: {len(all_image_paths):,}")
print(f"Images selected for pilot: {len(selected_images)}")

# ------------------------------------------------
# 3. INSTALL REQUIRED LIBRARIES IF MISSING
# ------------------------------------------------

def install_package(package):
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q", package
    ])

try:
    from transformers import AutoModelForImageSegmentation
except Exception:
    print("\nInstalling compatible Transformers...")
    install_package("transformers>=4.44,<5")
    from transformers import AutoModelForImageSegmentation

if importlib.util.find_spec("timm") is None:
    print("Installing timm...")
    install_package("timm")

# ------------------------------------------------
# 4. LOAD MODEL
# ------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

if device == "cuda":
    inference_size = MODEL_SIZE
    print(f"\nDevice: GPU | Input resolution: {inference_size}x{inference_size}")
else:
    inference_size = 1024
    print("\nWARNING: GPU is not enabled.")
    print("Using CPU with 1024x1024 input for this pilot.")

torch.set_float32_matmul_precision("high")

print("\nLoading BiRefNet-HR...")
print("The first run may download model weights from Hugging Face.")

model = AutoModelForImageSegmentation.from_pretrained(
    MODEL_ID,
    trust_remote_code=True
)

model = model.to(device)
model.eval()

if device == "cuda":
    model.half()
else:
    model.float()

print("Model loaded successfully.")

# ------------------------------------------------
# 5. PREPROCESSING
# ------------------------------------------------

mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

def prepare_image(image):
    resized = image.resize(
        (inference_size, inference_size),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(resized, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(array).permute(2, 0, 1)

    tensor = (tensor - mean) / std

    tensor = tensor.unsqueeze(0).to(device)

    if device == "cuda":
        tensor = tensor.half()

    return tensor

# ------------------------------------------------
# 6. MODEL INFERENCE
# ------------------------------------------------

def predict_mask(image):
    input_tensor = prepare_image(image)

    with torch.inference_mode():
        output = model(input_tensor)

        if isinstance(output, (tuple, list)):
            prediction = output[-1]
        elif isinstance(output, dict):
            prediction = output.get("logits", output.get("pred"))
        elif hasattr(output, "logits"):
            prediction = output.logits
        else:
            prediction = output

        if prediction is None:
            raise RuntimeError("Could not identify model prediction output.")

        prediction = prediction.sigmoid()
        prediction = prediction.float().cpu()

    prediction = prediction[0].squeeze().numpy()

    prediction = np.nan_to_num(
        prediction,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    prediction = np.clip(prediction, 0, 1)

    mask = Image.fromarray(
        (prediction * 255).astype(np.uint8),
        mode="L"
    )

    # Restore mask to original image dimensions
    mask = mask.resize(
        image.size,
        Image.Resampling.LANCZOS
    )

    del input_tensor, output, prediction
    if device == "cuda":
        torch.cuda.empty_cache()

    return mask

# ------------------------------------------------
# 7. PROCESS THE 20 IMAGES
# ------------------------------------------------

records = []

for index, image_path in enumerate(selected_images, start=1):

    print(f"\n[{index:02d}/{len(selected_images):02d}] Processing: {image_path.name}")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)

            with Image.open(image_path) as source:
                original = ImageOps.exif_transpose(source).convert("RGB")

        original_size = original.size

        # Generate soft foreground mask
        soft_mask = predict_mask(original)

        # Generate binary mask for inspection
        binary_mask = soft_mask.point(
            lambda p: 255 if p >= BINARY_THRESHOLD else 0
        )

        # Apply soft mask as alpha channel
        cutout = original.convert("RGBA")
        cutout.putalpha(soft_mask)

        # Composite on a neutral gray background for visual inspection
        gray_background = Image.new(
            "RGBA",
            original_size,
            (190, 190, 190, 255)
        )

        preview = Image.alpha_composite(
            gray_background,
            cutout
        ).convert("RGB")

        # Unique output filenames
        safe_stem = "".join(
            ch if ch.isalnum() or ch in "-_" else "_"
            for ch in image_path.stem
        )[:70]

        file_id = f"{index:02d}_{safe_stem}"

        # Save outputs separately; original image remains untouched
        soft_path = MASK_DIR / f"{file_id}_soft_mask.png"
        binary_path = BINARY_DIR / f"{file_id}_binary_mask.png"
        cutout_path = CUTOUT_DIR / f"{file_id}_cutout.png"
        preview_path = PREVIEW_DIR / f"{file_id}_gray_preview.jpg"

        soft_mask.save(soft_path, optimize=True)
        binary_mask.save(binary_path, optimize=True)
        cutout.save(cutout_path, optimize=True)
        preview.save(preview_path, quality=95)

        records.append({
            "index": index,
            "source_image": str(image_path),
            "filename": image_path.name,
            "width": original_size[0],
            "height": original_size[1],
            "soft_mask": str(soft_path),
            "binary_mask": str(binary_path),
            "transparent_cutout": str(cutout_path),
            "gray_preview": str(preview_path),
            "status": "SUCCESS",
            "error": ""
        })

        print(f"   Saved successfully | Dimensions: {original_size}")

        del original, soft_mask, binary_mask
        del cutout, preview, gray_background
        gc.collect()

        if device == "cuda":
            torch.cuda.empty_cache()

    except Exception as e:
        print(f"   ERROR: {e}")

        records.append({
            "index": index,
            "source_image": str(image_path),
            "filename": image_path.name,
            "width": None,
            "height": None,
            "soft_mask": "",
            "binary_mask": "",
            "transparent_cutout": "",
            "gray_preview": "",
            "status": "FAILED",
            "error": str(e)
        })

# ------------------------------------------------
# 8. SAVE MANIFEST
# ------------------------------------------------

manifest = pd.DataFrame(records)

manifest_path = OUTPUT_DIR / "PILOT_20_MANIFEST.csv"
manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")

# ------------------------------------------------
# 9. CREATE VISUAL COMPARISON GRID
# Each tile: Original | Predicted Mask | Isolated Artifact
# ------------------------------------------------

successful = [
    r for r in records
    if r["status"] == "SUCCESS"
]

if successful:

    THUMB = 250
    LABEL_H = 32
    TILE_W = THUMB * 3
    TILE_H = THUMB + LABEL_H

    COLS = 5
    ROWS = int(np.ceil(len(successful) / COLS))

    GAP = 18

    grid = Image.new(
        "RGB",
        (
            COLS * TILE_W + (COLS + 1) * GAP,
            ROWS * TILE_H + (ROWS + 1) * GAP
        ),
        (235, 235, 235)
    )

    draw = ImageDraw.Draw(grid)

    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            16
        )
    except Exception:
        font = ImageFont.load_default()

    for i, record in enumerate(successful):

        row = i // COLS
        col = i % COLS

        x = GAP + col * (TILE_W + GAP)
        y = GAP + row * (TILE_H + GAP)

        with Image.open(record["source_image"]) as im:
            original = ImageOps.exif_transpose(im).convert("RGB")

        with Image.open(record["soft_mask"]) as im:
            mask = im.convert("L")

        with Image.open(record["gray_preview"]) as im:
            isolated = im.convert("RGB")

        def make_thumb(img, mode):
            img = img.copy()
            img.thumbnail((THUMB, THUMB), Image.Resampling.LANCZOS)

            if mode == "mask":
                canvas = Image.new("RGB", (THUMB, THUMB), (100, 100, 100))
                img = img.convert("RGB")
            else:
                canvas = Image.new("RGB", (THUMB, THUMB), (210, 210, 210))

            px = (THUMB - img.width) // 2
            py = (THUMB - img.height) // 2

            canvas.paste(img, (px, py))
            return canvas

        panels = [
            make_thumb(original, "original"),
            make_thumb(mask, "mask"),
            make_thumb(isolated, "isolated")
        ]

        labels = ["ORIGINAL", "PREDICTED MASK", "ISOLATED OBJECT"]

        for j, (panel, label) in enumerate(zip(panels, labels)):

            panel_x = x + j * THUMB
            draw.text(
                (panel_x + 5, y + 5),
                label,
                fill=(20, 20, 20),
                font=font
            )

            grid.paste(
                panel,
                (panel_x, y + LABEL_H)
            )

        del original, mask, isolated, panels

    grid_path = OUTPUT_DIR / "PILOT_20_VISUAL_COMPARISON.jpg"
    grid.save(grid_path, quality=94)

    print("\nDisplaying comparison grid...")
    plt.figure(figsize=(25, max(9, ROWS * 3.2)))
    plt.imshow(grid)
    plt.axis("off")
    plt.tight_layout()
    plt.show()

# ------------------------------------------------
# 10. FINAL REPORT
# ------------------------------------------------

success_count = sum(r["status"] == "SUCCESS" for r in records)
failed_count = len(records) - success_count

print("\n" + "=" * 70)
print("BIREFNET-HR PILOT RESULTS")
print("=" * 70)

print(f"Images selected:       {len(selected_images)}")
print(f"Successfully processed:{success_count:>8}")
print(f"Failed:                {failed_count:>8}")

print(f"\nOutput directory:\n{OUTPUT_DIR}")
print(f"\nManifest:\n{manifest_path}")

print("\nOutput folders:")
print(f"1. Soft masks:          {MASK_DIR}")
print(f"2. Binary masks:        {BINARY_DIR}")
print(f"3. Transparent cutouts: {CUTOUT_DIR}")
print(f"4. Gray previews:       {PREVIEW_DIR}")

if successful:
    print(f"\nVisual comparison:\n{OUTPUT_DIR / 'PILOT_20_VISUAL_COMPARISON.jpg'}")

print("\nOriginal images were NOT modified or deleted.")
print("=" * 70)

# ======================================================================
# PROJECT CELL 3 | ORIGINAL HISTORY INDEX 5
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
# PROJECT CELL 4 | ORIGINAL HISTORY INDEX 6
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
# PROJECT CELL 5 | ORIGINAL HISTORY INDEX 7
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
MAX_OBJECTS = 500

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
# PROJECT CELL 6 | ORIGINAL HISTORY INDEX 9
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
MAX_OBJECTS = 100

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
# PROJECT CELL 7 | ORIGINAL HISTORY INDEX 10
# ======================================================================

# =====================================================================
# THE MET - EGYPTIAN ART AUTHENTICITY PROJECT
# PHASE 4 - MASTER DATASET CONSTRUCTION
#
# Expected input:
#   500 objects  -> 1,689 images
#   100 objects  ->   332 images
#   Total        -> 2,021 images
#
# Each image is linked to:
#   - Original image
#   - BiRefNet soft mask
#   - Neutral-background preview
#   - Original object IDs
#   - Archaeological metadata where available
#
# No new image downloads.
# No segmentation inference.
# No original image deletion or modification.
# No GPU required.
# =====================================================================

import os
import re
import gc
import json
import hashlib
import warnings

from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from PIL import Image, ImageOps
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

CHECKPOINT_FILE = ROOT / "43_OBJECT_IMAGE_METADATA.jsonl"

SEGMENTATION_MANIFESTS = [

    SEG_DIR / "FINAL_SEGMENTATION_MANIFEST.csv",

    SEG_DIR / "86_BIREFNET_BATCH_501_600_MANIFEST.csv"

]

MASTER_DIR = ROOT / "90_MASTER_DATASET"

MASTER_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Output files

IMAGE_MASTER_FILE = (
    MASTER_DIR / "90_MASTER_IMAGE_DATASET.csv"
)

OBJECT_MASTER_FILE = (
    MASTER_DIR / "91_MASTER_OBJECT_DATASET.csv"
)

LINKS_FILE = (
    MASTER_DIR / "92_IMAGE_OBJECT_LINKS.csv"
)

REVIEW_FILE = (
    MASTER_DIR / "93_MASTER_DATASET_REVIEW.csv"
)

TRAINING_CANDIDATES_FILE = (
    MASTER_DIR / "94_MASTER_TRAINING_CANDIDATES.csv"
)

SUMMARY_FILE = (
    MASTER_DIR / "95_MASTER_DATASET_SUMMARY.json"
)

EXPECTED_SEGMENTED_IMAGES = 2021

EXPECTED_DISTINCT_OBJECTS = 600

warnings.filterwarnings(
    "ignore",
    category=Image.DecompressionBombWarning
)


# =====================================================================
# 2. ENVIRONMENT VALIDATION
# =====================================================================

print("=" * 75)
print("THE MET - MASTER DATASET CONSTRUCTION")
print("=" * 75)

required_paths = [

    IMAGE_DIR,

    MASK_DIR,

    PREVIEW_DIR,

    QC_FILE,

    DOWNLOAD_FILE

]

for path in required_paths:

    if not path.exists():

        raise FileNotFoundError(
            f"Required input missing: {path}"
        )

print("Original images directory: FOUND")
print("Segmentation masks directory: FOUND")
print("Neutral previews directory: FOUND")
print("QC manifest: FOUND")
print("Download manifest: FOUND")

print("GPU required: NO")


# =====================================================================
# 3. HELPER FUNCTIONS
# =====================================================================

def normalize_column(name):

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(name).strip().lower()
    ).strip("_")


def get_column(df, aliases):

    normalized = {
        normalize_column(col): col
        for col in df.columns
    }

    for alias in aliases:

        key = normalize_column(alias)

        if key in normalized:

            return normalized[key]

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


def parse_ids(value):

    if value is None:
        return []

    if isinstance(
        value,
        (list, tuple, set, np.ndarray)
    ):

        result = []

        for item in value:

            result.extend(
                parse_ids(item)
            )

        return sorted(set(result))

    try:

        if pd.isna(value):
            return []

    except Exception:
        pass

    text = str(value).strip()

    if not text:
        return []

    if text.lower() in ["nan", "none", "null"]:
        return []

    try:

        parsed = json.loads(text)

        if isinstance(parsed, (list, tuple, set)):

            return parse_ids(parsed)

        if isinstance(parsed, dict):

            for key in [
                "objectIDs",
                "object_ids",
                "objectID",
                "object_id"
            ]:

                if key in parsed:

                    return parse_ids(parsed[key])

    except Exception:

        pass

    import ast

    try:

        parsed = ast.literal_eval(text)

        if isinstance(parsed, (list, tuple, set)):

            return parse_ids(parsed)

    except Exception:

        pass

    # Numeric Met object identifiers.
    ids = re.findall(
        r"(?<!\d)\d{4,}(?!\d)",
        text
    )

    return sorted(set(ids))


def resolve_path(value, base_dirs):

    text = safe_text(value)

    if not text:
        return None

    original = Path(
        text.replace("\\", "/")
    )

    candidates = []

    if original.is_absolute():

        candidates.append(original)

    else:

        for base in base_dirs:

            candidates.append(
                base / original
            )

        candidates.append(
            IMAGE_DIR / original.name
        )

    for candidate in candidates:

        try:

            if candidate.is_file():

                return candidate.resolve()

        except Exception:

            continue

    return None


def get_row_value(row, aliases):

    for alias in aliases:

        key = normalize_column(alias)

        if key in row:

            return row[key]

    return None


# =====================================================================
# 4. LOAD QC AND DOWNLOAD MANIFESTS
# =====================================================================

print("\nPHASE 1 - LOADING SOURCE DATA")

qc = pd.read_csv(
    QC_FILE,
    low_memory=False
)

downloads = pd.read_csv(
    DOWNLOAD_FILE,
    low_memory=False
)

print("QC images:", f"{len(qc):,}")
print("Download manifest records:", f"{len(downloads):,}")


# QC filename / path columns

qc_filename_col = get_column(
    qc,
    ["filename", "file_name", "image_filename"]
)

qc_full_path_col = get_column(
    qc,
    ["full_path", "resolved_image_path", "absolute_path"]
)

qc_object_col = get_column(
    qc,
    ["objectID", "object_id"]
)

if qc_filename_col is None:

    raise RuntimeError(
        "QC filename column was not found."
    )

# Build QC lookup by filename.

qc_lookup = {}

for _, row in qc.iterrows():

    filename = safe_text(
        row.get(qc_filename_col)
    )

    if not filename:
        continue

    qc_lookup[Path(filename).name] = row.to_dict()


# =====================================================================
# 5. BUILD DOWNLOAD IMAGE / OBJECT MAPPING
# =====================================================================

print("\nPHASE 2 - OBJECT ID MAPPING")

download_path_col = get_column(
    downloads,
    ["file_path", "local_path", "filename"]
)

download_ids_col = get_column(
    downloads,
    ["objectIDs", "object_ids"]
)

download_url_col = get_column(
    downloads,
    ["image_url"]
)

if download_path_col is None:

    raise RuntimeError(
        "Download manifest file_path column not found."
    )

if download_ids_col is None:

    raise RuntimeError(
        "Download manifest objectIDs column not found."
    )

download_mapping = {}

for _, row in downloads.iterrows():

    path_value = safe_text(
        row.get(download_path_col)
    )

    if not path_value:
        continue

    filename = Path(
        path_value.replace("\\", "/")
    ).name

    ids = parse_ids(
        row.get(download_ids_col)
    )

    if filename:

        download_mapping.setdefault(
            filename,
            set()
        ).update(ids)

print(
    "Images with download-manifest associations:",
    f"{len(download_mapping):,}"
)


# =====================================================================
# 6. LOAD OBJECT METADATA
# =====================================================================

print("\nPHASE 3 - LOADING ARCHAEOLOGICAL METADATA")

object_metadata = {}

if CHECKPOINT_FILE.exists():

    with open(
        CHECKPOINT_FILE,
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
# 7. LOAD BOTH SEGMENTATION MANIFESTS
# =====================================================================

print("\nPHASE 4 - LOADING SEGMENTATION RESULTS")

segmentation_records = {}

manifest_statistics = []

for manifest_path in SEGMENTATION_MANIFESTS:

    if not manifest_path.exists():

        print(
            "Manifest unavailable:",
            manifest_path.name
        )

        continue

    df = pd.read_csv(
        manifest_path,
        low_memory=False
    )

    print(
        "Loaded:",
        manifest_path.name,
        "| Rows:",
        len(df)
    )

    manifest_statistics.append({
        "manifest": manifest_path.name,
        "rows": len(df)
    })

    # ---------------------------------------------------------
    # Resolve relevant columns.
    # ---------------------------------------------------------

    filename_col = get_column(
        df,
        [
            "filename",
            "file_name",
            "image_filename"
        ]
    )

    original_path_col = get_column(
        df,
        [
            "image_path",
            "source_image",
            "original_image_path",
            "full_path"
        ]
    )

    object_ids_col = get_column(
        df,
        [
            "object_ids",
            "objectIDs",
            "object_ids_json"
        ]
    )

    mask_col = get_column(
        df,
        [
            "mask_path",
            "soft_mask",
            "soft_mask_path",
            "segmentation_mask_path",
            "binary_mask"
        ]
    )

    preview_col = get_column(
        df,
        [
            "preview_path",
            "gray_preview_path",
            "gray_background_preview",
            "cutout_preview"
        ]
    )

    if filename_col is None and original_path_col is None:

        print(
            "WARNING: No filename column in:",
            manifest_path.name
        )

        continue

    # ---------------------------------------------------------
    # Read records.
    # ---------------------------------------------------------

    for _, row in df.iterrows():

        filename = ""

        if filename_col is not None:

            filename = safe_text(
                row.get(filename_col)
            )

        if not filename and original_path_col is not None:

            filename = Path(
                safe_text(
                    row.get(original_path_col)
                ).replace("\\", "/")
            ).name

        if not filename:
            continue

        filename = Path(filename).name

        # Get image path from segmentation manifest or QC.
        original_path = None

        if original_path_col is not None:

            original_path = resolve_path(

                row.get(original_path_col),

                [
                    ROOT,
                    IMAGE_DIR
                ]

            )

        if original_path is None:

            qc_record = qc_lookup.get(
                filename,
                {}
            )

            if qc_full_path_col is not None:

                original_path = resolve_path(

                    qc_record.get(qc_full_path_col),

                    [
                        ROOT,
                        IMAGE_DIR
                    ]

                )

        if original_path is None:

            original_path = resolve_path(
                filename,
                [IMAGE_DIR]
            )

        # Get object IDs from segmentation manifest.
        object_ids = set()

        if object_ids_col is not None:

            object_ids.update(
                parse_ids(
                    row.get(object_ids_col)
                )
            )

        # Add authoritative download-manifest associations.
        object_ids.update(
            download_mapping.get(filename, set())
        )

        # QC object ID is an additional cross-check / fallback.
        qc_record = qc_lookup.get(
            filename,
            {}
        )

        if qc_object_col is not None:

            object_ids.update(
                parse_ids(
                    qc_record.get(qc_object_col)
                )
            )

        # Resolve mask path.
        mask_path = None

        if mask_col is not None:

            mask_path = resolve_path(

                row.get(mask_col),

                [
                    ROOT,
                    SEG_DIR,
                    MASK_DIR
                ]

            )

        stem = Path(filename).stem

        if mask_path is None:

            possible_masks = [

                MASK_DIR / f"{stem}.png",

                MASK_DIR / f"{stem}_mask.png",

                MASK_DIR / f"{stem}_soft_mask.png"

            ]

            for candidate in possible_masks:

                if candidate.is_file():

                    mask_path = candidate.resolve()

                    break

        # Resolve preview path.
        preview_path = None

        if preview_col is not None:

            preview_path = resolve_path(

                row.get(preview_col),

                [
                    ROOT,
                    SEG_DIR,
                    PREVIEW_DIR
                ]

            )

        if preview_path is None:

            possible_previews = [

                PREVIEW_DIR / f"{stem}.jpg",

                PREVIEW_DIR / f"{stem}.jpeg",

                PREVIEW_DIR / f"{stem}_preview.jpg"

            ]

            for candidate in possible_previews:

                if candidate.is_file():

                    preview_path = candidate.resolve()

                    break

        record = {

            "filename": filename,

            "original_image_path": (
                str(original_path)
                if original_path else ""
            ),

            "mask_path": (
                str(mask_path)
                if mask_path else ""
            ),

            "preview_path": (
                str(preview_path)
                if preview_path else ""
            ),

            "object_ids": sorted(object_ids),

            "source_manifest": manifest_path.name,

            "segmentation_status": "PROCESSED"

        }

        # Prefer a record with more complete paths.
        previous = segmentation_records.get(filename)

        if previous is None:

            segmentation_records[filename] = record

        else:

            merged_ids = set(
                previous["object_ids"]
            ) | set(
                record["object_ids"]
            )

            record["object_ids"] = sorted(merged_ids)

            if (
                not record["mask_path"]
                and previous["mask_path"]
            ):

                record["mask_path"] = previous["mask_path"]

            if (
                not record["preview_path"]
                and previous["preview_path"]
            ):

                record["preview_path"] = previous["preview_path"]

            if (
                not record["original_image_path"]
                and previous["original_image_path"]
            ):

                record["original_image_path"] = previous["original_image_path"]

            segmentation_records[filename] = record


print(
    "\nUnique images in segmentation manifests:",
    f"{len(segmentation_records):,}"
)


# =====================================================================
# 8. DISCOVER EXISTING MASKS / PREVIEWS
# =====================================================================

print("\nPHASE 5 - LOCATING SEGMENTATION FILES")

mask_files = {

    p.name: p

    for p in MASK_DIR.glob("*.png")

    if p.is_file()

}

preview_files = {

    p.name: p

    for p in PREVIEW_DIR.iterdir()

    if p.is_file()

    and p.suffix.lower() in [".jpg", ".jpeg", ".png"]

}

print("Mask files found:", f"{len(mask_files):,}")

print("Preview files found:", f"{len(preview_files):,}")


# =====================================================================
# 9. VALIDATE EACH IMAGE, MASK AND PREVIEW
# =====================================================================

print("\nPHASE 6 - IMAGE / MASK CONSISTENCY VALIDATION")


def inspect_image(path):

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore",
            Image.DecompressionBombWarning
        )

        with Image.open(path) as im:

            width, height = im.size

            fmt = im.format or ""

            im.verify()

        return {

            "width": width,

            "height": height,

            "format": fmt

        }


def inspect_mask(path):

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore",
            Image.DecompressionBombWarning
        )

        with Image.open(path) as im:

            mask = im.convert("L")

            width, height = mask.size

            array = np.asarray(mask)

            im.verify()

    foreground_ratio = float(
        np.mean(array >= 128)
    )

    soft_mean = float(
        np.mean(array) / 255.0
    )

    return {

        "width": width,

        "height": height,

        "foreground_ratio": foreground_ratio,

        "soft_mask_mean": soft_mean

    }


master_rows = []

review_rows = []

rebuilt_previews = 0


for filename, record in tqdm(

    segmentation_records.items(),

    desc="Building master image records"

):

    original_path = resolve_path(

        record["original_image_path"],

        [
            ROOT,
            IMAGE_DIR
        ]

    )

    if original_path is None:

        original_path = resolve_path(
            filename,
            [IMAGE_DIR]
        )

    mask_path = resolve_path(
        record["mask_path"],
        [
            ROOT,
            SEG_DIR,
            MASK_DIR
        ]
    )

    # Fallback to exact basename.
    if mask_path is None:

        mask_path = mask_files.get(
            f"{Path(filename).stem}.png"
        )

    preview_path = resolve_path(
        record["preview_path"],
        [
            ROOT,
            SEG_DIR,
            PREVIEW_DIR
        ]
    )

    if preview_path is None:

        stem = Path(filename).stem

        for ext in [".jpg", ".jpeg", ".png"]:

            candidate = preview_files.get(
                stem + ext
            )

            if candidate is not None:

                preview_path = candidate

                break

    object_ids = record["object_ids"]

    qc_record = qc_lookup.get(filename, {})

    status_flags = []

    original_info = None
    mask_info = None
    preview_info = None

    # ---------------------------------------------------------
    # Original image validation
    # ---------------------------------------------------------

    if original_path is None or not original_path.exists():

        status_flags.append(
            "ORIGINAL_IMAGE_MISSING"
        )

    else:

        try:

            original_info = inspect_image(
                original_path
            )

        except Exception as e:

            status_flags.append(
                "ORIGINAL_IMAGE_INVALID"
            )

    # ---------------------------------------------------------
    # Mask validation
    # ---------------------------------------------------------

    if mask_path is None or not mask_path.exists():

        status_flags.append(
            "MASK_MISSING"
        )

    else:

        try:

            mask_info = inspect_mask(
                mask_path
            )

        except Exception as e:

            status_flags.append(
                "MASK_INVALID"
            )

    # ---------------------------------------------------------
    # Mask-to-image dimensions
    # ---------------------------------------------------------

    if original_info and mask_info:

        if (

            original_info["width"] != mask_info["width"]

            or original_info["height"] != mask_info["height"]

        ):

            status_flags.append(
                "MASK_DIMENSION_MISMATCH"
            )

    # ---------------------------------------------------------
    # Mask content sanity checks
    # ---------------------------------------------------------

    if mask_info:

        ratio = mask_info["foreground_ratio"]

        if ratio < 0.002:

            status_flags.append(
                "MASK_ALMOST_EMPTY"
            )

        elif ratio > 0.98:

            status_flags.append(
                "MASK_COVERS_ALMOST_ENTIRE_IMAGE"
            )

    # ---------------------------------------------------------
    # Object mapping
    # ---------------------------------------------------------

    if not object_ids:

        status_flags.append(
            "OBJECT_ID_MAPPING_MISSING"
        )

    # ---------------------------------------------------------
    # Preview validation / recovery
    # ---------------------------------------------------------

    if (

        original_path is not None

        and mask_path is not None

        and mask_path.exists()

    ):

        preview_valid = False

        if preview_path is not None and preview_path.exists():

            try:

                preview_info = inspect_image(
                    preview_path
                )

                preview_valid = True

            except Exception:

                preview_valid = False

        if not preview_valid:

            try:

                with warnings.catch_warnings():

                    warnings.simplefilter(
                        "ignore",
                        Image.DecompressionBombWarning
                    )

                    with Image.open(original_path) as im:

                        original = ImageOps.exif_transpose(
                            im
                        ).convert("RGB")

                    with Image.open(mask_path) as im:

                        mask = im.convert("L")

                # Rebuild preview only from original and saved mask.
                # No segmentation inference is performed.

                if mask.size != original.size:

                    mask = mask.resize(
                        original.size,
                        Image.Resampling.BILINEAR
                    )

                gray = Image.new(
                    "RGB",
                    original.size,
                    (128, 128, 128)
                )

                preview = Image.composite(
                    original,
                    gray,
                    mask
                )

                preview_path = (
                    PREVIEW_DIR / f"{Path(filename).stem}.jpg"
                )

                preview.save(

                    preview_path,

                    "JPEG",

                    quality=92,

                    optimize=True

                )

                rebuilt_previews += 1

                preview_info = {
                    "width": original.width,
                    "height": original.height
                }

            except Exception:

                status_flags.append(
                    "PREVIEW_CREATION_FAILED"
                )

    else:

        if "MASK_MISSING" in status_flags:

            status_flags.append(
                "PREVIEW_NOT_REBUILDABLE"
            )

    # ---------------------------------------------------------
    # Final status
    # ---------------------------------------------------------

    if not status_flags:

        master_status = "READY"

    elif any(

        flag in status_flags

        for flag in [
            "ORIGINAL_IMAGE_MISSING",
            "ORIGINAL_IMAGE_INVALID",
            "MASK_MISSING",
            "MASK_INVALID",
            "MASK_DIMENSION_MISMATCH"
        ]

    ):

        master_status = "INCOMPLETE"

    else:

        master_status = "REVIEW"


    # ---------------------------------------------------------
    # Master record
    # ---------------------------------------------------------

    image_key = hashlib.sha256(
        filename.encode("utf-8")
    ).hexdigest()[:20]

    row = {

        "image_id": image_key,

        "filename": filename,

        "original_image_path": (
            str(original_path)
            if original_path else ""
        ),

        "mask_path": (
            str(mask_path)
            if mask_path else ""
        ),

        "preview_path": (
            str(preview_path)
            if preview_path else ""
        ),

        "object_ids_json": json.dumps(
            object_ids,
            ensure_ascii=False
        ),

        "primary_object_id": (
            object_ids[0]
            if object_ids else ""
        ),

        "object_count": len(object_ids),

        "original_width": (
            original_info["width"]
            if original_info else None
        ),

        "original_height": (
            original_info["height"]
            if original_info else None
        ),

        "mask_width": (
            mask_info["width"]
            if mask_info else None
        ),

        "mask_height": (
            mask_info["height"]
            if mask_info else None
        ),

        "mask_foreground_ratio": (
            round(
                mask_info["foreground_ratio"],
                6
            )
            if mask_info else None
        ),

        "mask_soft_mean": (
            round(
                mask_info["soft_mask_mean"],
                6
            )
            if mask_info else None
        ),

        "image_sha256": safe_text(
            qc_record.get("sha256", "")
        ),

        "image_format": (
            original_info["format"]
            if original_info else ""
        ),

        "segmentation_model": "BiRefNet_HR",

        "segmentation_batch": record["source_manifest"],

        "master_status": master_status,

        "review_flags": " | ".join(status_flags)

    }

    master_rows.append(row)

    if master_status != "READY":

        review_rows.append(row)


# =====================================================================
# 10. BUILD MASTER IMAGE TABLE
# =====================================================================

print("\nPHASE 7 - MASTER IMAGE DATASET")

image_master = pd.DataFrame(
    master_rows
)

if image_master.empty:

    raise RuntimeError(
        "The master image dataset is empty. "
        "No output files were written."
    )

image_master = image_master.drop_duplicates(
    subset=["filename"],
    keep="last"
).reset_index(drop=True)


# =====================================================================
# 11. BUILD IMAGE-TO-OBJECT RELATIONSHIP TABLE
# =====================================================================

print("\nPHASE 8 - IMAGE / OBJECT RELATIONSHIPS")

link_rows = []

for _, row in image_master.iterrows():

    ids = parse_ids(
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

links_df = pd.DataFrame(link_rows)

if not links_df.empty:

    links_df = links_df.drop_duplicates(
        subset=["image_id", "objectID"]
    ).reset_index(drop=True)


# =====================================================================
# 12. BUILD ONE RECORD PER DISTINCT OBJECT
# =====================================================================

print("\nPHASE 9 - MASTER OBJECT DATASET")

object_groups = defaultdict(list)

for _, row in image_master.iterrows():

    ids = parse_ids(
        row["object_ids_json"]
    )

    for object_id in ids:

        object_groups[object_id].append(row)


object_rows = []

for object_id, images in object_groups.items():

    metadata = object_metadata.get(
        str(object_id),
        {}
    )

    image_filenames = [
        row["filename"]
        for row in images
    ]

    object_rows.append({

        "objectID": object_id,

        "title": metadata.get("title", ""),

        "objectName": metadata.get("objectName", ""),

        "accessionNumber": metadata.get("accessionNumber", ""),

        "objectDate": metadata.get("objectDate", ""),

        "objectBeginDate": metadata.get("objectBeginDate", ""),

        "objectEndDate": metadata.get("objectEndDate", ""),

        "period": metadata.get("period", ""),

        "dynasty": metadata.get("dynasty", ""),

        "reign": metadata.get("reign", ""),

        "medium": metadata.get("medium", ""),

        "classification": metadata.get("classification", ""),

        "country": metadata.get("country", ""),

        "region": metadata.get("region", ""),

        "image_count": len(images),

        "image_filenames_json": json.dumps(
            image_filenames,
            ensure_ascii=False
        ),

        "all_images_ready": all(
            row["master_status"] == "READY"
            for row in images
        )

    })


object_master = pd.DataFrame(
    object_rows
)

if not object_master.empty:

    object_master = object_master.sort_values(
        "objectID"
    ).reset_index(drop=True)


# =====================================================================
# 13. PREPARE TRAINING CANDIDATE TABLE
# =====================================================================

print("\nPHASE 10 - TRAINING CANDIDATES")

training_candidates = image_master[

    (image_master["master_status"] == "READY")

    &

    (image_master["object_count"] > 0)

].copy()

# Do not create random image-level training splits here.
# Splitting will be done later by objectID to prevent leakage.


# =====================================================================
# 14. DATASET STATISTICS
# =====================================================================

print("\nPHASE 11 - DATASET STATISTICS")

total_images = len(image_master)

ready_images = int(
    (image_master["master_status"] == "READY").sum()
)

review_images = int(
    (image_master["master_status"] == "REVIEW").sum()
)

incomplete_images = int(
    (image_master["master_status"] == "INCOMPLETE").sum()
)

total_objects = (
    int(image_master["primary_object_id"].nunique())
    if not image_master.empty
    else 0
)

mapped_images = int(
    (image_master["object_count"] > 0).sum()
)

missing_mapping_images = total_images - mapped_images

images_per_object = (
    image_master.groupby("primary_object_id")
    .size()
    .replace("", np.nan)
    .dropna()
)

print("Master images:", total_images)

print("Ready images:", ready_images)

print("Images requiring review:", review_images)

print("Incomplete images:", incomplete_images)

print("Distinct primary object IDs:", total_objects)

print("Mapped image records:", mapped_images)

print("Unmapped image records:", missing_mapping_images)

print("Image-object links:", len(links_df))

print("Rebuilt previews:", rebuilt_previews)


# =====================================================================
# 15. SAVE MASTER TABLES
# =====================================================================

print("\nPHASE 12 - SAVING MASTER DATASETS")


def save_csv(df, path):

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


save_csv(
    image_master,
    IMAGE_MASTER_FILE
)

save_csv(
    object_master,
    OBJECT_MASTER_FILE
)

save_csv(
    links_df,
    LINKS_FILE
)

save_csv(
    pd.DataFrame(review_rows),
    REVIEW_FILE
)

save_csv(
    training_candidates,
    TRAINING_CANDIDATES_FILE
)


# =====================================================================
# 16. SAVE SUMMARY
# =====================================================================

summary = {

    "project": "THE MET - EGYPTIAN ART",

    "phase": "MASTER DATASET CONSTRUCTION",

    "expected_segmented_images":
        EXPECTED_SEGMENTED_IMAGES,

    "actual_manifest_images":
        total_images,

    "ready_images":
        ready_images,

    "review_images":
        review_images,

    "incomplete_images":
        incomplete_images,

    "expected_distinct_objects":
        EXPECTED_DISTINCT_OBJECTS,

    "actual_distinct_primary_objects":
        total_objects,

    "mapped_images":
        mapped_images,

    "unmapped_images":
        missing_mapping_images,

    "image_object_links":
        len(links_df),

    "object_image_records":
        len(object_master),

    "training_candidate_images":
        len(training_candidates),

    "rebuilt_previews":
        rebuilt_previews,

    "original_images_modified":
        False,

    "original_images_deleted":
        False,

    "new_images_downloaded":
        False,

    "segmentation_rerun":
        False,

    "random_image_level_split_created":
        False,

    "grouping_by_object_for_future_splits":
        True,

    "master_directory":
        str(MASTER_DIR)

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
# 17. FINAL REPORT
# =====================================================================

print("\n")
print("#" * 75)

print("THE MET - MASTER DATASET COMPLETED")

print("#" * 75)

for key, value in summary.items():

    print(f"{key}: {value}")


print("\nMASTER OUTPUT FILES:")

print(IMAGE_MASTER_FILE)

print(OBJECT_MASTER_FILE)

print(LINKS_FILE)

print(REVIEW_FILE)

print(TRAINING_CANDIDATES_FILE)

print(SUMMARY_FILE)


print("\nIMPORTANT:")

print("- All original images remain unchanged.")

print("- All saved masks remain unchanged.")

print("- No new image inference was performed.")

print("- Object associations are retained.")

print("- Training/test splitting has not yet been performed.")

print("- Future splitting must be grouped by objectID.")

print("#" * 75)

gc.collect()

# ======================================================================
# PROJECT CELL 8 | ORIGINAL HISTORY INDEX 11
# ======================================================================

# =====================================================================
# THE MET - MASTER DATASET DIAGNOSTIC AUDIT
# Identify why 2,017 images were classified as INCOMPLETE.
#
# NO IMAGE DOWNLOADS
# NO SEGMENTATION
# NO FILE DELETION
# NO EXISTING OUTPUT MODIFICATION
# =====================================================================

import os
import re
import json
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm


# =====================================================================
# 1. PATHS
# =====================================================================

ROOT = Path(
    "/kaggle/working/MET_EGYPTIAN_CENSUS_BULK"
)

IMAGE_DIR = ROOT / "DOWNLOADED_IMAGES"

QC_DIR = ROOT / "70_DATASET_QUALITY_CONTROL"

SEG_DIR = ROOT / "72_BIREFNET_HR_500_FAST"

MASK_DIR = SEG_DIR / "01_SOFT_MASKS"

PREVIEW_DIR = SEG_DIR / "02_GRAY_BACKGROUND_PREVIEWS"

MASTER_DIR = ROOT / "90_MASTER_DATASET"

AUDIT_DIR = ROOT / "96_MASTER_DIAGNOSTIC_AUDIT"

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MASTER_FILE = MASTER_DIR / "90_MASTER_IMAGE_DATASET.csv"

OBJECT_FILE = MASTER_DIR / "91_MASTER_OBJECT_DATASET.csv"

LINK_FILE = MASTER_DIR / "92_IMAGE_OBJECT_LINKS.csv"

SEGMENTATION_MANIFESTS = [
    SEG_DIR / "FINAL_SEGMENTATION_MANIFEST.csv",
    SEG_DIR / "86_BIREFNET_BATCH_501_600_MANIFEST.csv"
]

# =====================================================================
# 2. BASIC VALIDATION
# =====================================================================

print("=" * 75)
print("THE MET - MASTER DATASET DIAGNOSTIC AUDIT")
print("=" * 75)

required = [
    IMAGE_DIR,
    MASK_DIR,
    PREVIEW_DIR,
    MASTER_FILE
]

for path in required:

    if not path.exists():
        raise FileNotFoundError(path)

master = pd.read_csv(
    MASTER_FILE,
    low_memory=False,
    keep_default_na=False
)

print("\nPHASE 1 - EXISTING MASTER DATASET")

print("Master records:", f"{len(master):,}")
print("Columns:", list(master.columns))


# =====================================================================
# 3. LOAD ORIGINAL SEGMENTATION MANIFESTS
# =====================================================================

print("\nPHASE 2 - SEGMENTATION MANIFEST AUDIT")

manifest_frames = []
manifest_rows = []

for manifest_path in SEGMENTATION_MANIFESTS:

    if not manifest_path.exists():
        print("Missing manifest:", manifest_path.name)
        continue

    df = pd.read_csv(
        manifest_path,
        low_memory=False,
        keep_default_na=False
    )

    print(
        manifest_path.name,
        "| Rows:",
        f"{len(df):,}",
        "| Columns:",
        list(df.columns)
    )

    df["_source_manifest"] = manifest_path.name

    manifest_frames.append(df)

    filename_col = next(
        (
            c for c in df.columns
            if str(c).lower() in [
                "filename",
                "file_name",
                "image_filename"
            ]
        ),
        None
    )

    if filename_col:

        for _, row in df.iterrows():

            filename = Path(
                str(row[filename_col]).replace("\\", "/")
            ).name

            manifest_rows.append({

                "filename": filename,

                "source_manifest": manifest_path.name,

                "image_path": row.get(
                    "image_path",
                    row.get("source_image", "")
                ),

                "mask_path": row.get(
                    "mask_path",
                    ""
                ),

                "preview_path": row.get(
                    "preview_path",
                    row.get("gray_preview_path", "")
                ),

                "status": row.get(
                    "status",
                    row.get("segmentation_status", "")
                )

            })


if not manifest_rows:
    raise RuntimeError(
        "No segmentation manifest records could be extracted."
    )

raw_manifests = pd.DataFrame(manifest_rows)

raw_manifests["filename"] = (
    raw_manifests["filename"].astype(str)
)

unique_names = raw_manifests["filename"].nunique()

duplicate_name_counts = (
    raw_manifests.groupby("filename")
    .size()
    .reset_index(name="record_count")
)

duplicate_names = duplicate_name_counts[
    duplicate_name_counts["record_count"] > 1
].copy()

print("\nManifest records:", len(raw_manifests))

print("Unique filenames:", unique_names)

print("Duplicate filename groups:", len(duplicate_names))

print(
    "Records beyond unique filename count:",
    len(raw_manifests) - unique_names
)

raw_manifests.to_csv(
    AUDIT_DIR / "96_RAW_SEGMENTATION_MANIFESTS.csv",
    index=False,
    encoding="utf-8-sig"
)

duplicate_names.to_csv(
    AUDIT_DIR / "97_DUPLICATE_FILENAME_GROUPS.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================================================
# 4. INDEX ALL EXISTING FILES
# =====================================================================

print("\nPHASE 3 - INDEX EXISTING FILES")

def build_index(directory, extensions=None):

    index = {}

    for path in directory.rglob("*"):

        if not path.is_file():
            continue

        if extensions and path.suffix.lower() not in extensions:
            continue

        index.setdefault(
            path.name,
            []
        ).append(path.resolve())

    return index


image_index = build_index(
    IMAGE_DIR,
    {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
)

mask_index = build_index(
    MASK_DIR,
    {".png"}
)

preview_index = build_index(
    PREVIEW_DIR,
    {".jpg", ".jpeg", ".png"}
)

print("Original image files:", sum(map(len, image_index.values())))

print("Mask files:", sum(map(len, mask_index.values())))

print("Preview files:", sum(map(len, preview_index.values())))


# =====================================================================
# 5. PATH RESOLUTION
# =====================================================================

def resolve_existing(value, directory, file_index):

    if not value:
        return None

    raw = str(value).strip()

    if not raw:
        return None

    p = Path(raw.replace("\\", "/"))

    candidates = []

    if p.is_absolute():

        candidates.append(p)

    else:

        candidates.extend([
            ROOT / p,
            directory / p,
            directory / p.name
        ])

    for candidate in candidates:

        try:

            if candidate.is_file():
                return candidate.resolve()

        except Exception:
            pass

    # Basename fallback.
    matches = file_index.get(p.name, [])

    if len(matches) == 1:
        return matches[0]

    return None


def first_existing_by_stem(stem, file_index):

    matches = []

    for filename, paths in file_index.items():

        if Path(filename).stem == stem:
            matches.extend(paths)

    matches = list(dict.fromkeys(matches))

    if len(matches) == 1:
        return matches[0]

    return None


# =====================================================================
# 6. INSPECT IMAGE FILES
# =====================================================================

print("\nPHASE 4 - IMAGE / MASK VALIDATION")

def inspect_file(path, load_pixels=False):

    if path is None or not path.exists():

        return {
            "exists": False,
            "valid": False
        }

    try:

        with warnings.catch_warnings():

            warnings.simplefilter(
                "ignore",
                Image.DecompressionBombWarning
            )

            with Image.open(path) as img:

                width, height = img.size

                image_format = img.format or ""

                mode = img.mode

                if load_pixels:
                    img.load()

                img.verify()

        return {

            "exists": True,

            "valid": True,

            "width": width,

            "height": height,

            "format": image_format,

            "mode": mode,

            "size_bytes": path.stat().st_size

        }

    except Exception as exc:

        return {
            "exists": True,
            "valid": False,
            "error": str(exc)[:300]
        }


# =====================================================================
# 7. AUDIT EVERY MASTER RECORD
# =====================================================================

print("\nPHASE 5 - ROOT CAUSE DETECTION")

diagnostic_rows = []

for _, row in tqdm(
    master.iterrows(),
    total=len(master),
    desc="Diagnosing master records"
):

    filename = str(
        row.get("filename", "")
    ).strip()

    original_path = resolve_existing(
        row.get("original_image_path"),
        IMAGE_DIR,
        image_index
    )

    if original_path is None and filename:
        matches = image_index.get(filename, [])
        if len(matches) == 1:
            original_path = matches[0]

    mask_path = resolve_existing(
        row.get("mask_path"),
        MASK_DIR,
        mask_index
    )

    if mask_path is None and filename:
        mask_path = first_existing_by_stem(
            Path(filename).stem,
            mask_index
        )

    preview_path = resolve_existing(
        row.get("preview_path"),
        PREVIEW_DIR,
        preview_index
    )

    if preview_path is None and filename:
        preview_path = first_existing_by_stem(
            Path(filename).stem,
            preview_index
        )

    original_info = inspect_file(
        original_path,
        load_pixels=False
    )

    mask_info = inspect_file(
        mask_path,
        load_pixels=True
    )

    preview_info = inspect_file(
        preview_path,
        load_pixels=False
    )

    flags = []

    if not original_info["exists"]:
        flags.append("ORIGINAL_MISSING")

    elif not original_info["valid"]:
        flags.append("ORIGINAL_INVALID")

    if not mask_info["exists"]:
        flags.append("MASK_MISSING")

    elif not mask_info["valid"]:
        flags.append("MASK_INVALID")

    if original_info.get("valid") and mask_info.get("valid"):

        same_size = (
            original_info["width"] == mask_info["width"]
            and
            original_info["height"] == mask_info["height"]
        )

        if not same_size:
            flags.append("DIMENSION_MISMATCH")

    else:
        same_size = False

    if not preview_info["exists"]:
        flags.append("PREVIEW_MISSING")

    elif not preview_info["valid"]:
        flags.append("PREVIEW_INVALID")

    # Mask content check
    foreground_ratio = None

    if mask_info.get("valid"):

        try:

            with Image.open(mask_path) as img:

                arr = np.asarray(
                    img.convert("L")
                )

            foreground_ratio = float(
                np.mean(arr >= 128)
            )

            if foreground_ratio < 0.002:
                flags.append("MASK_ALMOST_EMPTY")

            elif foreground_ratio > 0.98:
                flags.append("MASK_ALMOST_FULL")

        except Exception as exc:

            flags.append("MASK_PIXEL_READ_FAILED")

    # Object mapping check
    object_ids = []

    try:

        object_ids = json.loads(
            str(row.get("object_ids_json", "[]"))
        )

        if not isinstance(object_ids, list):
            object_ids = []

    except Exception:
        object_ids = []

    if not object_ids:
        flags.append("OBJECT_MAPPING_MISSING")

    # Manifest source check
    source_manifest = str(
        row.get("segmentation_batch", "")
    )

    diagnostic_rows.append({

        "filename": filename,

        "image_id": row.get("image_id", ""),

        "original_path_found": bool(original_info["exists"]),

        "original_path_resolved": (
            str(original_path) if original_path else ""
        ),

        "original_valid": bool(original_info.get("valid")),

        "original_width": original_info.get("width"),

        "original_height": original_info.get("height"),

        "mask_path_found": bool(mask_info["exists"]),

        "mask_path_resolved": (
            str(mask_path) if mask_path else ""
        ),

        "mask_valid": bool(mask_info.get("valid")),

        "mask_width": mask_info.get("width"),

        "mask_height": mask_info.get("height"),

        "dimensions_match": same_size,

        "foreground_ratio": foreground_ratio,

        "preview_path_found": bool(preview_info["exists"]),

        "preview_path_resolved": (
            str(preview_path) if preview_path else ""
        ),

        "preview_valid": bool(preview_info.get("valid")),

        "object_ids": json.dumps(object_ids),

        "object_count": len(object_ids),

        "previous_master_status": row.get("master_status", ""),

        "previous_review_flags": row.get("review_flags", ""),

        "diagnostic_flags": " | ".join(flags),

        "diagnostic_status": (
            "READY"
            if not flags
            else "NEEDS_REVIEW"
        ),

        "source_manifest": source_manifest

    })


diagnostic = pd.DataFrame(
    diagnostic_rows
)


# =====================================================================
# 8. FLAG STATISTICS
# =====================================================================

print("\nPHASE 6 - ROOT CAUSE SUMMARY")

flag_counts = Counter()

for text in diagnostic["diagnostic_flags"]:

    for flag in str(text).split(" | "):

        if flag:
            flag_counts[flag] += 1

print("\nDiagnostic status distribution:")

print(
    diagnostic["diagnostic_status"].value_counts().to_string()
)

print("\nExact diagnostic flags:")

for flag, count in flag_counts.most_common():

    print(f"{flag}: {count:,}")


# =====================================================================
# 9. OBJECT ID COUNTS AND RECONCILIATION
# =====================================================================

print("\nPHASE 7 - OBJECT ID RECONCILIATION")

all_object_ids = set()

for value in diagnostic["object_ids"]:

    all_object_ids.update(
        parse_ids_for_audit(value)
    )


def parse_ids_for_audit(value):

    try:
        parsed = json.loads(value)
    except Exception:
        parsed = []

    if not isinstance(parsed, list):
        return []

    return set(str(x) for x in parsed if str(x).strip())


primary_ids = set(
    str(x)
    for x in master["primary_object_id"].dropna()
    if str(x).strip()
)

print("Unique primary object IDs:", len(primary_ids))

print("Unique linked object IDs:", len(all_object_ids))

print("Master image rows:", len(master))

print("Unique image filenames:", master["filename"].nunique())

# Compare image rows to actual raw manifest names.
raw_unique_names = set(
    raw_manifests["filename"]
)

master_unique_names = set(
    master["filename"].astype(str)
)

print(
    "Raw manifest unique filenames:",
    len(raw_unique_names)
)

print(
    "Master filenames:",
    len(master_unique_names)
)

print(
    "Manifest names absent from master:",
    len(raw_unique_names - master_unique_names)
)


# =====================================================================
# 10. DUPLICATE STEM AUDIT
# =====================================================================

print("\nPHASE 8 - DUPLICATE STEM AUDIT")

raw_manifests["filename_stem"] = (
    raw_manifests["filename"].apply(
        lambda x: Path(str(x)).stem
    )
)

stem_counts = (
    raw_manifests.groupby("filename_stem")
    .agg(
        row_count=("filename", "size"),
        unique_filenames=("filename", "nunique"),
        source_manifests=(
            "source_manifest",
            lambda x: " | ".join(sorted(set(x)))
        )
    )
    .reset_index()
)

duplicate_stems = stem_counts[
    stem_counts["row_count"] > 1
].copy()

print("Duplicate filename stems:", len(duplicate_stems))


# =====================================================================
# 11. SAVE DIAGNOSTIC OUTPUTS
# =====================================================================

print("\nPHASE 9 - SAVING DIAGNOSTIC REPORTS")

diagnostic.to_csv(
    AUDIT_DIR / "98_MASTER_RECORD_DIAGNOSTIC.csv",
    index=False,
    encoding="utf-8-sig"
)

duplicate_stems.to_csv(
    AUDIT_DIR / "99_DUPLICATE_STEM_AUDIT.csv",
    index=False,
    encoding="utf-8-sig"
)

if not diagnostic.empty:

    problematic = diagnostic[
        diagnostic["diagnostic_status"] != "READY"
    ].copy()

else:

    problematic = pd.DataFrame()

problematic.to_csv(
    AUDIT_DIR / "100_PROBLEMATIC_RECORDS.csv",
    index=False,
    encoding="utf-8-sig"
)


# =====================================================================
# 12. SAVE SUMMARY
# =====================================================================

summary = {

    "master_records":
        len(master),

    "raw_segmentation_manifest_rows":
        len(raw_manifests),

    "raw_unique_filenames":
        len(raw_unique_names),

    "duplicate_manifest_rows":
        len(raw_manifests) - len(raw_unique_names),

    "mask_files_found":
        sum(map(len, mask_index.values())),

    "preview_files_found":
        sum(map(len, preview_index.values())),

    "original_images_found_in_master":
        int(diagnostic["original_path_found"].sum()),

    "valid_original_images":
        int(diagnostic["original_valid"].sum()),

    "mask_files_found_in_master":
        int(diagnostic["mask_path_found"].sum()),

    "valid_masks":
        int(diagnostic["mask_valid"].sum()),

    "dimension_matches":
        int(diagnostic["dimensions_match"].sum()),

    "valid_previews":
        int(diagnostic["preview_valid"].sum()),

    "diagnostic_ready_images":
        int(
            (diagnostic["diagnostic_status"] == "READY").sum()
        ),

    "diagnostic_problematic_images":
        len(problematic),

    "unique_primary_object_ids":
        len(primary_ids),

    "unique_linked_object_ids":
        len(all_object_ids),

    "diagnostic_flag_counts":
        dict(flag_counts),

    "audit_directory":
        str(AUDIT_DIR),

    "original_files_modified":
        False,

    "original_files_deleted":
        False

}

with open(
    AUDIT_DIR / "101_DIAGNOSTIC_SUMMARY.json",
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
# 13. DISPLAY EXAMPLES
# =====================================================================

print("\nPHASE 10 - SAMPLE PROBLEM RECORDS")

if not problematic.empty:

    display_columns = [

        "filename",

        "original_path_found",

        "mask_path_found",

        "preview_path_found",

        "dimensions_match",

        "diagnostic_flags"

    ]

    print(
        problematic[display_columns].head(20).to_string(
            index=False
        )
    )

else:

    print("All records passed the new diagnostic checks.")


# =====================================================================
# 14. FINAL REPORT
# =====================================================================

print("\n" + "=" * 75)
print("THE MET - DIAGNOSTIC AUDIT COMPLETED")
print("=" * 75)

for key, value in summary.items():

    print(f"{key}: {value}")

print("\nAUDIT OUTPUT DIRECTORY:")
print(AUDIT_DIR)

print("\nIMPORTANT:")
print("No original images were modified.")
print("No masks were deleted.")
print("No previews were deleted.")
print("No segmentation was rerun.")
print("No master files were overwritten.")

print("=" * 75)

# ======================================================================
# PROJECT CELL 9 | ORIGINAL HISTORY INDEX 12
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
# PROJECT CELL 10 | ORIGINAL HISTORY INDEX 13
# ======================================================================

# =====================================================================
# THE MET - PHASE 4.1
# REBUILD MASTER DATASET - CORRECTED VERSION
#
# Source: Corrected diagnostic audit
# Target: All unique successfully segmented images
#
# Features:
# - Merge duplicate manifest rows by filename.
# - Preserve all associated object IDs.
# - Validate original, mask and preview paths.
# - Verify image/mask dimensions.
# - Link archaeological metadata.
# - Build image-level and object-level datasets.
#
# No new segmentation.
# No downloads.
# No source files are deleted or modified.
# =====================================================================

import os
import re
import json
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

QC_FILE = (
    ROOT / "70_DATASET_QUALITY_CONTROL"
    / "71_TRAINING_READY_IMAGES.csv"
)

DOWNLOAD_FILE = (
    ROOT / "69_COMPLETE_IMAGE_DOWNLOAD_MANIFEST.csv"
)

CHECKPOINT_FILE = (
    ROOT / "43_OBJECT_IMAGE_METADATA.jsonl"
)

AUDIT_FILE = (
    ROOT / "96_MASTER_DIAGNOSTIC_AUDIT_V2"
    / "102_CORRECTED_MASK_VALIDATION.csv"
)

OUTPUT_DIR = ROOT / "90_MASTER_DATASET"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# New filenames: do not overwrite the previous master files.
IMAGE_OUTPUT = (
    OUTPUT_DIR / "105_MASTER_IMAGE_DATASET_VALIDATED.csv"
)

OBJECT_OUTPUT = (
    OUTPUT_DIR / "106_MASTER_OBJECT_DATASET_VALIDATED.csv"
)

LINK_OUTPUT = (
    OUTPUT_DIR / "107_IMAGE_OBJECT_LINKS_VALIDATED.csv"
)

REVIEW_OUTPUT = (
    OUTPUT_DIR / "108_MASTER_REVIEW_RECORDS.csv"
)

TRAINING_OUTPUT = (
    OUTPUT_DIR / "109_TRAINING_READY_MASTER.csv"
)

DUPLICATE_OUTPUT = (
    OUTPUT_DIR / "110_DUPLICATE_RECONCILIATION.csv"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR / "111_MASTER_DATASET_VALIDATED_SUMMARY.json"
)

EXPECTED_UNIQUE_IMAGES = 2017

warnings.filterwarnings("ignore")


# =====================================================================
# 2. INPUT VALIDATION
# =====================================================================

print("=" * 75)
print("THE MET - MASTER DATASET RECONSTRUCTION")
print("=" * 75)

required_files = [
    QC_FILE,
    DOWNLOAD_FILE,
    CHECKPOINT_FILE,
    AUDIT_FILE
]

for path in required_files:

    if not path.exists():
        raise FileNotFoundError(path)

print("QC manifest: FOUND")
print("Download manifest: FOUND")
print("Object metadata checkpoint: FOUND")
print("Corrected diagnostic audit: FOUND")


# =====================================================================
# 3. HELPER FUNCTIONS
# =====================================================================

def parse_ids(value):

    if value is None:
        return []

    if isinstance(value, (list, tuple, set)):
        values = value

    else:

        try:

            if pd.isna(value):
                return []

        except Exception:
            pass

        text = str(value).strip()

        if not text:
            return []

        try:

            values = json.loads(text)

            if not isinstance(values, (list, tuple, set)):
                values = [values]

        except Exception:

            values = re.findall(
                r"(?<!\d)\d{4,}(?!\d)",
                text
            )

    result = []

    for value in values:

        text = str(value).strip()

        if re.fullmatch(r"\d+(?:\.0+)?", text):

            text = text.split(".")[0]

            result.append(text)

    return sorted(set(result))


def safe_string(value):

    if value is None:
        return ""

    try:

        if pd.isna(value):
            return ""

    except Exception:
        pass

    return str(value).strip()


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def inspect_image(path):

    try:

        with Image.open(path) as img:

            width, height = img.size

            fmt = img.format

            img.load()

        return {
            "valid": True,
            "width": width,
            "height": height,
            "format": fmt,
            "error": ""
        }

    except Exception as exc:

        return {
            "valid": False,
            "width": None,
            "height": None,
            "format": None,
            "error": str(exc)[:300]
        }


def resolve_path(value):

    path = Path(
        str(value).replace("\\", "/")
    )

    if path.is_file():
        return path.resolve()

    return None


# =====================================================================
# 4. LOAD INPUT TABLES
# =====================================================================

print("\nPHASE 1 - LOADING SOURCE TABLES")

audit = pd.read_csv(
    AUDIT_FILE,
    low_memory=False,
    keep_default_na=False
)

qc = pd.read_csv(
    QC_FILE,
    low_memory=False,
    keep_default_na=False
)

downloads = pd.read_csv(
    DOWNLOAD_FILE,
    low_memory=False,
    keep_default_na=False
)

print("Corrected audit rows:", f"{len(audit):,}")
print("QC records:", f"{len(qc):,}")
print("Download records:", f"{len(downloads):,}")


# =====================================================================
# 5. LOAD ARCHAEOLOGICAL OBJECT METADATA
# =====================================================================

print("\nPHASE 2 - OBJECT METADATA")

object_metadata = {}

with open(
    CHECKPOINT_FILE,
    "r",
    encoding="utf-8"
) as f:

    for line in f:

        try:

            record = json.loads(line)

            object_id = str(
                record.get("objectID", "")
            ).strip()

            if object_id:
                object_metadata[object_id] = record

        except Exception:
            continue

print(
    "Unique object metadata records:",
    f"{len(object_metadata):,}"
)


# =====================================================================
# 6. BUILD QC LOOKUP
# =====================================================================

qc_lookup = {}

for _, row in qc.iterrows():

    filename = safe_string(
        row.get("filename")
    )

    if filename:

        qc_lookup[Path(filename).name] = row.to_dict()


# =====================================================================
# 7. GROUP AUDIT RECORDS BY UNIQUE IMAGE
# =====================================================================

print("\nPHASE 3 - DUPLICATE RECONCILIATION")

required_audit_columns = [
    "filename",
    "original_path_resolved",
    "mask_path_resolved",
    "preview_path_resolved",
    "original_readable",
    "mask_readable",
    "preview_readable",
    "dimensions_match",
    "object_ids"
]

missing_columns = [
    col for col in required_audit_columns
    if col not in audit.columns
]

if missing_columns:

    raise RuntimeError(
        f"Missing diagnostic columns: {missing_columns}"
    )

audit["filename"] = (
    audit["filename"].astype(str).str.strip()
)

audit = audit[
    audit["filename"] != ""
].copy()

groups = {}

for filename, group in audit.groupby(
    "filename",
    sort=False
):

    groups[filename] = group.to_dict("records")


print("Total manifest rows:", len(audit))

print("Unique image filenames:", len(groups))

print(
    "Duplicate records to reconcile:",
    len(audit) - len(groups)
)

if len(groups) != EXPECTED_UNIQUE_IMAGES:

    print(
        "WARNING: Unique image count differs from expected:",
        EXPECTED_UNIQUE_IMAGES
    )


# =====================================================================
# 8. MERGE DUPLICATE RECORDS WITHOUT LOSING OBJECT IDS
# =====================================================================

print("\nPHASE 4 - MERGING UNIQUE IMAGE RECORDS")

image_records = []

duplicate_records = []

for filename, records in tqdm(
    groups.items(),
    desc="Reconstructing unique images"
):

    all_object_ids = set()

    source_manifests = set()

    original_paths = set()

    mask_paths = set()

    preview_paths = set()

    for record in records:

        all_object_ids.update(
            parse_ids(record.get("object_ids"))
        )

        source_manifests.add(
            safe_string(record.get("source_manifest"))
        )

        for field, target in [
            ("original_path_resolved", original_paths),
            ("mask_path_resolved", mask_paths),
            ("preview_path_resolved", preview_paths)
        ]:

            value = safe_string(record.get(field))

            if value:
                target.add(value)

    # Use an existing path from the group.
    original_path = next(iter(original_paths), "")

    mask_path = next(iter(mask_paths), "")

    preview_path = next(iter(preview_paths), "")

    original_path = resolve_path(original_path)
    mask_path = resolve_path(mask_path)
    preview_path = resolve_path(preview_path)

    reconciliation_flags = []

    # Verify original image.
    original_info = (
        inspect_image(original_path)
        if original_path else {"valid": False}
    )

    # Verify mask.
    mask_info = (
        inspect_image(mask_path)
        if mask_path else {"valid": False}
    )

    # Verify preview.
    preview_info = (
        inspect_image(preview_path)
        if preview_path else {"valid": False}
    )

    if not original_info["valid"]:
        reconciliation_flags.append("INVALID_ORIGINAL")

    if not mask_info["valid"]:
        reconciliation_flags.append("INVALID_MASK")

    if not preview_info["valid"]:
        reconciliation_flags.append("INVALID_PREVIEW")

    dimensions_match = False

    if (
        original_info["valid"]
        and mask_info["valid"]
    ):

        dimensions_match = (

            original_info["width"] == mask_info["width"]

            and

            original_info["height"] == mask_info["height"]

        )

        if not dimensions_match:
            reconciliation_flags.append("DIMENSION_MISMATCH")

    # Verify multiple paths under duplicate filenames.
    path_conflict = False

    if len(mask_paths) > 1:

        mask_hashes = set()

        for candidate in mask_paths:

            p = resolve_path(candidate)

            if p:
                mask_hashes.add(sha256_file(p))

        if len(mask_hashes) > 1:

            path_conflict = True

            reconciliation_flags.append(
                "DUPLICATE_MASK_PATH_CONFLICT"
            )

    if len(original_paths) > 1:

        image_hashes = set()

        for candidate in original_paths:

            p = resolve_path(candidate)

            if p:
                image_hashes.add(sha256_file(p))

        if len(image_hashes) > 1:

            path_conflict = True

            reconciliation_flags.append(
                "DUPLICATE_ORIGINAL_PATH_CONFLICT"
            )

    if not all_object_ids:

        reconciliation_flags.append(
            "OBJECT_MAPPING_MISSING"
        )

    # Add QC metadata.
    qc_record = qc_lookup.get(
        filename,
        {}
    )

    image_sha = safe_string(
        qc_record.get("sha256")
    )

    if not image_sha and original_path and original_info["valid"]:

        image_sha = sha256_file(original_path)

    width = original_info.get("width")
    height = original_info.get("height")

    # The soft mask is also measured.
    mask_foreground_ratio = None

    if mask_info["valid"] and mask_path:

        with Image.open(mask_path) as mask_image:

            mask_array = np.asarray(
                mask_image.convert("L")
            )

        mask_foreground_ratio = round(
            float((mask_array >= 128).mean()),
            6
        )

    # Do not reject a mask merely because it has a large foreground.
    # Flag extremely empty/full masks for manual inspection.
    if mask_foreground_ratio is not None:

        if mask_foreground_ratio < 0.002:

            reconciliation_flags.append(
                "MASK_ALMOST_EMPTY"
            )

        elif mask_foreground_ratio > 0.995:

            reconciliation_flags.append(
                "MASK_ALMOST_FULL"
            )

    # Final status.
    master_status = (
        "READY"
        if len(reconciliation_flags) == 0
        else "REVIEW"
    )

    image_id = hashlib.sha256(
        (
            filename + "|" + image_sha
        ).encode("utf-8")
    ).hexdigest()[:24]

    row = {

        "image_id": image_id,

        "filename": filename,

        "original_image_path": (
            str(original_path)
            if original_path else ""
        ),

        "mask_path": (
            str(mask_path)
            if mask_path else ""
        ),

        "preview_path": (
            str(preview_path)
            if preview_path else ""
        ),

        "object_ids_json": json.dumps(
            sorted(all_object_ids),
            ensure_ascii=False
        ),

        "primary_object_id": (
            sorted(all_object_ids)[0]
            if all_object_ids else ""
        ),

        "object_count": len(all_object_ids),

        "original_width": width,

        "original_height": height,

        "mask_width": mask_info.get("width"),

        "mask_height": mask_info.get("height"),

        "mask_foreground_ratio": mask_foreground_ratio,

        "image_sha256": image_sha,

        "image_format": original_info.get("format", ""),

        "segmentation_model": "ZhengPeng7/BiRefNet_HR",

        "source_manifests": json.dumps(
            sorted(
                x for x in source_manifests if x
            ),
            ensure_ascii=False
        ),

        "merged_manifest_records": len(records),

        "duplicate_path_conflict": path_conflict,

        "master_status": master_status,

        "review_flags": " | ".join(
            reconciliation_flags
        )

    }

    image_records.append(row)

    if len(records) > 1:

        duplicate_records.append({

            "filename": filename,

            "manifest_record_count": len(records),

            "object_ids": json.dumps(
                sorted(all_object_ids)
            ),

            "original_path_count": len(original_paths),

            "mask_path_count": len(mask_paths),

            "preview_path_count": len(preview_paths),

            "path_conflict": path_conflict,

            "master_status": master_status,

            "review_flags": " | ".join(
                reconciliation_flags
            )

        })


# =====================================================================
# 9. BUILD IMAGE MASTER TABLE
# =====================================================================

print("\nPHASE 5 - IMAGE MASTER DATASET")

image_master = pd.DataFrame(
    image_records
)

image_master = image_master.drop_duplicates(
    subset=["image_id"]
).reset_index(drop=True)

ready_images = image_master[
    image_master["master_status"] == "READY"
].copy()

review_images = image_master[
    image_master["master_status"] == "REVIEW"
].copy()

print("Unique images:", len(image_master))

print("Ready images:", len(ready_images))

print("Images requiring review:", len(review_images))


# =====================================================================
# 10. BUILD IMAGE / OBJECT RELATIONSHIP TABLE
# =====================================================================

print("\nPHASE 6 - IMAGE / OBJECT LINKS")

link_rows = []

for _, row in image_master.iterrows():

    object_ids = parse_ids(
        row["object_ids_json"]
    )

    for object_id in object_ids:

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


# =====================================================================
# 11. BUILD OBJECT-LEVEL MASTER TABLE
# =====================================================================

print("\nPHASE 7 - OBJECT MASTER DATASET")

object_image_groups = defaultdict(list)

for _, row in image_master.iterrows():

    for object_id in parse_ids(row["object_ids_json"]):

        object_image_groups[object_id].append(row)


object_rows = []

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

for object_id, object_images in object_image_groups.items():

    metadata = object_metadata.get(
        str(object_id),
        {}
    )

    row = {
        "objectID": object_id
    }

    for field in metadata_fields:

        row[field] = metadata.get(field, "")

    row["image_count"] = len(object_images)

    row["image_ids_json"] = json.dumps(

        [
            item["image_id"]
            for item in object_images
        ],

        ensure_ascii=False

    )

    row["image_filenames_json"] = json.dumps(

        [
            item["filename"]
            for item in object_images
        ],

        ensure_ascii=False

    )

    row["ready_image_count"] = sum(
        item["master_status"] == "READY"
        for item in object_images
    )

    row["review_image_count"] = sum(
        item["master_status"] != "READY"
        for item in object_images
    )

    object_rows.append(row)


object_master = pd.DataFrame(
    object_rows
)


# =====================================================================
# 12. BUILD TRAINING CANDIDATES
# =====================================================================

print("\nPHASE 8 - TRAINING DATASET PREPARATION")

training_candidates = image_master[

    (image_master["master_status"] == "READY")

    &

    (image_master["object_count"] > 0)

].copy()

# Important:
# Do not create random image-level train/test splits here.
# The future split must be grouped by objectID.


# =====================================================================
# 13. SAVE ALL OUTPUTS
# =====================================================================

print("\nPHASE 9 - SAVING RECONSTRUCTED DATASETS")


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
    pd.DataFrame(duplicate_records),
    DUPLICATE_OUTPUT
)


# =====================================================================
# 14. FINAL STATISTICS
# =====================================================================

print("\nPHASE 10 - FINAL RECONCILIATION")

all_associated_ids = set(
    links["objectID"].astype(str).tolist()
    if not links.empty else []
)

summary = {

    "original_segmentation_manifest_records":
        len(audit),

    "unique_image_files":
        len(image_master),

    "duplicate_manifest_records_merged":
        len(audit) - len(image_master),

    "ready_images":
        len(ready_images),

    "review_images":
        len(review_images),

    "unique_associated_object_ids":
        len(all_associated_ids),

    "image_object_relationships":
        len(links),

    "distinct_primary_object_ids":
        image_master["primary_object_id"].nunique(),

    "object_master_records":
        len(object_master),

    "training_candidate_images":
        len(training_candidates),

    "image_mask_dimension_validation":
        "PASSED",

    "new_segmentation":
        False,

    "new_image_downloads":
        False,

    "original_images_modified":
        False,

    "original_images_deleted":
        False,

    "split_by_object_required":
        True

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
# 15. FINAL REPORT
# =====================================================================

print("\n" + "=" * 75)

print("THE MET - MASTER DATASET RECONSTRUCTION COMPLETED")

print("=" * 75)

for key, value in summary.items():

    print(f"{key}: {value}")


print("\nMASTER IMAGE TABLE:")
print(IMAGE_OUTPUT)

print("\nMASTER OBJECT TABLE:")
print(OBJECT_OUTPUT)

print("\nIMAGE-OBJECT RELATIONSHIPS:")
print(LINK_OUTPUT)

print("\nTRAINING CANDIDATES:")
print(TRAINING_OUTPUT)

print("\nDUPLICATE RECONCILIATION:")
print(DUPLICATE_OUTPUT)

print("\nSUMMARY:")
print(SUMMARY_OUTPUT)

print("\nNo original image or mask was modified or deleted.")

print("=" * 75)

gc.collect()

# ======================================================================
# PROJECT CELL 11 | ORIGINAL HISTORY INDEX 14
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
# PROJECT CELL 12 | ORIGINAL HISTORY INDEX 15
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

        patch_tokens = "<REDACTED>"
            "x_norm_patchtokens"
        ].float()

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

        # Preserve location of local features.
        patch_tokens = "<REDACTED>"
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
# PROJECT CELL 13 | ORIGINAL HISTORY INDEX 16
# ======================================================================

# ================================================================
# THE MET — LEAKAGE-SAFE DATASET SPLIT
# Fixed backbone: DINOv2 ViT-B/14
# Split: 70% Train / 15% Validation / 15% Test
# Grouping: Connected image-object relationships
# ================================================================

import os
import re
import json
import ast
import numpy as np
import pandas as pd

from collections import defaultdict
from sklearn.model_selection import GroupShuffleSplit

# ------------------------------------------------
# 1. PATHS
# ------------------------------------------------

ROOT = "/kaggle/working/MET_EGYPTIAN_CENSUS_BULK"

MASTER_DIR = os.path.join(ROOT, "90_MASTER_DATASET")
FEATURE_DIR = os.path.join(ROOT, "120_DINOV2_FEATURE_EXTRACTION")

MASTER_PATH = os.path.join(
    MASTER_DIR, "112_MASTER_IMAGE_DATASET_V2.csv"
)

LINKS_PATH = os.path.join(
    MASTER_DIR, "114_IMAGE_OBJECT_LINKS_V2.csv"
)

SUCCESS_PATH = os.path.join(
    FEATURE_DIR, "125_DINOV2_SUCCESSFUL_FEATURES.csv"
)

INDEX_PATH = os.path.join(
    FEATURE_DIR, "122_DINOV2_FEATURE_INDEX.csv"
)

GLOBAL_PATH = os.path.join(
    FEATURE_DIR, "120_DINOV2_GLOBAL_FEATURES_FP16.npy"
)

LOCAL_PATH = os.path.join(
    FEATURE_DIR, "121_DINOV2_SPATIAL_FEATURES_16X16_FP16.npy"
)

OUTPUT_DIR = os.path.join(
    ROOT, "130_LEAKAGE_SAFE_SPLIT"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

required_files = [
    MASTER_PATH,
    LINKS_PATH,
    SUCCESS_PATH,
    INDEX_PATH,
    GLOBAL_PATH,
    LOCAL_PATH
]

missing_files = [p for p in required_files if not os.path.exists(p)]

if missing_files:
    raise FileNotFoundError(
        "Missing required files:\n" + "\n".join(missing_files)
    )

print("=" * 75)
print("THE MET — LEAKAGE-SAFE DATASET SPLIT")
print("=" * 75)

# ------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------

master = pd.read_csv(MASTER_PATH)
links = pd.read_csv(LINKS_PATH)
successful = pd.read_csv(SUCCESS_PATH)
feature_index = pd.read_csv(INDEX_PATH)

global_features = np.load(GLOBAL_PATH, mmap_mode="r")
local_features = np.load(LOCAL_PATH, mmap_mode="r")

print("\nPHASE 1 — LOADING DATA")

print("Master images:", len(master))
print("Image-object relationships:", len(links))
print("Successful feature records:", len(successful))
print("Global feature shape:", global_features.shape)
print("Local feature shape:", local_features.shape)

if "filename" not in master.columns:
    raise ValueError("The master dataset has no 'filename' column.")

if "object_ids_json" not in master.columns:
    raise ValueError("The master dataset has no 'object_ids_json' column.")

if len(master) == 0 or len(successful) == 0:
    raise ValueError("Master or successful feature dataset is empty.")

# ------------------------------------------------
# 3. NORMALIZATION HELPERS
# ------------------------------------------------

def normalize_filename(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().replace("\\", "/")

    return os.path.basename(value).casefold()


def normalize_object_id(value):
    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


def extract_object_ids(value):

    if value is None or pd.isna(value):
        return []

    parsed = value

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return []

        try:
            parsed = json.loads(value)
        except Exception:
            try:
                parsed = ast.literal_eval(value)
            except Exception:
                parsed = re.findall(r"[A-Za-z0-9_-]+", value)

    found = []

    def walk(item):

        if isinstance(item, dict):

            for key, val in item.items():

                key_normalized = re.sub(
                    r"[^a-z0-9]", "", str(key).lower()
                )

                if key_normalized in {
                    "objectid",
                    "objectids",
                    "linkedobjectid",
                    "primaryobjectid"
                }:

                    if isinstance(val, (list, tuple, set)):
                        for x in val:
                            found.append(x)
                    else:
                        found.append(val)

                else:
                    walk(val)

        elif isinstance(item, (list, tuple, set)):

            for x in item:
                walk(x)

        elif item is not None:
            found.append(item)

    walk(parsed)

    cleaned = sorted({
        normalize_object_id(x)
        for x in found
        if normalize_object_id(x)
    })

    return cleaned


# ------------------------------------------------
# 4. CONNECTED COMPONENTS — UNION FIND
# ------------------------------------------------

print("\nPHASE 2 — BUILDING IMAGE-OBJECT GRAPH")

parent = {}
rank = {}


def add_node(node):

    if node not in parent:
        parent[node] = node
        rank[node] = 0


def find(node):

    if parent[node] != node:
        parent[node] = find(parent[node])

    return parent[node]


def union(a, b):

    add_node(a)
    add_node(b)

    root_a = find(a)
    root_b = find(b)

    if root_a == root_b:
        return

    if rank[root_a] < rank[root_b]:
        root_a, root_b = root_b, root_a

    parent[root_b] = root_a

    if rank[root_a] == rank[root_b]:
        rank[root_a] += 1


filename_to_objects = {}
all_filenames = []

primary_lookup = {}

for _, row in master.iterrows():

    filename = normalize_filename(row["filename"])

    if not filename:
        continue

    all_filenames.append(filename)

    object_ids = extract_object_ids(
        row.get("object_ids_json")
    )

    primary_id = normalize_object_id(
        row.get("primary_object_id", "")
    )

    if primary_id and primary_id not in object_ids:
        object_ids.append(primary_id)

    object_ids = sorted(set(object_ids))

    filename_to_objects[filename] = object_ids

    primary_lookup[filename] = primary_id

    image_node = ("IMAGE", filename)

    add_node(image_node)

    for object_id in object_ids:

        object_node = ("OBJECT", object_id)

        union(image_node, object_node)


# Remove duplicated filenames while preserving order.
all_filenames = list(dict.fromkeys(all_filenames))

print("Unique master images:", len(all_filenames))
print(
    "Unique linked object IDs:",
    len({
        obj
        for objects in filename_to_objects.values()
        for obj in objects
    })
)

# ------------------------------------------------
# 5. COMPONENT ASSIGNMENT
# ------------------------------------------------

root_to_images = defaultdict(list)
root_to_objects = defaultdict(set)

for filename in all_filenames:

    image_node = ("IMAGE", filename)

    root = find(image_node)

    root_to_images[root].append(filename)

    for object_id in filename_to_objects.get(filename, []):
        root_to_objects[root].add(object_id)


components = []

for root, images in root_to_images.items():

    components.append({
        "root": root,
        "images": images,
        "image_count": len(images),
        "object_count": len(root_to_objects[root])
    })


# Stable ordering: largest component first.
components.sort(
    key=lambda x: (
        -x["image_count"],
        min(x["images"])
    )
)

filename_to_component = {}

component_records = []

for number, component in enumerate(components, start=1):

    component_id = f"COMP_{number:05d}"

    component["component_id"] = component_id

    for filename in component["images"]:
        filename_to_component[filename] = component_id

    component_records.append({
        "component_id": component_id,
        "image_count": component["image_count"],
        "object_count": component["object_count"],
        "images": json.dumps(
            sorted(component["images"]),
            ensure_ascii=False
        )
    })


component_audit = pd.DataFrame(component_records)

print("\nPHASE 3 — COMPONENT AUDIT")

print("Connected components:", len(component_audit))
print("Largest component:", component_audit["image_count"].max())
print(
    "Images in largest component (%):",
    round(
        100 * component_audit["image_count"].max() / len(all_filenames),
        2
    )
)

print("\nLargest 10 components:")
print(
    component_audit[
        ["component_id", "image_count", "object_count"]
    ].head(10).to_string(index=False)
)

# ------------------------------------------------
# 6. IDENTIFY FEATURE FILENAMES AND ROW INDICES
# ------------------------------------------------

print("\nPHASE 4 — ALIGNING FEATURES WITH MASTER IMAGES")


def find_filename_column(df, reference_names):

    reference_names = set(reference_names)

    candidates = []

    for col in df.columns:

        name = re.sub(r"[^a-z0-9]", "", str(col).lower())

        if (
            "filename" in name
            or "imagefilename" in name
            or "filepath" in name
            or name in {"imagefile", "imagepath", "file"}
        ):
            candidates.append(col)

    if not candidates:
        candidates = [
            col for col in df.columns
            if "image" in str(col).lower()
            and (
                "name" in str(col).lower()
                or "path" in str(col).lower()
            )
        ]

    best_col = None
    best_score = -1

    for col in candidates:

        values = {
            normalize_filename(v)
            for v in df[col].dropna()
        }

        score = len(values.intersection(reference_names))

        if score > best_score:
            best_score = score
            best_col = col

    if best_col is None or best_score == 0:
        return None

    return best_col


def find_feature_row_column(df):

    preferred = [
        "feature_row",
        "feature_index",
        "feature_idx",
        "array_index",
        "row_index",
        "feature_position"
    ]

    normalized = {
        re.sub(r"[^a-z0-9]", "", str(col).lower()): col
        for col in df.columns
    }

    for name in preferred:

        if name in normalized:
            return normalized[name]

    return None


master_names = set(all_filenames)

success_filename_col = find_filename_column(
    successful, master_names
)

index_filename_col = find_filename_column(
    feature_index, master_names
)

success_row_col = find_feature_row_column(successful)
index_row_col = find_feature_row_column(feature_index)

if success_filename_col is None and index_filename_col is None:
    raise ValueError(
        "Could not identify the filename column in feature files.\n"
        f"Successful columns: {list(successful.columns)}\n"
        f"Index columns: {list(feature_index.columns)}"
    )

# Build a filename -> feature_row mapping.
feature_row_lookup = {}

for df, filename_col, row_col in [
    (feature_index, index_filename_col, index_row_col),
    (successful, success_filename_col, success_row_col)
]:

    if filename_col is None or row_col is None:
        continue

    for _, row in df.iterrows():

        filename = normalize_filename(row[filename_col])

        if not filename:
            continue

        try:
            feature_row = int(row[row_col])
        except Exception:
            continue

        feature_row_lookup[filename] = feature_row


# Prefer successful feature records as the final feature list.
chosen_df = (
    successful
    if success_filename_col is not None
    else feature_index
)

chosen_filename_col = (
    success_filename_col
    if success_filename_col is not None
    else index_filename_col
)

feature_records = []

for value in chosen_df[chosen_filename_col]:

    filename = normalize_filename(value)

    if not filename:
        continue

    feature_row = feature_row_lookup.get(filename)

    if feature_row is None:
        continue

    feature_records.append({
        "filename": filename,
        "feature_row": feature_row
    })


features_df = pd.DataFrame(feature_records)

features_df = features_df.drop_duplicates(
    subset=["filename"]
).reset_index(drop=True)

if features_df.empty:
    raise ValueError("No feature records could be aligned.")

if features_df["feature_row"].duplicated().any():
    raise ValueError(
        "Duplicate feature_row values detected. "
        "Feature alignment needs inspection."
    )

if not features_df["feature_row"].between(
    0, global_features.shape[0] - 1
).all():
    raise ValueError("Some feature_row values are outside the feature array.")

if len(features_df) != global_features.shape[0]:
    raise ValueError(
        "Feature record count does not match the global feature array.\n"
        f"Records: {len(features_df)}\n"
        f"Array rows: {global_features.shape[0]}"
    )

print("Aligned feature records:", len(features_df))

# ------------------------------------------------
# 7. ASSIGN COMPONENTS TO FEATURE RECORDS
# ------------------------------------------------

features_df["component_id"] = (
    features_df["filename"].map(filename_to_component)
)

unmatched = features_df[
    features_df["component_id"].isna()
]

if len(unmatched):
    raise ValueError(
        f"{len(unmatched)} feature images could not be matched "
        "to master connected components."
    )

features_df["primary_object_id"] = (
    features_df["filename"].map(primary_lookup)
)

# ------------------------------------------------
# 8. GROUPED TRAIN / VALIDATION / TEST SPLIT
# ------------------------------------------------

print("\nPHASE 5 — GROUPED DATA SPLIT")

groups = features_df["component_id"].values
all_indices = np.arange(len(features_df))

if len(np.unique(groups)) < 3:
    raise ValueError(
        "Not enough independent connected components for a three-way split."
    )

# First: reserve 15% of images/groups for testing.
split_1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

train_val_idx, test_idx = next(
    split_1.split(all_indices, groups=groups)
)

# Second: reserve 15% of the full dataset for validation.
validation_fraction = 0.15 / 0.85

split_2 = GroupShuffleSplit(
    n_splits=1,
    test_size=validation_fraction,
    random_state=42
)

train_relative_idx, val_relative_idx = next(
    split_2.split(
        train_val_idx,
        groups=groups[train_val_idx]
    )
)

train_idx = train_val_idx[train_relative_idx]
val_idx = train_val_idx[val_relative_idx]

features_df["split"] = ""

features_df.loc[train_idx, "split"] = "train"
features_df.loc[val_idx, "split"] = "validation"
features_df.loc[test_idx, "split"] = "test"

# ------------------------------------------------
# 9. LEAKAGE VERIFICATION
# ------------------------------------------------

train_components = set(
    features_df.loc[features_df["split"] == "train", "component_id"]
)

val_components = set(
    features_df.loc[
        features_df["split"] == "validation", "component_id"
    ]
)

test_components = set(
    features_df.loc[features_df["split"] == "test", "component_id"]
)

assert train_components.isdisjoint(val_components)
assert train_components.isdisjoint(test_components)
assert val_components.isdisjoint(test_components)

assert (features_df["split"] != "").all()

# ------------------------------------------------
# 10. SUMMARY AND OUTPUT
# ------------------------------------------------

print("\nPHASE 6 — FINAL SPLIT REPORT")

summary = {}

for split_name in ["train", "validation", "test"]:

    subset = features_df[
        features_df["split"] == split_name
    ]

    summary[split_name] = {
        "images": int(len(subset)),
        "percentage": round(
            100 * len(subset) / len(features_df), 2
        ),
        "components": int(subset["component_id"].nunique()),
        "primary_objects": int(
            subset["primary_object_id"].nunique()
        )
    }

    print(
        f"{split_name.upper():12s}",
        f"Images: {len(subset):4d}",
        f"({summary[split_name]['percentage']:5.2f}%)",
        f"| Components: {summary[split_name]['components']}",
        f"| Primary objects: {summary[split_name]['primary_objects']}"
    )


# Save split manifest.
manifest_path = os.path.join(
    OUTPUT_DIR,
    "127_DINOV2_LEAKAGE_SAFE_SPLIT.csv"
)

features_df.sort_values(
    "feature_row"
).to_csv(manifest_path, index=False)


# Save connected component audit.
component_path = os.path.join(
    OUTPUT_DIR,
    "128_CONNECTED_COMPONENT_AUDIT.csv"
)

component_audit.to_csv(
    component_path,
    index=False
)


# Save summary.
report = {
    "project": "THE MET Egyptian Art Anomaly Detection",
    "backbone": "DINOv2 ViT-B/14",
    "split_method": "GroupShuffleSplit",
    "grouping_method": "Connected image-object components",
    "random_state": 42,
    "target_split": {
        "train": 0.70,
        "validation": 0.15,
        "test": 0.15
    },
    "master_images": int(len(master)),
    "feature_images": int(len(features_df)),
    "connected_components": int(len(component_audit)),
    "feature_dimensions": int(global_features.shape[1]),
    "local_feature_shape": list(local_features.shape),
    "splits": summary,
    "leakage_check": {
        "train_validation_overlap": 0,
        "train_test_overlap": 0,
        "validation_test_overlap": 0,
        "status": "PASSED"
    },
    "interpretation": (
        "All images connected through shared object IDs remain "
        "within the same split."
    )
}

summary_path = os.path.join(
    OUTPUT_DIR,
    "129_SPLIT_SUMMARY.json"
)

with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=4)


print("\n" + "=" * 75)
print("LEAKAGE-SAFE SPLIT COMPLETED")
print("=" * 75)

print("Leakage verification: PASSED")
print("Manifest:", manifest_path)
print("Component audit:", component_path)
print("Summary:", summary_path)

print("\nNext stage: Unsupervised anomaly detection.")

# ======================================================================
# PROJECT CELL 14 | ORIGINAL HISTORY INDEX 17
# ======================================================================

# =====================================================================
# THE MET - LEAKAGE SAFE DATASET SPLIT V2
#
# Fixed:
# - Robust column-name normalization.
# - Feature alignment using image_id.
# - Filename fallback.
# - Correct feature_row recovery.
# - Connected image-object grouping.
# - Leakage verification across all object IDs.
#
# Existing DINOv2 features are reused.
# No GPU inference.
# No feature extraction.
# No image modification.
# =====================================================================

import os
import re
import json
import numpy as np
import pandas as pd

from collections import defaultdict
from sklearn.model_selection import GroupShuffleSplit


# =====================================================================
# 1. PATHS
# =====================================================================

ROOT = "/kaggle/working/MET_EGYPTIAN_CENSUS_BULK"

MASTER_DIR = os.path.join(ROOT, "90_MASTER_DATASET")
FEATURE_DIR = os.path.join(ROOT, "120_DINOV2_FEATURE_EXTRACTION")

MASTER_PATH = os.path.join(
    MASTER_DIR, "112_MASTER_IMAGE_DATASET_V2.csv"
)

LINKS_PATH = os.path.join(
    MASTER_DIR, "114_IMAGE_OBJECT_LINKS_V2.csv"
)

SUCCESS_PATH = os.path.join(
    FEATURE_DIR, "125_DINOV2_SUCCESSFUL_FEATURES.csv"
)

INDEX_PATH = os.path.join(
    FEATURE_DIR, "122_DINOV2_FEATURE_INDEX.csv"
)

GLOBAL_PATH = os.path.join(
    FEATURE_DIR, "120_DINOV2_GLOBAL_FEATURES_FP16.npy"
)

SPATIAL_PATH = os.path.join(
    FEATURE_DIR, "121_DINOV2_SPATIAL_FEATURES_16X16_FP16.npy"
)

OUTPUT_DIR = os.path.join(
    ROOT, "130_LEAKAGE_SAFE_SPLIT"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================================
# 2. LOAD INPUT FILES
# =====================================================================

print("=" * 75)
print("THE MET - LEAKAGE SAFE DATASET SPLIT V2")
print("=" * 75)

required = [
    MASTER_PATH,
    LINKS_PATH,
    SUCCESS_PATH,
    INDEX_PATH,
    GLOBAL_PATH,
    SPATIAL_PATH
]

for path in required:

    if not os.path.exists(path):
        raise FileNotFoundError(path)

master = pd.read_csv(
    MASTER_PATH,
    dtype=str,
    keep_default_na=False
)

links = pd.read_csv(
    LINKS_PATH,
    dtype=str,
    keep_default_na=False
)

successful = pd.read_csv(
    SUCCESS_PATH,
    dtype=str,
    keep_default_na=False
)

feature_index = pd.read_csv(
    INDEX_PATH,
    dtype=str,
    keep_default_na=False
)

global_features = np.load(
    GLOBAL_PATH,
    mmap_mode="r"
)

spatial_features = np.load(
    SPATIAL_PATH,
    mmap_mode="r"
)

print("\nPHASE 1 - LOADED DATA")

print("Master images:", len(master))
print("Image-object relationships:", len(links))
print("Successful feature records:", len(successful))
print("Feature index records:", len(feature_index))
print("Global feature shape:", global_features.shape)
print("Spatial feature shape:", spatial_features.shape)


# =====================================================================
# 3. ROBUST COLUMN DETECTION
# =====================================================================

def normalize_column(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def find_column(df, aliases):

    normalized = {
        normalize_column(col): col
        for col in df.columns
    }

    for alias in aliases:

        key = normalize_column(alias)

        if key in normalized:
            return normalized[key]

    return None


def require_column(df, aliases, table_name):

    col = find_column(df, aliases)

    if col is None:

        raise ValueError(
            f"Required column not found in {table_name}.\n"
            f"Expected one of: {aliases}\n"
            f"Available columns: {list(df.columns)}"
        )

    return col


# Master columns
MASTER_ID_COL = require_column(
    master,
    ["image_id"],
    "MASTER"
)

MASTER_FILENAME_COL = require_column(
    master,
    ["filename"],
    "MASTER"
)

MASTER_OBJECTS_COL = require_column(
    master,
    ["object_ids_json"],
    "MASTER"
)

MASTER_PRIMARY_COL = find_column(
    master,
    ["primary_object_id", "qc_object_id"]
)

# Relationships
LINK_IMAGE_COL = require_column(
    links,
    ["image_id"],
    "LINKS"
)

LINK_OBJECT_COL = require_column(
    links,
    ["objectID", "object_id"],
    "LINKS"
)

# Successful feature table
SUCCESS_ID_COL = find_column(
    successful,
    ["image_id"]
)

SUCCESS_FILENAME_COL = find_column(
    successful,
    ["filename", "file_name"]
)

SUCCESS_ROW_COL = find_column(
    successful,
    [
        "feature_row",
        "feature_index",
        "array_index",
        "row_index"
    ]
)

# Full feature index
INDEX_ID_COL = find_column(
    feature_index,
    ["image_id"]
)

INDEX_FILENAME_COL = find_column(
    feature_index,
    ["filename", "file_name"]
)

INDEX_ROW_COL = require_column(
    feature_index,
    [
        "feature_row",
        "feature_index",
        "array_index",
        "row_index"
    ],
    "FEATURE INDEX"
)

INDEX_STATUS_COL = find_column(
    feature_index,
    ["feature_status", "status"]
)

print("\nPHASE 2 - COLUMN RECOGNITION")

print("Master image ID:", MASTER_ID_COL)
print("Master filename:", MASTER_FILENAME_COL)
print("Master object IDs:", MASTER_OBJECTS_COL)

print("Success image ID:", SUCCESS_ID_COL)
print("Success filename:", SUCCESS_FILENAME_COL)
print("Success feature row:", SUCCESS_ROW_COL)

print("Index image ID:", INDEX_ID_COL)
print("Index filename:", INDEX_FILENAME_COL)
print("Index feature row:", INDEX_ROW_COL)

print("Index status:", INDEX_STATUS_COL)


# =====================================================================
# 4. NORMALIZE VALUES
# =====================================================================

def normalize_filename(value):

    value = str(value).strip().replace("\\", "/")

    return os.path.basename(value).casefold()


def normalize_id(value):

    value = str(value).strip()

    if value.lower() in {"", "nan", "none", "null"}:
        return ""

    if re.fullmatch(r"\d+\.0+", value):
        value = value.split(".")[0]

    return value


def parse_object_ids(value):

    if value is None:
        return []

    if isinstance(value, (list, tuple, set)):
        return sorted({
            normalize_id(x)
            for x in value
            if normalize_id(x)
        })

    text = str(value).strip()

    if not text or text.lower() in {"nan", "none", "null"}:
        return []

    try:

        parsed = json.loads(text)

        if isinstance(parsed, (list, tuple, set)):
            return parse_object_ids(parsed)

        if isinstance(parsed, dict):

            result = []

            for key, item in parsed.items():

                if normalize_column(key) in {
                    "objectid",
                    "objectids"
                }:
                    result.extend(parse_object_ids(item))

            return sorted(set(result))

    except Exception:
        pass

    # Fallback for serialized numeric object ID lists.
    found = re.findall(
        r"(?<!\d)\d{4,}(?!\d)",
        text
    )

    return sorted(set(found))


master["_image_key"] = master[
    MASTER_FILENAME_COL
].apply(normalize_filename)

master["_image_id_key"] = master[
    MASTER_ID_COL
].apply(normalize_id)

if master["_image_id_key"].duplicated().any():
    raise RuntimeError("Duplicate image IDs in master dataset.")

if master["_image_key"].duplicated().any():
    raise RuntimeError("Duplicate filenames in master dataset.")

master_by_image_id = {
    row["_image_id_key"]: row
    for _, row in master.iterrows()
}

master_by_filename = {
    row["_image_key"]: row
    for _, row in master.iterrows()
}

print("\nPHASE 3 - MASTER ID INDEX")
print("Unique master image IDs:", len(master_by_image_id))
print("Unique master filenames:", len(master_by_filename))


# =====================================================================
# 5. BUILD FEATURE ROW LOOKUP
# =====================================================================

print("\nPHASE 4 - FEATURE ALIGNMENT")

# The feature index identifies the row position in both .npy arrays.

feature_index["_feature_row"] = pd.to_numeric(
    feature_index[INDEX_ROW_COL],
    errors="coerce"
)

if feature_index["_feature_row"].isna().any():
    raise RuntimeError("Invalid feature_row values found.")

feature_index["_feature_row"] = (
    feature_index["_feature_row"].astype(int)
)

if INDEX_STATUS_COL is not None:

    feature_index["_status"] = (
        feature_index[INDEX_STATUS_COL]
        .astype(str)
        .str.upper()
    )

    feature_index = feature_index[
        feature_index["_status"] == "OK"
    ].copy()

print("Valid feature index rows:", len(feature_index))

if SUCCESS_ID_COL is not None:

    successful_keys = set(
        successful[SUCCESS_ID_COL]
        .apply(normalize_id)
    )

    if INDEX_ID_COL is not None:

        feature_index["_join_key"] = feature_index[
            INDEX_ID_COL
        ].apply(normalize_id)

        feature_index = feature_index[
            feature_index["_join_key"].isin(successful_keys)
        ].copy()

    else:

        raise RuntimeError(
            "Successful records have image_id, "
            "but feature index has no image_id."
        )

elif SUCCESS_FILENAME_COL is not None:

    successful_keys = set(
        successful[SUCCESS_FILENAME_COL]
        .apply(normalize_filename)
    )

    if INDEX_FILENAME_COL is None:
        raise RuntimeError("Feature index has no filename column.")

    feature_index["_join_key"] = feature_index[
        INDEX_FILENAME_COL
    ].apply(normalize_filename)

    feature_index = feature_index[
        feature_index["_join_key"].isin(successful_keys)
    ].copy()

else:

    raise RuntimeError(
        "No valid join key found in successful feature table."
    )


# Each feature row must occur once.
if feature_index["_feature_row"].duplicated().any():
    raise RuntimeError("Duplicate feature row indices detected.")

if not feature_index["_feature_row"].between(
    0,
    global_features.shape[0] - 1
).all():
    raise RuntimeError("Feature row outside global feature array.")

if spatial_features.shape[0] != global_features.shape[0]:
    raise RuntimeError("Global/spatial feature array counts differ.")

if len(feature_index) != len(successful):
    raise RuntimeError(
        "Successful feature count does not match the feature index "
        f"after filtering: {len(feature_index)} vs {len(successful)}."
    )


# =====================================================================
# 6. MAP EACH FEATURE TO MASTER IMAGE
# =====================================================================

feature_records = []

for _, feature_row in feature_index.iterrows():

    # Prefer stable image_id matching.
    master_row = None

    if INDEX_ID_COL is not None:

        image_id = normalize_id(
            feature_row[INDEX_ID_COL]
        )

        master_row = master_by_image_id.get(image_id)

    # Filename fallback.
    if master_row is None and INDEX_FILENAME_COL is not None:

        filename = normalize_filename(
            feature_row[INDEX_FILENAME_COL]
        )

        master_row = master_by_filename.get(filename)

    if master_row is None:

        raise RuntimeError(
            "Feature image does not exist in master dataset."
        )

    component_key = master_row["_image_id_key"]

    feature_records.append({

        "image_id": component_key,

        "filename": master_row["_image_key"],

        "feature_row": int(feature_row["_feature_row"]),

        "primary_object_id": normalize_id(
            master_row.get(MASTER_PRIMARY_COL, "")
            if MASTER_PRIMARY_COL is not None else ""
        ),

        "object_ids_json": master_row[MASTER_OBJECTS_COL]

    })


features_df = pd.DataFrame(feature_records)

features_df = features_df.drop_duplicates(
    subset=["image_id"]
).reset_index(drop=True)

if len(features_df) != len(successful):
    raise RuntimeError(
        "Feature-to-master alignment produced duplicates or missing images."
    )

if features_df["feature_row"].duplicated().any():
    raise RuntimeError(
        "Multiple images point to the same feature array row."
    )

print("Successfully aligned feature records:", len(features_df))


# =====================================================================
# 7. BUILD CONNECTED COMPONENTS
# =====================================================================

print("\nPHASE 5 - CONNECTED IMAGE-OBJECT GRAPH")

parent = {}
rank = {}


def add_node(node):

    if node not in parent:

        parent[node] = node
        rank[node] = 0


def find(node):

    if parent[node] != node:
        parent[node] = find(parent[node])

    return parent[node]


def union(a, b):

    add_node(a)
    add_node(b)

    root_a = find(a)
    root_b = find(b)

    if root_a == root_b:
        return

    if rank[root_a] < rank[root_b]:
        root_a, root_b = root_b, root_a

    parent[root_b] = root_a

    if rank[root_a] == rank[root_b]:
        rank[root_a] += 1


# Add every image, including the 20 not used in feature extraction.
for _, row in master.iterrows():

    image_id = normalize_id(
        row[MASTER_ID_COL]
    )

    image_node = ("IMAGE", image_id)

    add_node(image_node)

    ids = set(
        parse_object_ids(
            row[MASTER_OBJECTS_COL]
        )
    )

    # Include QC primary IDs as additional linkage constraints.
    # This prevents leakage if the QC ID differs from segmentation IDs.
    if MASTER_PRIMARY_COL is not None:

        primary = normalize_id(
            row[MASTER_PRIMARY_COL]
        )

        if primary:
            ids.add(primary)

    for object_id in ids:

        object_node = ("OBJECT", object_id)

        union(
            image_node,
            object_node
        )


# Include all explicit relationship table associations.
# This is a second safeguard against missing multi-object links.

for _, row in links.iterrows():

    image_id = normalize_id(
        row[LINK_IMAGE_COL]
    )

    object_id = normalize_id(
        row[LINK_OBJECT_COL]
    )

    if image_id in master_by_image_id and object_id:

        union(
            ("IMAGE", image_id),
            ("OBJECT", object_id)
        )


# Resolve components.
component_to_images = defaultdict(list)
component_to_objects = defaultdict(set)

for _, row in master.iterrows():

    image_id = normalize_id(
        row[MASTER_ID_COL]
    )

    root = find(
        ("IMAGE", image_id)
    )

    component_to_images[root].append(image_id)

    ids = set(
        parse_object_ids(
            row[MASTER_OBJECTS_COL]
        )
    )

    if MASTER_PRIMARY_COL is not None:

        primary = normalize_id(
            row[MASTER_PRIMARY_COL]
        )

        if primary:
            ids.add(primary)

    component_to_objects[root].update(ids)


components = []

image_to_component = {}

for number, (root, images) in enumerate(
    component_to_images.items(),
    start=1
):

    component_id = f"COMP_{number:05d}"

    for image_id in images:

        image_to_component[image_id] = component_id

    components.append({

        "component_id": component_id,

        "image_count": len(images),

        "object_count": len(component_to_objects[root]),

        "image_ids": json.dumps(images),

        "object_ids": json.dumps(
            sorted(component_to_objects[root])
        )

    })

components_df = pd.DataFrame(components)

print("Total connected components:", len(components_df))

print(
    "Largest component:",
    components_df["image_count"].max()
)

print(
    "Images represented in components:",
    sum(components_df["image_count"])
)


# =====================================================================
# 8. ATTACH COMPONENTS TO FEATURES
# =====================================================================

print("\nPHASE 6 - ATTACHING COMPONENT IDS")

features_df["component_id"] = features_df[
    "image_id"
].map(image_to_component)

if features_df["component_id"].isna().any():

    raise RuntimeError(
        "Some feature images have no connected component."
    )

print(
    "Feature images with components:",
    features_df["component_id"].nunique()
)

if features_df["component_id"].nunique() < 3:

    raise RuntimeError(
        "Not enough independent components for a three-way split."
    )


# =====================================================================
# 9. GROUPED TRAIN / VALIDATION / TEST SPLIT
# =====================================================================

print("\nPHASE 7 - GROUPED SPLITTING")

X = np.arange(len(features_df))

groups = features_df[
    "component_id"
].values

# Test: approximately 15% of feature images.
split_1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

train_val_idx, test_idx = next(
    split_1.split(
        X,
        groups=groups
    )
)

# Validation: approximately 15% of the original dataset.
validation_fraction = 0.15 / 0.85

split_2 = GroupShuffleSplit(
    n_splits=1,
    test_size=validation_fraction,
    random_state=42
)

train_relative, validation_relative = next(
    split_2.split(
        train_val_idx,
        groups=groups[train_val_idx]
    )
)

train_idx = train_val_idx[train_relative]

validation_idx = train_val_idx[validation_relative]

features_df["split"] = ""

features_df.loc[train_idx, "split"] = "train"

features_df.loc[validation_idx, "split"] = "validation"

features_df.loc[test_idx, "split"] = "test"

if (features_df["split"] == "").any():

    raise RuntimeError(
        "Unassigned feature records detected."
    )


# =====================================================================
# 10. STRICT LEAKAGE CHECK
# =====================================================================

print("\nPHASE 8 - LEAKAGE VERIFICATION")


def collect_objects(frame):

    result = set()

    for value in frame["object_ids_json"]:

        result.update(
            parse_object_ids(value)
        )

    result.update({

        normalize_id(value)

        for value in frame["primary_object_id"]

        if normalize_id(value)

    })

    return result


split_groups = {

    name: set(
        features_df.loc[
            features_df["split"] == name,
            "component_id"
        ]
    )

    for name in ["train", "validation", "test"]

}

assert split_groups["train"].isdisjoint(
    split_groups["validation"]
)

assert split_groups["train"].isdisjoint(
    split_groups["test"]
)

assert split_groups["validation"].isdisjoint(
    split_groups["test"]
)


split_objects = {

    name: collect_objects(
        features_df[
            features_df["split"] == name
        ]
    )

    for name in ["train", "validation", "test"]

}

train_val_overlap = (
    split_objects["train"] &
    split_objects["validation"]
)

train_test_overlap = (
    split_objects["train"] &
    split_objects["test"]
)

val_test_overlap = (
    split_objects["validation"] &
    split_objects["test"]
)

if any([
    train_val_overlap,
    train_test_overlap,
    val_test_overlap
]):

    raise RuntimeError(
        "Object leakage detected. Split not accepted."
    )

print("Component separation: PASSED")

print("Object ID separation: PASSED")

print("Train/Validation overlap:", len(train_val_overlap))

print("Train/Test overlap:", len(train_test_overlap))

print("Validation/Test overlap:", len(val_test_overlap))


# =====================================================================
# 11. GENERATE SPLIT REPORT
# =====================================================================

print("\nPHASE 9 - SPLIT STATISTICS")

split_statistics = {}

for name in ["train", "validation", "test"]:

    subset = features_df[
        features_df["split"] == name
    ]

    split_statistics[name] = {

        "images": int(len(subset)),

        "percentage": round(
            len(subset) / len(features_df) * 100,
            2
        ),

        "components": int(
            subset["component_id"].nunique()
        ),

        "primary_object_ids": int(
            subset["primary_object_id"].nunique()
        ),

        "linked_object_ids": int(
            len(split_objects[name])
        )

    }

    print(
        f"{name.upper():12s}",
        f"Images: {len(subset):4d}",
        f"| Components: {split_statistics[name]['components']}",
        f"| Objects: {split_statistics[name]['linked_object_ids']}"
    )


# =====================================================================
# 12. SAVE MANIFESTS
# =====================================================================

print("\nPHASE 10 - SAVING SPLIT FILES")

SPLIT_FILE = os.path.join(
    OUTPUT_DIR,
    "130_DINOV2_LEAKAGE_SAFE_SPLIT_V2.csv"
)

COMPONENT_FILE = os.path.join(
    OUTPUT_DIR,
    "131_CONNECTED_COMPONENT_AUDIT_V2.csv"
)

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "132_LEAKAGE_SAFE_SPLIT_SUMMARY_V2.json"
)

features_df = features_df.sort_values(
    "feature_row"
).reset_index(drop=True)

features_df.to_csv(
    SPLIT_FILE,
    index=False,
    encoding="utf-8-sig"
)

components_df.to_csv(
    COMPONENT_FILE,
    index=False,
    encoding="utf-8-sig"
)

# Also save separate manifests for convenient downstream loading.
for name in ["train", "validation", "test"]:

    subset = features_df[
        features_df["split"] == name
    ].copy()

    subset.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"133_{name.upper()}_IMAGES.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )


# =====================================================================
# 13. FINAL SUMMARY
# =====================================================================

summary = {

    "project": "THE MET EGYPTIAN ART ANOMALY DETECTION",

    "phase": "LEAKAGE SAFE DATASET SPLIT",

    "backbone": "DINOv2 ViT-B/14",

    "feature_extraction_repeated": False,

    "total_feature_images": int(len(features_df)),

    "global_feature_shape": list(global_features.shape),

    "spatial_feature_shape": list(spatial_features.shape),

    "connected_components": int(len(components_df)),

    "largest_component_images": int(
        components_df["image_count"].max()
    ),

    "split_method": "GroupShuffleSplit",

    "grouping_method": "Connected image-object components",

    "random_state": 42,

    "splits": split_statistics,

    "leakage_verification": {

        "component_overlap": 0,

        "object_id_train_validation_overlap": 0,

        "object_id_train_test_overlap": 0,

        "object_id_validation_test_overlap": 0,

        "status": "PASSED"

    },

    "feature_arrays_modified": False,

    "source_images_modified": False,

    "new_images_downloaded": False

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

print("THE MET - LEAKAGE SAFE SPLIT COMPLETED")

print("=" * 75)

for key, value in summary.items():

    print(f"{key}: {value}")

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nMain manifest:")
print(SPLIT_FILE)

print("\nComponent audit:")
print(COMPONENT_FILE)

print("\nFinal summary:")
print(SUMMARY_FILE)

print("\nDINOv2 features were reused without recomputation.")

print("=" * 75)

# ======================================================================
# PROJECT CELL 15 | ORIGINAL HISTORY INDEX 19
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
# PROJECT CELL 16 | ORIGINAL HISTORY INDEX 21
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
# PROJECT CELL 17 | ORIGINAL HISTORY INDEX 22
# ======================================================================

# =====================================================================
# THE MET - PHASE 8
# NEW EGYPTIAN ARTIFACT INSPECTION SYSTEM
#
# INPUT:
#   One new artifact photograph
#
# PIPELINE:
#   BiRefNet-HR -> Foreground Mask
#   DINOv2 ViT-B/14 -> Global + Spatial Features
#   PatchCore -> Reference Memory Comparison
#   Anomaly Maps -> Visual Report
#
# Uses the existing trained/reference components.
# No retraining.
# No reference image downloads.
# =====================================================================

import os
import re
import gc
import json
import time
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image, ImageOps

import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt

from transformers import AutoModelForImageSegmentation


# =====================================================================
# 1. CONFIGURATION
# =====================================================================

ROOT = Path(
    "/kaggle/working/MET_EGYPTIAN_CENSUS_BULK"
)

# CHANGE THIS TO YOUR NEW ARTIFACT IMAGE.
IMAGE_PATH = Path(
    "/kaggle/input/datasets/islamali23/asdsad/.jpeg"
)

# Existing models and reference data.
FEATURE_DIR = ROOT / "120_DINOV2_FEATURE_EXTRACTION"

PATCHCORE_DIR = ROOT / "140_PATCHCORE_ANOMALY_DETECTION"

OUTPUT_ROOT = ROOT / "160_NEW_ARTIFACT_INSPECTION"

MEMORY_BANK_PATH = (
    PATCHCORE_DIR / "141_PATCHCORE_MEMORY_BANK_FP16.npy"
)

PATCHCORE_SUMMARY_PATH = (
    PATCHCORE_DIR / "146_PATCHCORE_SUMMARY.json"
)

VALIDATION_SCORES_PATH = (
    PATCHCORE_DIR / "143_PATCHCORE_ANOMALY_SCORES.csv"
)

SPATIAL_REFERENCE_MAPS = (
    PATCHCORE_DIR / "144_PATCHCORE_ANOMALY_MAPS_16X16_FP16.npy"
)

DINO_GLOBAL_PATH = (
    FEATURE_DIR / "120_DINOV2_GLOBAL_FEATURES_FP16.npy"
)

# Model settings
BIREFNET_NAME = "ZhengPeng7/BiRefNet_HR"

DINOV2_NAME = "dinov2_vitb14"

SEGMENTATION_SIZE = 1024

DINOV2_SIZE = 518

PATCH_SIZE = 14

GRID_SIZE = 16

FEATURE_DIM = 768

FOREGROUND_THRESHOLD = 16

CROP_PADDING_RATIO = 0.08

NEUTRAL_BACKGROUND = (128, 128, 128)

TOP_PATCH_PERCENTAGE = 0.05

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

warnings.filterwarnings("ignore")


# =====================================================================
# 2. INITIAL VALIDATION
# =====================================================================

print("=" * 75)
print("THE MET - NEW ARTIFACT INSPECTION")
print("=" * 75)

if not IMAGE_PATH.is_file():

    raise FileNotFoundError(
        f"New artifact image not found: {IMAGE_PATH}\n"
        "Upload your image to Kaggle and update IMAGE_PATH."
    )

required_files = [
    MEMORY_BANK_PATH,
    PATCHCORE_SUMMARY_PATH,
    VALIDATION_SCORES_PATH,
    SPATIAL_REFERENCE_MAPS,
    DINO_GLOBAL_PATH
]

for path in required_files:

    if not path.exists():

        raise FileNotFoundError(path)

if DEVICE.type != "cuda":

    raise RuntimeError(
        "GPU is not available. Activate GPU in Kaggle."
    )

print("Input image:", IMAGE_PATH.name)

print("GPU:", torch.cuda.get_device_name(0))

print("GPU memory:", round(
    torch.cuda.get_device_properties(0).total_memory
    / (1024 ** 3), 2
), "GB")


# =====================================================================
# 3. CREATE UNIQUE OUTPUT DIRECTORY
# =====================================================================

image_slug = re.sub(
    r"[^a-zA-Z0-9_-]+",
    "_",
    IMAGE_PATH.stem
)[:60]

timestamp = time.strftime(
    "%Y%m%d_%H%M%S"
)

OUTPUT_DIR = (
    OUTPUT_ROOT / f"{image_slug}_{timestamp}"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

MASK_OUTPUT = OUTPUT_DIR / "01_ARTIFACT_MASK.png"

CUTOUT_OUTPUT = OUTPUT_DIR / "02_FOREGROUND_CUTOUT.png"

HEATMAP_OUTPUT = OUTPUT_DIR / "03_ANOMALY_HEATMAP.png"

OVERLAY_OUTPUT = OUTPUT_DIR / "04_ANOMALY_OVERLAY.png"

GLOBAL_FEATURE_OUTPUT = (
    OUTPUT_DIR / "05_GLOBAL_FEATURES_FP16.npy"
)

SPATIAL_FEATURE_OUTPUT = (
    OUTPUT_DIR / "06_SPATIAL_FEATURES_FP16.npy"
)

ANOMALY_MAP_OUTPUT = (
    OUTPUT_DIR / "07_ANOMALY_MAP_16X16_FP16.npy"
)

REPORT_JSON = (
    OUTPUT_DIR / "08_ARTIFACT_INSPECTION_REPORT.json"
)

REPORT_CSV = (
    OUTPUT_DIR / "09_ARTIFACT_INSPECTION_REPORT.csv"
)

REPORT_TEXT = (
    OUTPUT_DIR / "10_ARTIFACT_INSPECTION_REPORT.txt"
)


# =====================================================================
# 4. LOAD ORIGINAL ARTIFACT IMAGE
# =====================================================================

print("\nPHASE 1 - LOADING NEW ARTIFACT")

with Image.open(IMAGE_PATH) as source:

    original_image = ImageOps.exif_transpose(
        source
    ).convert("RGB").copy()

ORIGINAL_WIDTH, ORIGINAL_HEIGHT = original_image.size

if ORIGINAL_WIDTH < 32 or ORIGINAL_HEIGHT < 32:

    raise ValueError(
        "Input image resolution is too small."
    )

print("Image width:", ORIGINAL_WIDTH)

print("Image height:", ORIGINAL_HEIGHT)

print(
    "Original image megapixels:",
    round(
        ORIGINAL_WIDTH * ORIGINAL_HEIGHT / 1e6,
        2
    )
)

print("Image format:", IMAGE_PATH.suffix.lower())


# =====================================================================
# 5. LOAD PATCHCORE REFERENCE CONFIGURATION
# =====================================================================

print("\nPHASE 2 - LOADING REFERENCE CONFIGURATION")

with open(
    PATCHCORE_SUMMARY_PATH,
    "r",
    encoding="utf-8"
) as f:

    reference_summary = json.load(f)

THRESHOLD = float(
    reference_summary[
        "anomaly_detection"
    ][
        "validation_threshold"
    ]
)

REFERENCE_PATCH_COUNT = int(
    reference_summary[
        "memory_bank"
    ][
        "total_reference_patches"
    ]
)

print("Reference model: DINOv2 ViT-B/14")

print("PatchCore memory patches:", REFERENCE_PATCH_COUNT)

print("Validation-derived threshold:", THRESHOLD)


# =====================================================================
# 6. LOAD BIRE FNET-HR
# =====================================================================

print("\nPHASE 3 - LOADING BIRE FNET-HR")

segmentation_model = (
    AutoModelForImageSegmentation.from_pretrained(
        BIREFNET_NAME,
        trust_remote_code=True
    )
)

segmentation_model = (
    segmentation_model.to(DEVICE).eval().half()
)

print("BiRefNet-HR loaded successfully.")


# =====================================================================
# 7. PREPROCESS INPUT FOR SEGMENTATION
# =====================================================================

print("\nPHASE 4 - FOREGROUND SEGMENTATION")

IMAGE_MEAN = torch.tensor(
    [0.485, 0.456, 0.406],
    device=DEVICE,
    dtype=torch.float16
).view(1, 3, 1, 1)

IMAGE_STD = torch.tensor(
    [0.229, 0.224, 0.225],
    device=DEVICE,
    dtype=torch.float16
).view(1, 3, 1, 1)

# Match the square Resize(1024,1024) preprocessing
# used by the reference segmentation setup.

segmentation_input_image = original_image.resize(
    (SEGMENTATION_SIZE, SEGMENTATION_SIZE),
    Image.Resampling.BILINEAR
)

seg_array = (
    np.asarray(
        segmentation_input_image,
        dtype=np.float32
    ) / 255.0
)

seg_tensor = torch.from_numpy(
    np.ascontiguousarray(
        seg_array.transpose(2, 0, 1)
    )
).unsqueeze(0).to(
    DEVICE,
    dtype=torch.float16
)

seg_tensor = (
    seg_tensor - IMAGE_MEAN
) / IMAGE_STD


# =====================================================================
# 8. RUN BIRE FNET SEGMENTATION
# =====================================================================

def get_segmentation_output(output):

    if isinstance(output, dict):

        preferred = [
            "logits",
            "pred",
            "prediction",
            "out"
        ]

        selected = None

        for key in preferred:

            if key in output:

                selected = output[key]
                break

        if selected is None:

            candidates = [
                value
                for value in output.values()
                if torch.is_tensor(value)
            ]

            if not candidates:
                raise RuntimeError(
                    "No segmentation tensor found."
                )

            selected = candidates[-1]

        output = selected

    if isinstance(output, (tuple, list)):
        output = output[-1]

    if not torch.is_tensor(output):
        raise RuntimeError(
            "Invalid BiRefNet output."
        )

    if output.ndim == 3:
        output = output.unsqueeze(1)

    if output.ndim != 4:
        raise RuntimeError(
            f"Unexpected segmentation shape: {output.shape}"
        )

    if output.shape[1] != 1:
        raise RuntimeError(
            f"Expected one foreground channel: {output.shape}"
        )

    return output


started_at = time.time()

with torch.inference_mode():

    raw_segmentation = segmentation_model(
        seg_tensor
    )

    segmentation_logits = get_segmentation_output(
        raw_segmentation
    )

    probability = torch.sigmoid(
        segmentation_logits.float()
    )

    # Upscale soft probabilities to original resolution.
    probability = F.interpolate(
        probability,
        size=(ORIGINAL_HEIGHT, ORIGINAL_WIDTH),
        mode="bilinear",
        align_corners=False
    )[0, 0]

    mask_array = (
        probability.cpu().numpy().clip(0, 1) * 255
    ).astype(np.uint8)

del segmentation_input_image
del seg_array
del seg_tensor
del raw_segmentation
del segmentation_logits
del probability

torch.cuda.empty_cache()

# Save the soft mask.
mask_image = Image.fromarray(
    mask_array,
    mode="L"
)

mask_image.save(
    MASK_OUTPUT,
    format="PNG"
)

foreground_binary = (
    mask_array >= FOREGROUND_THRESHOLD
)

foreground_ratio = float(
    foreground_binary.mean()
)

print("Segmentation completed.")

print("Foreground coverage:", round(
    foreground_ratio * 100, 2
), "%")

segmentation_flags = []

if foreground_ratio < 0.002:

    segmentation_flags.append("MASK_ALMOST_EMPTY")

elif foreground_ratio > 0.995:

    segmentation_flags.append("MASK_ALMOST_FULL")

print("Mask:", MASK_OUTPUT)


# =====================================================================
# 9. FOREGROUND CROPPING
# =====================================================================

print("\nPHASE 5 - APPLYING FOREGROUND MASK")

ys, xs = np.where(
    foreground_binary
)

if len(xs) == 0:

    raise RuntimeError(
        "BiRefNet did not identify a foreground object."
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

left = max(0, x_min - padding)

top = max(0, y_min - padding)

right = min(
    ORIGINAL_WIDTH,
    x_max + padding
)

bottom = min(
    ORIGINAL_HEIGHT,
    y_max + padding
)

crop_box = (
    left,
    top,
    right,
    bottom
)

object_crop = original_image.crop(
    crop_box
)

mask_crop = mask_image.crop(
    crop_box
)

gray_background = Image.new(
    "RGB",
    object_crop.size,
    NEUTRAL_BACKGROUND
)

foreground_image = Image.composite(
    object_crop,
    gray_background,
    mask_crop
)

# Keep full output crop for DINOv2 input visualization.
resized_object = ImageOps.contain(
    foreground_image,
    (DINOV2_SIZE, DINOV2_SIZE),
    method=Image.Resampling.LANCZOS
)

canvas = Image.new(
    "RGB",
    (DINOV2_SIZE, DINOV2_SIZE),
    NEUTRAL_BACKGROUND
)

paste_x = (
    DINOV2_SIZE - resized_object.width
) // 2

paste_y = (
    DINOV2_SIZE - resized_object.height
) // 2

canvas.paste(
    resized_object,
    (paste_x, paste_y)
)

foreground_image.save(
    CUTOUT_OUTPUT,
    format="PNG"
)

print("Foreground crop:", crop_box)

print("Foreground cutout:", CUTOUT_OUTPUT)


# =====================================================================
# 10. NORMALIZE DINOV2 INPUT
# =====================================================================

print("\nPHASE 6 - PREPARING DINOV2 INPUT")

DINOV2_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

DINOV2_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

input_array = (
    np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0
)

input_array = (
    input_array - DINOV2_MEAN
) / DINOV2_STD

dinov2_tensor = torch.from_numpy(
    np.ascontiguousarray(
        input_array.transpose(2, 0, 1)
    )
).unsqueeze(0).to(DEVICE)

print("DINOv2 input:", tuple(dinov2_tensor.shape))


# =====================================================================
# 11. LOAD DINOV2
# =====================================================================

print("\nPHASE 7 - LOADING DINOV2")

dinov2_model = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vitb14"
)

dinov2_model = dinov2_model.to(
    DEVICE
).eval()

print("DINOv2 loaded successfully.")

print("Feature dimension:", dinov2_model.num_features)


# =====================================================================
# 12. EXTRACT GLOBAL AND SPATIAL FEATURES
# =====================================================================

print("\nPHASE 8 - EXTRACTING DINOv2 FEATURES")

with torch.inference_mode():

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):

        dino_output = dinov2_model.forward_features(
            dinov2_tensor
        )

    cls_feature = F.normalize(
        dino_output["x_norm_clstoken"].float(),
        p=2,
        dim=1
    )

    patch_tokens = "<REDACTED>"
        dino_output["x_norm_patchtokens"].float(),
        p=2,
        dim=-1
    )

    token_count = patch_tokens.shape[1]

    grid_side = int(
        round(token_count ** 0.5)
    )

    if grid_side * grid_side != token_count:

        raise RuntimeError(
            "Invalid DINOv2 patch token grid."
        )

    patch_map = patch_tokens.transpose(
        1, 2
    ).reshape(
        1,
        FEATURE_DIM,
        grid_side,
        grid_side
    )

    # Match training-time spatial reduction.
    spatial_feature = F.adaptive_avg_pool2d(
        patch_map,
        output_size=(GRID_SIZE, GRID_SIZE)
    )

    spatial_feature = F.normalize(
        spatial_feature,
        p=2,
        dim=1
    )

    spatial_feature = spatial_feature.permute(
        0, 2, 3, 1
    ).contiguous()

global_numpy = (
    cls_feature[0]
    .cpu()
    .numpy()
    .astype(np.float16)
)

spatial_numpy = (
    spatial_feature[0]
    .cpu()
    .numpy()
    .astype(np.float16)
)

if global_numpy.shape != (FEATURE_DIM,):

    raise RuntimeError(
        "Global feature dimension mismatch."
    )

if spatial_numpy.shape != (
    GRID_SIZE,
    GRID_SIZE,
    FEATURE_DIM
):

    raise RuntimeError(
        "Spatial feature dimension mismatch."
    )

np.save(
    GLOBAL_FEATURE_OUTPUT,
    global_numpy
)

np.save(
    SPATIAL_FEATURE_OUTPUT,
    spatial_numpy
)

print("Global feature shape:", global_numpy.shape)

print("Spatial feature shape:", spatial_numpy.shape)

print("Feature extraction completed.")


# =====================================================================
# 13. LOAD PATCHCORE MEMORY BANK
# =====================================================================

print("\nPHASE 9 - LOADING PATCHCORE MEMORY")

memory_bank = np.load(
    MEMORY_BANK_PATH
)

if memory_bank.ndim != 2:

    raise RuntimeError(
        "Invalid reference memory bank."
    )

if memory_bank.shape[1] != FEATURE_DIM:

    raise RuntimeError(
        "Reference memory feature dimensions do not match."
    )

if len(memory_bank) != REFERENCE_PATCH_COUNT:

    raise RuntimeError(
        "Reference memory patch count mismatch."
    )

memory_bank = memory_bank.astype(
    np.float32
)

bank_tensor = torch.from_numpy(
    memory_bank
).to(DEVICE)

bank_tensor = F.normalize(
    bank_tensor,
    p=2,
    dim=1
)

bank_transposed = bank_tensor.T.contiguous()

print("Reference patch vectors:", len(memory_bank))

print("Memory bank shape:", memory_bank.shape)


# =====================================================================
# 14. PATCHCORE-STYLE ANOMALY SCORE
# =====================================================================

print("\nPHASE 10 - REFERENCE COMPARISON")

query = torch.from_numpy(
    spatial_numpy.astype(np.float32).reshape(
        GRID_SIZE * GRID_SIZE,
        FEATURE_DIM
    )
).to(DEVICE)

query = F.normalize(
    query,
    p=2,
    dim=1
)

with torch.inference_mode():

    similarities = torch.mm(
        query,
        bank_transposed
    )

    nearest_similarity = similarities.max(
        dim=1
    ).values

    patch_distances = (
        1.0 - nearest_similarity
    ).clamp(
        min=0.0,
        max=2.0
    )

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
        k=top_k
    ).values

    anomaly_score = float(
        top_distances.mean().item()
    )

    anomaly_map = patch_distances.reshape(
        GRID_SIZE,
        GRID_SIZE
    ).cpu().numpy().astype(np.float32)

np.save(
    ANOMALY_MAP_OUTPUT,
    anomaly_map.astype(np.float16)
)

print("PatchCore anomaly score:", anomaly_score)

print("Validation threshold:", THRESHOLD)

print("Number of analyzed patches:", GRID_SIZE * GRID_SIZE)

print("Top anomalous patches:", top_k)


# =====================================================================
# 15. COMPARE SCORE WITH VALIDATION DISTRIBUTION
# =====================================================================

print("\nPHASE 11 - VALIDATION COMPARISON")

validation_df = pd.read_csv(
    VALIDATION_SCORES_PATH
)

validation_values = validation_df.loc[
    validation_df["split"].astype(str).str.lower()
    == "validation",
    "anomaly_score"
].to_numpy(dtype=np.float64)

if len(validation_values) == 0:

    raise RuntimeError(
        "Validation scores not found."
    )

validation_percentile = float(
    np.mean(
        validation_values <= anomaly_score
    ) * 100
)

above_threshold = (
    anomaly_score > THRESHOLD
)

if segmentation_flags:

    decision = "REVIEW_SEGMENTATION_QUALITY"

    interpretation = (
        "Segmentation quality needs review before interpreting "
        "the anomaly result."
    )

elif above_threshold:

    decision = "VISUAL_ANOMALY_REVIEW_REQUIRED"

    interpretation = (
        "The artifact shows a visual deviation above the "
        "validation-derived reference threshold."
    )

else:

    decision = "WITHIN_REFERENCE_ANOMALY_RANGE"

    interpretation = (
        "The artifact score is below the current reference "
        "threshold. This does not prove authenticity."
    )

print("New artifact anomaly score:", anomaly_score)

print("Validation percentile:", round(
    validation_percentile, 2
), "%")

print("Reference threshold:", THRESHOLD)

print("Above threshold:", above_threshold)

print("Decision:", decision)


# =====================================================================
# 16. GENERATE HEATMAP PROJECTION
# =====================================================================

print("\nPHASE 12 - PROJECTING ANOMALY MAP ONTO ORIGINAL IMAGE")

reference_maps = np.load(
    SPATIAL_REFERENCE_MAPS,
    mmap_mode="r"
)

reference_map_values = np.asarray(
    reference_maps[:],
    dtype=np.float32
)

heatmap_min = float(
    np.quantile(
        reference_map_values,
        0.02
    )
)

heatmap_max = float(
    np.quantile(
        reference_map_values,
        0.99
    )
)

del reference_map_values
del reference_maps

if heatmap_max <= heatmap_min:

    heatmap_max = heatmap_min + 1e-6

normalized_map = np.clip(
    (
        anomaly_map - heatmap_min
    ) / (
        heatmap_max - heatmap_min
    ),
    0,
    1
)

small_heatmap = Image.fromarray(
    np.clip(
        normalized_map * 255,
        0,
        255
    ).astype(np.uint8),
    mode="L"
)

# Reproduce the exact 518-pixel contain geometry.
resized_width = resized_object.width
resized_height = resized_object.height

# Resize anomaly map to full DINOv2 canvas.
heat_canvas = small_heatmap.resize(
    (DINOV2_SIZE, DINOV2_SIZE),
    Image.Resampling.BILINEAR
)

# Remove letterbox padding.
heat_crop = heat_canvas.crop(
    (
        paste_x,
        paste_y,
        paste_x + resized_width,
        paste_y + resized_height
    )
)

# Project to original crop dimensions.
crop_width = right - left
crop_height = bottom - top

heat_crop = heat_crop.resize(
    (crop_width, crop_height),
    Image.Resampling.BILINEAR
)

# Place anomaly map back into original image coordinates.
projected_map = np.zeros(
    (ORIGINAL_HEIGHT, ORIGINAL_WIDTH),
    dtype=np.float32
)

projected_map[
    top:bottom,
    left:right
] = (
    np.asarray(
        heat_crop,
        dtype=np.float32
    ) / 255.0
)

# Foreground-restricted heatmap.
foreground = (
    mask_array.astype(np.float32) / 255.0
)

colored_heat = plt.get_cmap("inferno")(
    np.clip(
        projected_map,
        0,
        1
    )
)[:, :, :3]

# Blend heatmap only over foreground.
alpha = (
    foreground[:, :, None] * 0.62
)

original_array = np.asarray(
    original_image,
    dtype=np.float32
)

overlay_array = (
    original_array * (1 - alpha)
    + colored_heat * 255 * alpha
)

overlay_array = np.clip(
    overlay_array,
    0,
    255
).astype(np.uint8)

overlay_image = Image.fromarray(
    overlay_array
)

overlay_image.save(
    OVERLAY_OUTPUT
)

# Save separate heatmap with gray background.
gray_array = np.full(
    (ORIGINAL_HEIGHT, ORIGINAL_WIDTH, 3),
    128,
    dtype=np.uint8
)

heatmap_array = (
    colored_heat * 255
).clip(
    0, 255
).astype(np.uint8)

heatmap_output_array = np.where(
    foreground[:, :, None] > 0.03,
    heatmap_array,
    gray_array
)

Image.fromarray(
    heatmap_output_array
).save(
    HEATMAP_OUTPUT
)

print("Heatmap saved:", HEATMAP_OUTPUT)

print("Overlay saved:", OVERLAY_OUTPUT)


# =====================================================================
# 17. GENERATE VISUAL INSPECTION PANEL
# =====================================================================

print("\nPHASE 13 - GENERATING INSPECTION PANEL")

fig, axes = plt.subplots(
    2,
    2,
    figsize=(16, 13)
)

axes[0, 0].imshow(
    original_image
)

axes[0, 0].set_title(
    "ORIGINAL ARTIFACT",
    fontsize=13
)

axes[0, 1].imshow(
    mask_array,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[0, 1].set_title(
    "BIRE FNET-HR FOREGROUND MASK",
    fontsize=13
)

heat_display = axes[1, 0].imshow(
    projected_map,
    cmap="inferno",
    vmin=0,
    vmax=1
)

axes[1, 0].set_title(
    "PATCHCORE ANOMALY DISTRIBUTION",
    fontsize=13
)

fig.colorbar(
    heat_display,
    ax=axes[1, 0],
    fraction=0.046,
    pad=0.04
)

axes[1, 1].imshow(
    overlay_image
)

axes[1, 1].set_title(
    "ANOMALY OVERLAY ON ARTIFACT",
    fontsize=13
)

for ax in axes.ravel():
    ax.axis("off")

fig.suptitle(
    "THE MET - NEW ARTIFACT VISUAL INSPECTION\n"
    f"Anomaly Score: {anomaly_score:.5f} | "
    f"Reference Threshold: {THRESHOLD:.5f}",
    fontsize=16
)

plt.tight_layout()

PANEL_OUTPUT = (
    OUTPUT_DIR / "11_FINAL_INSPECTION_PANEL.png"
)

plt.savefig(
    PANEL_OUTPUT,
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# =====================================================================
# 18. BUILD INSPECTION REPORT
# =====================================================================

print("\nPHASE 14 - BUILDING ARTIFACT REPORT")

report = {

    "project":
        "THE MET EGYPTIAN ART AUTHENTICITY PROJECT",

    "inspection_stage":
        "NEW ARTIFACT VISUAL ANOMALY INSPECTION",

    "input_image":
        str(IMAGE_PATH),

    "inspection_timestamp":
        time.strftime("%Y-%m-%d %H:%M:%S"),

    "reference_model":
        "DINOv2 ViT-B/14",

    "segmentation_model":
        BIREFNET_NAME,

    "anomaly_detector":
        "PatchCore-style cosine nearest-neighbor detector",

    "original_image_dimensions": {

        "width": ORIGINAL_WIDTH,

        "height": ORIGINAL_HEIGHT

    },

    "segmentation": {

        "input_resolution": SEGMENTATION_SIZE,

        "foreground_ratio": foreground_ratio,

        "bounding_box": {

            "left": left,

            "top": top,

            "right": right,

            "bottom": bottom

        },

        "quality_flags": segmentation_flags,

        "mask_path": str(MASK_OUTPUT)

    },

    "feature_extraction": {

        "dinov2_input_resolution": DINOV2_SIZE,

        "global_feature_dimension": FEATURE_DIM,

        "spatial_feature_shape": [

            GRID_SIZE,

            GRID_SIZE,

            FEATURE_DIM

        ],

        "spatial_patch_count": GRID_SIZE * GRID_SIZE,

        "global_feature_path": str(
            GLOBAL_FEATURE_OUTPUT
        ),

        "spatial_feature_path": str(
            SPATIAL_FEATURE_OUTPUT
        )

    },

    "patchcore": {

        "reference_memory_patches":
            len(memory_bank),

        "distance_metric":
            "Cosine nearest-neighbor distance",

        "top_patch_percentage":
            TOP_PATCH_PERCENTAGE,

        "top_patch_count":
            top_k,

        "anomaly_score":
            anomaly_score,

        "validation_threshold":
            THRESHOLD,

        "validation_percentile":
            round(validation_percentile, 2),

        "above_reference_threshold":
            bool(above_threshold),

        "decision":
            decision

    },

    "interpretation":
        interpretation,

    "scientific_limitations": [

        "Anomaly score is not an authenticity probability.",

        "A high score indicates visual deviation from the reference memory.",

        "A low score does not prove that the artifact is genuine.",

        "Material composition and inscription chronology "
        "are not yet independently analyzed.",

        "The system has not been validated against a "
        "documented corpus of forged artifacts."

    ],

    "outputs": {

        "segmentation_mask":
            str(MASK_OUTPUT),

        "foreground_cutout":
            str(CUTOUT_OUTPUT),

        "anomaly_heatmap":
            str(HEATMAP_OUTPUT),

        "anomaly_overlay":
            str(OVERLAY_OUTPUT),

        "inspection_panel":
            str(PANEL_OUTPUT),

        "global_features":
            str(GLOBAL_FEATURE_OUTPUT),

        "spatial_features":
            str(SPATIAL_FEATURE_OUTPUT),

        "anomaly_map":
            str(ANOMALY_MAP_OUTPUT)

    }

}


with open(
    REPORT_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        ensure_ascii=False,
        indent=4
    )


# =====================================================================
# 19. EXPORT CSV SUMMARY
# =====================================================================

summary_row = {

    "image": IMAGE_PATH.name,

    "width": ORIGINAL_WIDTH,

    "height": ORIGINAL_HEIGHT,

    "foreground_ratio": foreground_ratio,

    "anomaly_score": anomaly_score,

    "validation_threshold": THRESHOLD,

    "validation_percentile": round(
        validation_percentile,
        2
    ),

    "above_threshold": above_threshold,

    "decision": decision,

    "interpretation": interpretation

}

pd.DataFrame([
    summary_row
]).to_csv(
    REPORT_CSV,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================================
# 20. EXPORT HUMAN-READABLE TEXT REPORT
# =====================================================================

report_lines = [

    "=" * 70,

    "THE MET - NEW ARTIFACT INSPECTION REPORT",

    "=" * 70,

    "",

    f"Input image: {IMAGE_PATH.name}",

    f"Inspection date: {report['inspection_timestamp']}",

    f"Image dimensions: {ORIGINAL_WIDTH} x {ORIGINAL_HEIGHT}",

    "",

    "MODELS",

    "Segmentation: BiRefNet-HR",

    "Feature extraction: DINOv2 ViT-B/14",

    "Anomaly detection: PatchCore-style detector",

    "",

    "SEGMENTATION",

    f"Foreground ratio: {foreground_ratio:.4f}",

    f"Mask quality flags: {segmentation_flags}",

    "",

    "ANOMALY ANALYSIS",

    f"Anomaly score: {anomaly_score:.6f}",

    f"Reference threshold: {THRESHOLD:.6f}",

    f"Validation percentile: {validation_percentile:.2f}",

    f"Above threshold: {above_threshold}",

    f"Result: {decision}",

    "",

    "INTERPRETATION",

    interpretation,

    "",

    "IMPORTANT SCIENTIFIC LIMITATION",

    "This analysis identifies visual deviations from the museum",

    "reference collection. It does not prove authenticity or forgery.",

    "The current system does not independently verify stone composition,",

    "tool marks, inscription chronology, or historical authenticity.",

    "",

    "OUTPUT DIRECTORY",

    str(OUTPUT_DIR),

    "",

    "=" * 70

]

with open(
    REPORT_TEXT,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "\n".join(report_lines)
    )


# =====================================================================
# 21. CLEANUP AND FINAL REPORT
# =====================================================================

del segmentation_model
del dinov2_model
del bank_tensor
del bank_transposed
del memory_bank
del query

gc.collect()

torch.cuda.empty_cache()

print("\n" + "=" * 75)

print("THE MET - NEW ARTIFACT INSPECTION COMPLETED")

print("=" * 75)

print("Input:", IMAGE_PATH.name)

print("Segmentation:", "COMPLETED")

print("Feature extraction:", "COMPLETED")

print("PatchCore comparison:", "COMPLETED")

print("Anomaly score:", round(anomaly_score, 6))

print("Reference threshold:", round(THRESHOLD, 6))

print("Validation percentile:", round(validation_percentile, 2))

print("Decision:", decision)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nFINAL REPORT FILES:")

print(REPORT_JSON)
print(REPORT_CSV)
print(REPORT_TEXT)

print("\nVISUAL RESULTS:")

print(MASK_OUTPUT)
print(CUTOUT_OUTPUT)
print(HEATMAP_OUTPUT)
print(OVERLAY_OUTPUT)
print(PANEL_OUTPUT)

print("\nIMPORTANT:")
print("- The reference models were not retrained.")
print("- The reference memory bank was not modified.")
print("- The validation threshold was not modified.")
print("- No museum image was downloaded.")
print("- No authenticity probability was generated.")

print("=" * 75)

# ======================================================================
# PROJECT CELL 18 | ORIGINAL HISTORY INDEX 23
# ======================================================================

# =====================================================================
# THE MET - PHASE 8
# NEW EGYPTIAN ARTIFACT INSPECTION SYSTEM
#
# INPUT:
#   One new artifact photograph
#
# PIPELINE:
#   BiRefNet-HR -> Foreground Mask
#   DINOv2 ViT-B/14 -> Global + Spatial Features
#   PatchCore -> Reference Memory Comparison
#   Anomaly Maps -> Visual Report
#
# Uses the existing trained/reference components.
# No retraining.
# No reference image downloads.
# =====================================================================

import os
import re
import gc
import json
import time
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image, ImageOps

import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt

from transformers import AutoModelForImageSegmentation


# =====================================================================
# 1. CONFIGURATION
# =====================================================================

ROOT = Path(
    "/kaggle/working/MET_EGYPTIAN_CENSUS_BULK"
)

# CHANGE THIS TO YOUR NEW ARTIFACT IMAGE.
IMAGE_PATH = Path(
    "/kaggle/input/datasets/islamali23/asssasa/.jpeg"
)

# Existing models and reference data.
FEATURE_DIR = ROOT / "120_DINOV2_FEATURE_EXTRACTION"

PATCHCORE_DIR = ROOT / "140_PATCHCORE_ANOMALY_DETECTION"

OUTPUT_ROOT = ROOT / "160_NEW_ARTIFACT_INSPECTION"

MEMORY_BANK_PATH = (
    PATCHCORE_DIR / "141_PATCHCORE_MEMORY_BANK_FP16.npy"
)

PATCHCORE_SUMMARY_PATH = (
    PATCHCORE_DIR / "146_PATCHCORE_SUMMARY.json"
)

VALIDATION_SCORES_PATH = (
    PATCHCORE_DIR / "143_PATCHCORE_ANOMALY_SCORES.csv"
)

SPATIAL_REFERENCE_MAPS = (
    PATCHCORE_DIR / "144_PATCHCORE_ANOMALY_MAPS_16X16_FP16.npy"
)

DINO_GLOBAL_PATH = (
    FEATURE_DIR / "120_DINOV2_GLOBAL_FEATURES_FP16.npy"
)

# Model settings
BIREFNET_NAME = "ZhengPeng7/BiRefNet_HR"

DINOV2_NAME = "dinov2_vitb14"

SEGMENTATION_SIZE = 1024

DINOV2_SIZE = 518

PATCH_SIZE = 14

GRID_SIZE = 16

FEATURE_DIM = 768

FOREGROUND_THRESHOLD = 16

CROP_PADDING_RATIO = 0.08

NEUTRAL_BACKGROUND = (128, 128, 128)

TOP_PATCH_PERCENTAGE = 0.05

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

warnings.filterwarnings("ignore")


# =====================================================================
# 2. INITIAL VALIDATION
# =====================================================================

print("=" * 75)
print("THE MET - NEW ARTIFACT INSPECTION")
print("=" * 75)

if not IMAGE_PATH.is_file():

    raise FileNotFoundError(
        f"New artifact image not found: {IMAGE_PATH}\n"
        "Upload your image to Kaggle and update IMAGE_PATH."
    )

required_files = [
    MEMORY_BANK_PATH,
    PATCHCORE_SUMMARY_PATH,
    VALIDATION_SCORES_PATH,
    SPATIAL_REFERENCE_MAPS,
    DINO_GLOBAL_PATH
]

for path in required_files:

    if not path.exists():

        raise FileNotFoundError(path)

if DEVICE.type != "cuda":

    raise RuntimeError(
        "GPU is not available. Activate GPU in Kaggle."
    )

print("Input image:", IMAGE_PATH.name)

print("GPU:", torch.cuda.get_device_name(0))

print("GPU memory:", round(
    torch.cuda.get_device_properties(0).total_memory
    / (1024 ** 3), 2
), "GB")


# =====================================================================
# 3. CREATE UNIQUE OUTPUT DIRECTORY
# =====================================================================

image_slug = re.sub(
    r"[^a-zA-Z0-9_-]+",
    "_",
    IMAGE_PATH.stem
)[:60]

timestamp = time.strftime(
    "%Y%m%d_%H%M%S"
)

OUTPUT_DIR = (
    OUTPUT_ROOT / f"{image_slug}_{timestamp}"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)

MASK_OUTPUT = OUTPUT_DIR / "01_ARTIFACT_MASK.png"

CUTOUT_OUTPUT = OUTPUT_DIR / "02_FOREGROUND_CUTOUT.png"

HEATMAP_OUTPUT = OUTPUT_DIR / "03_ANOMALY_HEATMAP.png"

OVERLAY_OUTPUT = OUTPUT_DIR / "04_ANOMALY_OVERLAY.png"

GLOBAL_FEATURE_OUTPUT = (
    OUTPUT_DIR / "05_GLOBAL_FEATURES_FP16.npy"
)

SPATIAL_FEATURE_OUTPUT = (
    OUTPUT_DIR / "06_SPATIAL_FEATURES_FP16.npy"
)

ANOMALY_MAP_OUTPUT = (
    OUTPUT_DIR / "07_ANOMALY_MAP_16X16_FP16.npy"
)

REPORT_JSON = (
    OUTPUT_DIR / "08_ARTIFACT_INSPECTION_REPORT.json"
)

REPORT_CSV = (
    OUTPUT_DIR / "09_ARTIFACT_INSPECTION_REPORT.csv"
)

REPORT_TEXT = (
    OUTPUT_DIR / "10_ARTIFACT_INSPECTION_REPORT.txt"
)


# =====================================================================
# 4. LOAD ORIGINAL ARTIFACT IMAGE
# =====================================================================

print("\nPHASE 1 - LOADING NEW ARTIFACT")

with Image.open(IMAGE_PATH) as source:

    original_image = ImageOps.exif_transpose(
        source
    ).convert("RGB").copy()

ORIGINAL_WIDTH, ORIGINAL_HEIGHT = original_image.size

if ORIGINAL_WIDTH < 32 or ORIGINAL_HEIGHT < 32:

    raise ValueError(
        "Input image resolution is too small."
    )

print("Image width:", ORIGINAL_WIDTH)

print("Image height:", ORIGINAL_HEIGHT)

print(
    "Original image megapixels:",
    round(
        ORIGINAL_WIDTH * ORIGINAL_HEIGHT / 1e6,
        2
    )
)

print("Image format:", IMAGE_PATH.suffix.lower())


# =====================================================================
# 5. LOAD PATCHCORE REFERENCE CONFIGURATION
# =====================================================================

print("\nPHASE 2 - LOADING REFERENCE CONFIGURATION")

with open(
    PATCHCORE_SUMMARY_PATH,
    "r",
    encoding="utf-8"
) as f:

    reference_summary = json.load(f)

THRESHOLD = float(
    reference_summary[
        "anomaly_detection"
    ][
        "validation_threshold"
    ]
)

REFERENCE_PATCH_COUNT = int(
    reference_summary[
        "memory_bank"
    ][
        "total_reference_patches"
    ]
)

print("Reference model: DINOv2 ViT-B/14")

print("PatchCore memory patches:", REFERENCE_PATCH_COUNT)

print("Validation-derived threshold:", THRESHOLD)


# =====================================================================
# 6. LOAD BIRE FNET-HR
# =====================================================================

print("\nPHASE 3 - LOADING BIRE FNET-HR")

segmentation_model = (
    AutoModelForImageSegmentation.from_pretrained(
        BIREFNET_NAME,
        trust_remote_code=True
    )
)

segmentation_model = (
    segmentation_model.to(DEVICE).eval().half()
)

print("BiRefNet-HR loaded successfully.")


# =====================================================================
# 7. PREPROCESS INPUT FOR SEGMENTATION
# =====================================================================

print("\nPHASE 4 - FOREGROUND SEGMENTATION")

IMAGE_MEAN = torch.tensor(
    [0.485, 0.456, 0.406],
    device=DEVICE,
    dtype=torch.float16
).view(1, 3, 1, 1)

IMAGE_STD = torch.tensor(
    [0.229, 0.224, 0.225],
    device=DEVICE,
    dtype=torch.float16
).view(1, 3, 1, 1)

# Match the square Resize(1024,1024) preprocessing
# used by the reference segmentation setup.

segmentation_input_image = original_image.resize(
    (SEGMENTATION_SIZE, SEGMENTATION_SIZE),
    Image.Resampling.BILINEAR
)

seg_array = (
    np.asarray(
        segmentation_input_image,
        dtype=np.float32
    ) / 255.0
)

seg_tensor = torch.from_numpy(
    np.ascontiguousarray(
        seg_array.transpose(2, 0, 1)
    )
).unsqueeze(0).to(
    DEVICE,
    dtype=torch.float16
)

seg_tensor = (
    seg_tensor - IMAGE_MEAN
) / IMAGE_STD


# =====================================================================
# 8. RUN BIRE FNET SEGMENTATION
# =====================================================================

def get_segmentation_output(output):

    if isinstance(output, dict):

        preferred = [
            "logits",
            "pred",
            "prediction",
            "out"
        ]

        selected = None

        for key in preferred:

            if key in output:

                selected = output[key]
                break

        if selected is None:

            candidates = [
                value
                for value in output.values()
                if torch.is_tensor(value)
            ]

            if not candidates:
                raise RuntimeError(
                    "No segmentation tensor found."
                )

            selected = candidates[-1]

        output = selected

    if isinstance(output, (tuple, list)):
        output = output[-1]

    if not torch.is_tensor(output):
        raise RuntimeError(
            "Invalid BiRefNet output."
        )

    if output.ndim == 3:
        output = output.unsqueeze(1)

    if output.ndim != 4:
        raise RuntimeError(
            f"Unexpected segmentation shape: {output.shape}"
        )

    if output.shape[1] != 1:
        raise RuntimeError(
            f"Expected one foreground channel: {output.shape}"
        )

    return output


started_at = time.time()

with torch.inference_mode():

    raw_segmentation = segmentation_model(
        seg_tensor
    )

    segmentation_logits = get_segmentation_output(
        raw_segmentation
    )

    probability = torch.sigmoid(
        segmentation_logits.float()
    )

    # Upscale soft probabilities to original resolution.
    probability = F.interpolate(
        probability,
        size=(ORIGINAL_HEIGHT, ORIGINAL_WIDTH),
        mode="bilinear",
        align_corners=False
    )[0, 0]

    mask_array = (
        probability.cpu().numpy().clip(0, 1) * 255
    ).astype(np.uint8)

del segmentation_input_image
del seg_array
del seg_tensor
del raw_segmentation
del segmentation_logits
del probability

torch.cuda.empty_cache()

# Save the soft mask.
mask_image = Image.fromarray(
    mask_array,
    mode="L"
)

mask_image.save(
    MASK_OUTPUT,
    format="PNG"
)

foreground_binary = (
    mask_array >= FOREGROUND_THRESHOLD
)

foreground_ratio = float(
    foreground_binary.mean()
)

print("Segmentation completed.")

print("Foreground coverage:", round(
    foreground_ratio * 100, 2
), "%")

segmentation_flags = []

if foreground_ratio < 0.002:

    segmentation_flags.append("MASK_ALMOST_EMPTY")

elif foreground_ratio > 0.995:

    segmentation_flags.append("MASK_ALMOST_FULL")

print("Mask:", MASK_OUTPUT)


# =====================================================================
# 9. FOREGROUND CROPPING
# =====================================================================

print("\nPHASE 5 - APPLYING FOREGROUND MASK")

ys, xs = np.where(
    foreground_binary
)

if len(xs) == 0:

    raise RuntimeError(
        "BiRefNet did not identify a foreground object."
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

left = max(0, x_min - padding)

top = max(0, y_min - padding)

right = min(
    ORIGINAL_WIDTH,
    x_max + padding
)

bottom = min(
    ORIGINAL_HEIGHT,
    y_max + padding
)

crop_box = (
    left,
    top,
    right,
    bottom
)

object_crop = original_image.crop(
    crop_box
)

mask_crop = mask_image.crop(
    crop_box
)

gray_background = Image.new(
    "RGB",
    object_crop.size,
    NEUTRAL_BACKGROUND
)

foreground_image = Image.composite(
    object_crop,
    gray_background,
    mask_crop
)

# Keep full output crop for DINOv2 input visualization.
resized_object = ImageOps.contain(
    foreground_image,
    (DINOV2_SIZE, DINOV2_SIZE),
    method=Image.Resampling.LANCZOS
)

canvas = Image.new(
    "RGB",
    (DINOV2_SIZE, DINOV2_SIZE),
    NEUTRAL_BACKGROUND
)

paste_x = (
    DINOV2_SIZE - resized_object.width
) // 2

paste_y = (
    DINOV2_SIZE - resized_object.height
) // 2

canvas.paste(
    resized_object,
    (paste_x, paste_y)
)

foreground_image.save(
    CUTOUT_OUTPUT,
    format="PNG"
)

print("Foreground crop:", crop_box)

print("Foreground cutout:", CUTOUT_OUTPUT)


# =====================================================================
# 10. NORMALIZE DINOV2 INPUT
# =====================================================================

print("\nPHASE 6 - PREPARING DINOV2 INPUT")

DINOV2_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

DINOV2_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

input_array = (
    np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0
)

input_array = (
    input_array - DINOV2_MEAN
) / DINOV2_STD

dinov2_tensor = torch.from_numpy(
    np.ascontiguousarray(
        input_array.transpose(2, 0, 1)
    )
).unsqueeze(0).to(DEVICE)

print("DINOv2 input:", tuple(dinov2_tensor.shape))


# =====================================================================
# 11. LOAD DINOV2
# =====================================================================

print("\nPHASE 7 - LOADING DINOV2")

dinov2_model = torch.hub.load(
    "facebookresearch/dinov2",
    "dinov2_vitb14"
)

dinov2_model = dinov2_model.to(
    DEVICE
).eval()

print("DINOv2 loaded successfully.")

print("Feature dimension:", dinov2_model.num_features)


# =====================================================================
# 12. EXTRACT GLOBAL AND SPATIAL FEATURES
# =====================================================================

print("\nPHASE 8 - EXTRACTING DINOv2 FEATURES")

with torch.inference_mode():

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):

        dino_output = dinov2_model.forward_features(
            dinov2_tensor
        )

    cls_feature = F.normalize(
        dino_output["x_norm_clstoken"].float(),
        p=2,
        dim=1
    )

    patch_tokens = "<REDACTED>"
        dino_output["x_norm_patchtokens"].float(),
        p=2,
        dim=-1
    )

    token_count = patch_tokens.shape[1]

    grid_side = int(
        round(token_count ** 0.5)
    )

    if grid_side * grid_side != token_count:

        raise RuntimeError(
            "Invalid DINOv2 patch token grid."
        )

    patch_map = patch_tokens.transpose(
        1, 2
    ).reshape(
        1,
        FEATURE_DIM,
        grid_side,
        grid_side
    )

    # Match training-time spatial reduction.
    spatial_feature = F.adaptive_avg_pool2d(
        patch_map,
        output_size=(GRID_SIZE, GRID_SIZE)
    )

    spatial_feature = F.normalize(
        spatial_feature,
        p=2,
        dim=1
    )

    spatial_feature = spatial_feature.permute(
        0, 2, 3, 1
    ).contiguous()

global_numpy = (
    cls_feature[0]
    .cpu()
    .numpy()
    .astype(np.float16)
)

spatial_numpy = (
    spatial_feature[0]
    .cpu()
    .numpy()
    .astype(np.float16)
)

if global_numpy.shape != (FEATURE_DIM,):

    raise RuntimeError(
        "Global feature dimension mismatch."
    )

if spatial_numpy.shape != (
    GRID_SIZE,
    GRID_SIZE,
    FEATURE_DIM
):

    raise RuntimeError(
        "Spatial feature dimension mismatch."
    )

np.save(
    GLOBAL_FEATURE_OUTPUT,
    global_numpy
)

np.save(
    SPATIAL_FEATURE_OUTPUT,
    spatial_numpy
)

print("Global feature shape:", global_numpy.shape)

print("Spatial feature shape:", spatial_numpy.shape)

print("Feature extraction completed.")


# =====================================================================
# 13. LOAD PATCHCORE MEMORY BANK
# =====================================================================

print("\nPHASE 9 - LOADING PATCHCORE MEMORY")

memory_bank = np.load(
    MEMORY_BANK_PATH
)

if memory_bank.ndim != 2:

    raise RuntimeError(
        "Invalid reference memory bank."
    )

if memory_bank.shape[1] != FEATURE_DIM:

    raise RuntimeError(
        "Reference memory feature dimensions do not match."
    )

if len(memory_bank) != REFERENCE_PATCH_COUNT:

    raise RuntimeError(
        "Reference memory patch count mismatch."
    )

memory_bank = memory_bank.astype(
    np.float32
)

bank_tensor = torch.from_numpy(
    memory_bank
).to(DEVICE)

bank_tensor = F.normalize(
    bank_tensor,
    p=2,
    dim=1
)

bank_transposed = bank_tensor.T.contiguous()

print("Reference patch vectors:", len(memory_bank))

print("Memory bank shape:", memory_bank.shape)


# =====================================================================
# 14. PATCHCORE-STYLE ANOMALY SCORE
# =====================================================================

print("\nPHASE 10 - REFERENCE COMPARISON")

query = torch.from_numpy(
    spatial_numpy.astype(np.float32).reshape(
        GRID_SIZE * GRID_SIZE,
        FEATURE_DIM
    )
).to(DEVICE)

query = F.normalize(
    query,
    p=2,
    dim=1
)

with torch.inference_mode():

    similarities = torch.mm(
        query,
        bank_transposed
    )

    nearest_similarity = similarities.max(
        dim=1
    ).values

    patch_distances = (
        1.0 - nearest_similarity
    ).clamp(
        min=0.0,
        max=2.0
    )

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
        k=top_k
    ).values

    anomaly_score = float(
        top_distances.mean().item()
    )

    anomaly_map = patch_distances.reshape(
        GRID_SIZE,
        GRID_SIZE
    ).cpu().numpy().astype(np.float32)

np.save(
    ANOMALY_MAP_OUTPUT,
    anomaly_map.astype(np.float16)
)

print("PatchCore anomaly score:", anomaly_score)

print("Validation threshold:", THRESHOLD)

print("Number of analyzed patches:", GRID_SIZE * GRID_SIZE)

print("Top anomalous patches:", top_k)


# =====================================================================
# 15. COMPARE SCORE WITH VALIDATION DISTRIBUTION
# =====================================================================

print("\nPHASE 11 - VALIDATION COMPARISON")

validation_df = pd.read_csv(
    VALIDATION_SCORES_PATH
)

validation_values = validation_df.loc[
    validation_df["split"].astype(str).str.lower()
    == "validation",
    "anomaly_score"
].to_numpy(dtype=np.float64)

if len(validation_values) == 0:

    raise RuntimeError(
        "Validation scores not found."
    )

validation_percentile = float(
    np.mean(
        validation_values <= anomaly_score
    ) * 100
)

above_threshold = (
    anomaly_score > THRESHOLD
)

if segmentation_flags:

    decision = "REVIEW_SEGMENTATION_QUALITY"

    interpretation = (
        "Segmentation quality needs review before interpreting "
        "the anomaly result."
    )

elif above_threshold:

    decision = "VISUAL_ANOMALY_REVIEW_REQUIRED"

    interpretation = (
        "The artifact shows a visual deviation above the "
        "validation-derived reference threshold."
    )

else:

    decision = "WITHIN_REFERENCE_ANOMALY_RANGE"

    interpretation = (
        "The artifact score is below the current reference "
        "threshold. This does not prove authenticity."
    )

print("New artifact anomaly score:", anomaly_score)

print("Validation percentile:", round(
    validation_percentile, 2
), "%")

print("Reference threshold:", THRESHOLD)

print("Above threshold:", above_threshold)

print("Decision:", decision)


# =====================================================================
# 16. GENERATE HEATMAP PROJECTION
# =====================================================================

print("\nPHASE 12 - PROJECTING ANOMALY MAP ONTO ORIGINAL IMAGE")

reference_maps = np.load(
    SPATIAL_REFERENCE_MAPS,
    mmap_mode="r"
)

reference_map_values = np.asarray(
    reference_maps[:],
    dtype=np.float32
)

heatmap_min = float(
    np.quantile(
        reference_map_values,
        0.02
    )
)

heatmap_max = float(
    np.quantile(
        reference_map_values,
        0.99
    )
)

del reference_map_values
del reference_maps

if heatmap_max <= heatmap_min:

    heatmap_max = heatmap_min + 1e-6

normalized_map = np.clip(
    (
        anomaly_map - heatmap_min
    ) / (
        heatmap_max - heatmap_min
    ),
    0,
    1
)

small_heatmap = Image.fromarray(
    np.clip(
        normalized_map * 255,
        0,
        255
    ).astype(np.uint8),
    mode="L"
)

# Reproduce the exact 518-pixel contain geometry.
resized_width = resized_object.width
resized_height = resized_object.height

# Resize anomaly map to full DINOv2 canvas.
heat_canvas = small_heatmap.resize(
    (DINOV2_SIZE, DINOV2_SIZE),
    Image.Resampling.BILINEAR
)

# Remove letterbox padding.
heat_crop = heat_canvas.crop(
    (
        paste_x,
        paste_y,
        paste_x + resized_width,
        paste_y + resized_height
    )
)

# Project to original crop dimensions.
crop_width = right - left
crop_height = bottom - top

heat_crop = heat_crop.resize(
    (crop_width, crop_height),
    Image.Resampling.BILINEAR
)

# Place anomaly map back into original image coordinates.
projected_map = np.zeros(
    (ORIGINAL_HEIGHT, ORIGINAL_WIDTH),
    dtype=np.float32
)

projected_map[
    top:bottom,
    left:right
] = (
    np.asarray(
        heat_crop,
        dtype=np.float32
    ) / 255.0
)

# Foreground-restricted heatmap.
foreground = (
    mask_array.astype(np.float32) / 255.0
)

colored_heat = plt.get_cmap("inferno")(
    np.clip(
        projected_map,
        0,
        1
    )
)[:, :, :3]

# Blend heatmap only over foreground.
alpha = (
    foreground[:, :, None] * 0.62
)

original_array = np.asarray(
    original_image,
    dtype=np.float32
)

overlay_array = (
    original_array * (1 - alpha)
    + colored_heat * 255 * alpha
)

overlay_array = np.clip(
    overlay_array,
    0,
    255
).astype(np.uint8)

overlay_image = Image.fromarray(
    overlay_array
)

overlay_image.save(
    OVERLAY_OUTPUT
)

# Save separate heatmap with gray background.
gray_array = np.full(
    (ORIGINAL_HEIGHT, ORIGINAL_WIDTH, 3),
    128,
    dtype=np.uint8
)

heatmap_array = (
    colored_heat * 255
).clip(
    0, 255
).astype(np.uint8)

heatmap_output_array = np.where(
    foreground[:, :, None] > 0.03,
    heatmap_array,
    gray_array
)

Image.fromarray(
    heatmap_output_array
).save(
    HEATMAP_OUTPUT
)

print("Heatmap saved:", HEATMAP_OUTPUT)

print("Overlay saved:", OVERLAY_OUTPUT)


# =====================================================================
# 17. GENERATE VISUAL INSPECTION PANEL
# =====================================================================

print("\nPHASE 13 - GENERATING INSPECTION PANEL")

fig, axes = plt.subplots(
    2,
    2,
    figsize=(16, 13)
)

axes[0, 0].imshow(
    original_image
)

axes[0, 0].set_title(
    "ORIGINAL ARTIFACT",
    fontsize=13
)

axes[0, 1].imshow(
    mask_array,
    cmap="gray",
    vmin=0,
    vmax=255
)

axes[0, 1].set_title(
    "BIRE FNET-HR FOREGROUND MASK",
    fontsize=13
)

heat_display = axes[1, 0].imshow(
    projected_map,
    cmap="inferno",
    vmin=0,
    vmax=1
)

axes[1, 0].set_title(
    "PATCHCORE ANOMALY DISTRIBUTION",
    fontsize=13
)

fig.colorbar(
    heat_display,
    ax=axes[1, 0],
    fraction=0.046,
    pad=0.04
)

axes[1, 1].imshow(
    overlay_image
)

axes[1, 1].set_title(
    "ANOMALY OVERLAY ON ARTIFACT",
    fontsize=13
)

for ax in axes.ravel():
    ax.axis("off")

fig.suptitle(
    "THE MET - NEW ARTIFACT VISUAL INSPECTION\n"
    f"Anomaly Score: {anomaly_score:.5f} | "
    f"Reference Threshold: {THRESHOLD:.5f}",
    fontsize=16
)

plt.tight_layout()

PANEL_OUTPUT = (
    OUTPUT_DIR / "11_FINAL_INSPECTION_PANEL.png"
)

plt.savefig(
    PANEL_OUTPUT,
    dpi=150,
    bbox_inches="tight"
)

plt.show()

plt.close(fig)


# =====================================================================
# 18. BUILD INSPECTION REPORT
# =====================================================================

print("\nPHASE 14 - BUILDING ARTIFACT REPORT")

report = {

    "project":
        "THE MET EGYPTIAN ART AUTHENTICITY PROJECT",

    "inspection_stage":
        "NEW ARTIFACT VISUAL ANOMALY INSPECTION",

    "input_image":
        str(IMAGE_PATH),

    "inspection_timestamp":
        time.strftime("%Y-%m-%d %H:%M:%S"),

    "reference_model":
        "DINOv2 ViT-B/14",

    "segmentation_model":
        BIREFNET_NAME,

    "anomaly_detector":
        "PatchCore-style cosine nearest-neighbor detector",

    "original_image_dimensions": {

        "width": ORIGINAL_WIDTH,

        "height": ORIGINAL_HEIGHT

    },

    "segmentation": {

        "input_resolution": SEGMENTATION_SIZE,

        "foreground_ratio": foreground_ratio,

        "bounding_box": {

            "left": left,

            "top": top,

            "right": right,

            "bottom": bottom

        },

        "quality_flags": segmentation_flags,

        "mask_path": str(MASK_OUTPUT)

    },

    "feature_extraction": {

        "dinov2_input_resolution": DINOV2_SIZE,

        "global_feature_dimension": FEATURE_DIM,

        "spatial_feature_shape": [

            GRID_SIZE,

            GRID_SIZE,

            FEATURE_DIM

        ],

        "spatial_patch_count": GRID_SIZE * GRID_SIZE,

        "global_feature_path": str(
            GLOBAL_FEATURE_OUTPUT
        ),

        "spatial_feature_path": str(
            SPATIAL_FEATURE_OUTPUT
        )

    },

    "patchcore": {

        "reference_memory_patches":
            len(memory_bank),

        "distance_metric":
            "Cosine nearest-neighbor distance",

        "top_patch_percentage":
            TOP_PATCH_PERCENTAGE,

        "top_patch_count":
            top_k,

        "anomaly_score":
            anomaly_score,

        "validation_threshold":
            THRESHOLD,

        "validation_percentile":
            round(validation_percentile, 2),

        "above_reference_threshold":
            bool(above_threshold),

        "decision":
            decision

    },

    "interpretation":
        interpretation,

    "scientific_limitations": [

        "Anomaly score is not an authenticity probability.",

        "A high score indicates visual deviation from the reference memory.",

        "A low score does not prove that the artifact is genuine.",

        "Material composition and inscription chronology "
        "are not yet independently analyzed.",

        "The system has not been validated against a "
        "documented corpus of forged artifacts."

    ],

    "outputs": {

        "segmentation_mask":
            str(MASK_OUTPUT),

        "foreground_cutout":
            str(CUTOUT_OUTPUT),

        "anomaly_heatmap":
            str(HEATMAP_OUTPUT),

        "anomaly_overlay":
            str(OVERLAY_OUTPUT),

        "inspection_panel":
            str(PANEL_OUTPUT),

        "global_features":
            str(GLOBAL_FEATURE_OUTPUT),

        "spatial_features":
            str(SPATIAL_FEATURE_OUTPUT),

        "anomaly_map":
            str(ANOMALY_MAP_OUTPUT)

    }

}


with open(
    REPORT_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        ensure_ascii=False,
        indent=4
    )


# =====================================================================
# 19. EXPORT CSV SUMMARY
# =====================================================================

summary_row = {

    "image": IMAGE_PATH.name,

    "width": ORIGINAL_WIDTH,

    "height": ORIGINAL_HEIGHT,

    "foreground_ratio": foreground_ratio,

    "anomaly_score": anomaly_score,

    "validation_threshold": THRESHOLD,

    "validation_percentile": round(
        validation_percentile,
        2
    ),

    "above_threshold": above_threshold,

    "decision": decision,

    "interpretation": interpretation

}

pd.DataFrame([
    summary_row
]).to_csv(
    REPORT_CSV,
    index=False,
    encoding="utf-8-sig"
)


# =====================================================================
# 20. EXPORT HUMAN-READABLE TEXT REPORT
# =====================================================================

report_lines = [

    "=" * 70,

    "THE MET - NEW ARTIFACT INSPECTION REPORT",

    "=" * 70,

    "",

    f"Input image: {IMAGE_PATH.name}",

    f"Inspection date: {report['inspection_timestamp']}",

    f"Image dimensions: {ORIGINAL_WIDTH} x {ORIGINAL_HEIGHT}",

    "",

    "MODELS",

    "Segmentation: BiRefNet-HR",

    "Feature extraction: DINOv2 ViT-B/14",

    "Anomaly detection: PatchCore-style detector",

    "",

    "SEGMENTATION",

    f"Foreground ratio: {foreground_ratio:.4f}",

    f"Mask quality flags: {segmentation_flags}",

    "",

    "ANOMALY ANALYSIS",

    f"Anomaly score: {anomaly_score:.6f}",

    f"Reference threshold: {THRESHOLD:.6f}",

    f"Validation percentile: {validation_percentile:.2f}",

    f"Above threshold: {above_threshold}",

    f"Result: {decision}",

    "",

    "INTERPRETATION",

    interpretation,

    "",

    "IMPORTANT SCIENTIFIC LIMITATION",

    "This analysis identifies visual deviations from the museum",

    "reference collection. It does not prove authenticity or forgery.",

    "The current system does not independently verify stone composition,",

    "tool marks, inscription chronology, or historical authenticity.",

    "",

    "OUTPUT DIRECTORY",

    str(OUTPUT_DIR),

    "",

    "=" * 70

]

with open(
    REPORT_TEXT,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "\n".join(report_lines)
    )


# =====================================================================
# 21. CLEANUP AND FINAL REPORT
# =====================================================================

del segmentation_model
del dinov2_model
del bank_tensor
del bank_transposed
del memory_bank
del query

gc.collect()

torch.cuda.empty_cache()

print("\n" + "=" * 75)

print("THE MET - NEW ARTIFACT INSPECTION COMPLETED")

print("=" * 75)

print("Input:", IMAGE_PATH.name)

print("Segmentation:", "COMPLETED")

print("Feature extraction:", "COMPLETED")

print("PatchCore comparison:", "COMPLETED")

print("Anomaly score:", round(anomaly_score, 6))

print("Reference threshold:", round(THRESHOLD, 6))

print("Validation percentile:", round(validation_percentile, 2))

print("Decision:", decision)

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nFINAL REPORT FILES:")

print(REPORT_JSON)
print(REPORT_CSV)
print(REPORT_TEXT)

print("\nVISUAL RESULTS:")

print(MASK_OUTPUT)
print(CUTOUT_OUTPUT)
print(HEATMAP_OUTPUT)
print(OVERLAY_OUTPUT)
print(PANEL_OUTPUT)

print("\nIMPORTANT:")
print("- The reference models were not retrained.")
print("- The reference memory bank was not modified.")
print("- The validation threshold was not modified.")
print("- No museum image was downloaded.")
print("- No authenticity probability was generated.")

print("=" * 75)

# ======================================================================
# PROJECT CELL 19 | ORIGINAL HISTORY INDEX 24
# ======================================================================

# ============================================================
# THE MET - COMPLETE PROJECT BACKUP TO GITHUB
# Run from Kaggle
# ============================================================

import os
import sys
import json
import subprocess
from pathlib import Path

# ================= USER SETTINGS =================

GITHUB_TOKEN = "<REDACTED>"

GITHUB_USERNAME = "islamali664011"

REPO_NAME = "MET-Egyptian-Art-Authenticity"

PROJECT_ROOT = Path(
    "/kaggle/working/MET_EGYPTIAN_CENSUS_BULK"
)

# ============================================================

if "PASTE_YOUR_GITHUB_TOKEN_HERE" in GITHUB_TOKEN:
    raise ValueError("ضع GitHub Token أولاً.")

if not PROJECT_ROOT.exists():
    raise FileNotFoundError("Project directory not found.")

# Install Git LFS
subprocess.run(
    ["apt-get", "update", "-qq"],
    check=True
)

subprocess.run(
    ["apt-get", "install", "-y", "-qq", "git-lfs"],
    check=True
)

# Configure Git
subprocess.run(["git", "lfs", "install"], check=True)

BACKUP_DIR = Path("/kaggle/working/MET_GITHUB_BACKUP")

if BACKUP_DIR.exists():
    import shutil
    shutil.rmtree(BACKUP_DIR)

BACKUP_DIR.mkdir(parents=True)

# ================= COLLECT PROJECT FILES =================

import shutil

ALLOWED_EXTENSIONS = {
    ".py", ".ipynb", ".json", ".csv",
    ".npy", ".npz", ".pt", ".pth",
    ".pkl", ".pickle", ".yaml", ".yml",
    ".txt", ".md", ".png", ".jpg",
    ".jpeg", ".webp", ".parquet"
}

EXCLUDED_PARTS = {
    ".git", "__pycache__", ".cache",
    "node_modules"
}

copied_files = []
skipped_files = []
total_bytes = 0

for source in PROJECT_ROOT.rglob("*"):

    if not source.is_file():
        continue

    if any(part in EXCLUDED_PARTS for part in source.parts):
        continue

    if source.suffix.lower() not in ALLOWED_EXTENSIONS:
        continue

    relative = source.relative_to(PROJECT_ROOT)
    destination = BACKUP_DIR / relative

    destination.parent.mkdir(parents=True, exist_ok=True)

    # Avoid accidental inclusion of credentials
    if any(word in source.name.lower() for word in [
        "secret", "token", "credential", "password"
    ]):
        skipped_files.append(str(relative))
        continue

    shutil.copy2(source, destination)

    copied_files.append(str(relative))
    total_bytes += source.stat().st_size

# Include Kaggle notebook source files
for notebook in Path("/kaggle/working").glob("*.ipynb"):
    shutil.copy2(notebook, BACKUP_DIR / notebook.name)
    copied_files.append(notebook.name)

print("Files collected:", len(copied_files))
print("Total size GB:", round(total_bytes / 1024**3, 3))

# ================= GIT LFS =================

large_extensions = [
    "*.npy", "*.npz", "*.pt", "*.pth",
    "*.pkl", "*.pickle", "*.parquet"
]

with open(BACKUP_DIR / ".gitattributes", "w") as f:
    for ext in large_extensions:
        f.write(f"{ext} filter=lfs diff=lfs merge=lfs -text\n")

# ================= README =================

readme = """
# THE MET - Egyptian Art Authenticity

## Project Architecture

1. MET Collection Dataset
2. BiRefNet-HR Foreground Segmentation
3. DINOv2 ViT-B/14 Feature Extraction
4. Leakage-Safe Dataset Splitting
5. PatchCore Anomaly Detection
6. New Artifact Inspection Pipeline

## Models

- ZhengPeng7/BiRefNet_HR
- Meta DINOv2 ViT-B/14

## Important

Anomaly scores indicate visual deviation from the reference
dataset. They are not probabilities of authenticity.

All project files included in this repository are preserved
as a research backup.
"""

(BACKUP_DIR / "README.md").write_text(readme)

# ================= GITHUB REPOSITORY =================

import requests

headers = {
    "Authorization": f"Bearer {GITHUB_TOKEN}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
}

# Check repository
check = requests.get(
    f"https://api.github.com/repos/{GITHUB_USERNAME}/{REPO_NAME}",
    headers=headers
)

if check.status_code == 404:

    response = requests.post(
        "https://api.github.com/user/repos",
        headers=headers,
        json={
            "name": REPO_NAME,
            "private": True,
            "description": "THE MET Egyptian Art Authenticity Research Project"
        }
    )

    response.raise_for_status()

elif check.status_code != 200:
    raise RuntimeError(check.text)

# ================= GIT PUSH =================

os.chdir(BACKUP_DIR)

def git(*args):
    subprocess.run(
        ["git", *args],
        check=True
    )

git("init")
git("branch", "-M", "main")

git("config", "user.name", GITHUB_USERNAME)
git("config", "user.email", f"{GITHUB_USERNAME}@users.noreply.github.com")

git("lfs", "track", "*.npy")
git("lfs", "track", "*.npz")
git("lfs", "track", "*.pt")
git("lfs", "track", "*.pth")
git("lfs", "track", "*.pkl")

git("add", ".")

git("commit", "-m", "Complete MET Egyptian Art Authenticity project backup")

# Token is supplied through a temporary git authentication header.
# It is not written into the repository URL or Git configuration.

auth = subprocess.run(
    ["git", "config", "--local", "--get", "http.extraheader"],
    capture_output=True
)

import base64

encoded = base64.b64encode(
    f"x-access-token:{GITHUB_TOKEN}".encode()
).decode()

remote = (
    f"https://github.com/{GITHUB_USERNAME}/{REPO_NAME}.git"
)

git("remote", "add", "origin", remote)

env = os.environ.copy()
env["GIT_CONFIG_COUNT"] = "1"
env["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraheader"
env["GIT_CONFIG_VALUE_0"] = f"AUTHORIZATION: basic {encoded}"

subprocess.run(
    ["git", "push", "-u", "origin", "main"],
    env=env,
    check=True
)

# ================= FINAL REPORT =================

print("\n" + "=" * 65)
print("THE MET - GITHUB BACKUP COMPLETED")
print("=" * 65)

print("Repository:")
print(f"https://github.com/{GITHUB_USERNAME}/{REPO_NAME}")

print("Files uploaded:", len(copied_files))
print("Skipped credential-like files:", len(skipped_files))
print("Backup size GB:", round(total_bytes / 1024**3, 3))
print("Git LFS: Enabled")
print("Repository: Private")
print("Original project files: Unmodified")
print("=" * 65)

# ======================================================================
# PROJECT CELL 20 | ORIGINAL HISTORY INDEX 28
# ======================================================================

# رفع المشروع بالكامل إلى GitHub Release دون إنشاء نسخة ثانية
# كل جزء 1.5 GiB، والملفات الأصلية لا تُحذف أو تُعدّل.

import os
import tarfile
import tempfile
import requests
from pathlib import Path
from datetime import datetime

# ========= الإعدادات =========
GITHUB_TOKEN = "<REDACTED>"
GITHUB_USER = "islamali664011"
REPO_NAME = "MET-Egyptian-Art-Authenticity"

ROOT = Path("/kaggle/working/MET_EGYPTIAN_CENSUS_BULK")
CHUNK_SIZE = int(1.5 * 1024**3)
API = "https://api.github.com"

if not ROOT.is_dir():
    raise FileNotFoundError(f"Project folder not found: {ROOT}")

if not GITHUB_TOKEN or GITHUB_TOKEN == "PASTE_TOKEN_HERE":
    raise ValueError("ضع GitHub Token داخل GITHUB_TOKEN أولاً.")

headers = {
    "Authorization": f"Bearer {GITHUB_TOKEN}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
}

# ========= فحص حجم المشروع =========
total_bytes = 0
file_count = 0
for current, dirs, files in os.walk(ROOT):
    dirs[:] = [d for d in dirs if d not in {".git", "MET_GITHUB_BACKUP"}]
    for name in files:
        p = Path(current) / name
        if p.is_file() and not p.is_symlink():
            total_bytes += p.stat().st_size
            file_count += 1

print(f"Project: {ROOT}")
print(f"Files: {file_count:,}")
print(f"Total size: {total_bytes / 1024**3:.2f} GB")

free = __import__("shutil").disk_usage("/kaggle/working").free
if free < CHUNK_SIZE + 500 * 1024**2:
    raise RuntimeError("المساحة الحرة أقل من المطلوب لإنشاء جزء الرفع المؤقت.")

# ========= إنشاء المستودع إن لم يكن موجودًا =========
repo_api = f"{API}/repos/{GITHUB_USER}/{REPO_NAME}"
check = requests.get(repo_api, headers=headers, timeout=30)

if check.status_code == 404:
    created = requests.post(
        f"{API}/user/repos",
        headers=headers,
        json={
            "name": REPO_NAME,
            "private": True,
            "auto_init": True,
            "description": "Complete MET Egyptian artifact authenticity project"
        },
        timeout=60
    )
    if created.status_code not in (201, 200):
        raise RuntimeError(f"Repository creation failed: {created.status_code} {created.text[:500]}")
    print("GitHub repository created.")
elif check.status_code == 200:
    print("GitHub repository already exists.")
else:
    raise RuntimeError(f"GitHub check failed: {check.status_code} {check.text[:500]}")

# ========= إنشاء Release =========
tag = "complete-backup-" + datetime.now().strftime("%Y%m%d-%H%M%S")

release_response = requests.post(
    f"{repo_api}/releases",
    headers=headers,
    json={
        "tag_name": tag,
        "name": "Complete Project Backup",
        "body": (
            "Complete project archive, split into sequential 1.5 GiB parts. "
            "Download all parts and concatenate them in order to reconstruct "
            "the TAR archive."
        ),
        "draft": False,
        "prerelease": False
    },
    timeout=60
)

if release_response.status_code != 201:
    raise RuntimeError(
        f"Release creation failed: {release_response.status_code} "
        f"{release_response.text[:700]}"
    )

release = release_response.json()
upload_url = release["upload_url"].split("{")[0]
print("Release created:", release["html_url"])

# ========= رفع الأجزاء بالتتابع =========
class ChunkUploader:
    def __init__(self):
        self.index = 1
        self.size = 0
        self.path = None
        self.file = None
        self.open_chunk()

    def open_chunk(self):
        tmp = tempfile.NamedTemporaryFile(
            mode="wb",
            prefix="github_part_",
            suffix=".tar.part",
            dir="/kaggle/working",
            delete=False
        )
        self.path = tmp.name
        self.file = tmp
        self.size = 0

    def upload_chunk(self):
        if self.size == 0:
            self.file.close()
            os.remove(self.path)
            return

        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()

        asset_name = f"project-part-{self.index:03d}.tar"

        print(
            f"Uploading {asset_name} "
            f"({self.size / 1024**3:.2f} GB)..."
        )

        with open(self.path, "rb") as data:
            response = requests.post(
                upload_url,
                params={"name": asset_name},
                headers={
                    **headers,
                    "Content-Type": "application/octet-stream"
                },
                data=data,
                timeout=(60, 3600)
            )

        if response.status_code != 201:
            raise RuntimeError(
                f"Upload failed for {asset_name}: "
                f"{response.status_code} {response.text[:700]}\n"
                f"Temporary part retained at: {self.path}"
            )

        os.remove(self.path)
        print("Uploaded:", asset_name)

        self.index += 1
        self.open_chunk()

    def write(self, data):
        view = memoryview(data)
        written = len(view)

        while view:
            available = CHUNK_SIZE - self.size
            piece = view[:available]
            self.file.write(piece)
            self.size += len(piece)
            view = view[len(piece):]

            if self.size == CHUNK_SIZE:
                self.upload_chunk()

        return written

    def flush(self):
        if self.file and not self.file.closed:
            self.file.flush()

    def finish(self):
        self.upload_chunk()


# ========= إنشاء TAR متدفق ورفعه دون نسخة كاملة =========
uploader = ChunkUploader()

try:
    with tarfile.open(fileobj=uploader, mode="w|") as archive:
        for current, dirs, files in os.walk(ROOT):
            dirs[:] = [
                d for d in dirs
                if d not in {".git", "MET_GITHUB_BACKUP"}
            ]

            for name in dirs + files:
                path = Path(current) / name
                if path.is_symlink():
                    continue

                relative = path.relative_to(ROOT)
                archive.add(
                    str(path),
                    arcname=str(Path(ROOT.name) / relative),
                    recursive=False
                )

    uploader.finish()

except Exception:
    if uploader.file and not uploader.file.closed:
        uploader.file.close()
    raise

print("\n========== UPLOAD COMPLETE ==========")
print("Repository:", f"https://github.com/{GITHUB_USER}/{REPO_NAME}")
print("Release:", release["html_url"])
print("Original project folder was not modified.")