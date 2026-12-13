# =====================================================================
# THE MET - MODULAR PROJECT SOURCE
# File: pipeline/01_segmentation/experiments/pilot_20_images.py
# Recovered from accepted Kaggle execution cell 2.
# Purpose: Pilot segmentation workflow for visual assessment on 20 images.
# Original execution logic preserved; paths/settings may be Kaggle-specific.
# =====================================================================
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
