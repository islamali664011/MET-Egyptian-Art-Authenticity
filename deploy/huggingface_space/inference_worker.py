# =====================================================================
# THE MET - MODULAR PROJECT SOURCE
# File: pipeline/06_inference/inspect_new_artifact.py
# Recovered from accepted Kaggle execution cell 17.
# Purpose: Single new-artifact inference, heatmap, and report generation.
# Original execution logic preserved; paths/settings may be Kaggle-specific.
# =====================================================================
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

# Set MET_INPUT_IMAGE in the environment or replace the fallback path.
IMAGE_PATH = Path(
    os.environ.get(
        "MET_INPUT_IMAGE",
        "/kaggle/input/new-artifact/new_artifact.jpg"
    )
)

# Existing project-specific inference assets.
# For Hugging Face deployment, MET_PATCHCORE_DIR can point to the
# downloaded asset folder instead of the original Kaggle directory.
PATCHCORE_DIR = Path(
    os.environ.get(
        "MET_PATCHCORE_DIR",
        str(ROOT / "140_PATCHCORE_ANOMALY_DETECTION")
    )
)

OUTPUT_ROOT = Path(
    os.environ.get(
        "MET_OUTPUT_DIR",
        str(ROOT / "160_NEW_ARTIFACT_INSPECTION")
    )
)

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

# Model settings
BIREFNET_NAME = os.environ.get("MET_BIREFNET_MODEL_DIR", "ZhengPeng7/BiRefNet_HR")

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
    SPATIAL_REFERENCE_MAPS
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

    patch_tokens = F.normalize(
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
