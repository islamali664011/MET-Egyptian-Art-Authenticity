from __future__ import annotations

import gc
import hashlib
import json
import os
import runpy
import shutil
import uuid
import zipfile
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import requests
import spaces
import torch
from PIL import Image
from huggingface_hub import snapshot_download

APP_DIR = Path(__file__).resolve().parent
WORKER = APP_DIR / "inference_worker.py"

RELEASE_MANIFEST_URL = (
    "https://github.com/islamali664011/"
    "MET-Egyptian-Art-Authenticity/releases/download/"
    "patchcore-inference-assets-20261213-193229/"
    "INFERENCE_ASSET_MANIFEST.json"
)

ASSET_DIR = Path(os.environ.get("MET_ASSET_DIR", "/tmp/met_patchcore_reference"))
UPLOAD_DIR = Path("/tmp/met_uploaded_inputs")
OUTPUT_BASE = Path("/tmp/met_inspection_outputs")
MODEL_CACHE = Path("/tmp/met_source_model_cache")

REQUIRED = {
    "141_PATCHCORE_MEMORY_BANK_FP16.npy",
    "146_PATCHCORE_SUMMARY.json",
    "143_PATCHCORE_ANOMALY_SCORES.csv",
    "144_PATCHCORE_ANOMALY_MAPS_16X16_FP16.npy",
}

for folder in (ASSET_DIR, UPLOAD_DIR, OUTPUT_BASE, MODEL_CACHE):
    folder.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    temp = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 300)) as response:
        response.raise_for_status()
        with open(temp, "wb") as output:
            for block in response.iter_content(4 * 1024 * 1024):
                if block:
                    output.write(block)
    if temp.stat().st_size == 0:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"Empty download: {destination.name}")
    os.replace(temp, destination)


def prepare_reference_assets() -> dict:
    manifest_path = ASSET_DIR / "INFERENCE_ASSET_MANIFEST.json"
    if not manifest_path.exists():
        download(RELEASE_MANIFEST_URL, manifest_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = {
        item["filename"]: item
        for item in manifest.get("assets", [])
    }
    missing = REQUIRED - set(records)
    if missing:
        raise RuntimeError(
            "Missing manifest entries: " + ", ".join(sorted(missing))
        )

    paths = {}
    for name in sorted(REQUIRED):
        item = records[name]
        path = ASSET_DIR / name
        expected_size = int(item["size_bytes"])
        expected_hash = item["sha256"]

        valid = (
            path.is_file()
            and path.stat().st_size == expected_size
            and sha256_file(path) == expected_hash
        )
        if not valid:
            path.unlink(missing_ok=True)
            download(item["download_url"], path)

        if path.stat().st_size != expected_size:
            raise RuntimeError(f"Size mismatch: {name}")
        if sha256_file(path) != expected_hash:
            path.unlink(missing_ok=True)
            raise RuntimeError(f"SHA256 mismatch: {name}")
        paths[name] = path

    bank = np.load(
        paths["141_PATCHCORE_MEMORY_BANK_FP16.npy"],
        mmap_mode="r",
        allow_pickle=False,
    )
    if bank.shape != (46720, 768) or bank.dtype != np.float16:
        raise RuntimeError(
            f"Unexpected memory bank: {bank.shape}, {bank.dtype}"
        )
    del bank

    maps = np.load(
        paths["144_PATCHCORE_ANOMALY_MAPS_16X16_FP16.npy"],
        mmap_mode="r",
        allow_pickle=False,
    )
    map_shape = list(maps.shape)
    if maps.ndim != 3 or maps.shape[1:] != (16, 16):
        raise RuntimeError(f"Unexpected map shape: {maps.shape}")
    del maps

    summary = json.loads(
        paths["146_PATCHCORE_SUMMARY.json"].read_text(encoding="utf-8")
    )
    threshold = float(summary["anomaly_detection"]["validation_threshold"])

    scores = pd.read_csv(paths["143_PATCHCORE_ANOMALY_SCORES.csv"])
    if not {"split", "anomaly_score"}.issubset(scores.columns):
        raise RuntimeError("Unexpected validation score columns.")

    validation = pd.to_numeric(
        scores.loc[
            scores["split"].astype(str).str.lower() == "validation",
            "anomaly_score",
        ],
        errors="coerce",
    ).dropna()
    if len(validation) == 0:
        raise RuntimeError("No validation scores are present.")

    return {
        "threshold": threshold,
        "validation_count": int(len(validation)),
        "memory_vectors": 46720,
        "map_shape": map_shape,
    }


def prepare_official_model_caches() -> dict:
    """
    Download source model files during CPU startup, before ZeroGPU is requested.
    The worker will load these cached weights only when its decorated function
    has been allocated a ZeroGPU device.
    """
    hf_home = MODEL_CACHE / "huggingface"
    torch_home = MODEL_CACHE / "torch"
    hf_home.mkdir(parents=True, exist_ok=True)
    torch_home.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(hf_home)
    os.environ["TORCH_HOME"] = str(torch_home)

    # Import after HF_HOME is configured so the Hub client uses this cache.
    from huggingface_hub import snapshot_download

    birefnet_path = snapshot_download(
        repo_id="ZhengPeng7/BiRefNet_HR",
        cache_dir=str(hf_home / "hub"),
    )
    os.environ["MET_BIREFNET_MODEL_DIR"] = str(birefnet_path)

    # Resolve/download DINOv2 source code and its official checkpoint on CPU.
    # Drop the CPU model immediately; the worker loads it onto ZeroGPU on demand.
    cpu_model = torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vitb14",
        trust_repo=True,
    )
    del cpu_model
    gc.collect()

    return {
        "birefnet_cache": str(birefnet_path),
        "torch_cache": str(torch_home),
        "dinov2_prefetch": "completed",
    }


ASSET_ERROR = None
MODEL_CACHE_ERROR = None

try:
    ASSET_INFO = prepare_reference_assets()
except Exception as exc:
    ASSET_INFO = None
    ASSET_ERROR = str(exc)

try:
    MODEL_CACHE_INFO = prepare_official_model_caches()
except Exception as exc:
    MODEL_CACHE_INFO = None
    MODEL_CACHE_ERROR = str(exc)


@spaces.GPU(duration=240)
def inspect_artifact(uploaded_path: str):
    """Request ZeroGPU only while the GPU inference worker is executing."""
    if not uploaded_path:
        raise gr.Error("Upload an artifact photograph first.")
    if ASSET_ERROR:
        raise gr.Error("PatchCore assets failed validation: " + ASSET_ERROR)
    if MODEL_CACHE_ERROR:
        raise gr.Error("Official model cache setup failed: " + MODEL_CACHE_ERROR)

    if not torch.cuda.is_available():
        raise gr.Error(
            "ZeroGPU was not allocated. Check that this Space uses "
            "zero-a10g hardware and that your daily quota is available."
        )

    source = Path(uploaded_path)
    if not source.is_file():
        raise gr.Error("Uploaded image is unavailable.")

    run_id = uuid.uuid4().hex
    input_path = UPLOAD_DIR / f"artifact_{run_id}{source.suffix.lower() or '.jpg'}"
    output_root = OUTPUT_BASE / run_id
    output_root.mkdir(parents=True, exist_ok=False)
    shutil.copy2(source, input_path)

    try:
        with Image.open(input_path) as image:
            image.verify()
        with Image.open(input_path) as image:
            if image.width < 32 or image.height < 32:
                raise ValueError("Image dimensions are too small.")
    except Exception as exc:
        raise gr.Error(f"Invalid image: {exc}") from exc

    # Execute the existing Kaggle inference pipeline inside this process so
    # the @spaces.GPU allocation covers all CUDA operations.
    old_environment = {
        "MET_INPUT_IMAGE": os.environ.get("MET_INPUT_IMAGE"),
        "MET_PATCHCORE_DIR": os.environ.get("MET_PATCHCORE_DIR"),
        "MET_OUTPUT_DIR": os.environ.get("MET_OUTPUT_DIR"),
        "HF_HOME": os.environ.get("HF_HOME"),
        "TORCH_HOME": os.environ.get("TORCH_HOME"),
    }

    os.environ["MET_INPUT_IMAGE"] = str(input_path)
    os.environ["MET_PATCHCORE_DIR"] = str(ASSET_DIR)
    os.environ["MET_OUTPUT_DIR"] = str(output_root)

    worker_namespace = None
    try:
        worker_namespace = runpy.run_path(
            str(WORKER),
            run_name="__main__",
        )
    except Exception as exc:
        raise gr.Error(
            "Inference worker failed. Check the Space Logs.\n"
            + str(exc)
        ) from exc
    finally:
        worker_namespace = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for key, value in old_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    folders = [path for path in output_root.iterdir() if path.is_dir()]
    if not folders:
        raise gr.Error("Inference completed without creating a report.")
    result_dir = max(folders, key=lambda path: path.stat().st_mtime)

    outputs = {
        "mask": result_dir / "01_ARTIFACT_MASK.png",
        "cutout": result_dir / "02_FOREGROUND_CUTOUT.png",
        "heatmap": result_dir / "03_ANOMALY_HEATMAP.png",
        "overlay": result_dir / "04_ANOMALY_OVERLAY.png",
        "panel": result_dir / "11_FINAL_INSPECTION_PANEL.png",
        "json": result_dir / "08_ARTIFACT_INSPECTION_REPORT.json",
        "csv": result_dir / "09_ARTIFACT_INSPECTION_REPORT.csv",
        "txt": result_dir / "10_ARTIFACT_INSPECTION_REPORT.txt",
    }

    missing = [name for name, path in outputs.items() if not path.is_file()]
    if missing:
        raise gr.Error("Missing output files: " + ", ".join(missing))

    report = json.loads(outputs["json"].read_text(encoding="utf-8"))
    patchcore = report["patchcore"]
    score = float(patchcore["anomaly_score"])
    threshold = float(patchcore["validation_threshold"])
    percentile = float(patchcore["validation_percentile"])
    decision = str(patchcore["decision"])

    summary = (
        f"Anomaly score: {score:.6f}\n"
        f"Reference threshold: {threshold:.6f}\n"
        f"Validation percentile: {percentile:.2f}%\n"
        f"Decision: {decision}\n\n"
        "This is a visual deviation result, not an authenticity probability. "
        "A low score does not prove authenticity; a high score does not prove forgery."
    )

    bundle = output_root / f"MET_inspection_{run_id}.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in result_dir.iterdir():
            if path.is_file():
                archive.write(path, arcname=path.name)

    gallery = [
        (str(outputs["mask"]), "Foreground mask"),
        (str(outputs["cutout"]), "Foreground cutout"),
        (str(outputs["heatmap"]), "Anomaly heatmap"),
        (str(outputs["overlay"]), "Anomaly overlay"),
        (str(outputs["panel"]), "Final inspection panel"),
    ]
    return gallery, summary, report, str(bundle)


css = """
.gradio-container { max-width: 1250px !important; margin: auto !important; }
#hero { padding: 24px; border-radius: 18px; background: linear-gradient(120deg,#182b35,#263a36); color:#f5f2e9; margin-bottom:18px; }
#run-button { background:#b88a43 !important; color:#101820 !important; border:0 !important; font-weight:700 !important; }
"""

with gr.Blocks(
    title="The MET — Egyptian Artifact Visual Inspection",
    theme=gr.themes.Soft(),
    css=css,
) as demo:
    gr.HTML("""
    <div id="hero">
      <h1>🏺 The MET — Egyptian Artifact Visual Inspection</h1>
      <p>BiRefNet-HR foreground segmentation · DINOv2 ViT-B/14 · PatchCore visual anomaly analysis</p>
      <p>Upload a photograph to compare it with the project's Egyptian-art reference memory.</p>
    </div>
    """)

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                label="Upload an artifact photograph",
                type="filepath",
                sources=["upload"],
                height=360,
            )
            run_button = gr.Button(
                "Inspect artifact",
                variant="primary",
                elem_id="run-button",
            )

            if ASSET_ERROR:
                gr.Markdown("**PatchCore reference error:** " + ASSET_ERROR)
            else:
                gr.Markdown(
                    f"**Reference assets verified.** "
                    f"Memory vectors: {ASSET_INFO['memory_vectors']:,}; "
                    f"validation threshold: {ASSET_INFO['threshold']:.6f}."
                )

            if MODEL_CACHE_ERROR:
                gr.Markdown("**Source model cache error:** " + MODEL_CACHE_ERROR)
            else:
                gr.Markdown(
                    "Official BiRefNet-HR and DINOv2 source weights were "
                    "cached during CPU startup. ZeroGPU is requested only "
                    "when you click Inspect artifact."
                )

        with gr.Column():
            result_summary = gr.Textbox(
                label="Visual anomaly result",
                lines=7,
                interactive=False,
            )
            report_json = gr.JSON(label="Structured inspection report")
            download_bundle = gr.File(label="Download complete inspection report")

    gallery = gr.Gallery(
        label="Inspection visualizations",
        columns=2,
        height="auto",
        object_fit="contain",
    )

    run_button.click(
        fn=inspect_artifact,
        inputs=[image_input],
        outputs=[gallery, result_summary, report_json, download_bundle],
        concurrency_limit=1,
    )

    gr.Markdown(
        """
        ---
        **ZeroGPU:** the Space runs on free shared GPU hardware only while the
        inspection callback executes. Free accounts have a limited daily GPU quota.

        **Scientific limitation:** visual deviation is not an authenticity
        probability and does not establish forgery or authenticity.
        """
    )

demo.queue(max_size=8, default_concurrency_limit=1)
demo.launch(server_name="0.0.0.0", server_port=7860)
