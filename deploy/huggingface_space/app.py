from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
WORKER = APP_DIR / "inference_worker.py"
MANIFEST_URL = (
    "https://github.com/islamali664011/"
    "MET-Egyptian-Art-Authenticity/releases/download/"
    "patchcore-inference-assets-20261213-193229/"
    "INFERENCE_ASSET_MANIFEST.json"
)
ASSET_DIR = Path(os.environ.get("MET_ASSET_DIR", "/tmp/met_patchcore_reference"))
UPLOAD_DIR = Path("/tmp/met_uploaded_inputs")
OUTPUT_BASE = Path("/tmp/met_inspection_outputs")
REQUIRED = {
    "141_PATCHCORE_MEMORY_BANK_FP16.npy",
    "146_PATCHCORE_SUMMARY.json",
    "143_PATCHCORE_ANOMALY_SCORES.csv",
    "144_PATCHCORE_ANOMALY_MAPS_16X16_FP16.npy",
}
for folder in (ASSET_DIR, UPLOAD_DIR, OUTPUT_BASE):
    folder.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, destination: Path) -> None:
    temp = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 300)) as response:
        response.raise_for_status()
        with open(temp, "wb") as f:
            for block in response.iter_content(4 * 1024 * 1024):
                if block:
                    f.write(block)
    if temp.stat().st_size == 0:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"Empty download: {destination.name}")
    os.replace(temp, destination)


def prepare_assets() -> dict:
    manifest_path = ASSET_DIR / "INFERENCE_ASSET_MANIFEST.json"
    if not manifest_path.exists():
        download(MANIFEST_URL, manifest_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = {x["filename"]: x for x in manifest.get("assets", [])}
    missing = REQUIRED - set(records)
    if missing:
        raise RuntimeError("Missing manifest entries: " + ", ".join(sorted(missing)))

    paths = {}
    for name in sorted(REQUIRED):
        record = records[name]
        path = ASSET_DIR / name
        valid = (
            path.is_file()
            and path.stat().st_size == int(record["size_bytes"])
            and sha256_file(path) == record["sha256"]
        )
        if not valid:
            path.unlink(missing_ok=True)
            download(record["download_url"], path)
        if path.stat().st_size != int(record["size_bytes"]):
            raise RuntimeError(f"Size mismatch: {name}")
        if sha256_file(path) != record["sha256"]:
            path.unlink(missing_ok=True)
            raise RuntimeError(f"SHA256 mismatch: {name}")
        paths[name] = path

    bank = np.load(paths["141_PATCHCORE_MEMORY_BANK_FP16.npy"],
                   mmap_mode="r", allow_pickle=False)
    if bank.shape != (46720, 768) or bank.dtype != np.float16:
        raise RuntimeError(f"Unexpected memory bank: {bank.shape}, {bank.dtype}")
    del bank

    maps = np.load(paths["144_PATCHCORE_ANOMALY_MAPS_16X16_FP16.npy"],
                   mmap_mode="r", allow_pickle=False)
    if maps.ndim != 3 or maps.shape[1:] != (16, 16):
        raise RuntimeError(f"Unexpected reference map shape: {maps.shape}")
    map_shape = list(maps.shape)
    del maps

    summary = json.loads(
        paths["146_PATCHCORE_SUMMARY.json"].read_text(encoding="utf-8")
    )
    threshold = float(summary["anomaly_detection"]["validation_threshold"])

    scores = pd.read_csv(paths["143_PATCHCORE_ANOMALY_SCORES.csv"])
    if not {"split", "anomaly_score"}.issubset(scores.columns):
        raise RuntimeError("Unexpected validation-score columns.")
    validation = pd.to_numeric(
        scores.loc[scores["split"].astype(str).str.lower() == "validation",
                   "anomaly_score"],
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


try:
    ASSET_INFO = prepare_assets()
    ASSET_ERROR = None
except Exception as exc:
    ASSET_INFO = None
    ASSET_ERROR = str(exc)


def inspect_artifact(uploaded_path: str):
    if not uploaded_path:
        raise gr.Error("Upload an artifact photograph first.")
    if ASSET_ERROR:
        raise gr.Error("PatchCore assets failed validation: " + ASSET_ERROR)
    if not torch.cuda.is_available():
        raise gr.Error(
            "This inference pipeline requires CUDA. Select NVIDIA T4 Small "
            "or better in Space Settings → Hardware, then restart the Space."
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
        with Image.open(input_path) as im:
            im.verify()
        with Image.open(input_path) as im:
            if im.width < 32 or im.height < 32:
                raise ValueError("Image dimensions are too small.")
    except Exception as exc:
        raise gr.Error(f"Invalid image: {exc}") from exc

    env = os.environ.copy()
    env.update({
        "MET_INPUT_IMAGE": str(input_path),
        "MET_PATCHCORE_DIR": str(ASSET_DIR),
        "MET_OUTPUT_DIR": str(output_root),
        "PYTHONUNBUFFERED": "1",
        "MPLBACKEND": "Agg",
        "TOKENIZERS_PARALLELISM": "false",
    })

    try:
        result = subprocess.run(
            [sys.executable, "-u", str(WORKER)],
            cwd=str(APP_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=1200,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise gr.Error("Inspection timed out after 20 minutes. Check Space Logs.") from exc

    log = result.stdout or ""
    if result.returncode != 0:
        raise gr.Error(
            "Inference failed. Open the Space Logs for details.\n\n" + log[-9000:]
        )

    folders = [p for p in output_root.iterdir() if p.is_dir()]
    if not folders:
        raise gr.Error("Inference ended without creating an output folder.")
    out = max(folders, key=lambda p: p.stat().st_mtime)

    files = {
        "mask": out / "01_ARTIFACT_MASK.png",
        "cutout": out / "02_FOREGROUND_CUTOUT.png",
        "heatmap": out / "03_ANOMALY_HEATMAP.png",
        "overlay": out / "04_ANOMALY_OVERLAY.png",
        "panel": out / "11_FINAL_INSPECTION_PANEL.png",
        "json": out / "08_ARTIFACT_INSPECTION_REPORT.json",
        "csv": out / "09_ARTIFACT_INSPECTION_REPORT.csv",
        "txt": out / "10_ARTIFACT_INSPECTION_REPORT.txt",
    }
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise gr.Error("Missing inference output files: " + ", ".join(missing))

    report = json.loads(files["json"].read_text(encoding="utf-8"))
    p = report["patchcore"]
    score = float(p["anomaly_score"])
    threshold = float(p["validation_threshold"])
    percentile = float(p["validation_percentile"])
    decision = str(p["decision"])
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
        for path in out.iterdir():
            if path.is_file():
                archive.write(path, arcname=path.name)

    gallery = [
        (str(files["mask"]), "Foreground mask"),
        (str(files["cutout"]), "Foreground cutout"),
        (str(files["heatmap"]), "Anomaly heatmap"),
        (str(files["overlay"]), "Anomaly overlay"),
        (str(files["panel"]), "Final inspection panel"),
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
                "Inspect artifact", variant="primary", elem_id="run-button"
            )
            status = (
                "Verified PatchCore assets are ready."
                if ASSET_ERROR is None
                else "Reference asset error: " + ASSET_ERROR
            )
            gr.Markdown("**Reference assets:** " + status)
            gr.Markdown(
                "The first inspection may take longer while official model "
                "weights are downloaded and cached."
            )
        with gr.Column():
            result_summary = gr.Textbox(
                label="Visual anomaly result", lines=7, interactive=False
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
        "---\n**Scientific limitation:** the system measures visual deviation "
        "from its reference collection. It does not prove authenticity or forgery."
    )

demo.queue(max_size=8, default_concurrency_limit=1)
demo.launch(server_name="0.0.0.0", server_port=7860)
