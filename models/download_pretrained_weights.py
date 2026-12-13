#!/usr/bin/env python3
"""
Download the pretrained model checkpoints used by this project.

This utility restores model files from the official public model sources.
The 14.89 GB Kaggle project Release does not necessarily contain the
Torch Hub / Hugging Face cache files because those caches normally live
outside MET_EGYPTIAN_CENSUS_BULK.

Usage:
  python models/download_pretrained_weights.py --output-dir /path/to/models/pretrained

The output directory size depends on the current upstream model snapshots.
Ensure sufficient free disk space before running.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import requests
from tqdm import tqdm


DINO_URL = (
    "https://dl.fbaipublicfiles.com/dinov2/"
    "dinov2_vitb14/dinov2_vitb14_pretrain.pth"
)

DINO_FILENAME = "dinov2_vitb14_pretrain.pth"
BIREFNET_REPO = "ZhengPeng7/BiRefNet_HR"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_dino(destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 100_000_000:
        print("Reusing existing DINOv2 checkpoint:", destination)
    else:
        temp = destination.with_suffix(destination.suffix + ".part")
        with requests.get(
            DINO_URL,
            stream=True,
            timeout=(30, 300),
            headers={"User-Agent": "MET-Egyptian-Art-Research/1.0"}
        ) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            with open(temp, "wb") as output, tqdm(
                total=total or None,
                unit="B",
                unit_scale=True,
                desc="DINOv2 ViT-B/14"
            ) as progress:
                for chunk in response.iter_content(4 * 1024 * 1024):
                    if chunk:
                        output.write(chunk)
                        progress.update(len(chunk))
        if temp.stat().st_size < 100_000_000:
            temp.unlink(missing_ok=True)
            raise RuntimeError("Downloaded DINOv2 checkpoint is unexpectedly small.")
        os.replace(temp, destination)

    return {
        "model": "facebookresearch/dinov2_vitb14",
        "source": DINO_URL,
        "path": str(destination),
        "size_bytes": destination.stat().st_size,
        "sha256": sha256_file(destination)
    }


def download_birefnet(destination: Path) -> list[dict]:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Install huggingface_hub first: pip install huggingface_hub"
        ) from exc

    destination.mkdir(parents=True, exist_ok=True)
    snapshot = Path(
        snapshot_download(
            repo_id=BIREFNET_REPO,
            local_dir=str(destination),
            local_dir_use_symlinks=False
        )
    )

    records = []
    for path in sorted(snapshot.rglob("*")):
        if not path.is_file():
            continue
        records.append({
            "model": BIREFNET_REPO,
            "path": str(path),
            "relative_path": str(path.relative_to(snapshot)),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path)
        })
    if not records:
        raise RuntimeError("BiRefNet-HR snapshot contains no files.")
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="models/pretrained",
        help="Destination for downloaded checkpoint files."
    )
    parser.add_argument("--skip-dinov2", action="store_true")
    parser.add_argument("--skip-birefnet", action="store_true")
    args = parser.parse_args()

    if args.skip_dinov2 and args.skip_birefnet:
        raise ValueError("Both models were skipped; nothing to download.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Output directory:", out.resolve())
    print("Check available disk space before downloading large model files.")

    report = {
        "project": "THE MET - Egyptian Artifact Authenticity",
        "models": []
    }

    if not args.skip_dinov2:
        report["models"].append(
            download_dino(out / "dinov2" / DINO_FILENAME)
        )

    if not args.skip_birefnet:
        report["models"].extend(
            download_birefnet(out / "birefnet_hr")
        )

    report_path = out / "MODEL_CHECKPOINT_MANIFEST.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\nMODEL DOWNLOAD COMPLETED")
    print("Manifest:", report_path)
    for item in report["models"]:
        print(
            item["path"],
            "| bytes:",
            item["size_bytes"],
            "| sha256:",
            item["sha256"]
        )


if __name__ == "__main__":
    main()
