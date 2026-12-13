#!/usr/bin/env python3
"""
Dataset image quality control.

Checks file readability, dimensions, format, SHA-256 exact duplicates and
64-bit difference-hash near-duplicate candidates. Near duplicates are
reported only; this script never deletes images.

Example:
python pipeline/00_data_acquisition/07_image_quality_control.py \
  --image-dir /kaggle/working/MET_EGYPTIAN_CENSUS_BULK/DOWNLOADED_IMAGES \
  --manifest /kaggle/working/MET_EGYPTIAN_CENSUS_BULK/69_COMPLETE_IMAGE_DOWNLOAD_MANIFEST.csv \
  --output-dir /kaggle/working/MET_EGYPTIAN_CENSUS_BULK/70_DATASET_QUALITY_CONTROL
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = 300_000_000


def resolve_path(value, image_dir):
    if not value or pd.isna(value):
        return None
    p = Path(str(value))
    candidates = [p] if p.is_absolute() else [image_dir / p, image_dir / p.name]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    matches = list(image_dir.rglob(p.name))
    return matches[0].resolve() if len(matches) == 1 else None


def sha256_file(path, block_size=4 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def dhash(image, hash_size=8):
    gray = ImageOps.grayscale(image).resize(
        (hash_size + 1, hash_size),
        Image.Resampling.LANCZOS
    )
    pixels = np.asarray(gray, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return value


def hamming(a, b):
    return (int(a) ^ int(b)).bit_count()


class BKNode:
    __slots__ = ("value", "items", "children")

    def __init__(self, value, item):
        self.value = int(value)
        self.items = [item]
        self.children = {}


class BKTree:
    """BK-tree for approximate nearest-neighbour lookup in Hamming space."""

    def __init__(self):
        self.root = None

    def add(self, value, item):
        value = int(value)
        if self.root is None:
            self.root = BKNode(value, item)
            return
        node = self.root
        while True:
            distance = hamming(value, node.value)
            if distance == 0:
                node.items.append(item)
                return
            if distance not in node.children:
                node.children[distance] = BKNode(value, item)
                return
            node = node.children[distance]

    def search(self, value, radius):
        if self.root is None:
            return []
        value = int(value)
        output = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = hamming(value, node.value)
            if distance <= radius:
                output.extend((item, distance) for item in node.items)
            low = distance - radius
            high = distance + radius
            for edge, child in node.children.items():
                if low <= edge <= high:
                    stack.append(child)
        return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--near-duplicate-distance", type=int, default=6)
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not image_dir.is_dir():
        raise FileNotFoundError(image_dir)

    manifest_df = None
    if args.manifest and Path(args.manifest).is_file():
        manifest_df = pd.read_csv(args.manifest, low_memory=False)

    records = []
    if manifest_df is not None and not manifest_df.empty:
        path_col = next(
            (c for c in ("file_path", "full_path", "image_path", "filename")
             if c in manifest_df.columns),
            None
        )
        if path_col is None:
            raise KeyError("Manifest has no image path/filename column.")

        for _, row in manifest_df.iterrows():
            path = resolve_path(row.get(path_col), image_dir)
            if path is None:
                continue
            item = row.to_dict()
            item["_resolved_path"] = str(path)
            records.append(item)

    if not records:
        for path in image_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in {
                ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"
            }:
                records.append({
                    "filename": path.name,
                    "_resolved_path": str(path.resolve())
                })

    # Avoid processing the same physical path more than once.
    unique = {}
    for record in records:
        unique[record["_resolved_path"]] = record
    records = list(unique.values())

    print("Image files discovered:", len(records))
    results = []

    for record in tqdm(records, desc="Inspecting images"):
        path = Path(record["_resolved_path"])
        row = {
            "filename": path.name,
            "relative_path": str(path.relative_to(image_dir)),
            "full_path": str(path),
            "objectIDs": record.get("objectIDs", record.get("objectID", "")),
            "file_size_bytes": path.stat().st_size,
            "sha256": "",
            "dhash": "",
            "format": "",
            "width": 0,
            "height": 0,
            "total_pixels": 0,
            "aspect_ratio": np.nan,
            "integrity": "INVALID",
            "quality_status": "REVIEW",
            "error": ""
        }
        try:
            row["sha256"] = sha256_file(path)
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im)
                row["format"] = im.format or ""
                row["width"], row["height"] = im.size
                row["total_pixels"] = row["width"] * row["height"]
                row["aspect_ratio"] = (
                    row["width"] / row["height"] if row["height"] else np.nan
                )
                row["dhash"] = f"{dhash(im):016x}"
            row["integrity"] = "VALID"
            row["quality_status"] = (
                "READY" if row["width"] >= 256 and row["height"] >= 256
                else "REVIEW_LOW_RESOLUTION"
            )
        except Exception as exc:
            row["error"] = str(exc)[:500]
            row["integrity"] = "INVALID"
            row["quality_status"] = "REVIEW_UNREADABLE"
        results.append(row)

    all_df = pd.DataFrame(results)
    valid = all_df[all_df["integrity"] == "VALID"].copy()

    # Exact duplicate file groups by SHA-256.
    exact_rows = []
    for digest, group in valid.groupby("sha256"):
        if len(group) > 1:
            paths = group["full_path"].tolist()
            exact_rows.append({
                "sha256": digest,
                "duplicate_count": len(paths),
                "files": "|".join(paths)
            })
    exact_df = pd.DataFrame(exact_rows)

    # Near-duplicate candidate search via a BK-tree over 64-bit dHash.
    tree = BKTree()
    near_pairs = []
    seen_pairs = set()
    for idx, row in tqdm(valid.iterrows(), total=len(valid),
                         desc="Near-duplicate screening"):
        value = int(str(row["dhash"]), 16)
        for other_idx, distance in tree.search(
            value, args.near_duplicate_distance
        ):
            key = tuple(sorted((int(idx), int(other_idx))))
            if key in seen_pairs:
                continue
            seen_pairs.add(key)
            other = valid.loc[other_idx]
            near_pairs.append({
                "file_a": other["full_path"],
                "file_b": row["full_path"],
                "dhash_distance": distance,
                "same_object_ids": str(other["objectIDs"]) == str(row["objectIDs"])
            })
        tree.add(value, int(idx))

    near_df = pd.DataFrame(near_pairs)

    training = valid[
        valid["quality_status"] == "READY"
    ].copy()

    review = all_df[
        all_df["quality_status"] != "READY"
    ].copy()

    object_link_rows = []
    for _, image_row in valid.iterrows():
        raw_ids = str(image_row.get("objectIDs", "") or "").strip()
        if not raw_ids or raw_ids.lower() in {"nan", "none", "null"}:
            continue
        parsed_ids = []
        try:
            parsed = json.loads(raw_ids)
            if isinstance(parsed, list):
                parsed_ids = [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            parsed_ids = [
                token.strip() for token in raw_ids.replace(";", "|").split("|")
                if token.strip()
            ]
        for object_id in sorted(set(parsed_ids)):
            object_link_rows.append({
                "objectID": object_id,
                "filename": image_row["filename"],
                "full_path": image_row["full_path"]
            })
    links_df = pd.DataFrame(object_link_rows)
    if links_df.empty:
        object_counts = pd.DataFrame(columns=["objectID", "image_count"])
    else:
        object_counts = (
            links_df.groupby("objectID")
            .size()
            .reset_index(name="image_count")
        )

    outputs = {
        "70_ALL_IMAGE_QUALITY_RESULTS.csv": all_df,
        "71_TRAINING_READY_IMAGES.csv": training,
        "72_IMAGES_REQUIRING_REVIEW.csv": review,
        "73_CORRUPTED_OR_UNREADABLE_IMAGES.csv": all_df[
            all_df["integrity"] != "VALID"
        ],
        "74_EXACT_DUPLICATE_IMAGES.csv": exact_df,
        "75_NEAR_DUPLICATE_PAIRS.csv": near_df,
        "76_OBJECT_IMAGE_COUNTS.csv": object_counts
    }

    for filename, frame in outputs.items():
        frame.to_csv(out / filename, index=False)

    summary = {
        "image_files_discovered": len(all_df),
        "valid_images": int((all_df["integrity"] == "VALID").sum()),
        "training_ready_images": len(training),
        "review_images": len(review),
        "corrupted_or_unreadable_images": int((all_df["integrity"] != "VALID").sum()),
        "exact_duplicate_groups": len(exact_df),
        "near_duplicate_candidate_pairs": len(near_df),
        "near_duplicate_distance_threshold": args.near_duplicate_distance,
        "original_images_deleted": False,
        "near_duplicates_automatically_excluded": False
    }
    with open(out / "77_QUALITY_CONTROL_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print("Output directory:", out)


if __name__ == "__main__":
    main()
