#!/usr/bin/env python3
"""
Resumable concurrent downloader for full-resolution public-domain Met images.

Downloads only image URLs whose path contains /original/. Each run takes
the next pending batch and records verified successes. Existing successful
files are never downloaded again. A disk safety check runs before requests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = 300_000_000


def get_url_column(df):
    for name in ("image_url", "url", "primaryImage", "image"):
        if name in df.columns:
            return name
    raise KeyError(f"No image URL column in {list(df.columns)}")


def completed_urls(checkpoint: Path):
    done = set()
    if not checkpoint.exists():
        return done
    with open(checkpoint, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") == "success":
                done.add(row["image_url"])
    return done


def filename_for(url):
    digest = hashlib.sha256(url.encode()).hexdigest()[:24]
    suffix = Path(urlparse(url).path).suffix.lower() or ".jpg"
    return digest + suffix


def download_one(url, image_dir, timeout, retries):
    filename = filename_for(url)
    destination = image_dir / filename
    temporary = destination.with_suffix(destination.suffix + ".part")

    if destination.exists():
        try:
            with Image.open(destination) as im:
                im.verify()
            return {
                "image_url": url, "filename": filename,
                "file_path": str(destination), "status": "success",
                "reused_existing_file": True
            }
        except Exception:
            destination.unlink(missing_ok=True)

    last_error = ""
    for attempt in range(retries):
        try:
            with requests.get(
                url, stream=True, timeout=timeout,
                headers={"User-Agent": "MET-Egyptian-Art-Research/1.0"}
            ) as response:
                if response.status_code == 403:
                    return {
                        "image_url": url, "filename": filename,
                        "status": "blocked_403", "error": "HTTP 403"
                    }
                if response.status_code == 404:
                    return {
                        "image_url": url, "filename": filename,
                        "status": "not_found", "error": "HTTP 404"
                    }
                if response.status_code == 429 or response.status_code >= 500:
                    last_error = f"HTTP {response.status_code}"
                    time.sleep(min(30, 2 ** attempt))
                    continue
                response.raise_for_status()

                with open(temporary, "wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            output.write(chunk)

            with Image.open(temporary) as image:
                image.verify()
            with Image.open(temporary) as image:
                width, height = image.size
                fmt = image.format

            os.replace(temporary, destination)
            return {
                "image_url": url,
                "filename": filename,
                "file_path": str(destination),
                "file_size_bytes": destination.stat().st_size,
                "width": width,
                "height": height,
                "image_format": fmt,
                "status": "success",
                "reused_existing_file": False
            }

        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = str(exc)
            time.sleep(min(30, 2 ** attempt))
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            last_error = f"invalid_image: {exc}"
            break
        finally:
            if temporary.exists() and not destination.exists():
                temporary.unlink(missing_ok=True)

    return {
        "image_url": url,
        "filename": filename,
        "status": "failed",
        "error": last_error
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-free-gib", type=float, default=1.0)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    input_df = pd.read_csv(args.input_csv, low_memory=False)
    url_col = get_url_column(input_df)
    df = input_df.copy()
    df[url_col] = df[url_col].fillna("").astype(str).str.strip()
    df = df[df[url_col].str.startswith("https://")].copy()
    df = df[df[url_col].str.contains("/original/", case=False)].copy()
    df = df.drop_duplicates(subset=[url_col]).reset_index(drop=True)

    image_dir = Path(args.image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    done = completed_urls(checkpoint)
    pending = df[~df[url_col].isin(done)].head(args.batch_size)
    free = __import__("shutil").disk_usage(image_dir).free / (1024 ** 3)

    print("Unique full-resolution URLs:", len(df))
    print("Previously verified:", len(done))
    print("Pending:", len(df) - len(done))
    print("Selected batch:", len(pending))
    print("Free disk GiB:", round(free, 2))

    if free < args.min_free_gib:
        raise RuntimeError("Disk safety stop: free space below --min-free-gib.")

    rows = []
    blocked = False

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                download_one,
                row[url_col],
                image_dir,
                (20, 120),
                args.retries
            ): row
            for _, row in pending.iterrows()
        }

        with open(checkpoint, "a", encoding="utf-8") as log:
            for future in tqdm(as_completed(futures), total=len(futures),
                               desc="Downloading original images"):
                result = future.result()
                source_row = futures[future]
                # Preserve object IDs, rights status, and source metadata
                # alongside each downloaded URL in the checkpoint/manifest.
                for column, value in source_row.items():
                    if column != url_col:
                        if pd.isna(value):
                            value = ""
                        result[column] = value
                rows.append(result)
                log.write(json.dumps(result, ensure_ascii=False) + "\n")
                log.flush()
                if result["status"] == "blocked_403":
                    blocked = True

    # Append a fresh current manifest from checkpoint successes.
    all_records = []
    with open(checkpoint, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("status") == "success":
                all_records.append(item)

    manifest = pd.DataFrame(all_records).drop_duplicates(
        subset=["image_url"], keep="last"
    )
    manifest.to_csv(args.manifest, index=False)

    print("\nBATCH COMPLETED")
    print("New successes:", sum(x["status"] == "success" for x in rows))
    print("New failures:", sum(x["status"] == "failed" for x in rows))
    print("Blocked 403:", blocked)
    print("Total verified downloads:", len(manifest))
    print("Manifest:", args.manifest)
    print("Checkpoint:", checkpoint)
    print("Image directory:", image_dir)


if __name__ == "__main__":
    main()
