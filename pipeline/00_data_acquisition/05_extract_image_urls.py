#!/usr/bin/env python3
"""
Extract original/preview image URLs from an existing MET object JSONL
checkpoint. No API requests are made by this script.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd


def read_jsonl(path: Path):
    rows = []
    invalid = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                invalid += 1
                continue
            if row.get("_retrieval_status") in (None, "success"):
                if row.get("objectID") is not None:
                    rows.append(row)
    return rows, invalid


def is_original(url: str) -> bool:
    return "/original/" in urlparse(url).path.lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    records, invalid = read_jsonl(checkpoint)

    object_rows = []
    link_rows = []
    unique = {}

    for obj in records:
        object_id = str(obj["objectID"])
        public_domain = bool(obj.get("isPublicDomain", False))
        primary = str(obj.get("primaryImage") or "").strip()
        preview = str(obj.get("primaryImageSmall") or "").strip()
        additional = obj.get("additionalImages") or []

        if not isinstance(additional, list):
            additional = []

        urls = []
        if primary:
            urls.append(("primary", primary))
        for index, url in enumerate(additional):
            if isinstance(url, str) and url.strip():
                urls.append((f"additional_{index + 1}", url.strip()))

        has_original = False
        has_preview = bool(preview)

        for image_role, url in urls:
            original = is_original(url)
            if original:
                has_original = True

            row = {
                "objectID": object_id,
                "objectNumber": obj.get("accessionNumber", ""),
                "title": obj.get("title", ""),
                "department": obj.get("department", ""),
                "objectDate": obj.get("objectDate", ""),
                "objectBeginDate": obj.get("objectBeginDate", ""),
                "objectEndDate": obj.get("objectEndDate", ""),
                "period": obj.get("period", ""),
                "dynasty": obj.get("dynasty", ""),
                "medium": obj.get("medium", ""),
                "country": obj.get("country", ""),
                "isPublicDomain": public_domain,
                "image_role": image_role,
                "image_url": url,
                "is_full_resolution": original
            }
            link_rows.append(row)

            if url not in unique:
                unique[url] = {
                    "image_url": url,
                    "objectIDs": set(),
                    "is_full_resolution": original,
                    "isPublicDomain": public_domain
                }
            unique[url]["objectIDs"].add(object_id)
            unique[url]["isPublicDomain"] = (
                unique[url]["isPublicDomain"] and public_domain
            )

        # Preview links are kept separately and not mixed with originals.
        if preview:
            link_rows.append({
                "objectID": object_id,
                "objectNumber": obj.get("accessionNumber", ""),
                "title": obj.get("title", ""),
                "department": obj.get("department", ""),
                "objectDate": obj.get("objectDate", ""),
                "objectBeginDate": obj.get("objectBeginDate", ""),
                "objectEndDate": obj.get("objectEndDate", ""),
                "period": obj.get("period", ""),
                "dynasty": obj.get("dynasty", ""),
                "medium": obj.get("medium", ""),
                "country": obj.get("country", ""),
                "isPublicDomain": public_domain,
                "image_role": "preview",
                "image_url": preview,
                "is_full_resolution": False
            })
            if preview not in unique:
                unique[preview] = {
                    "image_url": preview,
                    "objectIDs": set(),
                    "is_full_resolution": False,
                    "isPublicDomain": public_domain
                }
            unique[preview]["objectIDs"].add(object_id)
            unique[preview]["isPublicDomain"] = (
                unique[preview]["isPublicDomain"] and public_domain
            )

        object_rows.append({
            "objectID": object_id,
            "objectNumber": obj.get("accessionNumber", ""),
            "title": obj.get("title", ""),
            "objectDate": obj.get("objectDate", ""),
            "period": obj.get("period", ""),
            "dynasty": obj.get("dynasty", ""),
            "medium": obj.get("medium", ""),
            "isPublicDomain": public_domain,
            "primaryImage": primary,
            "primaryImageSmall": preview,
            "additional_image_count": len(additional),
            "has_full_resolution_image": has_original,
            "has_preview_image": has_preview,
            "metadata_status": obj.get("_retrieval_status", "success")
        })

    all_links = pd.DataFrame(link_rows)
    objects_df = pd.DataFrame(object_rows)

    all_links.to_csv(out / "60_IMAGE_OBJECTS_WITH_URLS.csv", index=False)
    objects_df.to_csv(out / "60_OBJECT_IMAGE_METADATA.csv", index=False)

    def unique_frame(rows, full_resolution=None, public_domain=None):
        data = []
        for url, item in rows.items():
            if full_resolution is not None and item["is_full_resolution"] != full_resolution:
                continue
            if public_domain is not None and item["isPublicDomain"] != public_domain:
                continue
            data.append({
                "image_url": url,
                "objectIDs": "|".join(sorted(item["objectIDs"])),
                "object_count": len(item["objectIDs"]),
                "is_full_resolution": item["is_full_resolution"],
                "isPublicDomain": item["isPublicDomain"]
            })
        return pd.DataFrame(data)

    unique_all = unique_frame(unique)
    unique_full = unique_frame(unique, full_resolution=True)
    unique_preview = unique_frame(unique, full_resolution=False)
    public_full = unique_frame(
        unique, full_resolution=True, public_domain=True
    )
    rights_review = unique_frame(
        unique, full_resolution=True, public_domain=False
    )

    unique_all.to_csv(out / "62_UNIQUE_IMAGE_URLS.csv", index=False)
    unique_full.to_csv(out / "62_UNIQUE_FULL_RESOLUTION_URLS.csv", index=False)
    unique_preview.to_csv(out / "62_UNIQUE_PREVIEW_URLS.csv", index=False)
    public_full.to_csv(out / "63_PUBLIC_DOMAIN_IMAGE_URLS.csv", index=False)
    rights_review.to_csv(out / "64_RIGHTS_REVIEW_IMAGE_URLS.csv", index=False)

    no_images = objects_df[
        ~objects_df["has_full_resolution_image"]
    ]
    no_images.to_csv(out / "66_PROCESSED_OBJECTS_WITHOUT_IMAGES.csv", index=False)

    summary = {
        "checkpoint_records": len(records),
        "invalid_jsonl_lines": invalid,
        "objects_with_metadata": len(objects_df),
        "objects_with_original_images": int(objects_df["has_full_resolution_image"].sum()),
        "objects_without_original_images": int((~objects_df["has_full_resolution_image"]).sum()),
        "all_object_image_links": len(all_links),
        "unique_all_image_urls": len(unique_all),
        "unique_full_resolution_urls": len(unique_full),
        "unique_preview_urls": len(unique_preview),
        "public_domain_full_resolution_urls": len(public_full),
        "rights_review_full_resolution_urls": len(rights_review),
        "api_requests_made": 0
    }
    with open(out / "68_FINAL_IMAGE_URL_EXTRACTION_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print("Output:", out)


if __name__ == "__main__":
    main()
