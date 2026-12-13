#!/usr/bin/env python3
"""
Paginated The Met image inventory using the current v1.1 search endpoint.

The legacy v1 search endpoint was retired on 2026-10-01. This script uses
v1.1 with offset/limit (maximum 500 per page), checkpoints each page, and
does not use the old 10,000-ID single-response approach.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

API = "https://collectionapi.metmuseum.org/public/collection/v1"
SEARCH = "https://collectionapi.metmuseum.org/public/collection/v1.1/search"


def get_json(session, url, params, retries=7):
    for attempt in range(retries):
        response = session.get(url, params=params, timeout=(20, 90))
        if response.status_code == 403:
            raise RuntimeError(
                "HTTP 403 from The Met API. Stop now; keep the checkpoint and retry later."
            )
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(min(90, 2 ** attempt))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError("API retry limit exceeded.")


def get_department_id(session):
    payload = get_json(session, f"{API}/departments", {})
    for row in payload.get("departments", []):
        if row.get("displayName", "").strip().casefold() == "egyptian art":
            return int(row["departmentId"])
    raise RuntimeError("Egyptian Art department was not found.")


def run_query(session, params, label, out, limit, pause):
    checkpoint = out / f"{label}_PAGES.jsonl"
    ids: list[int] = []
    offset = 0
    total = None

    if checkpoint.exists():
        checkpoint.unlink()

    with open(checkpoint, "a", encoding="utf-8") as log:
        while True:
            page_params = dict(params)
            page_params.update({"offset": offset, "limit": limit})
            payload = get_json(session, SEARCH, page_params)

            if total is None:
                total = int(payload.get("total", 0))
                print(f"{label}: API total = {total:,}")

            page_ids = payload.get("objectIDs") or []
            # Save the raw page response so it can be audited/resumed manually.
            log.write(json.dumps({
                "offset": offset,
                "limit": limit,
                "total": total,
                "retrieved": len(page_ids),
                "objectIDs": page_ids
            }) + "\n")
            log.flush()

            ids.extend(int(x) for x in page_ids)
            print(
                f"{label}: offset {offset:,}, "
                f"retrieved {len(page_ids):,}/{total:,}"
            )

            if not page_ids:
                break
            offset += len(page_ids)
            if offset >= total:
                break
            time.sleep(pause)

    unique = sorted(set(ids))
    pd.DataFrame({"objectID": unique}).to_csv(
        out / f"{label}_OBJECT_IDS.csv", index=False
    )
    print(
        f"{label}: total={total}, retrieved={len(ids)}, "
        f"unique={len(unique)}, duplicates={len(ids)-len(unique)}"
    )
    if total is not None and len(ids) != total:
        raise RuntimeError(
            f"{label}: incomplete inventory ({len(ids)} != API total {total}). "
            "Do not label it complete."
        )
    return unique, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--department-id", type=int, default=None)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--pause", type=float, default=0.5)
    parser.add_argument("--historical-begin", type=int, default=-400000)
    parser.add_argument("--historical-end", type=int, default=-343)
    parser.add_argument("--historical-only", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.limit <= 500:
        raise ValueError("v1.1 search limit must be between 1 and 500.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "MET-Egyptian-Art-Research/1.0"})

    department_id = args.department_id or get_department_id(session)
    print("Egyptian Art department ID:", department_id)

    base = {
        "departmentId": department_id,
        "hasImages": "true"
    }

    all_ids, all_total = run_query(
        session, base, "22_ALL_EGYPTIAN_IMAGE_OBJECTS",
        out, args.limit, args.pause
    )

    historical_ids, historical_total = run_query(
        session,
        {
            **base,
            "dateBegin": args.historical_begin,
            "dateEnd": args.historical_end
        },
        "23_PRE_343_BCE_IMAGE_OBJECTS",
        out, args.limit, args.pause
    )

    summary = {
        "endpoint": SEARCH,
        "department_id": department_id,
        "page_limit": args.limit,
        "all_image_api_total": all_total,
        "all_image_unique_ids": len(all_ids),
        "historical_api_total": historical_total,
        "historical_unique_ids": len(historical_ids),
        "all_search_complete": len(all_ids) == all_total,
        "historical_search_complete": len(historical_ids) == historical_total,
        "legacy_v1_endpoint_used": False,
        "object_ids": {
            "all_image_objects": all_ids,
            "historical_image_objects": historical_ids
        }
    }
    with open(out / "24_IMAGE_INVENTORY_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Image inventory completed:", out)


if __name__ == "__main__":
    main()
