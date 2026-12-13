#!/usr/bin/env python3
"""
Resumable sequential retrieval of The Met object records.

Input: objectID CSV created by 03_met_image_inventory.py or temporal audit.
Output: append-only JSONL checkpoint. A batch run processes only the next
pending IDs, so Kaggle sessions can stop and resume without re-fetching
successful records.

A 403 response stops the run immediately; the script does not evade blocks.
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


def find_id_column(df):
    aliases = {"objectid", "object_id", "id", "apiobjectid"}
    for col in df.columns:
        key = "".join(c for c in str(col).lower() if c.isalnum() or c == "_")
        if key in aliases:
            return col
    raise KeyError(f"No object ID column in {list(df.columns)}")


def load_completed(checkpoint: Path) -> set[str]:
    completed = set()
    if not checkpoint.exists():
        return completed
    with open(checkpoint, "r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("_retrieval_status") in {"success", "not_found"}:
                object_id = row.get("objectID")
                if object_id is not None:
                    completed.add(str(object_id))
    return completed


def retrieve(session, object_id, retries):
    url = f"{API}/objects/{object_id}"
    for attempt in range(retries):
        try:
            response = session.get(url, timeout=(20, 90))
            if response.status_code == 403:
                return "blocked", {"objectID": object_id, "http_status": 403}
            if response.status_code == 404:
                return "not_found", {
                    "objectID": object_id,
                    "_retrieval_status": "not_found",
                    "_http_status": 404
                }
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(min(90, 2 ** attempt))
                continue
            response.raise_for_status()
            payload = response.json()
            payload["_retrieval_status"] = "success"
            payload["_retrieved_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            return "success", payload
        except (requests.Timeout, requests.ConnectionError):
            if attempt == retries - 1:
                return "failed", {
                    "objectID": object_id,
                    "_retrieval_status": "failed",
                    "_error": "network_error"
                }
            time.sleep(min(60, 2 ** attempt))
    return "failed", {
        "objectID": object_id,
        "_retrieval_status": "failed",
        "_error": "retry_limit"
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--interval", type=float, default=1.5)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()

    input_df = pd.read_csv(args.input_csv, dtype=str, low_memory=False)
    id_col = find_id_column(input_df)
    ids = (
        input_df[id_col].dropna().astype(str).str.strip()
        .loc[lambda x: x.ne("")]
        .drop_duplicates().tolist()
    )
    checkpoint = Path(args.checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    completed = load_completed(checkpoint)
    pending = [x for x in ids if x not in completed]

    if args.start_index:
        pending = pending[args.start_index:]

    selected = pending[:args.batch_size]
    print("Candidate IDs:", len(ids))
    print("Previously completed:", len(completed))
    print("Pending:", len(pending))
    print("Selected this run:", len(selected))

    session = requests.Session()
    session.headers.update({"User-Agent": "MET-Egyptian-Art-Research/1.0"})
    successes = not_found = failures = 0

    with open(checkpoint, "a", encoding="utf-8") as output:
        for object_id in tqdm(selected, desc="Retrieving MET object records"):
            status, payload = retrieve(session, object_id, args.retries)
            if status == "blocked":
                print("HTTP 403 received. Stopping immediately.")
                print("Checkpoint retained:", checkpoint)
                break

            output.write(json.dumps(payload, ensure_ascii=False) + "\n")
            output.flush()

            if status == "success":
                successes += 1
            elif status == "not_found":
                not_found += 1
            else:
                failures += 1

            time.sleep(max(0.0, args.interval))

    total_completed = len(load_completed(checkpoint))
    print("\nBATCH SUMMARY")
    print("New successful:", successes)
    print("Not found:", not_found)
    print("Failed / retry later:", failures)
    print("Total completed checkpoint records:", total_completed)
    print("Remaining pending:", max(0, len(ids) - total_completed))
    print("Checkpoint:", checkpoint)


if __name__ == "__main__":
    main()
