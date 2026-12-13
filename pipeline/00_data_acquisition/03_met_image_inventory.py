#!/usr/bin/env python3
"""
Paginated The Met image inventory using current API v1.1.

Important: v1.1 search supports offset/limit, but offset + limit cannot
exceed 10,000 for a single query. Queries returning >10,000 results are
recursively partitioned by dateBegin/dateEnd. Date intervals can overlap
because objects themselves may span dates, therefore all results are
deduplicated by objectID and root/partition reconciliation is reported.
A mismatch is preserved as an audit result; it is never called complete.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://collectionapi.metmuseum.org/public/collection/v1"
SEARCH = "https://collectionapi.metmuseum.org/public/collection/v1.1/search"
MAX_QUERY_WINDOW = 10_000


def get_json(session, url, params, retries=7):
    for attempt in range(retries):
        try:
            response = session.get(url, params=params, timeout=(20, 90))
            if response.status_code == 403:
                raise RuntimeError(
                    "HTTP 403 from The Met API. Stop; retain the audit/checkpoint and retry later."
                )
            if response.status_code == 429 or response.status_code >= 500:
                time.sleep(min(90, 2 ** attempt))
                continue
            response.raise_for_status()
            return response.json()
        except (requests.Timeout, requests.ConnectionError):
            if attempt == retries - 1:
                raise
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError("API retry limit exceeded.")


def department_id_for_egyptian_art(session):
    payload = get_json(session, f"{API}/departments", {})
    for department in payload.get("departments", []):
        if department.get("displayName", "").strip().casefold() == "egyptian art":
            return int(department["departmentId"])
    raise RuntimeError("Egyptian Art department not found.")


def root_total(session, base_params, date_begin, date_end):
    params = dict(base_params)
    params.update({"dateBegin": int(date_begin), "dateEnd": int(date_end)})
    payload = get_json(session, SEARCH, params)
    return int(payload.get("total", 0))


def get_partition(session, base_params, label, date_begin, date_end,
                  limit, pause, pages_log, leaves_log):
    """
    Return IDs for one date partition. If this partition exceeds the
    documented 10,000-result window, bisect it recursively.
    """
    params = dict(base_params)
    params.update({"dateBegin": int(date_begin), "dateEnd": int(date_end)})
    first = get_json(session, SEARCH, {**params, "offset": 0, "limit": limit})
    total = int(first.get("total", 0))

    if total > MAX_QUERY_WINDOW:
        if date_begin >= date_end:
            leaves_log.append({
                "label": label, "dateBegin": date_begin,
                "dateEnd": date_end, "api_total": total,
                "retrieved": 0, "status": "UNSPLITTABLE_OVER_10000"
            })
            return []
        midpoint = (int(date_begin) + int(date_end)) // 2
        print(
            f"Partition {date_begin:,}..{date_end:,} has {total:,} results; "
            f"splitting at {midpoint:,}"
        )
        left = get_partition(
            session, base_params, label + "_L",
            date_begin, midpoint, limit, pause, pages_log, leaves_log
        )
        right = get_partition(
            session, base_params, label + "_R",
            midpoint + 1, date_end, limit, pause, pages_log, leaves_log
        )
        return left + right

    ids = []
    offset = 0
    while offset < total:
        page_params = dict(params)
        page_params.update({"offset": offset, "limit": min(limit, total - offset)})
        payload = first if offset == 0 else get_json(session, SEARCH, page_params)
        page_ids = payload.get("objectIDs") or []
        pages_log.append({
            "label": label,
            "dateBegin": int(date_begin),
            "dateEnd": int(date_end),
            "offset": offset,
            "limit": page_params["limit"],
            "api_total": total,
            "retrieved": len(page_ids)
        })
        ids.extend(int(x) for x in page_ids)
        if not page_ids:
            break
        offset += len(page_ids)
        if offset < total:
            time.sleep(pause)

    leaves_log.append({
        "label": label,
        "dateBegin": int(date_begin),
        "dateEnd": int(date_end),
        "api_total": total,
        "retrieved": len(ids),
        "status": "PAGED" if len(ids) == total else "INCOMPLETE_PAGE"
    })
    return ids


def run_inventory(session, base_params, label, begin, end,
                  limit, pause, out):
    raw_total = root_total(session, base_params, begin, end)
    pages_log = []
    leaves_log = []

    # First query is only for the exact API root count. We do not page
    # beyond 10,000 on this unpartitioned search.
    if raw_total <= MAX_QUERY_WINDOW:
        ids = get_partition(
            session, base_params, label, begin, end,
            limit, pause, pages_log, leaves_log
        )
    else:
        print(
            f"{label}: root total {raw_total:,} exceeds 10,000; "
            "using recursive date partitions."
        )
        ids = get_partition(
            session, base_params, label,
            begin, end, limit, pause, pages_log, leaves_log
        )

    unique_ids = sorted(set(ids))
    duplicates = len(ids) - len(unique_ids)

    pd.DataFrame({"objectID": unique_ids}).to_csv(
        out / f"{label}_OBJECT_IDS.csv", index=False
    )
    pd.DataFrame(pages_log).to_csv(
        out / f"{label}_PAGE_AUDIT.csv", index=False
    )
    pd.DataFrame(leaves_log).to_csv(
        out / f"{label}_PARTITION_AUDIT.csv", index=False
    )

    reconciliation = {
        "query_label": label,
        "unpartitioned_api_root_total": raw_total,
        "sum_of_partition_api_totals": sum(x["api_total"] for x in leaves_log),
        "retrieved_ids_including_duplicates": len(ids),
        "unique_retrieved_ids": len(unique_ids),
        "duplicate_ids_removed": duplicates,
        "difference_root_vs_unique": raw_total - len(unique_ids),
        "root_reconciliation_passed": raw_total == len(unique_ids),
        "all_leaf_pages_complete": all(
            x["status"] == "PAGED" for x in leaves_log
        ),
        "leaf_partition_count": len(leaves_log)
    }
    return unique_ids, reconciliation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--department-id", type=int, default=None)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--pause", type=float, default=0.5)
    parser.add_argument("--min-date", type=int, default=-400000)
    parser.add_argument("--max-date", type=int, default=2026)
    parser.add_argument("--historical-cutoff", type=int, default=-343)
    args = parser.parse_args()

    if not 1 <= args.limit <= 500:
        raise ValueError("API v1.1 limit must be between 1 and 500.")
    if args.max_date <= args.min_date:
        raise ValueError("--max-date must exceed --min-date.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "MET-Egyptian-Art-Research/1.0"})

    department = args.department_id or department_id_for_egyptian_art(session)
    base = {"departmentId": department, "hasImages": "true"}
    print("Egyptian Art department:", department)

    all_ids, all_audit = run_inventory(
        session, base, "22_ALL_EGYPTIAN_IMAGE_OBJECTS",
        args.min_date, args.max_date, args.limit, args.pause, out
    )

    historical_end = min(args.historical_cutoff, args.max_date)
    historical_ids, historical_audit = run_inventory(
        session, base, "23_PRE_343_BCE_IMAGE_OBJECTS",
        args.min_date, historical_end, args.limit, args.pause, out
    )

    summary = {
        "endpoint": SEARCH,
        "department_id": department,
        "page_limit": args.limit,
        "date_partitioning": "recursive bisection; overlapping object intervals deduplicated",
        "all_images": all_audit,
        "historical_images": historical_audit,
        "all_image_object_ids": len(all_ids),
        "historical_image_object_ids": len(historical_ids),
        "legacy_v1_search_used": False,
        "warning": (
            "A mismatch between root total and partition union is retained as an audit flag. "
            "Do not call the inventory exhaustive unless reconciliation passes."
        )
    }
    with open(out / "24_IMAGE_INVENTORY_SUMMARY.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print("Inventory outputs:", out)


if __name__ == "__main__":
    main()
