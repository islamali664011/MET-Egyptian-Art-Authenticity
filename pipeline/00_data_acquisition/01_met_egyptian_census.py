#!/usr/bin/env python3
"""
The Met Egyptian Art census.

Reconstructed, maintainable implementation based on the reported project
outputs. It downloads the official Open Access CSV, discovers the Egyptian
Art department ID from the live API, filters the department, reconciles IDs,
and produces historical/geographical census tables.

The script does not claim to recreate the unavailable original Kaggle cell
byte-for-byte. It writes derived outputs only and never deletes source data.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm

API = "https://collectionapi.metmuseum.org/public/collection/v1"
CSV_URL = (
    "https://media.githubusercontent.com/media/"
    "metmuseum/openaccess/master/MetObjects.csv"
)
TIMEOUT = (30, 180)


def request_json(url: str, params: dict | None = None, retries: int = 6) -> dict:
    for attempt in range(retries):
        try:
            response = requests.get(url, params=params, timeout=TIMEOUT)
            if response.status_code == 403:
                raise RuntimeError(
                    "The Met API returned HTTP 403. Stop and retry later; "
                    "do not rotate IPs or bypass access controls."
                )
            if response.status_code == 429 or response.status_code >= 500:
                wait = min(60, 2 ** attempt)
                print(f"HTTP {response.status_code}; retrying in {wait}s")
                time.sleep(wait)
                continue
            response.raise_for_status()
            return response.json()
        except (requests.Timeout, requests.ConnectionError):
            if attempt == retries - 1:
                raise
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"Could not retrieve JSON: {url}")


def download_stream(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 100_000_000:
        print(f"Reusing existing CSV: {destination}")
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=TIMEOUT) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with open(temporary, "wb") as output, tqdm(
            total=total or None, unit="B", unit_scale=True, desc="MetObjects.csv"
        ) as progress:
            for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    output.write(chunk)
                    progress.update(len(chunk))
    temporary.replace(destination)


def norm_columns(frame: pd.DataFrame) -> dict[str, str]:
    return {
        re.sub(r"[^a-z0-9]", "", str(column).lower()): column
        for column in frame.columns
    }


def find_column(frame: pd.DataFrame, *names: str) -> str:
    columns = norm_columns(frame)
    for name in names:
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if key in columns:
            return columns[key]
    raise KeyError(f"Missing one of columns {names}; got {list(frame.columns)}")


def optional_column(frame: pd.DataFrame, *names: str) -> str | None:
    try:
        return find_column(frame, *names)
    except KeyError:
        return None


def discover_department_id() -> int:
    data = request_json(f"{API}/departments")
    departments = data.get("departments", [])
    for department in departments:
        if str(department.get("displayName", "")).strip().casefold() == "egyptian art":
            return int(department["departmentId"])
    raise RuntimeError("Egyptian Art department not found in /departments.")


def fetch_department_ids(department_id: int) -> set[str]:
    data = request_json(
        f"{API}/objects",
        params={"departmentIds": department_id}
    )
    ids = data.get("objectIDs") or []
    return {str(int(x)) for x in ids if x is not None}


def geography_status(row: pd.Series, fields: dict[str, str | None]) -> str:
    def value(key: str) -> str:
        column = fields.get(key)
        return str(row.get(column, "") if column else "").strip().casefold()

    country = value("country")
    other_geo = " ".join(
        value(k) for k in ("country", "region", "subregion", "locale",
                           "city", "state", "county", "locus", "excavation")
    )

    egypt = bool(re.search(r"\begypt(?:ian)?\b", other_geo))
    sudan_nubia = bool(re.search(r"\b(sudan|nubia|nubian|kush|kushite)\b", other_geo))

    if egypt and sudan_nubia:
        return "EGYPT_AND_SUDAN_NUBIA"
    if egypt:
        return "EGYPT"
    if sudan_nubia:
        return "SUDAN_NUBIA_KUSH"
    if country or any(value(k) for k in ("region", "subregion", "locale", "city", "state", "county")):
        return "OTHER_RECORDED_GEOGRAPHY"
    return "GEO_NOT_RECORDED"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", default="/kaggle/working/MET_EGYPTIAN_CENSUS_BULK")
    parser.add_argument("--csv", default="")
    parser.add_argument("--department-id", type=int, default=None)
    parser.add_argument("--cutoff-bce", type=int, default=343)
    parser.add_argument("--alternative-cutoff-bce", type=int, default=332)
    parser.add_argument("--skip-api", action="store_true")
    args = parser.parse_args()

    out = Path(args.workdir)
    raw_dir = out / "00_RAW"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv) if args.csv else raw_dir / "MetObjects.csv"

    print("=" * 72)
    print("THE MET - EGYPTIAN ART COLLECTION CENSUS")
    print("=" * 72)

    if not csv_path.exists():
        download_stream(CSV_URL, csv_path)

    department_id = args.department_id or discover_department_id()
    print("Egyptian Art department ID:", department_id)

    if args.skip_api:
        api_ids: set[str] = set()
    else:
        api_ids = fetch_department_ids(department_id)
        pd.DataFrame({"objectID": sorted(api_ids)}).to_csv(
            out / "00_API_EGYPTIAN_DEPARTMENT_IDS.csv", index=False
        )

    # The CSV is large; process in chunks rather than loading all 500k+ rows.
    chunks: list[pd.DataFrame] = []
    total_rows = 0
    for chunk in pd.read_csv(csv_path, dtype=str, low_memory=False, chunksize=50_000):
        total_rows += len(chunk)
        dept_col = find_column(chunk, "Department", "department")
        selected = chunk[
            chunk[dept_col].fillna("").str.strip().str.casefold() == "egyptian art"
        ].copy()
        if not selected.empty:
            chunks.append(selected)

    if not chunks:
        raise RuntimeError("No Egyptian Art records found in MetObjects.csv.")

    egyptian = pd.concat(chunks, ignore_index=True)
    id_col = find_column(egyptian, "Object ID", "objectID")
    egyptian[id_col] = egyptian[id_col].astype(str).str.strip()
    egyptian = egyptian.drop_duplicates(subset=[id_col], keep="first")
    egyptian = egyptian.rename(columns={id_col: "objectID"})

    # Preserve the official CSV values and all its columns.
    egyptian.to_csv(out / "01_ALL_EGYPTIAN_ART_OBJECTS.csv", index=False)

    if not args.skip_api:
        csv_ids = set(egyptian["objectID"].dropna().astype(str))
        reconciliation = pd.DataFrame([{
            "metric": "API reported objects",
            "count": len(api_ids)
        }, {
            "metric": "Unique API Object IDs",
            "count": len(api_ids)
        }, {
            "metric": "Unique Egyptian Art CSV records",
            "count": len(csv_ids)
        }, {
            "metric": "IDs present in both sources",
            "count": len(api_ids & csv_ids)
        }, {
            "metric": "API IDs absent from CSV",
            "count": len(api_ids - csv_ids)
        }, {
            "metric": "CSV IDs absent from API",
            "count": len(csv_ids - api_ids)
        }])
        reconciliation.to_csv(
            out / "10_API_CSV_RECONCILIATION.csv", index=False
        )

    begin_col = find_column(egyptian, "Object Begin Date", "objectBeginDate")
    end_col = find_column(egyptian, "Object End Date", "objectEndDate")
    begin = pd.to_numeric(egyptian[begin_col], errors="coerce")
    end = pd.to_numeric(egyptian[end_col], errors="coerce")

    cutoff = -abs(args.cutoff_bce)
    alternative_cutoff = -abs(args.alternative_cutoff_bce)

    dated = begin.notna() & end.notna()
    # Conservative interval rule: both machine-readable endpoints must
    # fall before the cutoff. Intervals touching/crossing the boundary
    # are kept in a separate review table.
    before = dated & (begin <= cutoff) & (end <= cutoff)
    crossing = dated & (begin <= cutoff) & (end > cutoff)
    partial = begin.isna() | end.isna()

    before_df = egyptian.loc[before].copy()
    before_df.to_csv(out / "02_ALL_OBJECTS_BEFORE_343_BCE.csv", index=False)

    alt_before = dated & (begin <= alternative_cutoff) & (end <= alternative_cutoff)
    egyptian.loc[alt_before].to_csv(
        out / "07_OBJECTS_BEFORE_332_BCE.csv", index=False
    )

    boundary = egyptian.loc[crossing | partial].copy()
    boundary.to_csv(out / "06_DATE_BOUNDARY_AND_PARTIAL_REVIEW.csv", index=False)

    geo_fields = {
        key: optional_column(egyptian, *names)
        for key, names in {
            "country": ("Country", "country"),
            "region": ("Region", "region"),
            "subregion": ("Subregion", "subregion"),
            "locale": ("Locale", "locale"),
            "city": ("City", "city"),
            "state": ("State", "state"),
            "county": ("County", "county"),
            "locus": ("Locus", "locus"),
            "excavation": ("Excavation", "excavation")
        }.items()
    }

    geography = before_df.apply(
        lambda row: geography_status(row, geo_fields), axis=1
    )
    before_df = before_df.copy()
    before_df["geography_status"] = geography.values

    confirmed = before_df[
        before_df["geography_status"].isin(
            ["EGYPT", "SUDAN_NUBIA_KUSH", "EGYPT_AND_SUDAN_NUBIA"]
        )
    ]
    no_geo = before_df[
        before_df["geography_status"] == "GEO_NOT_RECORDED"
    ]
    other_geo = before_df[
        before_df["geography_status"] == "OTHER_RECORDED_GEOGRAPHY"
    ]

    confirmed.to_csv(out / "03_EGYPT_SUDAN_NUBIA_CONFIRMED.csv", index=False)
    no_geo.to_csv(out / "04_GEOGRAPHY_NOT_RECORDED.csv", index=False)
    other_geo.to_csv(out / "05_OTHER_GEOGRAPHY_REVIEW.csv", index=False)

    period_col = optional_column(egyptian, "Period", "period")
    dynasty_col = optional_column(egyptian, "Dynasty", "dynasty")
    breakdown_frames = []
    if period_col:
        temp = egyptian[period_col].fillna("[NOT RECORDED]").value_counts().rename_axis("value").reset_index(name="count")
        temp.insert(0, "field", "period")
        breakdown_frames.append(temp)
    if dynasty_col:
        temp = egyptian[dynasty_col].fillna("[NOT RECORDED]").value_counts().rename_axis("value").reset_index(name="count")
        temp.insert(0, "field", "dynasty")
        breakdown_frames.append(temp)
    if breakdown_frames:
        pd.concat(breakdown_frames, ignore_index=True).to_csv(
            out / "08_PERIOD_DYNASTY_BREAKDOWN.csv", index=False
        )

    summary = [
        ("The Met API reported objects", len(api_ids) if not args.skip_api else None),
        ("Unique Egyptian Art CSV records", len(egyptian)),
        (f"Records with both dates before {args.cutoff_bce} BCE", int(before.sum())),
        ("Confirmed Egypt/Sudan/Nubia before cutoff", len(confirmed)),
        ("Geography not recorded before cutoff", len(no_geo)),
        ("Other recorded geography before cutoff", len(other_geo)),
        (f"Date intervals crossing {args.cutoff_bce} BCE", int(crossing.sum())),
        ("Partial or missing machine-readable dates", int(partial.sum())),
        (f"Records with both dates before {args.alternative_cutoff_bce} BCE", int(alt_before.sum())),
        ("Total source rows scanned", total_rows)
    ]
    pd.DataFrame(summary, columns=["metric", "count"]).to_csv(
        out / "09_FINAL_CENSUS_SUMMARY.csv", index=False
    )

    print("\nCENSUS COMPLETED")
    for key, value in summary:
        print(f"{key}: {value}")
    print("Output directory:", out)


if __name__ == "__main__":
    main()
