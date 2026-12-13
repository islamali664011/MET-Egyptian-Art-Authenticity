#!/usr/bin/env python3
"""
Temporal/reproduction audit for the pre-343 BCE Egyptian Art candidates.

This is an auditable rule-based screen, not an authenticity decision.
All records remain in the output; flagged records are separated for review.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def locate(df, *names, required=False):
    norm = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in df.columns}
    for name in names:
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        if key in norm:
            return norm[key]
    if required:
        raise KeyError(f"Missing columns {names}")
    return None


def text_column(df, column):
    if column is None:
        return pd.Series("", index=df.index, dtype=str)
    return df[column].fillna("").astype(str)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--main-cutoff", type=int, default=343)
    args = parser.parse_args()

    source = pd.read_csv(args.input, low_memory=False, dtype=str)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    title = text_column(source, locate(source, "Title", "title"))
    name = text_column(source, locate(source, "Object Name", "objectName"))
    medium = text_column(source, locate(source, "Medium", "medium"))
    date = text_column(source, locate(source, "Object Date", "objectDate"))
    period = text_column(source, locate(source, "Period", "period"))
    dynasty = text_column(source, locate(source, "Dynasty", "dynasty"))

    descriptive = (title + " " + name + " " + medium).str.casefold()
    date_text = date.str.casefold()
    period_text = period.str.casefold()

    explicit_facsimile = descriptive.str.contains(
        r"\bfacsimil(?:e|es)\b", regex=True, na=False
    )

    # A modern creation date is a reason for review, but not proof that
    # the object is inauthentic. Date phrases may also mention originals.
    modern_year = date_text.str.contains(
        r"\b(?:18|19|20)\d{2}\b", regex=True, na=False
    )
    twentieth_century = period_text.str.contains(
        r"twentieth century|20th century", regex=True, na=False
    )
    reproduction_terms = descriptive.str.contains(
        r"\breproduct(?:ion|ive|ions)?\b|\bcopy\b|\bcast\b|\bimpression\b|\breplica(?:ted)?\b",
        regex=True,
        na=False
    )
    explicitly_ancient_replication = (
        descriptive.str.contains(r"\breplicat(?:ed|ion)\b", regex=True, na=False)
        & descriptive.str.contains(r"\bancient\b", regex=True, na=False)
    )

    original_period_label = period_text.str.contains(
        r"original\s*:", regex=True, na=False
    ) | date_text.str.contains(
        r"original\s*(?:ca\.?|circa)?\s*.*\b(?:bce|b\.c\.|bc)\b",
        regex=True,
        na=False
    )

    out_df = source.copy()
    out_df["audit_modern_date"] = modern_year
    out_df["audit_twentieth_century_period"] = twentieth_century
    out_df["audit_explicit_facsimile"] = explicit_facsimile
    out_df["audit_reproduction_terms"] = reproduction_terms
    out_df["audit_ancient_replication"] = explicitly_ancient_replication
    out_df["audit_original_period_label"] = original_period_label

    classification = []
    for idx in out_df.index:
        if bool(explicitly_ancient_replication.loc[idx]):
            label = "ANCIENT_REPLICATED_OBJECT_KEEP"
        elif bool(explicit_facsimile.loc[idx]):
            label = "EXPLICIT_FACSIMILE_SEPARATE"
        elif bool(modern_year.loc[idx] or twentieth_century.loc[idx]):
            label = "MODERN_DATED_OBJECT_REVIEW"
        elif bool(reproduction_terms.loc[idx]):
            label = "REPRODUCTION_TERMS_REVIEW"
        else:
            label = "REFERENCE_CANDIDATE_NO_FLAG"
        classification.append(label)

    out_df["temporal_classification"] = classification

    outputs = {
        "15_FULL_TEMPORAL_CLASSIFICATION.csv": out_df,
        "16_EXPLICIT_FACSIMILES.csv": out_df[
            out_df["temporal_classification"] == "EXPLICIT_FACSIMILE_SEPARATE"
        ],
        "17_MODERN_DATED_REVIEW.csv": out_df[
            out_df["temporal_classification"] == "MODERN_DATED_OBJECT_REVIEW"
        ],
        "18_ANCIENT_REPLICATION_KEEP.csv": out_df[
            out_df["temporal_classification"] == "ANCIENT_REPLICATED_OBJECT_KEEP"
        ],
        "19_OTHER_REPRODUCTION_REVIEW.csv": out_df[
            out_df["temporal_classification"] == "REPRODUCTION_TERMS_REVIEW"
        ],
        "20_REFERENCE_CANDIDATES_PENDING_VALIDATION.csv": out_df[
            out_df["temporal_classification"] == "REFERENCE_CANDIDATE_NO_FLAG"
        ]
    }

    for filename, frame in outputs.items():
        frame.to_csv(out / filename, index=False)

    counts = out_df["temporal_classification"].value_counts().to_dict()
    pd.DataFrame(
        [{"temporal_classification": k, "count": int(v)} for k, v in counts.items()]
    ).to_csv(out / "21_TEMPORAL_CLASSIFICATION_SUMMARY.csv", index=False)

    print("Records audited:", len(out_df))
    print("Classification counts:", counts)
    print("No records were deleted.")
    print("All flagged records require human review.")
    print("Output:", out)


if __name__ == "__main__":
    main()
