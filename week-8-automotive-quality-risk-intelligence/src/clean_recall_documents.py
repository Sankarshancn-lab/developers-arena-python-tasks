"""
Automotive Quality Risk Intelligence

Supplementary recall document preparation
and campaign identifier compatibility audit.
"""

import json
import pandas as pd

from config import PROCESSED_DIR, REPORTS_DIR
from data_loader import load_recall_documents

from cleaning_utils import (
    clean_text,
    normalize_category,
    normalize_campaign_id,
    clean_model_year,
)


def main():

    print("=" * 70)
    print("RECALL DOCUMENT PREPARATION")
    print("=" * 70)

    chunks = []
    total = 0

    for chunk in load_recall_documents():

        total += len(chunk)
        chunks.append(chunk)

        print(
            f"\rScanned {total:,} records",
            end="",
            flush=True
        )

    print()

    df = pd.concat(
        chunks,
        ignore_index=True
    )

    del chunks

    df = df.rename(columns={
        "NHTSA ID": "document_campaign_id",
        "DOCUMENT NAME": "document_name",
        "MAKE": "make",
        "MODEL": "model",
        "MODEL YEAR": "model_year",
        "SUMMARY": "document_summary",
    })

    df["document_campaign_id"] = (
        normalize_campaign_id(
            df["document_campaign_id"]
        )
    )

    for col in ["make", "model"]:

        df[col] = normalize_category(df[col])

    for col in [
        "document_name",
        "document_summary"
    ]:

        df[col] = clean_text(df[col])

    df["model_year"] = clean_model_year(
        df["model_year"]
    )

    print("\nDOCUMENT DATASET OVERVIEW")

    print(f"Raw records: {len(df):,}")

    print(
        "Unique document campaign IDs:",
        df["document_campaign_id"].nunique()
    )

    print(
        "Unique document names:",
        df["document_name"].nunique()
    )

    raw_count = len(df)

    df = df.drop_duplicates().reset_index(
        drop=True
    )

    print(
        "Exact duplicate records removed:",
        raw_count - len(df)
    )

    print(
        "Missing model years:",
        int(df["model_year"].isna().sum())
    )

    # Separate document content from
    # document-vehicle relationships.

    document_keys = [
        "document_campaign_id",
        "document_name"
    ]

    documents = df[
        [
            *document_keys,
            "document_summary"
        ]
    ].drop_duplicates()

    vehicles = df[
        [
            *document_keys,
            "make",
            "model",
            "model_year"
        ]
    ].drop_duplicates()

    # Check whether the same document key
    # has multiple summary variants.

    variants = (
        documents.groupby(document_keys)
        ["document_summary"]
        .nunique(dropna=True)
    )

    summary_conflicts = int(
        variants.gt(1).sum()
    )

    print(
        "Document keys with multiple summaries:",
        summary_conflicts
    )

    recalls = pd.read_parquet(
        PROCESSED_DIR /
        "recall_campaigns.parquet",
        columns=["recall_campaign_id"]
    )

    recall_ids = recalls[
        "recall_campaign_id"
    ].astype("string")

    document_ids = (
        df["document_campaign_id"]
        .dropna()
        .drop_duplicates()
    )

    print("\nCAMPAIGN IDENTIFIER FORMATS")

    print("\nDocument ID lengths:")

    print(
        document_ids.str.len()
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nRecall ID lengths:")

    print(
        recall_ids.str.len()
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nSample document IDs:")

    print(document_ids.head(10).tolist())

    print("\nSample recall IDs:")

    print(recall_ids.head(10).tolist())

    # Exact campaign identifier matching.

    exact_matches = document_ids.loc[
        document_ids.isin(recall_ids)
    ]

    print("\nCAMPAIGN MATCHING AUDIT")

    print(
        "Exact identifier matches:",
        len(exact_matches)
    )

    # Test six-character campaign prefixes.
    # Do not treat ambiguous prefixes as
    # confirmed campaign matches.

    recall_prefixes = recalls.copy()

    recall_prefixes["campaign_prefix"] = (
        recall_ids.str.slice(0, 6)
    )

    prefix_counts = (
        recall_prefixes.groupby(
            "campaign_prefix"
        )["recall_campaign_id"]
        .nunique()
    )

    ambiguous_prefixes = prefix_counts.loc[
        prefix_counts.gt(1)
    ]

    unique_prefixes = prefix_counts.loc[
        prefix_counts.eq(1)
    ].index

    prefix_matches = document_ids.loc[
        document_ids.str.fullmatch(
            r"\d{2}[A-Z]\d{3}",
            na=False
        )
        & document_ids.isin(unique_prefixes)
    ]

    print(
        "Unique six-character prefix candidates:",
        len(prefix_matches)
    )

    print(
        "Ambiguous recall prefixes:",
        len(ambiguous_prefixes)
    )

    # Preserve document data independently.
    # Campaign links remain provisional
    # until matching rules are reviewed.

    assert not documents.duplicated().any()

    assert not vehicles.duplicated().any()

    document_index = pd.MultiIndex.from_frame(
        documents[document_keys]
        .drop_duplicates()
    )

    vehicle_index = pd.MultiIndex.from_frame(
        vehicles[document_keys]
    )

    assert vehicle_index.isin(
        document_index
    ).all()

    documents.to_parquet(
        PROCESSED_DIR /
        "recall_documents.parquet",
        index=False
    )

    vehicles.to_parquet(
        PROCESSED_DIR /
        "recall_document_vehicles.parquet",
        index=False
    )

    report = {
        "raw_records": int(raw_count),

        "cleaned_records": int(len(df)),

        "exact_duplicates_removed": int(
            raw_count - len(df)
        ),

        "unique_document_campaign_ids": int(
            document_ids.nunique()
        ),

        "unique_document_names": int(
            df["document_name"].nunique()
        ),

        "document_content_records": int(
            len(documents)
        ),

        "document_vehicle_relationships": int(
            len(vehicles)
        ),

        "document_summary_conflicts":
            summary_conflicts,

        "exact_campaign_matches": int(
            len(exact_matches)
        ),

        "unique_prefix_match_candidates": int(
            len(prefix_matches)
        ),

        "ambiguous_recall_prefixes": int(
            len(ambiguous_prefixes)
        ),

        "missing_model_year_records": int(
            df["model_year"].isna().sum()
        ),
    }

    report_path = (
        REPORTS_DIR /
        "recall_document_cleaning_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\nCLEANING SUMMARY")

    for key, value in report.items():

        print(f"{key}: {value:,}")

    print("\nOUTPUT FILES")

    print(
        PROCESSED_DIR /
        "recall_documents.parquet"
    )

    print(
        PROCESSED_DIR /
        "recall_document_vehicles.parquet"
    )

    print(report_path)

    print("\nRECALL DOCUMENT PREPARATION COMPLETED")


if __name__ == "__main__":
    main()