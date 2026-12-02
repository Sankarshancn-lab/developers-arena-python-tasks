"""
Automotive Quality Risk Intelligence

Component taxonomy and vocabulary audit.

Extracts component terminology from complaints,
recalls and investigations before harmonization.
"""

import json
import pandas as pd

from config import (
    PROCESSED_DIR,
    REPORTS_DIR,
    DOCS_DIR,
)

from cleaning_utils import normalize_category


DATASETS = {
    "complaints": {
        "file": "complaint_components.parquet",
        "id": "complaint_id",
    },

    "recalls": {
        "file": "recall_vehicles.parquet",
        "id": "recall_campaign_id",
    },

    "investigations": {
        "file": "investigation_vehicles.parquet",
        "id": "investigation_id",
    },
}


def load_component_vocabulary(
    source,
    settings
):

    id_column = settings["id"]

    df = pd.read_parquet(
        PROCESSED_DIR / settings["file"],
        columns=[
            id_column,
            "component",
        ]
    )

    df["component"] = normalize_category(
        df["component"]
    )

    total_records = len(df)

    missing_components = int(
        df["component"].isna().sum()
    )

    valid = df.dropna(
        subset=["component"]
    ).copy()

    vocabulary = (
        valid.groupby("component")
        .agg(
            relationship_count=(
                id_column,
                "size"
            ),

            unique_entity_count=(
                id_column,
                "nunique"
            ),
        )
        .reset_index()
        .sort_values(
            "relationship_count",
            ascending=False
        )
    )

    vocabulary.insert(
        0,
        "source",
        source
    )

    vocabulary["component_root"] = (
        vocabulary["component"]
        .str.split(":", n=1)
        .str[0]
        .str.strip()
    )

    print("\n" + "=" * 70)

    print(source.upper())

    print("=" * 70)

    print(
        f"Total relationship records: "
        f"{total_records:,}"
    )

    print(
        f"Missing component records: "
        f"{missing_components:,}"
    )

    print(
        f"Unique component labels: "
        f"{len(vocabulary):,}"
    )

    print(
        "Unique component roots:",
        vocabulary[
            "component_root"
        ].nunique()
    )

    print("\nTOP 20 COMPONENT LABELS")

    print(
        vocabulary[
            [
                "component",
                "relationship_count",
                "unique_entity_count",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )

    print("\nCOMPONENT ROOTS")

    roots = (
        vocabulary.groupby(
            "component_root"
        )["relationship_count"]
        .sum()
        .sort_values(ascending=False)
    )

    print(roots.to_string())

    summary = {
        "total_relationship_records":
            int(total_records),

        "missing_component_records":
            missing_components,

        "unique_component_labels":
            int(len(vocabulary)),

        "unique_component_roots":
            int(
                vocabulary[
                    "component_root"
                ].nunique()
            ),
    }

    return vocabulary, summary


def main():

    print("=" * 70)
    print("COMPONENT TAXONOMY AUDIT")
    print("=" * 70)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    DOCS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    vocabularies = {}

    summaries = {}

    for source, settings in DATASETS.items():

        vocabulary, summary = (
            load_component_vocabulary(
                source,
                settings
            )
        )

        vocabularies[source] = vocabulary

        summaries[source] = summary

    # Combine all source vocabularies.

    combined = pd.concat(
        vocabularies.values(),
        ignore_index=True
    )

    combined.to_csv(
        DOCS_DIR /
        "component_vocabulary.csv",
        index=False
    )

    # Identify exact terminology overlap.

    complaint_labels = set(
        vocabularies["complaints"]
        ["component"]
    )

    recall_labels = set(
        vocabularies["recalls"]
        ["component"]
    )

    investigation_labels = set(
        vocabularies["investigations"]
        ["component"]
    )

    all_labels = (
        complaint_labels
        | recall_labels
        | investigation_labels
    )

    exact_complaint_recall = (
        complaint_labels & recall_labels
    )

    exact_complaint_investigation = (
        complaint_labels
        & investigation_labels
    )

    common_all_sources = (
        complaint_labels
        & recall_labels
        & investigation_labels
    )

    print("\n" + "=" * 70)

    print("CROSS-DATASET TERMINOLOGY OVERLAP")

    print("=" * 70)

    print(
        "Total distinct component labels:",
        len(all_labels)
    )

    print(
        "Exact complaint-recall label matches:",
        len(exact_complaint_recall)
    )

    print(
        "Exact complaint-investigation matches:",
        len(exact_complaint_investigation)
    )

    print(
        "Labels common to all three sources:",
        len(common_all_sources)
    )

    # Create a complete vocabulary comparison.

    comparison = pd.DataFrame({
        "component": sorted(all_labels)
    })

    comparison["in_complaints"] = (
        comparison["component"]
        .isin(complaint_labels)
    )

    comparison["in_recalls"] = (
        comparison["component"]
        .isin(recall_labels)
    )

    comparison["in_investigations"] = (
        comparison["component"]
        .isin(investigation_labels)
    )

    comparison["component_root"] = (
        comparison["component"]
        .str.split(":", n=1)
        .str[0]
        .str.strip()
    )

    # Leave mapping decisions blank
    # until vocabulary inspection.

    comparison["component_family"] = ""

    comparison["mapping_status"] = (
        "PENDING_REVIEW"
    )

    comparison.to_csv(
        DOCS_DIR /
        "component_mapping_template.csv",
        index=False
    )

    # Evaluate complaint coverage under
    # exact component matching.

    complaints = vocabularies["complaints"]

    matched_relationships = int(
        complaints.loc[
            complaints["component"]
            .isin(recall_labels),
            "relationship_count"
        ].sum()
    )

    total_relationships = summaries[
        "complaints"
    ]["total_relationship_records"]

    exact_coverage = (
        matched_relationships
        / total_relationships
        * 100
        if total_relationships else 0
    )

    print(
        "\nComplaint relationships with "
        "exact recall component terminology:",
        f"{matched_relationships:,}"
    )

    print(
        "Exact terminology coverage:",
        f"{exact_coverage:.2f}%"
    )

    report = {
        "source_summaries": summaries,

        "total_distinct_component_labels":
            len(all_labels),

        "exact_complaint_recall_labels":
            len(exact_complaint_recall),

        "exact_complaint_investigation_labels":
            len(exact_complaint_investigation),

        "common_labels_all_sources":
            len(common_all_sources),

        "complaint_relationships_with_exact_recall_label":
            matched_relationships,

        "exact_terminology_coverage_percent":
            round(exact_coverage, 2),
    }

    report_path = (
        REPORTS_DIR /
        "component_taxonomy_audit.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nOUTPUT FILES")

    print(
        DOCS_DIR /
        "component_vocabulary.csv"
    )

    print(
        DOCS_DIR /
        "component_mapping_template.csv"
    )

    print(report_path)

    print("\nCOMPONENT TAXONOMY AUDIT COMPLETED")


if __name__ == "__main__":
    main()