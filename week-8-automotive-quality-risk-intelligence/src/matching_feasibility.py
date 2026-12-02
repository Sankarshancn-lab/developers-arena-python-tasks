"""
Automotive Quality Risk Intelligence

Cross-dataset matching feasibility assessment.

Evaluates vehicle and component compatibility
between complaints and recall campaigns.

No uncontrolled fuzzy matching is performed.
"""

import json
import pandas as pd

from config import (
    PROCESSED_DIR,
    REPORTS_DIR,
    DOCS_DIR,
)

from cleaning_utils import normalize_category


MATCH_LEVELS = {
    "L1_MAKE_MODEL": [
        "make",
        "model",
    ],

    "L2_VEHICLE_COHORT": [
        "make",
        "model",
        "model_year",
    ],

    "L3_COMPONENT_FAMILY": [
        "make",
        "model",
        "model_year",
        "component_family",
    ],

    "L4_EXACT_COMPONENT": [
        "make",
        "model",
        "model_year",
        "component",
    ],
}


def load_datasets():

    complaints = pd.read_parquet(
        PROCESSED_DIR /
        "complaints_cleaned.parquet",
        columns=[
            "complaint_id",
            "make",
            "model",
            "model_year",
            "complaint_received_date",
            "availability_date",
        ]
    )

    components = pd.read_parquet(
        PROCESSED_DIR /
        "complaint_components_harmonized.parquet",
        columns=[
            "complaint_id",
            "component",
            "component_family",
            "component_match_eligible",
        ]
    )

    recalls = pd.read_parquet(
        PROCESSED_DIR /
        "recall_vehicles_harmonized.parquet",
        columns=[
            "recall_campaign_id",
            "make",
            "model",
            "model_year",
            "component",
            "component_family",
            "component_match_eligible",
        ]
    )

    campaigns = pd.read_parquet(
        PROCESSED_DIR /
        "recall_campaigns.parquet",
        columns=[
            "recall_campaign_id",
            "recall_report_received_date",
        ]
    )

    complaint_records = components.merge(
        complaints,
        on="complaint_id",
        how="left",
        validate="many_to_one"
    )

    recall_records = recalls.merge(
        campaigns,
        on="recall_campaign_id",
        how="left",
        validate="many_to_one"
    )

    assert len(complaint_records) == len(components)

    assert len(recall_records) == len(recalls)

    for df in [
        complaint_records,
        recall_records
    ]:

        for col in ["make", "model", "component"]:

            df[col] = normalize_category(
                df[col]
            )

        for col in ["make", "model"]:

            df[col] = df[col].replace(
                [
                    "UNKNOWN",
                    "OTHER",
                    "UNSPECIFIED",
                    "N/A",
                    "NONE",
                ],
                pd.NA
            )

    return (
        complaint_records,
        recall_records,
        complaints,
        campaigns
    )


def prepare_level(
    complaints,
    recalls,
    keys
):

    complaint_subset = complaints.dropna(
        subset=keys
    ).copy()

    recall_subset = recalls.dropna(
        subset=keys
    ).copy()

    component_level = (
        "component_family" in keys
        or "component" in keys
    )

    if component_level:

        complaint_subset = complaint_subset.loc[
            complaint_subset[
                "component_match_eligible"
            ]
        ].copy()

        recall_subset = recall_subset.loc[
            recall_subset[
                "component_match_eligible"
            ]
        ].copy()

    return complaint_subset, recall_subset


def evaluate_level(
    level,
    keys,
    complaints,
    recalls,
    total_complaints,
    total_campaigns
):

    complaint_subset, recall_subset = (
        prepare_level(
            complaints,
            recalls,
            keys
        )
    )

    complaint_keys = (
        complaint_subset[keys]
        .drop_duplicates()
    )

    recall_keys = (
        recall_subset[keys]
        .drop_duplicates()
    )

    common_keys = complaint_keys.merge(
        recall_keys,
        on=keys,
        how="inner",
        validate="one_to_one"
    )

    matched_complaints = (
        complaint_subset.merge(
            common_keys,
            on=keys,
            how="inner",
            validate="many_to_one"
        )
    )

    matched_recalls = (
        recall_subset.merge(
            common_keys,
            on=keys,
            how="inner",
            validate="many_to_one"
        )
    )

    matched_complaint_count = (
        matched_complaints[
            "complaint_id"
        ].nunique()
    )

    matched_campaign_count = (
        matched_recalls[
            "recall_campaign_id"
        ].nunique()
    )

    relationship_coverage = (
        len(matched_complaints)
        / len(complaints)
        * 100
    )

    eligible_coverage = (
        len(matched_complaints)
        / len(complaint_subset)
        * 100
        if len(complaint_subset)
        else 0
    )

    complaint_coverage = (
        matched_complaint_count
        / total_complaints
        * 100
    )

    campaign_coverage = (
        matched_campaign_count
        / total_campaigns
        * 100
    )

    result = {
        "matching_level": level,

        "eligible_complaint_relationships":
            int(len(complaint_subset)),

        "eligible_recall_relationships":
            int(len(recall_subset)),

        "unique_complaint_keys":
            int(len(complaint_keys)),

        "unique_recall_keys":
            int(len(recall_keys)),

        "common_matching_keys":
            int(len(common_keys)),

        "matched_complaint_relationships":
            int(len(matched_complaints)),

        "matched_unique_complaints":
            int(matched_complaint_count),

        "matched_recall_campaigns":
            int(matched_campaign_count),

        "overall_relationship_coverage_percent":
            round(relationship_coverage, 2),

        "eligible_relationship_coverage_percent":
            round(eligible_coverage, 2),

        "unique_complaint_coverage_percent":
            round(complaint_coverage, 2),

        "recall_campaign_coverage_percent":
            round(campaign_coverage, 2),
    }

    print("\n" + "=" * 70)

    print(level)

    print("=" * 70)

    print("Matching keys:", keys)

    for name, value in result.items():

        if name == "matching_level":

            continue

        if isinstance(value, int):

            print(f"{name}: {value:,}")

        else:

            print(f"{name}: {value}")

    return result


def evaluate_temporal_feasibility(
    complaints,
    recalls,
    keys,
    level
):

    complaint_subset, recall_subset = (
        prepare_level(
            complaints,
            recalls,
            keys
        )
    )

    complaint_subset = complaint_subset.dropna(
        subset=["availability_date"]
    )

    # Earliest available complaint for each
    # compatible vehicle-component key.

    earliest_complaints = (
        complaint_subset.groupby(
            keys,
            as_index=False
        )
        .agg(
            earliest_complaint_date=(
                "availability_date",
                "min"
            )
        )
    )

    recall_keys = recall_subset[
        [
            "recall_campaign_id",
            "recall_report_received_date",
            *keys
        ]
    ].drop_duplicates()

    matched = recall_keys.merge(
        earliest_complaints,
        on=keys,
        how="inner",
        validate="many_to_one"
    )

    matched["days_before_recall"] = (
        matched["recall_report_received_date"]
        - matched["earliest_complaint_date"]
    ).dt.days

    # Positive values indicate complaints
    # available strictly before report receipt.

    preceding = matched.loc[
        matched["days_before_recall"].gt(0)
    ].copy()

    campaign_leads = (
        preceding.groupby(
            "recall_campaign_id",
            as_index=False
        )["days_before_recall"]
        .max()
    )

    report = {
        "matching_level": level,

        "matched_recall_campaigns":
            int(
                matched[
                    "recall_campaign_id"
                ].nunique()
            ),

        "campaigns_with_preceding_complaints":
            int(len(campaign_leads)),

        "campaigns_with_complaints_30_days_before":
            int(
                campaign_leads[
                    "days_before_recall"
                ].ge(30).sum()
            ),

        "campaigns_with_complaints_90_days_before":
            int(
                campaign_leads[
                    "days_before_recall"
                ].ge(90).sum()
            ),

        "campaigns_with_complaints_180_days_before":
            int(
                campaign_leads[
                    "days_before_recall"
                ].ge(180).sum()
            ),

        "median_earliest_complaint_lead_days":
            round(
                float(
                    campaign_leads[
                        "days_before_recall"
                    ].median()
                ),
                2
            )
            if len(campaign_leads)
            else None,
    }

    print("\n" + "=" * 70)

    print("TEMPORAL FEASIBILITY:", level)

    print("=" * 70)

    for key, value in report.items():

        print(f"{key}: {value}")

    return report


def audit_vehicle_names(
    complaints,
    recalls
):

    complaint_names = (
        complaints[
            ["make", "model"]
        ]
        .dropna()
        .drop_duplicates()
    )

    recall_names = (
        recalls[
            ["make", "model"]
        ]
        .dropna()
        .drop_duplicates()
    )

    comparison = complaint_names.merge(
        recall_names,
        on=["make", "model"],
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    comparison["matching_status"] = (
        comparison["_merge"]
        .map({
            "both": "COMMON",
            "left_only": "COMPLAINT_ONLY",
            "right_only": "RECALL_ONLY",
        })
    )

    comparison = comparison.drop(
        columns="_merge"
    )

    comparison.to_csv(
        DOCS_DIR /
        "vehicle_name_compatibility.csv",
        index=False
    )

    print("\nVEHICLE NAME COMPATIBILITY")

    print(
        comparison["matching_status"]
        .value_counts()
        .to_string()
    )

    return {
        str(key): int(value)
        for key, value in
        comparison["matching_status"]
        .value_counts().items()
    }


def main():

    print("=" * 70)

    print("CROSS-DATASET MATCHING FEASIBILITY")

    print("=" * 70)

    (
        complaints,
        recalls,
        complaint_entities,
        campaign_entities
    ) = load_datasets()

    total_complaints = len(
        complaint_entities
    )

    total_campaigns = len(
        campaign_entities
    )

    print(
        "\nUnique complaints:",
        f"{total_complaints:,}"
    )

    print(
        "Unique recall campaigns:",
        f"{total_campaigns:,}"
    )

    print(
        "Complaint relationships:",
        f"{len(complaints):,}"
    )

    print(
        "Recall relationships:",
        f"{len(recalls):,}"
    )

    results = []

    for level, keys in MATCH_LEVELS.items():

        result = evaluate_level(
            level,
            keys,
            complaints,
            recalls,
            total_complaints,
            total_campaigns
        )

        results.append(result)

    # Stricter matching should not increase
    # the number of matched complaints.

    counts = [
        result["matched_unique_complaints"]
        for result in results
    ]

    assert all(
        counts[i] >= counts[i + 1]
        for i in range(len(counts) - 1)
    ), "Unexpected matching hierarchy"

    print("\nMatching hierarchy checks passed.")

    temporal_results = []

    for level in [
        "L3_COMPONENT_FAMILY",
        "L4_EXACT_COMPONENT",
    ]:

        temporal = evaluate_temporal_feasibility(
            complaints,
            recalls,
            MATCH_LEVELS[level],
            level
        )

        temporal_results.append(temporal)

    vehicle_name_audit = audit_vehicle_names(
        complaints,
        recalls
    )

    pd.DataFrame(results).to_csv(
        REPORTS_DIR /
        "matching_feasibility_summary.csv",
        index=False
    )

    pd.DataFrame(temporal_results).to_csv(
        REPORTS_DIR /
        "temporal_feasibility_summary.csv",
        index=False
    )

    report = {
        "total_unique_complaints":
            total_complaints,

        "total_recall_campaigns":
            total_campaigns,

        "matching_levels":
            results,

        "temporal_feasibility":
            temporal_results,

        "vehicle_name_compatibility":
            vehicle_name_audit,
    }

    report_path = (
        REPORTS_DIR /
        "matching_feasibility_report.json"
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
        REPORTS_DIR /
        "matching_feasibility_summary.csv"
    )

    print(
        REPORTS_DIR /
        "temporal_feasibility_summary.csv"
    )

    print(
        DOCS_DIR /
        "vehicle_name_compatibility.csv"
    )

    print(report_path)

    print(
        "\nMATCHING FEASIBILITY AUDIT COMPLETED"
    )


if __name__ == "__main__":
    main()