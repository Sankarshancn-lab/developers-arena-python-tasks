"""
Automotive Quality Risk Intelligence

Prepare reusable analytical tables for
exploratory and advanced analytics.
"""

import json
import pandas as pd

from config import PROCESSED_DIR, REPORTS_DIR


def main():

    print("=" * 70)
    print("ANALYTICAL DATA PREPARATION")
    print("=" * 70)

    complaints = pd.read_parquet(
        PROCESSED_DIR / "complaints_cleaned.parquet"
    )

    components = pd.read_parquet(
        PROCESSED_DIR /
        "complaint_components_harmonized.parquet"
    )

    recalls = pd.read_parquet(
        PROCESSED_DIR / "recall_campaigns.parquet"
    )

    recall_vehicles = pd.read_parquet(
        PROCESSED_DIR /
        "recall_vehicles_harmonized.parquet"
    )

    print("\nSOURCE DATASETS")

    print(f"Complaints: {len(complaints):,}")
    print(f"Complaint components: {len(components):,}")
    print(f"Recall campaigns: {len(recalls):,}")
    print(f"Recall relationships: {len(recall_vehicles):,}")

    # Validate source keys.

    assert complaints["complaint_id"].is_unique

    assert recalls["recall_campaign_id"].is_unique

    assert components["complaint_id"].isin(
        complaints["complaint_id"]
    ).all()

    assert recall_vehicles["recall_campaign_id"].isin(
        recalls["recall_campaign_id"]
    ).all()

    # One row per complaint-component family.

    complaint_families = components[
        [
            "complaint_id",
            "component_family",
            "component_match_eligible",
        ]
    ].drop_duplicates()

    assert not complaint_families.duplicated(
        subset=[
            "complaint_id",
            "component_family"
        ]
    ).any()

    complaint_fields = [
        "complaint_id",
        "manufacturer",
        "make",
        "model",
        "model_year",
        "complaint_received_date",
        "availability_date",
        "reported_crash",
        "reported_fire",
        "reported_injuries",
        "reported_deaths",
        "reported_severe_outcome",
    ]

    complaint_families = complaint_families.merge(
        complaints[complaint_fields],
        on="complaint_id",
        how="left",
        validate="many_to_one"
    )

    complaint_families["complaint_year"] = (
        complaint_families[
            "complaint_received_date"
        ].dt.year
    )

    complaint_families["complaint_month"] = (
        complaint_families[
            "complaint_received_date"
        ].dt.to_period("M").astype(str)
    )

    complaint_families["availability_month"] = (
        complaint_families[
            "availability_date"
        ].dt.to_period("M").astype(str)
    )

    # One row per recall campaign-component family.

    recall_families = recall_vehicles[
        [
            "recall_campaign_id",
            "component_family",
            "component_match_eligible",
        ]
    ].drop_duplicates()

    assert not recall_families.duplicated(
        subset=[
            "recall_campaign_id",
            "component_family"
        ]
    ).any()

    recall_families = recall_families.merge(
        recalls[
            [
                "recall_campaign_id",
                "reporting_manufacturer",
                "recall_report_received_date",
                "potential_units_affected",
                "recall_initiated_by",
            ]
        ],
        on="recall_campaign_id",
        how="left",
        validate="many_to_one"
    )

    recall_families["recall_year"] = (
        recall_families[
            "recall_report_received_date"
        ].dt.year
    )

    recall_families["recall_month"] = (
        recall_families[
            "recall_report_received_date"
        ].dt.to_period("M").astype(str)
    )

    # Annual complaint metrics.
    # Use the unique complaint table to avoid
    # counting the same complaint multiple times.

    complaints["analysis_year"] = (
        complaints[
            "complaint_received_date"
        ].dt.year
    )

    annual_complaints = (
        complaints.groupby("analysis_year")
        .agg(
            total_complaints=(
                "complaint_id", "nunique"
            ),
            reported_crash_complaints=(
                "reported_crash",
                lambda x: x.eq(1).sum()
            ),
            reported_fire_complaints=(
                "reported_fire",
                lambda x: x.eq(1).sum()
            ),
            reported_injury_complaints=(
                "reported_injuries",
                lambda x: x.gt(0).sum()
            ),
            reported_fatality_complaints=(
                "reported_deaths",
                lambda x: x.gt(0).sum()
            ),
            severe_outcome_complaints=(
                "reported_severe_outcome",
                lambda x: x.eq(1).sum()
            ),
            known_severity_complaints=(
                "reported_severe_outcome",
                "count"
            ),
        )
        .reset_index()
    )

    annual_complaints[
        "severe_outcome_percent"
    ] = (
        annual_complaints[
            "severe_outcome_complaints"
        ]
        / annual_complaints[
            "known_severity_complaints"
        ].replace(0, float("nan"))
        * 100
    ).round(2)

    annual_complaints[
        "complaint_yoy_growth_percent"
    ] = (
        annual_complaints[
            "total_complaints"
        ].pct_change() * 100
    ).round(2)

    # Annual recall metrics.

    recalls["analysis_year"] = (
        recalls[
            "recall_report_received_date"
        ].dt.year
    )

    annual_recalls = (
        recalls.groupby("analysis_year")
        .agg(
            total_recall_campaigns=(
                "recall_campaign_id",
                "nunique"
            ),
            campaign_reported_potential_units=(
                "potential_units_affected",
                "sum"
            ),
        )
        .reset_index()
    )

    annual_recalls[
        "recall_yoy_growth_percent"
    ] = (
        annual_recalls[
            "total_recall_campaigns"
        ].pct_change() * 100
    ).round(2)

    # Component-family complaint metrics.

    family_summary = (
        complaint_families.groupby(
            "component_family"
        )
        .agg(
            unique_complaints=(
                "complaint_id",
                "nunique"
            ),
            severe_outcome_complaints=(
                "reported_severe_outcome",
                lambda x: x.eq(1).sum()
            ),
            known_severity_complaints=(
                "reported_severe_outcome",
                "count"
            ),
            crash_complaints=(
                "reported_crash",
                lambda x: x.eq(1).sum()
            ),
            fire_complaints=(
                "reported_fire",
                lambda x: x.eq(1).sum()
            ),
            injury_complaints=(
                "reported_injuries",
                lambda x: x.gt(0).sum()
            ),
            fatality_complaints=(
                "reported_deaths",
                lambda x: x.gt(0).sum()
            ),
        )
        .reset_index()
    )

    family_summary[
        "severe_outcome_percent"
    ] = (
        family_summary[
            "severe_outcome_complaints"
        ]
        / family_summary[
            "known_severity_complaints"
        ].replace(0, float("nan"))
        * 100
    ).round(2)

    family_summary[
        "share_of_all_complaints_percent"
    ] = (
        family_summary["unique_complaints"]
        / len(complaints)
        * 100
    ).round(2)

    family_summary = family_summary.sort_values(
        "unique_complaints",
        ascending=False
    )

    # Component-family recall metrics.

    recall_family_summary = (
        recall_families.groupby(
            "component_family"
        )
        .agg(
            unique_recall_campaigns=(
                "recall_campaign_id",
                "nunique"
            )
        )
        .reset_index()
        .sort_values(
            "unique_recall_campaigns",
            ascending=False
        )
    )

    # Final integrity checks.

    assert annual_complaints[
        "total_complaints"
    ].sum() == len(complaints)

    assert annual_recalls[
        "total_recall_campaigns"
    ].sum() == len(recalls)

    assert (
        family_summary[
            "severe_outcome_complaints"
        ]
        <= family_summary[
            "known_severity_complaints"
        ]
    ).all()

    assert (
        family_summary[
            "known_severity_complaints"
        ]
        <= family_summary[
            "unique_complaints"
        ]
    ).all()

    print("\nAll analytical integrity checks passed.")

    # Save reusable analytical datasets.

    complaint_families.to_parquet(
        PROCESSED_DIR /
        "complaint_family_analytics.parquet",
        index=False
    )

    recall_families.to_parquet(
        PROCESSED_DIR /
        "recall_family_analytics.parquet",
        index=False
    )

    annual_complaints.to_csv(
        REPORTS_DIR /
        "annual_complaint_metrics.csv",
        index=False
    )

    annual_recalls.to_csv(
        REPORTS_DIR /
        "annual_recall_metrics.csv",
        index=False
    )

    family_summary.to_csv(
        REPORTS_DIR /
        "component_family_metrics.csv",
        index=False
    )

    recall_family_summary.to_csv(
        REPORTS_DIR /
        "recall_family_metrics.csv",
        index=False
    )

    print("\nANNUAL COMPLAINT METRICS")

    print(
        annual_complaints.to_string(
            index=False
        )
    )

    print("\nANNUAL RECALL METRICS")

    print(
        annual_recalls.to_string(
            index=False
        )
    )

    print("\nTOP 15 COMPLAINT COMPONENT FAMILIES")

    print(
        family_summary.head(15).to_string(
            index=False
        )
    )

    print("\nTOP 15 RECALL COMPONENT FAMILIES")

    print(
        recall_family_summary.head(15).to_string(
            index=False
        )
    )

    report = {
        "unique_complaints": int(len(complaints)),

        "original_complaint_component_relationships":
            int(len(components)),

        "complaint_family_relationships":
            int(len(complaint_families)),

        "redundant_complaint_family_rows_removed":
            int(len(components) - len(complaint_families)),

        "unique_recall_campaigns":
            int(len(recalls)),

        "original_recall_relationships":
            int(len(recall_vehicles)),

        "recall_family_relationships":
            int(len(recall_families)),

        "redundant_recall_family_rows_removed":
            int(len(recall_vehicles) - len(recall_families)),

        "complaint_component_families":
            int(
                complaint_families[
                    "component_family"
                ].nunique()
            ),

        "recall_component_families":
            int(
                recall_families[
                    "component_family"
                ].nunique()
            ),
    }

    with (
        REPORTS_DIR /
        "analytical_preparation_report.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    print("\nPREPARATION SUMMARY")

    for key, value in report.items():

        print(f"{key}: {value:,}")

    print("\nANALYTICAL DATA PREPARATION COMPLETED")


if __name__ == "__main__":
    main()