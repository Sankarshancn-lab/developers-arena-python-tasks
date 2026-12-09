"""
Automotive Quality Risk Intelligence

Investigation consistency audit.

Checks investigation identifiers, date coverage,
vehicle relationships, and recall campaign links.
"""

import json
import pandas as pd

from config import (
    PROCESSED_DIR,
    REPORTS_DIR,
    START_DATE,
    END_DATE,
)

from data_loader import load_investigations

from cleaning_utils import (
    clean_text,
    normalize_category,
    normalize_campaign_id,
    parse_date,
    clean_model_year,
)


def main():

    print("=" * 70)
    print("INVESTIGATION CONSISTENCY AUDIT")
    print("=" * 70)

    chunks = []

    total_records = 0

    for chunk in load_investigations():

        total_records += len(chunk)

        chunks.append(chunk)

        print(
            f"\rScanned {total_records:,} records",
            end="",
            flush=True
        )

    print()

    df = pd.concat(
        chunks,
        ignore_index=True
    )

    del chunks

    for col in df.columns:

        df[col] = clean_text(df[col])

    df["investigation_id"] = normalize_category(
        df["NHTSA_ACTION_NUMBER"]
    )

    df["campaign_id"] = normalize_campaign_id(
        df["CAMPNO"]
    )

    df["opening_date"] = parse_date(
        df["ODATE"]
    )

    df["closing_date"] = parse_date(
        df["CDATE"]
    )

    df["model_year"] = clean_model_year(
        df["YEAR"]
    )

    start = pd.Timestamp(START_DATE)
    end = pd.Timestamp(END_DATE)

    print("\nDATASET OVERVIEW")

    print(f"Total records: {len(df):,}")

    print(
        "Unique investigations:",
        df["investigation_id"].nunique()
    )

    print(
        "Missing investigation IDs:",
        int(df["investigation_id"].isna().sum())
    )

    group_sizes = df.groupby(
        "investigation_id"
    ).size()

    print(
        "Investigations with multiple records:",
        int(group_sizes.gt(1).sum())
    )

    print(
        "Maximum records per investigation:",
        int(group_sizes.max())
    )

    # Check consistency before applying
    # historical study-period filters.

    fields_to_check = [
        "opening_date",
        "closing_date",
        "SUBJECT",
        "SUMMARY",
        "MFR_NAME",
    ]

    conflicts = {}

    print("\nINVESTIGATION FIELD CONSISTENCY")

    for field in fields_to_check:

        distinct = df.groupby(
            "investigation_id"
        )[field].nunique(
            dropna=True
        )

        count = int(
            distinct.gt(1).sum()
        )

        conflicts[field] = count

        print(
            f"{field}: "
            f"{count:,} conflicting investigations"
        )

    # Investigations opened during the
    # primary study period.

    opened_in_period = df.loc[
        df["opening_date"].between(
            start,
            end,
            inclusive="both"
        )
    ].copy()

    # Investigations opened before 2020
    # and confirmed to close during or
    # after the study period.

    earlier_confirmed_overlap = df.loc[
        df["opening_date"].lt(start)
        & df["closing_date"].ge(start)
    ].copy()

    # Missing closing dates do not prove
    # that an investigation remained open.

    earlier_unknown_closure = df.loc[
        df["opening_date"].lt(start)
        & df["closing_date"].isna()
    ].copy()

    print("\nSTUDY PERIOD COVERAGE")

    print(
        "Investigations opened during 2020-2024:",
        opened_in_period[
            "investigation_id"
        ].nunique()
    )

    print(
        "Earlier investigations with confirmed overlap:",
        earlier_confirmed_overlap[
            "investigation_id"
        ].nunique()
    )

    print(
        "Earlier investigations with unknown closure:",
        earlier_unknown_closure[
            "investigation_id"
        ].nunique()
    )

    print(
        "Investigations with missing opening dates:",
        df.loc[
            df["opening_date"].isna(),
            "investigation_id"
        ].nunique()
    )

    print(
        "Investigations with missing closing dates:",
        df.loc[
            df["closing_date"].isna(),
            "investigation_id"
        ].nunique()
    )

    # Date sequence checks.

    invalid_sequence = (
        df["closing_date"]
        < df["opening_date"]
    )

    print("\nDATE CONSISTENCY")

    print(
        "Closing date before opening date - rows:",
        int(invalid_sequence.sum())
    )

    print(
        "Closing date before opening date - investigations:",
        df.loc[
            invalid_sequence,
            "investigation_id"
        ].nunique()
    )

    # Vehicle-component relationships.

    relationship_columns = [
        "investigation_id",
        "MAKE",
        "MODEL",
        "model_year",
        "COMPNAME",
    ]

    relationships = df[
        relationship_columns
    ].drop_duplicates()

    print("\nRELATIONSHIP AUDIT")

    print(
        "Unique investigation-vehicle-component relationships:",
        len(relationships)
    )

    print(
        "Repeated relationship rows:",
        len(df) - len(relationships)
    )

    print(
        "Missing or invalid model-year records:",
        int(df["model_year"].isna().sum())
    )

    print(
        "Missing make records:",
        int(df["MAKE"].isna().sum())
    )

    print(
        "Missing model records:",
        int(df["MODEL"].isna().sum())
    )

    print(
        "Missing component records:",
        int(df["COMPNAME"].isna().sum())
    )

    # Investigation-recall relationships.

    links = (
        df[
            [
                "investigation_id",
                "campaign_id"
            ]
        ]
        .dropna()
        .drop_duplicates()
    )

    recall_campaigns = pd.read_parquet(
        PROCESSED_DIR /
        "recall_campaigns.parquet",
        columns=[
            "recall_campaign_id",
            "recall_report_received_date",
        ]
    )

    matched_links = links.merge(
        recall_campaigns,
        left_on="campaign_id",
        right_on="recall_campaign_id",
        how="inner",
        validate="many_to_one"
    )

    print("\nRECALL LINKAGE AUDIT")

    print(
        "Unique investigation-recall links:",
        len(links)
    )

    print(
        "Investigations with recorded recall links:",
        links["investigation_id"].nunique()
    )

    print(
        "Distinct linked recall campaigns:",
        links["campaign_id"].nunique()
    )

    print(
        "Links matching study-period vehicle recalls:",
        len(matched_links)
    )

    print(
        "Matched investigations:",
        matched_links[
            "investigation_id"
        ].nunique()
    )

    print(
        "Matched recall campaigns:",
        matched_links[
            "campaign_id"
        ].nunique()
    )

    campaign_coverage = (
        matched_links["campaign_id"].nunique()
        / len(recall_campaigns)
        * 100
    )

    print(
        "Study-period recall linkage coverage:",
        f"{campaign_coverage:.2f}%"
    )

    # Annual investigation coverage.

    annual = (
        opened_in_period.assign(
            year=opened_in_period[
                "opening_date"
            ].dt.year
        )
        .groupby("year")["investigation_id"]
        .nunique()
    )

    print("\nINVESTIGATIONS BY OPENING YEAR")

    for year, count in annual.items():

        print(f"{year}: {count:,}")

    report = {
        "total_records": int(len(df)),

        "unique_investigations": int(
            df["investigation_id"].nunique()
        ),

        "investigation_field_conflicts":
            conflicts,

        "investigations_opened_in_period": int(
            opened_in_period[
                "investigation_id"
            ].nunique()
        ),

        "earlier_confirmed_overlap": int(
            earlier_confirmed_overlap[
                "investigation_id"
            ].nunique()
        ),

        "earlier_unknown_closure": int(
            earlier_unknown_closure[
                "investigation_id"
            ].nunique()
        ),

        "missing_opening_date_investigations": int(
            df.loc[
                df["opening_date"].isna(),
                "investigation_id"
            ].nunique()
        ),

        "missing_closing_date_investigations": int(
            df.loc[
                df["closing_date"].isna(),
                "investigation_id"
            ].nunique()
        ),

        "invalid_date_sequence_investigations": int(
            df.loc[
                invalid_sequence,
                "investigation_id"
            ].nunique()
        ),

        "unique_vehicle_component_relationships":
            int(len(relationships)),

        "repeated_relationship_rows": int(
            len(df) - len(relationships)
        ),

        "investigation_recall_links":
            int(len(links)),

        "matched_study_period_links":
            int(len(matched_links)),

        "matched_investigations": int(
            matched_links[
                "investigation_id"
            ].nunique()
        ),

        "matched_recall_campaigns": int(
            matched_links[
                "campaign_id"
            ].nunique()
        ),

        "recall_linkage_coverage_percent":
            round(campaign_coverage, 2),

        "annual_investigation_counts": {
            str(year): int(count)
            for year, count in annual.items()
        },
    }

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output = (
        REPORTS_DIR /
        "investigation_consistency_audit.json"
    )

    with output.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nAudit saved to:", output)

    print(
        "INVESTIGATION CONSISTENCY AUDIT COMPLETED"
    )


if __name__ == "__main__":
    main()