"""
Automotive Quality Risk Intelligence

Recall campaign consistency audit.

Validates campaign-level attributes before
creating cleaned recall analytical tables.
"""

import json
import pandas as pd

from config import (
    REPORTS_DIR,
    START_DATE,
    END_DATE,
)

from data_loader import load_recalls

from cleaning_utils import (
    clean_text,
    normalize_category,
    normalize_campaign_id,
    parse_date,
    clean_nonnegative_numeric,
)


SELECTED_COLUMNS = [
    "RECORD_ID",
    "CAMPNO",
    "MAKETXT",
    "MODELTXT",
    "YEARTXT",
    "COMPNAME",
    "MFGNAME",
    "MFGTXT",
    "RCLTYPECD",
    "POTAFF",
    "RCDATE",
    "ODATE",
    "DATEA",
    "INFLUENCED_BY",
    "DO_NOT_DRIVE",
    "PARK_OUTSIDE",
]


def main():

    print("=" * 70)
    print("RECALL CAMPAIGN CONSISTENCY AUDIT")
    print("=" * 70)

    chunks = []

    for chunk in load_recalls(
        usecols=SELECTED_COLUMNS
    ):

        chunks.append(chunk)

    df = pd.concat(
        chunks,
        ignore_index=True
    )

    del chunks

    for col in df.columns:

        df[col] = clean_text(df[col])

    df["campaign_id"] = normalize_campaign_id(
        df["CAMPNO"]
    )

    df["recall_type"] = normalize_category(
        df["RCLTYPECD"]
    )

    df["report_received_date"] = parse_date(
        df["RCDATE"]
    )

    df["notification_date"] = parse_date(
        df["ODATE"]
    )

    df["record_creation_date"] = parse_date(
        df["DATEA"]
    )

    df["potential_units"] = (
        clean_nonnegative_numeric(
            df["POTAFF"]
        )
    )

    print(f"\nTotal recall records: {len(df):,}")

    print(
        "Unique record IDs:",
        df["RECORD_ID"].nunique()
    )

    print(
        "Repeated record IDs:",
        int(df["RECORD_ID"].duplicated().sum())
    )

    print(
        "Missing campaign IDs:",
        int(df["campaign_id"].isna().sum())
    )

    print(
        "Unique campaigns:",
        df["campaign_id"].nunique()
    )

    # Vehicle-related recalls only.

    vehicle = df.loc[
        df["recall_type"].eq("V")
    ].copy()

    print(
        f"\nVehicle recall records: "
        f"{len(vehicle):,}"
    )

    print(
        "Unique vehicle campaigns:",
        vehicle["campaign_id"].nunique()
    )

    # Filter records using the report receipt date.

    period = vehicle.loc[
        vehicle["report_received_date"].between(
            pd.Timestamp(START_DATE),
            pd.Timestamp(END_DATE),
            inclusive="both"
        )
    ].copy()

    print("\nSTUDY PERIOD: 2020-2024")

    print(
        f"Vehicle recall records: "
        f"{len(period):,}"
    )

    print(
        "Unique recall campaigns:",
        period["campaign_id"].nunique()
    )

    group_sizes = period.groupby(
        "campaign_id"
    ).size()

    print(
        "Campaigns with multiple records:",
        int(group_sizes.gt(1).sum())
    )

    print(
        "Maximum records per campaign:",
        int(group_sizes.max())
        if not group_sizes.empty else 0
    )

    # Check campaign-level field consistency.

    fields_to_check = [
        "MFGNAME",
        "MFGTXT",
        "report_received_date",
        "notification_date",
        "record_creation_date",
        "potential_units",
        "INFLUENCED_BY",
        "DO_NOT_DRIVE",
        "PARK_OUTSIDE",
    ]

    conflicts = {}

    print("\nCAMPAIGN FIELD CONSISTENCY")

    for field in fields_to_check:

        distinct = period.groupby(
            "campaign_id"
        )[field].nunique(
            dropna=True
        )

        count = int(
            distinct.gt(1).sum()
        )

        conflicts[field] = count

        print(
            f"{field}: "
            f"{count:,} conflicting campaigns"
        )

    # Check date consistency across all
    # vehicle records, before period filtering.

    date_counts = vehicle.groupby(
        "campaign_id"
    )["report_received_date"].nunique(
        dropna=True
    )

    full_date_conflicts = int(
        date_counts.gt(1).sum()
    )

    print(
        "\nReport date conflicts across all years:",
        full_date_conflicts
    )

    # Audit campaign-vehicle-component relationships.

    relationship_columns = [
        "campaign_id",
        "MAKETXT",
        "MODELTXT",
        "YEARTXT",
        "COMPNAME",
    ]

    repeated_relationships = int(
        period.duplicated(
            subset=relationship_columns
        ).sum()
    )

    print("\nRELATIONSHIP AUDIT")

    print(
        "Repeated campaign-vehicle-component rows:",
        repeated_relationships
    )

    print(
        "Unknown model-year records:",
        int(period["YEARTXT"].eq("9999").sum())
    )

    print(
        "Missing make records:",
        int(period["MAKETXT"].isna().sum())
    )

    print(
        "Missing model records:",
        int(period["MODELTXT"].isna().sum())
    )

    print(
        "Missing component records:",
        int(period["COMPNAME"].isna().sum())
    )

    # Audit potentially affected units.

    units = period["potential_units"]

    missing_units = int(
        units.isna().sum()
    )

    zero_units = int(
        units.eq(0).sum()
    )

    fractional_units = int(
        units.mod(1).ne(0).fillna(False).sum()
    )

    print("\nPOTENTIAL UNITS AFFECTED AUDIT")

    print("Missing or invalid values:", missing_units)

    print("Zero values:", zero_units)

    print("Fractional values:", fractional_units)

    print("Minimum value:", units.min())

    print("Maximum value:", units.max())

    # Date consistency checks.

    notification_before_report = int(
        period["notification_date"].lt(
            period["report_received_date"]
        ).sum()
    )

    creation_before_report = int(
        period["record_creation_date"].lt(
            period["report_received_date"]
        ).sum()
    )

    invalid_notification_dates = int(
        (
            period["ODATE"].notna()
            & period["notification_date"].isna()
        ).sum()
    )

    print("\nDATE CONSISTENCY")

    print(
        "Notification before report receipt:",
        notification_before_report
    )

    print(
        "Record creation before report receipt:",
        creation_before_report
    )

    print(
        "Invalid notification dates:",
        invalid_notification_dates
    )

    # Annual coverage.

    annual = (
        period.assign(
            year=period[
                "report_received_date"
            ].dt.year
        )
        .groupby("year")["campaign_id"]
        .nunique()
    )

    print("\nUNIQUE CAMPAIGNS BY REPORT YEAR")

    for year, count in annual.items():

        print(f"{year}: {count:,}")

    result = {
        "total_records": int(len(df)),

        "unique_record_ids": int(
            df["RECORD_ID"].nunique()
        ),

        "unique_campaigns": int(
            df["campaign_id"].nunique()
        ),

        "vehicle_records": int(len(vehicle)),

        "vehicle_campaigns": int(
            vehicle["campaign_id"].nunique()
        ),

        "study_period_records": int(
            len(period)
        ),

        "study_period_campaigns": int(
            period["campaign_id"].nunique()
        ),

        "campaign_field_conflicts": conflicts,

        "full_history_report_date_conflicts":
            full_date_conflicts,

        "repeated_relationships":
            repeated_relationships,

        "missing_potential_units":
            missing_units,

        "zero_potential_units":
            zero_units,

        "fractional_potential_units":
            fractional_units,

        "notification_before_report":
            notification_before_report,

        "creation_before_report":
            creation_before_report,

        "invalid_notification_dates":
            invalid_notification_dates,

        "annual_campaign_counts": {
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
        "recall_consistency_audit.json"
    )

    with output.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    print("\nAudit saved to:", output)

    print("RECALL CONSISTENCY AUDIT COMPLETED")


if __name__ == "__main__":
    main()