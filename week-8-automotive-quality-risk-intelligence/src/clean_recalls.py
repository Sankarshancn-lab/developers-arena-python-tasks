"""
Automotive Quality Risk Intelligence

Recall cleaning and transformation pipeline.

Outputs:
1. Unique recall campaigns
2. Campaign-vehicle-component relationships
3. Campaign-manufacturer relationships
4. Recall cleaning report
"""

import json
import pandas as pd

from config import (
    PROCESSED_DIR,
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
    clean_model_year,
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
    "ODATE",
    "RCDATE",
    "DATEA",
    "INFLUENCED_BY",
    "DESC_DEFECT",
    "CONEQUENCE_DEFECT",
    "CORRECTIVE_ACTION",
    "DO_NOT_DRIVE",
    "PARK_OUTSIDE",
]


COLUMN_MAPPING = {
    "RECORD_ID": "record_id",
    "CAMPNO": "recall_campaign_id",
    "MAKETXT": "make",
    "MODELTXT": "model",
    "YEARTXT": "model_year",
    "COMPNAME": "component",
    "MFGNAME": "reporting_manufacturer",
    "MFGTXT": "recalled_product_manufacturer",
    "RCLTYPECD": "recall_type",
    "POTAFF": "potential_units_affected",
    "ODATE": "owner_notification_date",
    "RCDATE": "recall_report_received_date",
    "DATEA": "record_creation_date",
    "INFLUENCED_BY": "recall_initiated_by",
    "DESC_DEFECT": "defect_description",
    "CONEQUENCE_DEFECT": "defect_consequence",
    "CORRECTIVE_ACTION": "corrective_action",
    "DO_NOT_DRIVE": "do_not_drive",
    "PARK_OUTSIDE": "park_outside",
}


def load_study_records():

    chunks = []

    total_records = 0
    vehicle_records = 0

    for chunk in load_recalls(
        usecols=SELECTED_COLUMNS
    ):

        total_records += len(chunk)

        chunk = chunk.loc[
            normalize_category(
                chunk["RCLTYPECD"]
            ).eq("V")
        ].copy()

        vehicle_records += len(chunk)

        report_dates = parse_date(
            chunk["RCDATE"]
        )

        chunk = chunk.loc[
            report_dates.between(
                pd.Timestamp(START_DATE),
                pd.Timestamp(END_DATE),
                inclusive="both"
            )
        ].copy()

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

    return df, total_records, vehicle_records


def clean_records(df):

    df = df.rename(
        columns=COLUMN_MAPPING
    )

    df["record_id"] = clean_text(
        df["record_id"]
    )

    df["recall_campaign_id"] = (
        normalize_campaign_id(
            df["recall_campaign_id"]
        )
    )

    category_columns = [
        "make",
        "model",
        "component",
        "reporting_manufacturer",
        "recalled_product_manufacturer",
        "recall_type",
        "recall_initiated_by",
        "do_not_drive",
        "park_outside",
    ]

    for col in category_columns:

        df[col] = normalize_category(
            df[col]
        )

    text_columns = [
        "defect_description",
        "defect_consequence",
        "corrective_action",
    ]

    for col in text_columns:

        df[col] = clean_text(
            df[col]
        )

    df["model_year"] = clean_model_year(
        df["model_year"]
    )

    date_columns = [
        "recall_report_received_date",
        "owner_notification_date",
        "record_creation_date",
    ]

    for col in date_columns:

        df[col] = parse_date(
            df[col]
        )

    units = clean_nonnegative_numeric(
        df["potential_units_affected"]
    )

    units = units.where(
        units.mod(1).eq(0)
    )

    df["potential_units_affected"] = (
        units.astype("Int64")
    )

    df["notification_before_report"] = (
        df["owner_notification_date"]
        < df["recall_report_received_date"]
    )

    df["creation_before_report"] = (
        df["record_creation_date"]
        < df["recall_report_received_date"]
    )

    return df


def create_analytical_tables(df):

    campaign_fields = [
        "recall_campaign_id",
        "reporting_manufacturer",
        "recall_type",
        "potential_units_affected",
        "recall_report_received_date",
        "owner_notification_date",
        "record_creation_date",
        "recall_initiated_by",
        "do_not_drive",
        "park_outside",
    ]

    grouped = df.groupby(
        "recall_campaign_id"
    )

    conflicts = {}

    print("\nCAMPAIGN CONSISTENCY CHECK")

    for col in campaign_fields:

        if col == "recall_campaign_id":
            continue

        distinct = grouped[col].nunique(
            dropna=True
        )

        count = int(
            distinct.gt(1).sum()
        )

        if count:

            conflicts[col] = count

    if conflicts:

        raise ValueError(
            "Conflicting campaign-level "
            f"attributes: {conflicts}"
        )

    print(
        "No conflicting core campaign fields."
    )

    campaigns = (
        df[campaign_fields]
        .groupby(
            "recall_campaign_id",
            as_index=False
        )
        .first()
    )

    # Preserve distinct recall text variants
    # instead of arbitrarily selecting one.

    text_columns = [
        "defect_description",
        "defect_consequence",
        "corrective_action",
    ]

    text_conflicts = {}

    for col in text_columns:

        distinct = grouped[col].nunique(
            dropna=True
        )

        text_conflicts[col] = int(
            distinct.gt(1).sum()
        )

        print(
            f"{col}: "
            f"{text_conflicts[col]:,} "
            "campaigns with multiple variants"
        )

    recall_texts = df[
        [
            "recall_campaign_id",
            *text_columns
        ]
    ].drop_duplicates()

    # Campaign-vehicle-component table.

    relationship_columns = [
        "recall_campaign_id",
        "make",
        "model",
        "model_year",
        "component",
    ]

    vehicles = (
        df[relationship_columns]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # Preserve manufacturer relationships.

    manufacturers = (
        df[
            [
                "recall_campaign_id",
                "recalled_product_manufacturer"
            ]
        ]
        .dropna(
            subset=[
                "recalled_product_manufacturer"
            ]
        )
        .drop_duplicates()
        .reset_index(drop=True)
    )

    relationship_counts = (
        vehicles.groupby(
            "recall_campaign_id"
        )
        .size()
        .rename(
            "vehicle_component_count"
        )
    )

    campaigns = campaigns.merge(
        relationship_counts,
        on="recall_campaign_id",
        how="left",
        validate="one_to_one"
    )

    manufacturer_counts = (
        manufacturers.groupby(
            "recall_campaign_id"
        )
        .size()
        .rename("manufacturer_count")
    )

    campaigns = campaigns.merge(
        manufacturer_counts,
        on="recall_campaign_id",
        how="left",
        validate="one_to_one"
    )

    campaigns["manufacturer_count"] = (
        campaigns["manufacturer_count"]
        .fillna(0)
        .astype("Int64")
    )

    campaigns["recall_year"] = (
        campaigns[
            "recall_report_received_date"
        ].dt.year
    )

    campaigns["recall_month"] = (
        campaigns[
            "recall_report_received_date"
        ]
        .dt.to_period("M")
        .astype(str)
    )

    campaigns["notification_before_report"] = (
        campaigns["owner_notification_date"]
        < campaigns["recall_report_received_date"]
    )

    campaigns["creation_before_report"] = (
        campaigns["record_creation_date"]
        < campaigns["recall_report_received_date"]
    )

    return (
        campaigns,
        vehicles,
        manufacturers,
        recall_texts,
        text_conflicts
    )


def validate_outputs(
    campaigns,
    vehicles,
    manufacturers,
    recall_texts
):

    key = "recall_campaign_id"

    assert campaigns[key].notna().all()

    assert campaigns[key].is_unique

    assert not vehicles.duplicated().any()

    assert not manufacturers.duplicated().any()

    assert not recall_texts.duplicated().any()

    for table in [
        vehicles,
        manufacturers,
        recall_texts
    ]:

        assert table[key].isin(
            campaigns[key]
        ).all()

    assert set(vehicles[key]) == set(
        campaigns[key]
    )

    assert campaigns[
        "recall_report_received_date"
    ].between(
        pd.Timestamp(START_DATE),
        pd.Timestamp(END_DATE)
    ).all()

    assert campaigns[
        "potential_units_affected"
    ].notna().all()

    assert campaigns[
        "potential_units_affected"
    ].gt(0).all()

    print(
        "\nAll recall output integrity "
        "checks passed."
    )


def main():

    print("=" * 70)
    print("RECALL CLEANING PIPELINE")
    print("=" * 70)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    raw, total_raw, vehicle_raw = (
        load_study_records()
    )

    print(
        f"\nStudy period records: {len(raw):,}"
    )

    cleaned = clean_records(raw)

    del raw

    (
        campaigns,
        vehicles,
        manufacturers,
        recall_texts,
        text_conflicts
    ) = create_analytical_tables(
        cleaned
    )

    validate_outputs(
        campaigns,
        vehicles,
        manufacturers,
        recall_texts
    )

    outputs = {
        "recall_campaigns.parquet":
            campaigns,

        "recall_vehicles.parquet":
            vehicles,

        "recall_manufacturers.parquet":
            manufacturers,

        "recall_texts.parquet":
            recall_texts,
    }

    for filename, dataframe in outputs.items():

        dataframe.to_parquet(
            PROCESSED_DIR / filename,
            index=False
        )

    annual_counts = (
        campaigns.groupby(
            "recall_year"
        ).size()
    )

    report = {
        "raw_records": int(total_raw),

        "vehicle_records_all_years": int(
            vehicle_raw
        ),

        "non_vehicle_records_excluded": int(
            total_raw - vehicle_raw
        ),

        "vehicle_records_outside_study_period": int(
            vehicle_raw - len(cleaned)
        ),

        "study_period_vehicle_records": int(
            len(cleaned)
        ),

        "unique_recall_campaigns": int(
            len(campaigns)
        ),

        "unique_vehicle_component_relationships": int(
            len(vehicles)
        ),

        "repeated_relationship_rows_removed": int(
            len(cleaned) - len(vehicles)
        ),

        "manufacturer_relationships": int(
            len(manufacturers)
        ),

        "campaigns_with_multiple_manufacturers": int(
            campaigns["manufacturer_count"]
            .gt(1).sum()
        ),

        "recall_text_records": int(
            len(recall_texts)
        ),

        "unknown_model_year_relationships": int(
            vehicles["model_year"]
            .isna().sum()
        ),

        "notification_before_report_campaigns": int(
            campaigns["notification_before_report"]
            .sum()
        ),

        "creation_before_report_campaigns": int(
            campaigns["creation_before_report"]
            .sum()
        ),

        "campaigns_with_text_variants":
            text_conflicts,

        "annual_campaign_counts": {
            str(year): int(count)
            for year, count in annual_counts.items()
        },
    }

    report_path = (
        REPORTS_DIR /
        "recall_cleaning_report.json"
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

    print("\nCLEANING SUMMARY")

    for key, value in report.items():

        if isinstance(value, int):

            print(f"{key}: {value:,}")

        else:

            print(f"{key}: {value}")

    print("\nOUTPUT FILES")

    for filename in outputs:

        print(
            PROCESSED_DIR / filename
        )

    print(report_path)

    print("\nRECALL CLEANING COMPLETED")


if __name__ == "__main__":
    main()