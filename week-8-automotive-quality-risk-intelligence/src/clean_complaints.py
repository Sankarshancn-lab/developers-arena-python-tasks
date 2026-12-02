"""
Automotive Quality Risk Intelligence

Complaint cleaning and transformation pipeline.

Outputs:
1. Unique vehicle complaints
2. Complaint-component relationships
3. Complaint cleaning report
"""

import json
import pandas as pd

from config import (
    PROCESSED_DIR,
    REPORTS_DIR,
    START_DATE,
    END_DATE,
)

from data_loader import load_complaints

from cleaning_utils import (
    clean_text,
    normalize_category,
    parse_date,
    clean_model_year,
    clean_nonnegative_numeric,
    clean_binary_flag,
)


SELECTED_COLUMNS = [
    "CMPLID",
    "ODINO",
    "MFR_NAME",
    "MAKETXT",
    "MODELTXT",
    "YEARTXT",
    "CRASH",
    "FAILDATE",
    "FIRE",
    "INJURED",
    "DEATHS",
    "COMPDESC",
    "STATE",
    "DATEA",
    "LDATE",
    "MILES",
    "OCCURENCES",
    "CDESCR",
    "CMPL_TYPE",
    "PROD_TYPE",
]


COLUMN_MAPPING = {
    "CMPLID": "record_id",
    "ODINO": "complaint_id",
    "MFR_NAME": "manufacturer",
    "MAKETXT": "make",
    "MODELTXT": "model",
    "YEARTXT": "model_year",
    "CRASH": "reported_crash",
    "FAILDATE": "incident_date",
    "FIRE": "reported_fire",
    "INJURED": "reported_injuries",
    "DEATHS": "reported_deaths",
    "COMPDESC": "component",
    "STATE": "consumer_state",
    "DATEA": "record_added_date",
    "LDATE": "complaint_received_date",
    "MILES": "mileage",
    "OCCURENCES": "occurrences",
    "CDESCR": "complaint_description",
    "CMPL_TYPE": "complaint_source",
    "PROD_TYPE": "product_type",
}


def load_vehicle_records():

    chunks = []
    total_raw_records = 0

    for chunk in load_complaints(
        usecols=SELECTED_COLUMNS
    ):

        total_raw_records += len(chunk)

        chunk = chunk.loc[
            normalize_category(
                chunk["PROD_TYPE"]
            ).eq("V")
        ].copy()

        chunks.append(chunk)

        print(
            f"\rScanned {total_raw_records:,} records",
            end="",
            flush=True
        )

    print()

    dataframe = pd.concat(
        chunks,
        ignore_index=True
    )

    return dataframe, total_raw_records


def clean_records(df):

    df = df.rename(columns=COLUMN_MAPPING)

    text_columns = [
        "record_id",
        "complaint_id",
        "complaint_description",
    ]

    for col in text_columns:

        df[col] = clean_text(df[col])

    category_columns = [
        "manufacturer",
        "make",
        "model",
        "component",
        "consumer_state",
        "complaint_source",
        "product_type",
    ]

    for col in category_columns:

        df[col] = normalize_category(df[col])

    df["model_year"] = clean_model_year(
        df["model_year"]
    )

    date_columns = [
        "incident_date",
        "record_added_date",
        "complaint_received_date",
    ]

    for col in date_columns:

        df[col] = parse_date(df[col])

    for col in [
        "reported_crash",
        "reported_fire"
    ]:

        df[col] = clean_binary_flag(df[col])

    numeric_columns = [
        "reported_injuries",
        "reported_deaths",
        "mileage",
        "occurrences",
    ]

    for col in numeric_columns:

        values = clean_nonnegative_numeric(
            df[col]
        )

        values = values.where(
            values.mod(1).eq(0)
        )

        df[col] = values.astype("Int64")

    # Preserve date anomalies through flags.

    df["incident_after_received"] = (
        df["incident_date"]
        > df["complaint_received_date"]
    )

    df["incident_before_1980"] = (
        df["incident_date"]
        < pd.Timestamp("1980-01-01")
    )

    df["record_added_after_received"] = (
        df["record_added_date"]
        > df["complaint_received_date"]
    )

    # Zero mileage may be genuine or a
    # missing-value replacement.

    df["mileage_zero_or_unknown"] = (
        df["mileage"].eq(0)
    )

    # Reporting delay is only calculated
    # for chronologically consistent dates.

    df["reporting_delay_days"] = (
        df["complaint_received_date"]
        - df["incident_date"]
    ).dt.days.astype("Int64")

    invalid_delay = (
        df["incident_after_received"]
        | df["incident_before_1980"]
    )

    df.loc[
        invalid_delay,
        "reporting_delay_days"
    ] = pd.NA

    # Conservative availability proxy.

    df["availability_date"] = df[
        [
            "complaint_received_date",
            "record_added_date"
        ]
    ].max(axis=1)

    # Keep complaints received during
    # the defined study period.

    df = df.loc[
        df["complaint_received_date"].between(
            pd.Timestamp(START_DATE),
            pd.Timestamp(END_DATE),
            inclusive="both"
        )
    ].copy()

    return df


def create_analytical_tables(df):

    # Check all retained complaint-level
    # fields before collapsing records.

    complaint_fields = [
        col for col in df.columns
        if col not in [
            "record_id",
            "component"
        ]
    ]

    conflicts = {}

    grouped = df.groupby("complaint_id")

    for col in complaint_fields:

        if col == "complaint_id":
            continue

        distinct = grouped[col].nunique(
            dropna=True
        )

        count = int(distinct.gt(1).sum())

        if count:
            conflicts[col] = count

    print("\nAdditional field consistency:")

    print(
        conflicts if conflicts
        else "No conflicting fields"
    )

    # Preserve all distinct component
    # relationships.

    components = df[
        [
            "complaint_id",
            "record_id",
            "component"
        ]
    ].copy()

    components["component_missing"] = (
        components["component"].isna()
    )

    components["component"] = (
        components["component"]
        .fillna("UNSPECIFIED")
    )

    components = components.drop_duplicates(
        subset=[
            "complaint_id",
            "component"
        ]
    )

    component_counts = (
        components.groupby("complaint_id")
        ["component"]
        .nunique()
        .rename("component_count")
    )

    # Stop rather than silently resolve
    # conflicting complaint attributes.

    if conflicts:

        raise ValueError(
            "Conflicting complaint-level fields "
            f"require review: {conflicts}"
        )

    # First nonmissing value per field
    # is safe only after consistency checks.

    complaints = (
        df[complaint_fields]
        .groupby(
            "complaint_id",
            as_index=False
        )
        .first()
    )

    complaints = complaints.merge(
        component_counts,
        on="complaint_id",
        how="left",
        validate="one_to_one"
    )

    complaints["multiple_components"] = (
        complaints["component_count"] > 1
    )

    complaints["complaint_year"] = (
        complaints["complaint_received_date"]
        .dt.year
    )

    complaints["complaint_month"] = (
        complaints["complaint_received_date"]
        .dt.to_period("M")
        .astype(str)
    )

    # Reported severe outcomes, not
    # independently verified incidents.

    outcomes = pd.DataFrame({
        "crash": complaints["reported_crash"].eq(1),
        "fire": complaints["reported_fire"].eq(1),
        "injury": complaints["reported_injuries"].gt(0),
        "death": complaints["reported_deaths"].gt(0),
    })

    severe = pd.Series(
        pd.NA,
        index=complaints.index,
        dtype="Int8"
    )

    severe.loc[
        outcomes.fillna(False).any(axis=1)
    ] = 1

    severe.loc[
        outcomes.notna().all(axis=1)
        & ~outcomes.fillna(False).any(axis=1)
    ] = 0

    complaints["reported_severe_outcome"] = severe

    return complaints, components


def validate_outputs(complaints, components):

    assert complaints["complaint_id"].notna().all()

    assert complaints["complaint_id"].is_unique

    assert not components.duplicated(
        subset=[
            "complaint_id",
            "component"
        ]
    ).any()

    assert components["complaint_id"].isin(
        complaints["complaint_id"]
    ).all()

    assert complaints["complaint_received_date"].between(
        pd.Timestamp(START_DATE),
        pd.Timestamp(END_DATE)
    ).all()

    assert len(complaints) == (
        components["complaint_id"].nunique()
    )

    print("\nAll output integrity checks passed.")


def main():

    print("=" * 70)
    print("COMPLAINT CLEANING PIPELINE")
    print("=" * 70)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    raw, total_raw = load_vehicle_records()

    vehicle_records = len(raw)

    print(
        f"\nVehicle records: {vehicle_records:,}"
    )

    cleaned = clean_records(raw)

    del raw

    complaints, components = (
        create_analytical_tables(cleaned)
    )

    validate_outputs(
        complaints,
        components
    )

    complaints.to_parquet(
        PROCESSED_DIR /
        "complaints_cleaned.parquet",
        index=False
    )

    components.to_parquet(
        PROCESSED_DIR /
        "complaint_components.parquet",
        index=False
    )

    report = {
        "raw_records": int(total_raw),

        "vehicle_records": int(vehicle_records),

        "non_vehicle_records_excluded": int(
            total_raw - vehicle_records
        ),

        "vehicle_records_in_study_period": int(
            len(cleaned)
        ),

        "unique_vehicle_complaints": int(
            len(complaints)
        ),

        "complaint_component_records": int(
            len(components)
        ),

        "multiple_component_complaints": int(
            complaints["multiple_components"].sum()
        ),

        "unknown_model_year_complaints": int(
            complaints["model_year"].isna().sum()
        ),

        "incident_after_received_complaints": int(
            complaints["incident_after_received"].sum()
        ),

        "incident_before_1980_complaints": int(
            complaints["incident_before_1980"].sum()
        ),

        "reported_crash_complaints": int(
            complaints["reported_crash"].eq(1).sum()
        ),

        "reported_fire_complaints": int(
            complaints["reported_fire"].eq(1).sum()
        ),

        "reported_injury_complaints": int(
            complaints["reported_injuries"].gt(0).sum()
        ),

        "reported_fatality_complaints": int(
            complaints["reported_deaths"].gt(0).sum()
        ),

        "reported_severe_outcome_complaints": int(
            complaints["reported_severe_outcome"].eq(1).sum()
        ),

        "missing_component_records": int(
            components["component_missing"].sum()
        ),
    }

    report_path = (
        REPORTS_DIR /
        "complaint_cleaning_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\nCLEANING SUMMARY")

    for key, value in report.items():

        print(
            f"{key}: {value:,}"
        )

    print("\nOUTPUT FILES")

    print(
        PROCESSED_DIR /
        "complaints_cleaned.parquet"
    )

    print(
        PROCESSED_DIR /
        "complaint_components.parquet"
    )

    print(report_path)

    print("\nCOMPLAINT CLEANING COMPLETED")


if __name__ == "__main__":
    main()