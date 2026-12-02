"""
Automotive Quality Risk Intelligence

Investigation cleaning and transformation pipeline.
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


COLUMN_MAPPING = {
    "NHTSA_ACTION_NUMBER": "investigation_id",
    "MAKE": "make",
    "MODEL": "model",
    "YEAR": "model_year",
    "COMPNAME": "component",
    "MFR_NAME": "manufacturer",
    "ODATE": "opening_date",
    "CDATE": "closing_date",
    "CAMPNO": "recall_campaign_id",
    "SUBJECT": "subject",
    "SUMMARY": "summary",
}


def load_records():

    chunks = []
    total = 0

    for chunk in load_investigations():

        total += len(chunk)
        chunks.append(chunk)

        print(
            f"\rScanned {total:,} records",
            end="",
            flush=True
        )

    print()

    return pd.concat(
        chunks,
        ignore_index=True
    )


def clean_records(df):

    df = df.rename(columns=COLUMN_MAPPING)

    category_columns = [
        "investigation_id",
        "make",
        "model",
        "component",
        "manufacturer",
    ]

    for col in category_columns:

        df[col] = normalize_category(df[col])

    df["recall_campaign_id"] = (
        normalize_campaign_id(
            df["recall_campaign_id"]
        )
    )

    df["model_year"] = clean_model_year(
        df["model_year"]
    )

    for col in [
        "opening_date",
        "closing_date"
    ]:

        df[col] = parse_date(df[col])

    for col in ["subject", "summary"]:

        df[col] = clean_text(df[col])

    return df


def create_analytical_tables(df):

    key = "investigation_id"

    investigation_fields = [
        key,
        "opening_date",
        "closing_date",
        "subject",
        "summary",
    ]

    grouped = df.groupby(key)

    conflicts = {}

    for col in investigation_fields[1:]:

        count = int(
            grouped[col]
            .nunique(dropna=True)
            .gt(1)
            .sum()
        )

        if count:

            conflicts[col] = count

    if conflicts:

        raise ValueError(
            f"Conflicting investigation fields: "
            f"{conflicts}"
        )

    print(
        "\nNo conflicting core investigation fields."
    )

    investigations = (
        df[investigation_fields]
        .groupby(key, as_index=False)
        .first()
    )

    vehicles = (
        df[
            [
                key,
                "make",
                "model",
                "model_year",
                "component",
            ]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    manufacturers = (
        df[
            [
                key,
                "manufacturer"
            ]
        ]
        .dropna(subset=["manufacturer"])
        .drop_duplicates()
        .reset_index(drop=True)
    )

    links = (
        df[
            [
                key,
                "recall_campaign_id"
            ]
        ]
        .dropna()
        .drop_duplicates()
        .reset_index(drop=True)
    )

    return (
        investigations,
        vehicles,
        manufacturers,
        links
    )


def add_study_period_flags(investigations):

    start = pd.Timestamp(START_DATE)
    end = pd.Timestamp(END_DATE)

    opened = investigations["opening_date"]
    closed = investigations["closing_date"]

    investigations["invalid_date_sequence"] = (
        closed.lt(opened)
    )

    investigations["opened_in_study_period"] = (
        opened.between(
            start,
            end,
            inclusive="both"
        )
    )

    investigations["earlier_confirmed_overlap"] = (
        opened.lt(start)
        & closed.ge(start)
        & ~investigations["invalid_date_sequence"]
    )

    investigations["earlier_unknown_closure"] = (
        opened.lt(start)
        & closed.isna()
    )

    investigations["missing_opening_date"] = (
        opened.isna()
    )

    investigations["missing_closing_date"] = (
        closed.isna()
    )

    investigations["duration_days"] = (
        closed - opened
    ).dt.days.astype("Int64")

    investigations.loc[
        investigations["invalid_date_sequence"],
        "duration_days"
    ] = pd.NA

    investigations["opening_year"] = (
        opened.dt.year.astype("Int64")
    )

    investigations["study_period_category"] = (
        "OUTSIDE_STUDY_PERIOD"
    )

    investigations.loc[
        investigations["opened_in_study_period"],
        "study_period_category"
    ] = "OPENED_IN_PERIOD"

    investigations.loc[
        investigations["earlier_confirmed_overlap"],
        "study_period_category"
    ] = "EARLIER_CONFIRMED_OVERLAP"

    investigations.loc[
        investigations["earlier_unknown_closure"],
        "study_period_category"
    ] = "EARLIER_UNKNOWN_CLOSURE"

    investigations.loc[
        investigations["missing_opening_date"],
        "study_period_category"
    ] = "UNKNOWN_OPENING_DATE"

    investigations.loc[
        investigations["invalid_date_sequence"],
        "study_period_category"
    ] = "INVALID_DATE_SEQUENCE"

    return investigations


def integrate_recall_links(
    investigations,
    links
):

    recalls = pd.read_parquet(
        PROCESSED_DIR /
        "recall_campaigns.parquet",
        columns=[
            "recall_campaign_id",
            "recall_report_received_date",
        ]
    )

    links = links.merge(
        recalls,
        on="recall_campaign_id",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    links["matched_study_period_recall"] = (
        links["_merge"].eq("both")
    )

    links = links.drop(columns="_merge")

    links = links.merge(
        investigations[
            [
                "investigation_id",
                "opening_date",
                "closing_date",
                "invalid_date_sequence",
            ]
        ],
        on="investigation_id",
        how="left",
        validate="many_to_one"
    )

    links["opening_to_recall_days"] = (
        links["recall_report_received_date"]
        - links["opening_date"]
    ).dt.days.astype("Int64")

    links["recall_before_opening"] = (
        links["opening_to_recall_days"]
        .lt(0)
    )

    linked_ids = set(
        links["investigation_id"]
    )

    matched_ids = set(
        links.loc[
            links["matched_study_period_recall"],
            "investigation_id"
        ]
    )

    investigations["has_recorded_recall_link"] = (
        investigations["investigation_id"]
        .isin(linked_ids)
    )

    investigations["has_study_period_recall_link"] = (
        investigations["investigation_id"]
        .isin(matched_ids)
    )

    return investigations, links, recalls


def add_relationship_counts(
    investigations,
    vehicles,
    manufacturers
):

    vehicle_counts = (
        vehicles.groupby("investigation_id")
        .size()
        .rename("vehicle_component_count")
    )

    manufacturer_counts = (
        manufacturers.groupby("investigation_id")
        .size()
        .rename("manufacturer_count")
    )

    investigations = investigations.merge(
        vehicle_counts,
        on="investigation_id",
        how="left",
        validate="one_to_one"
    )

    investigations = investigations.merge(
        manufacturer_counts,
        on="investigation_id",
        how="left",
        validate="one_to_one"
    )

    investigations["manufacturer_count"] = (
        investigations["manufacturer_count"]
        .fillna(0)
        .astype("Int64")
    )

    return investigations


def validate_outputs(
    investigations,
    vehicles,
    manufacturers,
    links
):

    key = "investigation_id"

    assert investigations[key].notna().all()

    assert investigations[key].is_unique

    assert not vehicles.duplicated().any()

    assert not manufacturers.duplicated().any()

    assert not links.duplicated(
        subset=[
            key,
            "recall_campaign_id"
        ]
    ).any()

    for table in [
        vehicles,
        manufacturers,
        links
    ]:

        assert table[key].isin(
            investigations[key]
        ).all()

    assert set(vehicles[key]) == set(
        investigations[key]
    )

    assert investigations.loc[
        investigations["invalid_date_sequence"],
        "duration_days"
    ].isna().all()

    print(
        "\nAll investigation output integrity "
        "checks passed."
    )


def main():

    print("=" * 70)
    print("INVESTIGATION CLEANING PIPELINE")
    print("=" * 70)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    raw = load_records()

    raw_count = len(raw)

    cleaned = clean_records(raw)

    del raw

    (
        investigations,
        vehicles,
        manufacturers,
        links
    ) = create_analytical_tables(cleaned)

    del cleaned

    investigations = add_study_period_flags(
        investigations
    )

    (
        investigations,
        links,
        recalls
    ) = integrate_recall_links(
        investigations,
        links
    )

    investigations = add_relationship_counts(
        investigations,
        vehicles,
        manufacturers
    )

    validate_outputs(
        investigations,
        vehicles,
        manufacturers,
        links
    )

    outputs = {
        "investigations_cleaned.parquet":
            investigations,

        "investigation_vehicles.parquet":
            vehicles,

        "investigation_manufacturers.parquet":
            manufacturers,

        "investigation_recall_links.parquet":
            links,
    }

    for filename, dataframe in outputs.items():

        dataframe.to_parquet(
            PROCESSED_DIR / filename,
            index=False
        )

    matched = links.loc[
        links["matched_study_period_recall"]
    ]

    matched_campaigns = matched[
        "recall_campaign_id"
    ].nunique()

    annual = (
        investigations.loc[
            investigations["opened_in_study_period"]
        ]
        .groupby("opening_year")
        .size()
    )

    report = {
        "raw_records": int(raw_count),

        "unique_investigations": int(
            len(investigations)
        ),

        "vehicle_component_relationships": int(
            len(vehicles)
        ),

        "repeated_relationship_rows_removed": int(
            raw_count - len(vehicles)
        ),

        "manufacturer_relationships": int(
            len(manufacturers)
        ),

        "multiple_manufacturer_investigations": int(
            investigations["manufacturer_count"]
            .gt(1).sum()
        ),

        "opened_in_study_period": int(
            investigations["opened_in_study_period"]
            .sum()
        ),

        "earlier_confirmed_overlap": int(
            investigations["earlier_confirmed_overlap"]
            .sum()
        ),

        "earlier_unknown_closure": int(
            investigations["earlier_unknown_closure"]
            .sum()
        ),

        "missing_opening_date": int(
            investigations["missing_opening_date"]
            .sum()
        ),

        "missing_closing_date": int(
            investigations["missing_closing_date"]
            .sum()
        ),

        "invalid_date_sequences": int(
            investigations["invalid_date_sequence"]
            .sum()
        ),

        "documented_recall_links": int(
            len(links)
        ),

        "matched_study_period_links": int(
            len(matched)
        ),

        "matched_investigations": int(
            matched["investigation_id"].nunique()
        ),

        "matched_recall_campaigns": int(
            matched_campaigns
        ),

        "recall_before_investigation_opening_links": int(
            matched["recall_before_opening"].sum()
        ),

        "recall_linkage_coverage_percent": round(
            matched_campaigns / len(recalls) * 100,
            2
        ),

        "annual_investigation_counts": {
            str(year): int(count)
            for year, count in annual.items()
        },

        "study_period_categories": {
            str(category): int(count)
            for category, count in
            investigations["study_period_category"]
            .value_counts().items()
        },
    }

    report_path = (
        REPORTS_DIR /
        "investigation_cleaning_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\nCLEANING SUMMARY")

    for key, value in report.items():

        if isinstance(value, int):

            print(f"{key}: {value:,}")

        else:

            print(f"{key}: {value}")

    print("\nOUTPUT FILES")

    for filename in outputs:

        print(PROCESSED_DIR / filename)

    print(report_path)

    print("\nINVESTIGATION CLEANING COMPLETED")


if __name__ == "__main__":
    main()