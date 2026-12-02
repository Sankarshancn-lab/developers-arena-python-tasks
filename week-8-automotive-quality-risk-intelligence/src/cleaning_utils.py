"""
Reusable data cleaning utilities for NHTSA datasets.
"""

import pandas as pd


def clean_text(series):
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    return cleaned.replace("", pd.NA)


def normalize_category(series):
    return clean_text(series).str.upper()


def parse_date(series):
    values = clean_text(series)

    valid_format = values.str.fullmatch(
        r"\d{8}",
        na=False
    )

    return pd.to_datetime(
        values.where(valid_format),
        format="%Y%m%d",
        errors="coerce"
    )


def clean_model_year(series):
    years = pd.to_numeric(
        clean_text(series),
        errors="coerce"
    )

    years = years.where(
        years.notna()
        & years.ne(9999)
        & years.mod(1).eq(0)
        & years.between(1886, 2027)
    )

    return years.astype("Int64")


def clean_nonnegative_numeric(series):
    values = pd.to_numeric(
        clean_text(series),
        errors="coerce"
    )

    return values.where(values >= 0)


def clean_binary_flag(series):
    values = normalize_category(series)

    return values.map({
        "Y": 1,
        "N": 0
    }).astype("Int8")


def normalize_campaign_id(series):
    return (
        normalize_category(series)
        .str.replace("-", "", regex=False)
        .str.replace(" ", "", regex=False)
    )


def filter_date_range(
    dataframe,
    date_column,
    start_date,
    end_date
):
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)

    return dataframe.loc[
        dataframe[date_column].between(
            start,
            end,
            inclusive="both"
        )
    ].copy()