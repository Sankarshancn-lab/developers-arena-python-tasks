"""Data loading, schema validation and initial profiling."""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    EXPECTED_COLUMNS,
    ID_COLUMN,
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    configure_logging,
)

logger = logging.getLogger(__name__)

NUMERIC_COLUMNS = (
    "Tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SeniorCitizen",
    TARGET_COLUMN,
)

CATEGORICAL_COLUMNS = (
    "Contract",
    "PaymentMethod",
    "PaperlessBilling",
)


def load_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw customer churn dataset."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path)


def validate_columns(data: pd.DataFrame) -> None:
    """Validate the expected dataset columns."""
    if data.empty:
        raise ValueError("Dataset is empty.")

    if data.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    missing = set(EXPECTED_COLUMNS) - set(data.columns)
    unexpected = set(data.columns) - set(EXPECTED_COLUMNS)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if unexpected:
        raise ValueError(f"Unexpected columns: {sorted(unexpected)}")


def validate_numeric_columns(data: pd.DataFrame) -> None:
    """Validate numeric data types and finite values."""
    for column in NUMERIC_COLUMNS:
        series = data[column]

        if not pd.api.types.is_numeric_dtype(series):
            raise TypeError(f"{column} must contain numeric values.")

        if pd.api.types.is_complex_dtype(series):
            raise TypeError(f"{column} must contain real numbers.")

        if not np.isfinite(series.to_numpy(dtype=float)).all():
            raise ValueError(f"{column} contains non-finite values.")


def validate_categorical_columns(data: pd.DataFrame) -> None:
    """Validate non-empty text values across supported Pandas dtypes."""
    for column in (ID_COLUMN, *CATEGORICAL_COLUMNS):
        valid_values = data[column].map(
            lambda value: isinstance(value, str) and bool(value.strip())
        )

        if not valid_values.all():
            raise TypeError(
                f"{column} must contain non-empty string values."
            )


def validate_schema(data: pd.DataFrame) -> None:
    """Validate dataset structure and essential data quality rules."""
    validate_columns(data)

    missing_counts = data.isna().sum()
    missing_counts = missing_counts[missing_counts > 0]

    if not missing_counts.empty:
        raise ValueError(
            f"Missing values detected: {missing_counts.to_dict()}"
        )

    if data[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate CustomerIDs detected.")

    validate_numeric_columns(data)
    validate_categorical_columns(data)

    if not data[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Churn must contain binary values 0 and 1.")

    if not data["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("SeniorCitizen must contain binary values 0 and 1.")

    if data[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Dataset must contain both churn classes.")


def profile_dataset(data: pd.DataFrame) -> dict[str, Any]:
    """Generate a reproducible dataset quality profile."""
    expected_product = data["Tenure"] * data["MonthlyCharges"]

    correlation = data["TotalCharges"].corr(expected_product)

    churn_counts = data[TARGET_COLUMN].value_counts()

    numeric_summary = json.loads(
        data[list(NUMERIC_COLUMNS)].describe().to_json()
    )

    return {
        "rows": int(data.shape[0]),
        "columns": int(data.shape[1]),
        "column_names": data.columns.tolist(),
        "data_types": {
            column: str(dtype)
            for column, dtype in data.dtypes.items()
        },
        "missing_values": {
            column: int(count)
            for column, count in data.isna().sum().items()
        },
        "total_missing_values": int(data.isna().sum().sum()),
        "duplicate_rows": int(data.duplicated().sum()),
        "duplicate_customer_ids": int(
            data[ID_COLUMN].duplicated().sum()
        ),
        "churn_distribution": {
            str(key): int(value)
            for key, value in churn_counts.items()
        },
        "churn_rate": float(data[TARGET_COLUMN].mean()),
        "total_charges_product_correlation": (
            float(correlation) if np.isfinite(correlation) else None
        ),
        "numeric_summary": numeric_summary,
    }


def save_profile(
    profile: dict[str, Any],
    output_path: Path,
) -> None:
    """Save the validation profile as a JSON report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(profile, indent=4, allow_nan=False),
        encoding="utf-8",
    )

    logger.info("Validation report saved to %s", output_path)


def run_validation() -> dict[str, Any]:
    """Execute dataset loading, validation and profiling."""
    configure_logging()

    data = load_dataset()

    logger.info(
        "Dataset loaded: %s rows, %s columns",
        *data.shape,
    )

    validate_schema(data)

    profile = profile_dataset(data)

    report_path = PROCESSED_DATA_DIR / "data_validation.json"

    save_profile(profile, report_path)

    logger.info("Dataset validation passed.")

    return profile


if __name__ == "__main__":
    run_validation()