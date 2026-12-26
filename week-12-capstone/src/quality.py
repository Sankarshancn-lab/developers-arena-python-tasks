"""Investigate customer churn dataset quality and limitations."""

import hashlib
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    ID_COLUMN,
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    configure_logging,
)
from src.data import (
    CATEGORICAL_COLUMNS,
    load_dataset,
    profile_dataset,
    save_profile,
    validate_schema,
)

logger = logging.getLogger(__name__)

CONTINUOUS_COLUMNS = (
    "Tenure",
    "MonthlyCharges",
    "TotalCharges",
)

LIMITATIONS = (
    "The dataset contains a small number of customers.",
    "The churn classes are imbalanced.",
    "TotalCharges may be inconsistent with tenure and monthly charges.",
    "Dataset provenance and label-generation rules are unverified.",
    "The dataset may be synthetic or rule-generated.",
    "Model results must not be interpreted as real-world performance.",
    "Retention costs, customer value and save rates are not provided.",
)


def calculate_file_hash(path: Path) -> str:
    """Calculate the SHA-256 fingerprint of a dataset."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_numeric_ranges(data: pd.DataFrame) -> dict[str, Any]:
    """Inspect numerical ranges and potentially invalid values."""
    results = {}

    for column in CONTINUOUS_COLUMNS:
        series = data[column]

        results[column] = {
            "minimum": float(series.min()),
            "maximum": float(series.max()),
            "mean": float(series.mean()),
            "median": float(series.median()),
            "negative_values": int((series < 0).sum()),
            "zero_values": int((series == 0).sum()),
        }

    results["Tenure"]["fractional_values"] = int(
        data["Tenure"].mod(1).ne(0).sum()
    )

    return results


def inspect_categories(data: pd.DataFrame) -> dict[str, Any]:
    """Inspect observed categorical values and their frequencies."""
    results = {}

    for column in CATEGORICAL_COLUMNS:
        counts = data[column].value_counts().sort_index()

        results[column] = {
            "unique_values": int(data[column].nunique()),
            "frequencies": {
                str(value): int(count)
                for value, count in counts.items()
            },
        }

    return results


def inspect_total_charges(
    data: pd.DataFrame,
    correlation: float | None,
) -> dict[str, Any]:
    """Compare reported total charges with the simple charge product."""
    estimated_product = data["Tenure"] * data["MonthlyCharges"]

    difference = data["TotalCharges"] - estimated_product
    absolute_difference = difference.abs()

    exact_matches = int(difference.eq(0).sum())
    mismatches = int(difference.ne(0).sum())

    return {
        "correlation": correlation,
        "exact_matches": exact_matches,
        "mismatches": mismatches,
        "mismatch_percentage": float(mismatches / len(data) * 100),
        "mean_absolute_difference": float(
            absolute_difference.mean()
        ),
        "median_absolute_difference": float(
            absolute_difference.median()
        ),
        "maximum_absolute_difference": float(
            absolute_difference.max()
        ),
        "interpretation": (
            "The arithmetic product is a diagnostic comparison, "
            "not a verified billing formula. Differences may indicate "
            "data-quality problems or undocumented billing history."
        ),
        "decision": (
            "Preserve the original TotalCharges column. Do not "
            "construct features that assume arithmetic consistency."
        ),
    }


def inspect_feature_duplicates(data: pd.DataFrame) -> dict[str, int]:
    """Inspect repeated feature patterns without using IDs or labels."""
    features = data.drop(columns=[ID_COLUMN, TARGET_COLUMN])

    repeated = features.duplicated(keep=False)

    return {
        "unique_feature_patterns": len(features.drop_duplicates()),
        "rows_in_repeated_patterns": int(repeated.sum()),
        "repeated_feature_patterns": len(features.loc[repeated].drop_duplicates()),
    }


def inspect_text_quality(data: pd.DataFrame) -> dict[str, int]:
    """Identify text values containing surrounding whitespace."""
    return {
        column: int(
            data[column].map(
                lambda value: value != value.strip()
            ).sum()
        )
        for column in (ID_COLUMN, *CATEGORICAL_COLUMNS)
    }


def generate_quality_report(data: pd.DataFrame) -> dict[str, Any]:
    """Generate a structured dataset quality investigation report."""
    profile = profile_dataset(data)

    numeric_ranges = inspect_numeric_ranges(data)
    categories = inspect_categories(data)

    charge_analysis = inspect_total_charges(
        data,
        profile["total_charges_product_correlation"],
    )

    duplicate_analysis = inspect_feature_duplicates(data)
    text_quality = inspect_text_quality(data)

    return {
        "dataset": RAW_DATA_PATH.name,
        "sha256": calculate_file_hash(RAW_DATA_PATH),
        "rows": profile["rows"],
        "columns": profile["columns"],
        "missing_values": profile["total_missing_values"],
        "duplicate_rows": profile["duplicate_rows"],
        "duplicate_customer_ids": profile["duplicate_customer_ids"],
        "churn_distribution": profile["churn_distribution"],
        "churn_rate": profile["churn_rate"],
        "numeric_ranges": numeric_ranges,
        "categorical_analysis": categories,
        "total_charges_analysis": charge_analysis,
        "feature_duplicates": duplicate_analysis,
        "text_quality": text_quality,
        "limitations": list(LIMITATIONS),
        "methodological_decisions": [
            "Preserve the raw dataset.",
            "Exclude CustomerID from predictive features.",
            "Do not correct TotalCharges using an assumed formula.",
            "Perform target-aware leakage investigation on training data.",
            "Investigate simple prediction rules during modelling.",
            "Do not use holdout results to make modelling decisions.",
            "Do not claim real-world predictive performance.",
        ],
    }


def run_quality_audit() -> dict[str, Any]:
    """Execute the complete data quality investigation."""
    configure_logging()

    data = load_dataset()
    validate_schema(data)

    logger.info("Investigating %s customer records.", len(data))

    report = generate_quality_report(data)

    output_path = PROCESSED_DATA_DIR / "data_quality.json"

    save_profile(report, output_path)

    logger.info("Data quality investigation completed.")

    return report


if __name__ == "__main__":
    run_quality_audit()