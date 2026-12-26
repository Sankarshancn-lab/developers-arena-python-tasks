"""Define predictive features and reusable preprocessing pipelines."""

import logging
from collections.abc import Sequence
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    EXPECTED_COLUMNS,
    ID_COLUMN,
    PROCESSED_DATA_DIR,
    TARGET_COLUMN,
    configure_logging,
)
from src.data import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    save_profile,
)
from src.split import load_training_data

logger = logging.getLogger(__name__)

BINARY_FEATURES = ("SeniorCitizen",)

NUMERIC_FEATURES = tuple(
    column
    for column in NUMERIC_COLUMNS
    if column not in (*BINARY_FEATURES, TARGET_COLUMN)
)

CATEGORICAL_FEATURES = CATEGORICAL_COLUMNS

FEATURE_COLUMNS = tuple(
    column
    for column in EXPECTED_COLUMNS
    if column not in (ID_COLUMN, TARGET_COLUMN)
)

FEATURE_SETS = {
    "full": FEATURE_COLUMNS,
    "tenure_only": ("Tenure",),
    "without_tenure": tuple(
        column
        for column in FEATURE_COLUMNS
        if column != "Tenure"
    ),
    "without_total_charges": tuple(
        column
        for column in FEATURE_COLUMNS
        if column != "TotalCharges"
    ),
    "without_senior_citizen": tuple(
        column
        for column in FEATURE_COLUMNS
        if column != "SeniorCitizen"
    ),
}

FEATURE_REPORT_PATH = (
    PROCESSED_DATA_DIR / "feature_specification.json"
)


def validate_feature_names(
    feature_names: Sequence[str],
) -> tuple[str, ...]:
    """Validate a proposed collection of predictive features."""
    names = tuple(feature_names)

    if not names:
        raise ValueError("Feature selection cannot be empty.")

    if len(set(names)) != len(names):
        raise ValueError("Duplicate feature names detected.")

    unsupported = set(names) - set(FEATURE_COLUMNS)

    if unsupported:
        raise ValueError(
            f"Unsupported predictive features: {sorted(unsupported)}"
        )

    return names


def select_features(
    data: pd.DataFrame,
    feature_names: Sequence[str] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Select approved predictive features in a consistent order."""
    names = validate_feature_names(feature_names)

    missing = set(names) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required features: {sorted(missing)}"
        )

    return data.loc[:, list(names)].copy()


def split_features_target(
    data: pd.DataFrame,
    feature_names: Sequence[str] = FEATURE_COLUMNS,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictive attributes from the target variable."""
    if TARGET_COLUMN not in data.columns:
        raise ValueError("Target column is missing.")

    features = select_features(data, feature_names)

    target = data[TARGET_COLUMN].copy()

    return features, target


def build_preprocessor(
    feature_names: Sequence[str] = FEATURE_COLUMNS,
) -> ColumnTransformer:
    """Construct an unfitted preprocessing transformer."""
    names = validate_feature_names(feature_names)

    numeric = [
        feature
        for feature in names
        if feature in NUMERIC_FEATURES
    ]

    categorical = [
        feature
        for feature in names
        if feature in CATEGORICAL_FEATURES
    ]

    binary = [
        feature
        for feature in names
        if feature in BINARY_FEATURES
    ]

    transformers = []

    if numeric:
        transformers.append(
            (
                "numeric",
                StandardScaler(),
                numeric,
            )
        )

    if categorical:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical,
            )
        )

    if binary:
        transformers.append(
            (
                "binary",
                "passthrough",
                binary,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_pipeline(
    estimator: BaseEstimator,
    feature_names: Sequence[str] = FEATURE_COLUMNS,
) -> Pipeline:
    """Create a fresh preprocessing and modelling pipeline."""
    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(feature_names),
            ),
            (
                "model",
                clone(estimator),
            ),
        ]
    )


def generate_feature_report(
    training_data: pd.DataFrame,
) -> dict[str, Any]:
    """Document feature selection without fitting a model."""
    features, target = split_features_target(training_data)

    return {
        "analysis_scope": "training_only",
        "training_rows": len(features),
        "feature_count": features.shape[1],
        "features": features.columns.tolist(),
        "target": TARGET_COLUMN,
        "excluded_columns": [ID_COLUMN, TARGET_COLUMN],
        "feature_groups": {
            "numeric": list(NUMERIC_FEATURES),
            "categorical": list(CATEGORICAL_FEATURES),
            "binary": list(BINARY_FEATURES),
        },
        "preprocessing": {
            "numeric": "StandardScaler",
            "categorical": (
                "OneHotEncoder with unknown-category handling"
            ),
            "binary": "Passthrough",
            "missing_values": (
                "Validated inputs; no silent imputation"
            ),
        },
        "feature_sets": {
            name: list(columns)
            for name, columns in FEATURE_SETS.items()
        },
        "target_distribution": {
            str(label): int(count)
            for label, count in target.value_counts().items()
        },
        "model_fitted": False,
        "limitations": [
            "Dataset provenance remains unverified.",
            "Possible synthetic or rule-generated target labels.",
            "Tenure has an unusually strong association with churn.",
            "TotalCharges has unresolved consistency concerns.",
            "Age-related subgroup performance requires review.",
            "Real-world predictive performance cannot be inferred.",
        ],
        "decisions": [
            "Exclude CustomerID from model input.",
            "Exclude Churn from model input.",
            "Fit preprocessing inside each training fold.",
            "Do not construct assumed charge arithmetic features.",
            "Compare models using predefined feature ablations.",
            "Reserve the holdout partition for final evaluation.",
        ],
    }


def run_feature_setup() -> dict[str, Any]:
    """Generate the training feature specification."""
    configure_logging()

    training_data = load_training_data()

    report = generate_feature_report(training_data)

    save_profile(report, FEATURE_REPORT_PATH)

    logger.info(
        "Training records: %s",
        report["training_rows"],
    )

    logger.info(
        "Candidate predictive features: %s",
        report["feature_count"],
    )

    logger.info("Feature groups: %s", report["feature_groups"])
    logger.info("Feature specification completed.")

    return report


if __name__ == "__main__":
    run_feature_setup()