"""Test feature selection and preprocessing pipeline behavior."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from src.config import ID_COLUMN, RANDOM_STATE, TARGET_COLUMN
from src.features import (
    FEATURE_COLUMNS,
    FEATURE_REPORT_PATH,
    FEATURE_SETS,
    build_pipeline,
    select_features,
    split_features_target,
    validate_feature_names,
)


@pytest.fixture
def feature_sample() -> pd.DataFrame:
    """Provide synthetic records for isolated pipeline testing."""
    return pd.DataFrame(
        {
            "CustomerID": ["C001", "C002", "C003", "C004"],
            "Tenure": [5, 12, 30, 45],
            "MonthlyCharges": [120, 90, 70, 45],
            "TotalCharges": [500, 1500, 3200, 4100],
            "Contract": [
                "Month-to-month",
                "Month-to-month",
                "One year",
                "Two year",
            ],
            "PaymentMethod": [
                "Credit Card",
                "Electronic Check",
                "Bank Transfer",
                "Credit Card",
            ],
            "PaperlessBilling": ["Yes", "No", "Yes", "No"],
            "SeniorCitizen": [0, 1, 0, 1],
            "Churn": [1, 1, 0, 0],
        }
    )


def test_feature_selection(feature_sample: pd.DataFrame) -> None:
    """Exclude identifiers and the prediction target."""
    features, target = split_features_target(feature_sample)

    assert tuple(features.columns) == FEATURE_COLUMNS
    assert features.shape == (4, 7)
    assert ID_COLUMN not in features.columns
    assert TARGET_COLUMN not in features.columns
    assert target.name == TARGET_COLUMN


@pytest.mark.parametrize(
    ("names", "message"),
    [
        ((), "cannot be empty"),
        (("CustomerID",), "Unsupported predictive features"),
        (("Churn",), "Unsupported predictive features"),
        (("Unknown",), "Unsupported predictive features"),
        (("Tenure", "Tenure"), "Duplicate feature names"),
    ],
)
def test_invalid_feature_names(
    names: tuple[str, ...],
    message: str,
) -> None:
    """Reject invalid, duplicated or leaking feature selections."""
    with pytest.raises(ValueError, match=message):
        validate_feature_names(names)


def test_missing_feature(feature_sample: pd.DataFrame) -> None:
    """Reject records missing an approved predictive attribute."""
    invalid = feature_sample.drop(columns=["Tenure"])

    with pytest.raises(ValueError, match="Missing required features"):
        select_features(invalid)


def test_pipeline_structure() -> None:
    """Verify the combined preprocessing and estimator pipeline."""
    estimator = LogisticRegression(
        random_state=RANDOM_STATE,
    )

    pipeline = build_pipeline(estimator)

    assert isinstance(
        pipeline.named_steps["preprocessor"],
        ColumnTransformer,
    )

    assert isinstance(
        pipeline.named_steps["model"],
        LogisticRegression,
    )

    assert pipeline.named_steps["model"] is not estimator


def test_unknown_category_handling(
    feature_sample: pd.DataFrame,
) -> None:
    """Handle unseen categories without failing prediction."""
    features, target = split_features_target(feature_sample)

    pipeline = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
    )

    pipeline.fit(features, target)

    unknown_customer = features.iloc[[0]].copy()
    unknown_customer["Contract"] = "Unseen contract"

    probabilities = pipeline.predict_proba(unknown_customer)

    assert probabilities.shape == (1, 2)
    assert np.isfinite(probabilities).all()
    assert probabilities.sum() == pytest.approx(1.0)


def test_defensive_feature_exclusion(
    feature_sample: pd.DataFrame,
) -> None:
    """Ensure excluded columns cannot enter the transformer."""
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000)
    )

    pipeline.fit(
        feature_sample,
        feature_sample[TARGET_COLUMN],
    )

    names = (
        pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
        .tolist()
    )

    assert all(ID_COLUMN not in name for name in names)
    assert all(TARGET_COLUMN not in name for name in names)


def test_tenure_only_pipeline(
    feature_sample: pd.DataFrame,
) -> None:
    """Verify support for a single-feature ablation pipeline."""
    feature_names = FEATURE_SETS["tenure_only"]

    features, target = split_features_target(
        feature_sample,
        feature_names,
    )

    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        feature_names,
    )

    pipeline.fit(features, target)

    transformed_names = (
        pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
        .tolist()
    )

    assert transformed_names == ["numeric__Tenure"]
    assert pipeline.predict_proba(features).shape == (4, 2)


def test_feature_report_integrity() -> None:
    """Verify the actual training feature specification."""
    report = json.loads(
        FEATURE_REPORT_PATH.read_text(encoding="utf-8")
    )

    assert report["analysis_scope"] == "training_only"
    assert report["training_rows"] == 400
    assert report["feature_count"] == 7
    assert report["features"] == list(FEATURE_COLUMNS)
    assert report["model_fitted"] is False