"""Provide validated customer predictions and risk prioritization."""

import json
from collections.abc import Mapping
from importlib.metadata import version
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import ID_COLUMN, MODEL_DIR
from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    select_features,
    validate_feature_names,
)
from src.quality import calculate_file_hash

MODEL_PATH = MODEL_DIR / "churn_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

EXPLANATION_REFERENCE_PATH = (
    MODEL_DIR / "explanation_reference.json"
)


def load_model_bundle(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> tuple[Pipeline, dict[str, Any]]:
    """Load and validate a trusted fitted model artifact."""
    if not metadata_path.is_file():
        raise FileNotFoundError("Model metadata is missing.")

    if not model_path.is_file():
        raise FileNotFoundError("Model artifact is missing.")

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    if metadata.get("metadata_version") != 1:
        raise ValueError("Unsupported model metadata version.")

    if metadata["model_sha256"] != calculate_file_hash(
        model_path
    ):
        raise ValueError("Model fingerprint mismatch.")

    expected_version = metadata["software_versions"][
        "scikit-learn"
    ]

    if version("scikit-learn") != expected_version:
        raise RuntimeError("Scikit-learn version mismatch.")

    validate_feature_names(metadata["features"])

    if not 0 < metadata["threshold"] < 1:
        raise ValueError("Invalid saved threshold.")

    pipeline = joblib.load(model_path)

    if not isinstance(pipeline, Pipeline):
        raise TypeError("Expected a fitted scikit-learn Pipeline.")

    if pipeline.classes_.tolist() != [0, 1]:
        raise ValueError("Unexpected model class ordering.")

    if list(pipeline.feature_names_in_) != metadata["features"]:
        raise ValueError("Model feature metadata mismatch.")

    return pipeline, metadata


def load_explanation_reference(
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Load the training-derived explanation reference."""
    if not EXPLANATION_REFERENCE_PATH.is_file():
        raise FileNotFoundError("Explanation reference is missing.")

    reference = json.loads(
        EXPLANATION_REFERENCE_PATH.read_text(
            encoding="utf-8"
        )
    )

    if reference["model_sha256"] != metadata["model_sha256"]:
        raise ValueError("Explanation model fingerprint mismatch.")

    if reference["features"] != metadata["features"]:
        raise ValueError("Explanation feature mismatch.")

    if reference["scope"] != "training_only":
        raise ValueError("Invalid explanation reference scope.")

    return reference


def predict_scores(
    data: pd.DataFrame,
    pipeline: Pipeline,
    metadata: dict[str, Any],
) -> np.ndarray:
    """Generate positive-class model scores consistently."""
    if data.empty:
        raise ValueError("Prediction input cannot be empty.")

    features = select_features(
        data,
        metadata["features"],
    )

    scores = pipeline.predict_proba(features)[:, 1]

    if not (
        np.isfinite(scores).all()
        and ((scores >= 0) & (scores <= 1)).all()
    ):
        raise RuntimeError("Invalid model prediction scores.")

    return scores


def validate_customer(
    customer: Mapping[str, Any],
    metadata: dict[str, Any],
    reference: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Validate customer attributes and flag extrapolation risks."""
    expected = set(metadata["features"])
    supplied = set(customer)

    missing = expected - supplied
    unexpected = supplied - expected

    if missing:
        raise ValueError(
            f"Missing customer attributes: {sorted(missing)}"
        )

    if unexpected:
        raise ValueError(
            f"Unexpected customer attributes: {sorted(unexpected)}"
        )

    validated = {}
    warnings = []

    for feature in metadata["features"]:
        value = customer[feature]

        if feature in NUMERIC_FEATURES:
            if isinstance(value, bool) or not isinstance(
                value,
                Real,
            ):
                raise ValueError(
                    f"{feature} must contain a numerical value."
                )

            number = float(value)

            if not isfinite(number) or number < 0:
                raise ValueError(
                    f"{feature} must be finite and non-negative."
                )

            if feature == "Tenure":
                if not number.is_integer():
                    raise ValueError(
                        "Tenure must be a whole number."
                    )

                validated[feature] = int(number)
            else:
                validated[feature] = number

            bounds = reference["observed_ranges"][feature]

            if not bounds["minimum"] <= number <= bounds["maximum"]:
                warnings.append(
                    f"{feature} is outside the observed "
                    "training range."
                )

        elif feature in CATEGORICAL_FEATURES:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{feature} must contain non-empty text."
                )

            text = value.strip()

            validated[feature] = text

            if text not in reference["observed_categories"][feature]:
                warnings.append(
                    f"{feature} contains an unseen category. "
                    "The prediction may be less reliable."
                )

        else:
            raise ValueError(
                f"Unsupported prediction attribute: {feature}"
            )

    return validated, warnings


def assign_risk_band(
    score: float,
    threshold: float,
) -> str:
    """Assign a prototype risk band using the frozen threshold."""
    if score >= threshold:
        return "High"

    if score >= threshold / 2:
        return "Medium"

    return "Low"


def predict_customer(
    customer: Mapping[str, Any],
    pipeline: Pipeline,
    metadata: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, Any]:
    """Predict and explain an individual customer's model score."""
    validated, warnings = validate_customer(
        customer,
        metadata,
        reference,
    )

    feature_names = metadata["features"]

    rows = [validated]

    for feature in feature_names:
        alternative = {
            **validated,
            feature: reference["reference_values"][feature],
        }

        rows.append(alternative)

    scores = predict_scores(
        pd.DataFrame(rows, columns=feature_names),
        pipeline,
        metadata,
    )

    original_score = float(scores[0])

    drivers = []

    for index, feature in enumerate(
        feature_names,
        start=1,
    ):
        reference_score = float(scores[index])

        difference = original_score - reference_score

        drivers.append(
            {
                "feature": feature,
                "customer_value": validated[feature],
                "reference_value": reference[
                    "reference_values"
                ][feature],
                "reference_score": reference_score,
                "score_difference": difference,
            }
        )

    drivers.sort(
        key=lambda driver: abs(driver["score_difference"]),
        reverse=True,
    )

    threshold = metadata["threshold"]

    return {
        "churn_probability": original_score,
        "probability_calibrated": False,
        "predicted_churn": int(
            original_score >= threshold
        ),
        "risk_band": assign_risk_band(
            original_score,
            threshold,
        ),
        "classification_threshold": threshold,
        "drivers": drivers,
        "input_warnings": warnings,
        "explanation_method": (
            "One-feature substitution using training references."
        ),
        "explanation_limitation": (
            "Score changes are descriptive model sensitivities. "
            "They are not additive contributions or causal effects."
        ),
    }


def rank_customers(
    data: pd.DataFrame,
    pipeline: Pipeline,
    metadata: dict[str, Any],
    reference: dict[str, Any],
    contact_threshold: float | None = None,
) -> pd.DataFrame:
    """Rank validated customer records by estimated churn risk."""
    if data.empty:
        raise ValueError("No customers available for ranking.")

    if ID_COLUMN not in data.columns:
        raise ValueError("CustomerID is required for ranking.")

    identifiers = data[ID_COLUMN]

    if not identifiers.map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ValueError("Invalid customer identifiers.")

    if identifiers.duplicated().any():
        raise ValueError("Duplicate customer identifiers.")

    threshold = metadata["threshold"]

    priority_threshold = (
        threshold
        if contact_threshold is None
        else contact_threshold
    )

    if not 0 <= priority_threshold <= 1:
        raise ValueError("Contact threshold must be between 0 and 1.")

    features = select_features(
        data,
        metadata["features"],
    )

    rows = []
    warning_messages = []

    for record in features.to_dict(orient="records"):
        validated, warnings = validate_customer(
            record,
            metadata,
            reference,
        )

        rows.append(validated)
        warning_messages.append("; ".join(warnings))

    ranked = pd.DataFrame(
        rows,
        columns=metadata["features"],
    )

    scores = predict_scores(
        ranked,
        pipeline,
        metadata,
    )

    ranked.insert(
        0,
        ID_COLUMN,
        identifiers.to_numpy(),
    )

    ranked["churn_probability"] = scores

    ranked["predicted_churn"] = (
        scores >= threshold
    ).astype(int)

    ranked["risk_band"] = [
        assign_risk_band(float(score), threshold)
        for score in scores
    ]

    ranked["contact_priority"] = (
        scores >= priority_threshold
    )

    ranked["input_warnings"] = warning_messages

    ranked = ranked.sort_values(
        "churn_probability",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)

    ranked.insert(
        0,
        "risk_rank",
        range(1, len(ranked) + 1),
    )

    return ranked