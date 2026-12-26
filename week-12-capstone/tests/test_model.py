"""Test threshold optimization and persisted model integrity."""

import json

import joblib
import numpy as np
import pytest

from src.features import select_features
from src.finalize import (
    METADATA_PATH,
    MODEL_PATH,
    optimize_threshold,
)
from src.quality import calculate_file_hash
from src.split import load_training_data
from src.tune import TUNING_REPORT_PATH


def test_threshold_optimization() -> None:
    """Identify an improved threshold using synthetic scores."""
    result = optimize_threshold(
        [0, 1, 0, 1],
        [0.1, 0.4, 0.2, 0.35],
    )

    assert result["selected_threshold"] == pytest.approx(0.35)

    assert result["optimized_metrics"]["f1"] == (
        pytest.approx(1.0)
    )


def test_threshold_never_reduces_f1() -> None:
    """Verify that optimization retains or improves the default F1."""
    report = optimize_threshold(
        [0, 1, 1, 0],
        [0.1, 0.8, 0.6, 0.7],
    )

    assert report["optimized_metrics"]["f1"] >= (
        report["default_metrics"]["f1"] - 1e-12
    )

    assert 0 < report["selected_threshold"] < 1


def test_invalid_threshold_inputs() -> None:
    """Reject threshold optimization with an invalid target."""
    with pytest.raises(ValueError, match="both binary classes"):
        optimize_threshold(
            [0, 0],
            [0.1, 0.2],
        )


def test_model_metadata_integrity() -> None:
    """Verify model fingerprints and stored selection metadata."""
    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    tuning_report = json.loads(
        TUNING_REPORT_PATH.read_text(encoding="utf-8")
    )

    recommendation = tuning_report["recommendation"]

    assert MODEL_PATH.is_file()
    assert metadata["model_sha256"] == (
        calculate_file_hash(MODEL_PATH)
    )

    assert metadata["candidate_id"] == (
        recommendation["candidate_id"]
    )

    assert metadata["features"] == recommendation["features"]
    assert metadata["training_rows"] == 400
    assert metadata["feature_count"] == 5
    assert metadata["model_fitted"] is True
    assert metadata["holdout_evaluated"] is False
    assert metadata["serialization_verified"] is True
    assert 0 < metadata["threshold"] < 1


def test_persisted_pipeline_predictions() -> None:
    """Verify predictions from the locally generated model artifact."""
    metadata = json.loads(
        METADATA_PATH.read_text(encoding="utf-8")
    )

    assert metadata["model_sha256"] == (
        calculate_file_hash(MODEL_PATH)
    )

    pipeline = joblib.load(MODEL_PATH)

    training_data = load_training_data()

    features = select_features(
        training_data.iloc[:5],
        metadata["features"],
    )

    probabilities = pipeline.predict_proba(features)

    assert pipeline.classes_.tolist() == [0, 1]

    assert list(pipeline.feature_names_in_) == (
        metadata["features"]
    )

    assert probabilities.shape == (5, 2)
    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(5),
        atol=1e-12,
    )