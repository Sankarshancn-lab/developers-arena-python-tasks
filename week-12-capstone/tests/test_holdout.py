"""Test final holdout reporting and evaluation safeguards."""

import json

import numpy as np
import pandas as pd
import pytest

import src.holdout as holdout
from src.predict import load_model_bundle, predict_scores
from src.split import load_training_data


def test_subgroup_calculation() -> None:
    """Verify descriptive subgroup metrics using synthetic records."""
    data = pd.DataFrame(
        {
            "SeniorCitizen": [0, 0, 1, 1],
            "Churn": [0, 1, 0, 1],
        }
    )

    results = holdout.summarize_subgroups(
        data,
        np.array([0.1, 0.7, 0.8, 0.9]),
        0.6,
    )

    assert results[0]["precision"] == pytest.approx(1.0)
    assert results[0]["recall"] == pytest.approx(1.0)

    assert results[1]["precision"] == pytest.approx(0.5)
    assert results[1]["recall"] == pytest.approx(1.0)


def test_final_holdout_report() -> None:
    """Verify the completed evaluation report and frozen threshold."""
    _, metadata = load_model_bundle()

    report = json.loads(
        holdout.HOLDOUT_REPORT_PATH.read_text(
            encoding="utf-8"
        )
    )

    assert report["status"] == "completed"
    assert report["holdout_evaluated"] is True
    assert report["holdout_rows"] == 100
    assert report["training_rows"] == 400
    assert report["fixed_threshold"] == metadata["threshold"]
    assert report["model_sha256"] == metadata["model_sha256"]

    matrix = np.asarray(
        report["metrics"]["confusion_matrix"]
    )

    assert matrix.sum() == 100

    capture = report["metrics"]["churn_capture"]

    assert capture["top_10_percent"]["customer_budget"] == 10
    assert capture["top_20_percent"]["customer_budget"] == 20


def test_precision_recall_curve() -> None:
    """Verify the stored precision-recall curve coordinates."""
    report = json.loads(
        holdout.HOLDOUT_REPORT_PATH.read_text(
            encoding="utf-8"
        )
    )

    curve = report["precision_recall_curve"]

    assert len(curve["precision"]) == len(curve["recall"])

    assert len(curve["precision"]) == (
        len(curve["thresholds"]) + 1
    )

    assert all(
        0 <= value <= 1
        for value in curve["precision"]
    )

    assert all(
        0 <= value <= 1
        for value in curve["recall"]
    )


def test_evaluation_artifacts() -> None:
    """Verify that final evaluation documentation and charts exist."""
    assert holdout.HOLDOUT_MARKDOWN_PATH.is_file()

    filenames = (
        "holdout_precision_recall.png",
        "holdout_confusion_matrix.png",
    )

    for filename in filenames:
        path = holdout.EVALUATION_FIGURE_DIR / filename

        assert path.is_file()

        assert path.read_bytes().startswith(
            b"\x89PNG\r\n\x1a\n"
        )


def test_cached_holdout_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent repeated access to the holdout partition."""

    def reject_holdout_access() -> None:
        """Fail if the reserved partition is accessed again."""
        raise AssertionError("Holdout was accessed again.")

    monkeypatch.setattr(
        holdout,
        "load_holdout_data",
        reject_holdout_access,
    )

    result = holdout.run_holdout_evaluation()

    assert result["status"] == "completed"


def test_shared_prediction_service() -> None:
    """Verify shared prediction scores without accessing the holdout."""
    pipeline, metadata = load_model_bundle()

    data = load_training_data().iloc[:3]

    scores = predict_scores(
        data,
        pipeline,
        metadata,
    )

    assert scores.shape == (3,)
    assert np.isfinite(scores).all()