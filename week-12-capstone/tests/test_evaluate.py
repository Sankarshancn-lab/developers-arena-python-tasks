"""Test model metrics, cross-validation and baseline report integrity."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import CV_FOLDS
from src.evaluate import (
    evaluate_binary,
    evaluate_cross_validation,
)
from src.features import build_pipeline
from src.train import BASELINE_REPORT_PATH


def test_perfect_classification_metrics() -> None:
    """Verify metrics for perfectly separated binary outcomes."""
    result = evaluate_binary(
        [0, 1, 0, 1],
        [0.1, 0.9, 0.2, 0.8],
    )

    for metric in (
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "accuracy",
    ):
        assert result[metric] == pytest.approx(1.0)

    assert result["confusion_matrix"] == [[2, 0], [0, 2]]


def test_capture_with_tied_scores() -> None:
    """Verify deterministic ranking when predictions are tied."""
    result = evaluate_binary(
        [1, 0, 1, 0],
        [0.5, 0.5, 0.5, 0.5],
    )

    capture = result["churn_capture"]["top_10_percent"]

    assert capture["customer_budget"] == 1
    assert capture["churners_captured"] == 1
    assert capture["capture_rate"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("labels", "scores", "message"),
    [
        (
            [0, 1],
            [0.2],
            "same length",
        ),
        (
            [0, 1],
            [0.2, 1.2],
            "finite scores between",
        ),
        (
            [0, 1],
            [0.2, float("nan")],
            "finite scores between",
        ),
        (
            [0, 0],
            [0.2, 0.1],
            "both binary classes",
        ),
    ],
)
def test_invalid_evaluation_inputs(
    labels: list[int],
    scores: list[float],
    message: str,
) -> None:
    """Reject invalid evaluation inputs."""
    with pytest.raises(ValueError, match=message):
        evaluate_binary(labels, scores)


def test_cross_validation_coverage() -> None:
    """Verify complete out-of-fold coverage using synthetic records."""
    features = pd.DataFrame(
        {"Tenure": list(range(1, 21))}
    )

    target = pd.Series([0, 1] * 10)

    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        ("Tenure",),
    )

    report, scores = evaluate_cross_validation(
        pipeline,
        features,
        target,
    )

    assert report["cv_folds"] == CV_FOLDS
    assert len(report["fold_metrics"]) == CV_FOLDS
    assert scores.shape == (20,)
    assert np.isfinite(scores).all()

    matrix = np.asarray(
        report["oof_metrics"]["confusion_matrix"]
    )

    assert matrix.sum() == 20


def test_baseline_report_integrity() -> None:
    """Verify the actual baseline report and holdout policy."""
    report = json.loads(
        BASELINE_REPORT_PATH.read_text(encoding="utf-8")
    )

    assert report["training_rows"] == 400
    assert report["holdout_evaluated"] is False
    assert report["final_model_selected"] is False
    assert report["primary_metric"] == "average_precision"
    assert len(report["experiments"]) == 6

    for experiment in report["experiments"].values():
        assert len(experiment["fold_metrics"]) == CV_FOLDS

        matrix = np.asarray(
            experiment["oof_metrics"]["confusion_matrix"]
        )

        assert matrix.sum() == 400

    assert report["tenure_rule_investigation"][
        "training_only_descriptive"
    ] is True