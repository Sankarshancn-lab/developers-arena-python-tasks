"""Test tuning reconstruction and model-selection safeguards."""

import json
from typing import Any

from src.tune import (
    TUNING_REPORT_PATH,
    build_candidate_pipeline,
    recommend_candidate,
)


def make_candidate(
    family: str,
    features: list[str],
    scores: list[float],
) -> dict[str, Any]:
    """Construct synthetic comparison results for selection tests."""
    return {
        "family": family,
        "features": features,
        "parameters": {},
        "cv_summary": {
            "average_precision": {
                "mean": sum(scores) / len(scores),
            }
        },
        "fold_metrics": [
            {"average_precision": score}
            for score in scores
        ],
    }


def test_prefer_reduced_logistic_model() -> None:
    """Prefer fewer features when AP remains comparable."""
    candidates = {
        "full_logistic": make_candidate(
            "logistic",
            ["Tenure", "TotalCharges", "SeniorCitizen"],
            [0.90] * 5,
        ),
        "reduced_logistic": make_candidate(
            "logistic",
            ["Tenure"],
            [0.895] * 5,
        ),
        "tree": make_candidate(
            "decision_tree",
            ["Tenure"],
            [0.91] * 5,
        ),
    }

    result = recommend_candidate(candidates)

    assert result["candidate_id"] == "reduced_logistic"


def test_complex_model_requires_consistent_improvement() -> None:
    """Reject an alternative with insufficient paired-fold wins."""
    candidates = {
        "logistic": make_candidate(
            "logistic",
            ["Tenure"],
            [0.90] * 5,
        ),
        "tree": make_candidate(
            "decision_tree",
            ["Tenure"],
            [0.99, 0.99, 0.99, 0.86, 0.86],
        ),
    }

    result = recommend_candidate(candidates)

    assert result["candidate_id"] == "logistic"


def test_select_clearly_better_alternative() -> None:
    """Recommend an alternative that meets both improvement criteria."""
    candidates = {
        "logistic": make_candidate(
            "logistic",
            ["Tenure"],
            [0.80] * 5,
        ),
        "tree": make_candidate(
            "decision_tree",
            ["Tenure"],
            [0.84] * 5,
        ),
    }

    result = recommend_candidate(candidates)

    assert result["candidate_id"] == "tree"


def test_pipeline_reconstruction() -> None:
    """Verify reconstruction using stored hyperparameters."""
    pipeline = build_candidate_pipeline(
        "logistic",
        ("Tenure",),
        {
            "model__C": 0.1,
            "model__class_weight": "balanced",
        },
    )

    parameters = pipeline.get_params()

    assert parameters["model__C"] == 0.1
    assert parameters["model__class_weight"] == "balanced"


def test_tuning_report_integrity() -> None:
    """Verify the actual training-only comparison report."""
    report = json.loads(
        TUNING_REPORT_PATH.read_text(encoding="utf-8")
    )

    assert report["training_rows"] == 400
    assert report["primary_metric"] == "average_precision"
    assert report["holdout_evaluated"] is False
    assert report["final_model_selected"] is False

    assert len(report["feature_ablations"]) == 6
    assert len(report["tuned_candidates"]) == 12

    recommended = report["recommendation"]["candidate_id"]

    assert recommended in report["tuned_candidates"]

    assert set(report["ranking"]) == set(
        report["tuned_candidates"]
    )