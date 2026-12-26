"""Calculate classification and retention prioritization metrics."""

from math import ceil
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import (
    CLASSIFICATION_THRESHOLD,
    CV_FOLDS,
    RANDOM_STATE,
    TOP_RISK_PERCENTAGES,
)

SCALAR_METRICS = (
    "average_precision",
    "roc_auc",
    "precision",
    "recall",
    "f1",
    "accuracy",
)


def validate_evaluation_inputs(
    y_true: ArrayLike,
    scores: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate binary outcomes and numerical prediction scores."""
    labels = np.asarray(y_true)
    probabilities = np.asarray(scores, dtype=float)

    if labels.ndim != 1 or probabilities.ndim != 1:
        raise ValueError("Evaluation inputs must be one-dimensional.")

    if len(labels) != len(probabilities):
        raise ValueError("Evaluation inputs must have the same length.")

    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Evaluation requires both binary classes.")

    if not (
        np.isfinite(probabilities).all()
        and ((probabilities >= 0) & (probabilities <= 1)).all()
    ):
        raise ValueError("Expected finite scores between 0 and 1.")

    return labels, probabilities


def calculate_churn_capture(
    labels: np.ndarray,
    probabilities: np.ndarray,
    fraction: float,
) -> dict[str, Any]:
    """Calculate churners captured within a ranked customer budget."""
    if not 0 < fraction <= 1:
        raise ValueError("Capture fraction must be between 0 and 1.")

    customer_budget = ceil(len(labels) * fraction)

    ranked_indices = np.argsort(
        -probabilities,
        kind="stable",
    )

    selected = ranked_indices[:customer_budget]

    captured = int(labels[selected].sum())
    total_churners = int(labels.sum())

    return {
        "customer_budget": customer_budget,
        "churners_captured": captured,
        "total_churners": total_churners,
        "capture_rate": captured / total_churners,
    }


def evaluate_binary(
    y_true: ArrayLike,
    scores: ArrayLike,
    threshold: float = CLASSIFICATION_THRESHOLD,
) -> dict[str, Any]:
    """Calculate binary classification and business metrics."""
    labels, probabilities = validate_evaluation_inputs(
        y_true,
        scores,
    )

    if not 0 < threshold < 1:
        raise ValueError("Classification threshold must be between 0 and 1.")

    predictions = (probabilities >= threshold).astype(int)

    capture_results = {
        f"top_{int(fraction * 100)}_percent": (
            calculate_churn_capture(
                labels,
                probabilities,
                fraction,
            )
        )
        for fraction in TOP_RISK_PERCENTAGES
    }

    return {
        "threshold": threshold,
        "average_precision": float(
            average_precision_score(labels, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(labels, probabilities)
        ),
        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=[0, 1],
        ).tolist(),
        "churn_capture": capture_results,
    }


def create_cross_validator() -> StratifiedKFold:
    """Create the shared reproducible cross-validation strategy."""
    return StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def summarize_fold_metrics(
    folds: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize scalar metrics across validation folds."""
    return {
        metric: {
            "mean": float(
                np.mean(
                    [fold[metric] for fold in folds]
                )
            ),
            "std": float(
                np.std(
                    [fold[metric] for fold in folds],
                    ddof=1,
                )
            ),
        }
        for metric in SCALAR_METRICS
    }


def evaluate_cross_validation(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate fresh pipelines using stratified out-of-fold scores."""
    validator = create_cross_validator()

    oof_scores = np.full(len(target), np.nan)

    folds = []

    for fold_number, indices in enumerate(
        validator.split(features, target),
        start=1,
    ):
        train_indices, validation_indices = indices

        estimator = clone(pipeline)

        estimator.fit(
            features.iloc[train_indices],
            target.iloc[train_indices],
        )

        probabilities = estimator.predict_proba(
            features.iloc[validation_indices]
        )[:, 1]

        oof_scores[validation_indices] = probabilities

        fold_metrics = evaluate_binary(
            target.iloc[validation_indices],
            probabilities,
        )

        folds.append(
            {
                "fold": fold_number,
                **fold_metrics,
            }
        )

    if not np.isfinite(oof_scores).all():
        raise RuntimeError("Incomplete out-of-fold prediction coverage.")

    report = {
        "cv_folds": CV_FOLDS,
        "fold_metrics": folds,
        "cv_summary": summarize_fold_metrics(folds),
        "oof_metrics": evaluate_binary(target, oof_scores),
    }

    return report, oof_scores