"""Evaluate baseline models and investigate suspicious churn patterns."""

import logging
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CV_FOLDS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    configure_logging,
)
from src.data import save_profile
from src.evaluate import (
    evaluate_binary,
    evaluate_cross_validation,
)
from src.features import (
    FEATURE_SETS,
    build_pipeline,
    split_features_target,
)
from src.split import load_training_data

logger = logging.getLogger(__name__)

BASELINE_REPORT_PATH = (
    PROCESSED_DATA_DIR / "baseline_results.json"
)

EXPLORATORY_TENURE_THRESHOLD = 12


def create_baseline_experiments(
) -> dict[str, tuple[BaseEstimator, str]]:
    """Define baseline estimators and predefined feature sets."""
    logistic = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    return {
        "dummy_prior": (
            DummyClassifier(strategy="prior"),
            "full",
        ),
        "logistic_full": (
            logistic,
            "full",
        ),
        "logistic_tenure_only": (
            logistic,
            "tenure_only",
        ),
        "logistic_without_tenure": (
            logistic,
            "without_tenure",
        ),
        "tenure_decision_stump": (
            DecisionTreeClassifier(
                max_depth=1,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
            ),
            "tenure_only",
        ),
        "shallow_tree_full": (
            DecisionTreeClassifier(
                max_depth=2,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
            ),
            "full",
        ),
    }


def evaluate_baseline_experiment(
    data: pd.DataFrame,
    estimator: BaseEstimator,
    feature_set: str,
) -> dict[str, Any]:
    """Evaluate an individual experiment on the training partition."""
    feature_names = FEATURE_SETS[feature_set]

    features, target = split_features_target(
        data,
        feature_names,
    )

    pipeline = build_pipeline(
        estimator,
        feature_names,
    )

    results, _ = evaluate_cross_validation(
        pipeline,
        features,
        target,
    )

    return {
        "model_type": type(estimator).__name__,
        "feature_set": feature_set,
        "features": list(feature_names),
        **results,
    }


def investigate_tenure_rule(
    data: pd.DataFrame,
) -> dict[str, Any]:
    """Examine the tenure rule previously identified during EDA."""
    target = data[TARGET_COLUMN]

    short_tenure = data["Tenure"].le(
        EXPLORATORY_TENURE_THRESHOLD
    )

    rule_scores = short_tenure.astype(float)

    return {
        "rule": "Predict churn when Tenure <= 12",
        "training_only_descriptive": True,
        "threshold_selected_from": "training EDA",
        "short_tenure_customers": int(short_tenure.sum()),
        "short_tenure_churners": int(
            target.loc[short_tenure].sum()
        ),
        "long_tenure_customers": int(
            (~short_tenure).sum()
        ),
        "long_tenure_churners": int(
            target.loc[~short_tenure].sum()
        ),
        "descriptive_metrics": evaluate_binary(
            target,
            rule_scores,
        ),
        "interpretation": (
            "This rule was identified from the training EDA. "
            "Its results are descriptive, not independent "
            "validation. Binary rule scores are not calibrated "
            "churn probabilities."
        ),
    }


def run_baselines() -> dict[str, Any]:
    """Execute baseline cross-validation and leakage diagnostics."""
    configure_logging()

    training_data = load_training_data()

    experiments = create_baseline_experiments()

    results = {}

    for name, experiment in experiments.items():
        estimator, feature_set = experiment

        logger.info("Evaluating baseline: %s", name)

        result = evaluate_baseline_experiment(
            training_data,
            estimator,
            feature_set,
        )

        results[name] = result

        mean_ap = result["cv_summary"]["average_precision"]["mean"]

        logger.info(
            "%s | Mean Average Precision: %.6f",
            name,
            mean_ap,
        )

    report = {
        "evaluation_scope": "training_cross_validation_only",
        "training_rows": len(training_data),
        "cv_folds": CV_FOLDS,
        "primary_metric": "average_precision",
        "holdout_evaluated": False,
        "final_model_selected": False,
        "experiments": results,
        "tenure_rule_investigation": investigate_tenure_rule(
            training_data
        ),
        "leakage_checks": {
            "identifier_excluded": True,
            "target_excluded_from_features": True,
            "preprocessing_fitted_inside_folds": True,
            "tenure_only_experiment": True,
            "without_tenure_experiment": True,
            "shallow_tree_experiment": True,
            "feature_timestamps_verified": False,
            "label_generation_verified": False,
        },
        "limitations": [
            "Dataset provenance remains unverified.",
            "The dataset may be synthetic or rule-generated.",
            "Tenure showed unusually strong target association.",
            "TotalCharges has unresolved consistency concerns.",
            "Cross-validation results are internal estimates.",
            "Exploratory feature decisions used training data.",
            "High scores do not establish real-world performance.",
            "Feature availability before churn is unverified.",
            "Pooled out-of-fold scores may differ in calibration.",
            "Capture metrics use stable ordering for tied scores.",
        ],
        "conclusion": (
            "Baseline results support model comparison and "
            "further investigation. They do not prove the "
            "presence or absence of target leakage."
        ),
    }

    save_profile(report, BASELINE_REPORT_PATH)

    logger.info(
        "Completed %s baseline experiments.",
        len(results),
    )

    logger.info("Holdout evaluation has not been performed.")

    return report


if __name__ == "__main__":
    run_baselines()