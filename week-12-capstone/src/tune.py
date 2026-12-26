"""Compare model families, feature ablations and tuned pipelines."""

import logging
from collections.abc import Sequence
from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    configure_logging,
)
from src.data import save_profile
from src.evaluate import (
    create_cross_validator,
    evaluate_cross_validation,
)
from src.features import (
    FEATURE_SETS,
    build_pipeline,
    split_features_target,
)
from src.split import load_training_data

logger = logging.getLogger(__name__)

TUNING_REPORT_PATH = (
    PROCESSED_DATA_DIR / "model_comparison.json"
)

FEATURE_TOLERANCE = 0.01
COMPLEXITY_MARGIN = 0.02
REQUIRED_FOLD_WINS = 4

EXPERIMENT_FEATURE_SETS = {
    **FEATURE_SETS,
    "without_total_charges_and_senior_citizen": tuple(
        feature
        for feature in FEATURE_SETS["full"]
        if feature not in ("TotalCharges", "SeniorCitizen")
    ),
}

TUNING_FEATURE_SETS = (
    "full",
    "without_total_charges",
    "without_senior_citizen",
    "without_total_charges_and_senior_citizen",
)

FAMILY_ORDER = {
    "logistic": 0,
    "decision_tree": 1,
    "random_forest": 2,
}

PARAMETER_GRIDS = {
    "logistic": {
        "model__C": [0.1, 1.0, 10.0],
        "model__class_weight": [None, "balanced"],
    },
    "decision_tree": {
        "model__max_depth": [2, 3],
        "model__min_samples_leaf": [5, 10],
        "model__class_weight": [None, "balanced"],
    },
    "random_forest": {
        "model__max_depth": [3, 5],
        "model__min_samples_leaf": [3, 8],
    },
}


def create_estimator(family: str) -> BaseEstimator:
    """Construct a fresh estimator for a supported model family."""
    if family == "logistic":
        return LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        )

    if family == "decision_tree":
        return DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        )

    if family == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )

    raise ValueError(f"Unsupported model family: {family}")


def build_candidate_pipeline(
    family: str,
    feature_names: Sequence[str],
    parameters: dict[str, Any] | None = None,
) -> Pipeline:
    """Reconstruct an unfitted candidate pipeline."""
    pipeline = build_pipeline(
        create_estimator(family),
        feature_names,
    )

    if parameters:
        pipeline.set_params(**parameters)

    return pipeline


def evaluate_candidate(
    data: pd.DataFrame,
    family: str,
    feature_set: str,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a specified model and feature combination."""
    feature_names = EXPERIMENT_FEATURE_SETS[feature_set]

    features, target = split_features_target(
        data,
        feature_names,
    )

    pipeline = build_candidate_pipeline(
        family,
        feature_names,
        parameters,
    )

    evaluation, _ = evaluate_cross_validation(
        pipeline,
        features,
        target,
    )

    return {
        "family": family,
        "feature_set": feature_set,
        "features": list(feature_names),
        "parameters": parameters or {},
        **evaluation,
    }


def mean_average_precision(
    result: dict[str, Any],
) -> float:
    """Extract the primary cross-validation selection metric."""
    return float(
        result["cv_summary"]["average_precision"]["mean"]
    )


def run_feature_ablations(
    data: pd.DataFrame,
) -> dict[str, Any]:
    """Compare feature subsets using fixed logistic regression."""
    results = {}

    for feature_set in EXPERIMENT_FEATURE_SETS:
        logger.info("Running feature ablation: %s", feature_set)

        result = evaluate_candidate(
            data,
            "logistic",
            feature_set,
        )

        results[feature_set] = result

        logger.info(
            "Ablation %s | Mean AP: %.6f",
            feature_set,
            mean_average_precision(result),
        )

    return results


def search_candidate(
    data: pd.DataFrame,
    family: str,
    feature_set: str,
) -> dict[str, Any]:
    """Tune one candidate using training-only grid search."""
    feature_names = EXPERIMENT_FEATURE_SETS[feature_set]

    features, target = split_features_target(
        data,
        feature_names,
    )

    pipeline = build_candidate_pipeline(
        family,
        feature_names,
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAMETER_GRIDS[family],
        scoring="average_precision",
        cv=create_cross_validator(),
        refit=False,
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
    )

    search.fit(features, target)

    best_parameters = dict(search.best_params_)

    result = evaluate_candidate(
        data,
        family,
        feature_set,
        best_parameters,
    )

    trial_results = [
        {
            "parameters": dict(parameters),
            "mean_average_precision": float(mean),
            "std_ap_population": float(std),
            "rank": int(rank),
        }
        for parameters, mean, std, rank in zip(
            search.cv_results_["params"],
            search.cv_results_["mean_test_score"],
            search.cv_results_["std_test_score"],
            search.cv_results_["rank_test_score"],
            strict=True,
        )
    ]

    result["grid_search"] = {
        "scoring": "average_precision",
        "best_parameters": best_parameters,
        "best_mean_average_precision": float(search.best_score_),
        "trials": trial_results,
        "trial_count": len(trial_results),
    }

    return result


def run_model_search(
    data: pd.DataFrame,
) -> dict[str, Any]:
    """Tune each model family on predefined feature subsets."""
    results = {}

    for family in FAMILY_ORDER:
        for feature_set in TUNING_FEATURE_SETS:
            name = f"{family}__{feature_set}"

            logger.info("Tuning candidate: %s", name)

            result = search_candidate(
                data,
                family,
                feature_set,
            )

            results[name] = result

            logger.info(
                "%s | Mean AP: %.6f | Parameters: %s",
                name,
                mean_average_precision(result),
                result["parameters"],
            )

    return results


def choose_near_best(
    candidates: dict[str, Any],
) -> str:
    """Prefer simpler candidates within the predefined AP margin."""
    best_score = max(
        mean_average_precision(result)
        for result in candidates.values()
    )

    eligible = [
        name
        for name, result in candidates.items()
        if mean_average_precision(result)
        >= best_score - FEATURE_TOLERANCE
    ]

    def preference(name: str) -> tuple[Any, ...]:
        """Rank eligible candidates by simplicity and feature quality."""
        result = candidates[name]
        features = result["features"]

        return (
            FAMILY_ORDER[result["family"]],
            len(features),
            "TotalCharges" in features,
            "SeniorCitizen" in features,
            -mean_average_precision(result),
            name,
        )

    return min(eligible, key=preference)


def paired_fold_wins(
    candidate: dict[str, Any],
    reference: dict[str, Any],
) -> int:
    """Count validation folds where a candidate beats the reference."""
    return sum(
        candidate_fold["average_precision"]
        > reference_fold["average_precision"]
        for candidate_fold, reference_fold in zip(
            candidate["fold_metrics"],
            reference["fold_metrics"],
            strict=True,
        )
    )


def recommend_candidate(
    results: dict[str, Any],
) -> dict[str, Any]:
    """Recommend a candidate using the predefined selection policy."""
    logistic_candidates = {
        name: result
        for name, result in results.items()
        if result["family"] == "logistic"
    }

    reference_name = max(
        logistic_candidates,
        key=lambda name: mean_average_precision(
            logistic_candidates[name]
        ),
    )

    reference = logistic_candidates[reference_name]

    preferred_logistic = choose_near_best(
        logistic_candidates
    )

    eligible_alternatives = {}

    complexity_assessment = {}

    for name, result in results.items():
        if result["family"] == "logistic":
            continue

        improvement = (
            mean_average_precision(result)
            - mean_average_precision(reference)
        )

        wins = paired_fold_wins(result, reference)

        qualifies = (
            improvement >= COMPLEXITY_MARGIN
            and wins >= REQUIRED_FOLD_WINS
        )

        complexity_assessment[name] = {
            "average_precision_improvement": improvement,
            "paired_fold_wins": wins,
            "qualifies": qualifies,
        }

        if qualifies:
            eligible_alternatives[name] = result

    if eligible_alternatives:
        selected = choose_near_best(
            eligible_alternatives
        )

        reason = (
            "An alternative model satisfies the predefined "
            "improvement and paired-fold consistency criteria."
        )
    else:
        selected = preferred_logistic

        reason = (
            "No alternative model satisfies the predefined "
            "complexity improvement criteria. Prefer logistic "
            "regression with fewer features where comparable."
        )

    return {
        "candidate_id": selected,
        "family": results[selected]["family"],
        "features": results[selected]["features"],
        "parameters": results[selected]["parameters"],
        "mean_average_precision": mean_average_precision(
            results[selected]
        ),
        "best_logistic_reference": reference_name,
        "reason": reason,
        "complexity_assessment": complexity_assessment,
    }


def run_tuning() -> dict[str, Any]:
    """Execute feature ablation and training-only model comparison."""
    configure_logging()

    training_data = load_training_data()

    ablations = run_feature_ablations(training_data)

    candidates = run_model_search(training_data)

    recommendation = recommend_candidate(candidates)

    ranking = sorted(
        candidates,
        key=lambda name: mean_average_precision(
            candidates[name]
        ),
        reverse=True,
    )

    report = {
        "evaluation_scope": "training_cross_validation_only",
        "training_rows": len(training_data),
        "primary_metric": "average_precision",
        "holdout_evaluated": False,
        "final_model_selected": False,
        "feature_ablations": ablations,
        "tuned_candidates": candidates,
        "ranking": ranking,
        "recommendation": recommendation,
        "selection_policy": {
            "feature_tolerance": FEATURE_TOLERANCE,
            "complexity_margin": COMPLEXITY_MARGIN,
            "required_paired_fold_wins": REQUIRED_FOLD_WINS,
        },
        "limitations": [
            "Dataset provenance is unverified.",
            "The target may be synthetic or rule-generated.",
            "Tenure has unusually strong predictive association.",
            "TotalCharges consistency remains unresolved.",
            "Feature availability before churn is unverified.",
            "Tuning and comparison reuse the same training folds.",
            "Tuned scores are internal selection estimates.",
            "Selection margins are not significance tests.",
            "Real-world performance cannot be inferred.",
        ],
    }

    save_profile(report, TUNING_REPORT_PATH)

    logger.info(
        "Completed %s feature ablations.",
        len(ablations),
    )

    logger.info(
        "Completed %s tuned candidate experiments.",
        len(candidates),
    )

    logger.info(
        "Recommended candidate: %s",
        recommendation["candidate_id"],
    )

    logger.info("Holdout evaluation has not been performed.")

    return report


if __name__ == "__main__":
    run_tuning()