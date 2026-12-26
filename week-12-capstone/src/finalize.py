"""Finalize the selected churn pipeline and persist model artifacts."""

import json
import logging
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline

from src.config import (
    CLASSIFICATION_THRESHOLD,
    MODEL_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    configure_logging,
)
from src.evaluate import (
    evaluate_binary,
    evaluate_cross_validation,
    validate_evaluation_inputs,
)
from src.features import split_features_target
from src.quality import calculate_file_hash
from src.split import (
    SPLIT_MANIFEST_PATH,
    load_training_data,
)
from src.tune import (
    TUNING_REPORT_PATH,
    build_candidate_pipeline,
    mean_average_precision,
    recommend_candidate,
)

logger = logging.getLogger(__name__)

MODEL_PATH = MODEL_DIR / "churn_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"


def optimize_threshold(
    y_true: ArrayLike,
    scores: ArrayLike,
) -> dict[str, Any]:
    """Select a classification threshold using training OOF scores."""
    labels, probabilities = validate_evaluation_inputs(
        y_true,
        scores,
    )

    precision, recall, thresholds = precision_recall_curve(
        labels,
        probabilities,
    )

    default_metrics = evaluate_binary(
        labels,
        probabilities,
        CLASSIFICATION_THRESHOLD,
    )

    candidates = [
        (
            CLASSIFICATION_THRESHOLD,
            default_metrics["f1"],
            default_metrics["recall"],
        )
    ]

    for threshold, p_value, r_value in zip(
        thresholds,
        precision[:-1],
        recall[:-1],
        strict=True,
    ):
        if not 0 < threshold < 1:
            continue

        denominator = p_value + r_value

        f1 = (
            2 * p_value * r_value / denominator
            if denominator > 0
            else 0.0
        )

        candidates.append(
            (
                float(threshold),
                float(f1),
                float(r_value),
            )
        )

    selected_threshold, _, _ = max(
        candidates,
        key=lambda candidate: (
            round(candidate[1], 12),
            round(candidate[2], 12),
            -abs(
                candidate[0] - CLASSIFICATION_THRESHOLD
            ),
            candidate[0],
        ),
    )

    optimized_metrics = evaluate_binary(
        labels,
        probabilities,
        selected_threshold,
    )

    return {
        "selection_scope": "training_out_of_fold_predictions",
        "objective": "maximize_f1",
        "tie_breaker": (
            "Prefer higher recall, then proximity to "
            "the default threshold."
        ),
        "candidate_thresholds": len(
            {candidate[0] for candidate in candidates}
        ),
        "default_threshold": CLASSIFICATION_THRESHOLD,
        "selected_threshold": selected_threshold,
        "default_metrics": default_metrics,
        "optimized_metrics": optimized_metrics,
        "limitations": (
            "Threshold selection reuses training cross-validation "
            "predictions. Results are internal selection estimates. "
            "The threshold is not optimized using actual campaign "
            "costs or customer lifetime values."
        ),
    }


def load_model_recommendation() -> dict[str, Any]:
    """Validate the previously saved training recommendation."""
    if not TUNING_REPORT_PATH.is_file():
        raise FileNotFoundError(
            "Model comparison report is missing."
        )

    report = json.loads(
        TUNING_REPORT_PATH.read_text(encoding="utf-8")
    )

    if report["evaluation_scope"] != (
        "training_cross_validation_only"
    ):
        raise ValueError("Invalid model comparison scope.")

    if report["holdout_evaluated"] is not False:
        raise ValueError("Unexpected holdout evaluation detected.")

    recommendation = recommend_candidate(
        report["tuned_candidates"]
    )

    if recommendation != report["recommendation"]:
        raise ValueError("Model recommendation mismatch.")

    return report


def verify_reproduced_score(
    evaluation: dict[str, Any],
    expected_ap: float,
) -> None:
    """Check that the reconstructed model reproduces its CV result."""
    actual_ap = mean_average_precision(evaluation)

    if not np.isclose(
        actual_ap,
        expected_ap,
        rtol=0.0,
        atol=1e-10,
    ):
        raise RuntimeError(
            f"Cross-validation score mismatch: "
            f"expected={expected_ap}, actual={actual_ap}"
        )

    logger.info(
        "Cross-validation AP reproduced: %.6f",
        actual_ap,
    )


def generate_metadata(
    pipeline: Pipeline,
    recommendation: dict[str, Any],
    comparison_report: dict[str, Any],
    evaluation: dict[str, Any],
    threshold_report: dict[str, Any],
    training_rows: int,
) -> dict[str, Any]:
    """Generate model metadata for reproducibility and serving."""
    return {
        "metadata_version": 1,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "project": "Customer Churn Risk and Retention Intelligence",
        "model_filename": MODEL_PATH.name,
        "candidate_id": recommendation["candidate_id"],
        "model_family": recommendation["family"],
        "estimator_type": type(
            pipeline.named_steps["model"]
        ).__name__,
        "features": recommendation["features"],
        "feature_count": len(recommendation["features"]),
        "target": TARGET_COLUMN,
        "classes": pipeline.classes_.tolist(),
        "training_rows": training_rows,
        "random_state": RANDOM_STATE,
        "selected_parameters": recommendation["parameters"],
        "estimator_parameters": (
            pipeline.named_steps["model"].get_params(
                deep=False
            )
        ),
        "primary_metric": "average_precision",
        "selection_mean_average_precision": (
            recommendation["mean_average_precision"]
        ),
        "selection_reason": recommendation["reason"],
        "selection_policy": comparison_report[
            "selection_policy"
        ],
        "threshold": threshold_report["selected_threshold"],
        "threshold_optimization": threshold_report,
        "training_cv_summary": evaluation["cv_summary"],
        "training_oof_metrics": evaluation["oof_metrics"],
        "source_fingerprints": {
            "dataset_sha256": calculate_file_hash(
                RAW_DATA_PATH
            ),
            "split_manifest_sha256": calculate_file_hash(
                SPLIT_MANIFEST_PATH
            ),
            "tuning_report_sha256": calculate_file_hash(
                TUNING_REPORT_PATH
            ),
        },
        "software_versions": {
            "python": python_version(),
            "scikit-learn": version("scikit-learn"),
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "joblib": version("joblib"),
        },
        "final_model_selected": True,
        "model_fitted": True,
        "holdout_evaluated": False,
        "probabilities_calibrated": False,
        "limitations": [
            "Dataset provenance remains unverified.",
            "Possible synthetic or rule-generated target labels.",
            "Tenure has an unusually strong target association.",
            "Feature timing before churn remains unverified.",
            "TotalCharges and SeniorCitizen are excluded.",
            "Excluding an age-related feature does not prove fairness.",
            "Training CV scores may be optimistic after tuning.",
            "Threshold optimization uses training OOF scores.",
            "Model scores are not externally calibrated.",
            "Real-world predictive performance is not established.",
        ],
    }


def persist_model(
    pipeline: Pipeline,
    reference_features: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    """Verify and persist a fitted pipeline and its metadata."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if MODEL_PATH.exists() or METADATA_PATH.exists():
        raise FileExistsError(
            "Model artifacts already exist. "
            "Do not overwrite them without review."
        )

    with TemporaryDirectory(dir=MODEL_DIR) as directory:
        temporary_dir = Path(directory)

        temporary_model = (
            temporary_dir / MODEL_PATH.name
        )

        temporary_metadata = (
            temporary_dir / METADATA_PATH.name
        )

        joblib.dump(
            pipeline,
            temporary_model,
            compress=3,
        )

        restored_pipeline = joblib.load(temporary_model)

        original_scores = pipeline.predict_proba(
            reference_features
        )

        restored_scores = restored_pipeline.predict_proba(
            reference_features
        )

        np.testing.assert_allclose(
            original_scores,
            restored_scores,
            rtol=0.0,
            atol=1e-12,
        )

        metadata["model_sha256"] = calculate_file_hash(
            temporary_model
        )

        metadata["serialization_verified"] = True

        temporary_metadata.write_text(
            json.dumps(
                metadata,
                indent=4,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        temporary_model.replace(MODEL_PATH)
        temporary_metadata.replace(METADATA_PATH)

    logger.info("Model saved to %s", MODEL_PATH)
    logger.info("Metadata saved to %s", METADATA_PATH)
    logger.info("Model serialization verified.")


def finalize_training() -> dict[str, Any]:
    """Optimize the threshold and fit the selected final pipeline."""
    configure_logging()

    if MODEL_PATH.exists() or METADATA_PATH.exists():
        raise FileExistsError(
            "Existing model artifacts must be reviewed "
            "before retraining."
        )

    comparison_report = load_model_recommendation()

    recommendation = comparison_report["recommendation"]

    training_data = load_training_data()

    if len(training_data) != comparison_report["training_rows"]:
        raise ValueError("Training dataset size mismatch.")

    features, target = split_features_target(
        training_data,
        recommendation["features"],
    )

    pipeline = build_candidate_pipeline(
        recommendation["family"],
        recommendation["features"],
        recommendation["parameters"],
    )

    evaluation, oof_scores = evaluate_cross_validation(
        pipeline,
        features,
        target,
    )

    verify_reproduced_score(
        evaluation,
        recommendation["mean_average_precision"],
    )

    threshold_report = optimize_threshold(
        target,
        oof_scores,
    )

    logger.info(
        "Selected classification threshold: %.6f",
        threshold_report["selected_threshold"],
    )

    logger.info(
        "Default threshold F1: %.6f",
        threshold_report["default_metrics"]["f1"],
    )

    logger.info(
        "Optimized threshold F1: %.6f",
        threshold_report["optimized_metrics"]["f1"],
    )

    pipeline.fit(features, target)

    metadata = generate_metadata(
        pipeline,
        recommendation,
        comparison_report,
        evaluation,
        threshold_report,
        len(features),
    )

    persist_model(
        pipeline,
        features,
        metadata,
    )

    logger.info("Final model: %s", metadata["candidate_id"])
    logger.info("Training records: %s", len(features))
    logger.info("Holdout evaluation has not been performed.")

    return metadata


if __name__ == "__main__":
    finalize_training()