"""Generate training-based model explanations and reference values."""

import logging
from typing import Any

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.config import (
    FIGURE_DIR,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    configure_logging,
)
from src.data import save_profile
from src.eda import create_figure, style_axis
from src.features import NUMERIC_FEATURES, select_features
from src.predict import (
    EXPLANATION_REFERENCE_PATH,
    load_model_bundle,
)
from src.quality import calculate_file_hash
from src.split import (
    SPLIT_MANIFEST_PATH,
    load_training_data,
)

logger = logging.getLogger(__name__)

IMPORTANCE_FIGURE_PATH = (
    FIGURE_DIR
    / "evaluation"
    / "feature_importance.png"
)

PERMUTATION_REPEATS = 10


def build_reference_values(
    features: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize representative values from the training partition."""
    reference_values = {}
    observed_ranges = {}
    observed_categories = {}

    for feature in features.columns:
        series = features[feature]

        if feature in NUMERIC_FEATURES:
            median = series.quantile(
                0.5,
                interpolation="nearest",
            )

            reference_values[feature] = (
                int(median)
                if feature == "Tenure"
                else float(median)
            )

            observed_ranges[feature] = {
                "minimum": float(series.min()),
                "maximum": float(series.max()),
            }

        else:
            reference_values[feature] = str(
                series.mode().iloc[0]
            )

            observed_categories[feature] = sorted(
                str(value)
                for value in series.unique()
            )

    return {
        "reference_values": reference_values,
        "observed_ranges": observed_ranges,
        "observed_categories": observed_categories,
    }


def calculate_global_importance(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
) -> list[dict[str, Any]]:
    """Measure original-feature importance by training permutation."""
    results = permutation_importance(
        pipeline,
        features,
        target,
        scoring="average_precision",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    importance = [
        {
            "feature": feature,
            "mean_ap_decrease": float(mean),
            "std_ap_decrease": float(std),
        }
        for feature, mean, std in zip(
            features.columns,
            results.importances_mean,
            results.importances_std,
            strict=True,
        )
    ]

    return sorted(
        importance,
        key=lambda item: item["mean_ap_decrease"],
        reverse=True,
    )


def plot_feature_importance(
    importance: list[dict[str, Any]],
) -> None:
    """Visualize AP changes after individual feature permutations."""
    figure = create_figure((9, 5))

    axis = figure.subplots()

    labels = [
        item["feature"]
        for item in importance
    ]

    values = [
        item["mean_ap_decrease"]
        for item in importance
    ]

    bars = axis.barh(
        labels,
        values,
        color="#0F766E",
        height=0.55,
    )

    axis.bar_label(
        bars,
        fmt="%.3f",
        padding=4,
    )

    axis.axvline(
        0,
        color="#64748B",
        linewidth=1,
    )

    axis.set_title(
        "Permutation Feature Importance\n"
        "Training partition — descriptive model behavior"
    )

    axis.set_xlabel("Mean decrease in Average Precision")
    axis.invert_yaxis()
    axis.margins(x=0.25)
    axis.grid(axis="x", alpha=0.2)

    style_axis(axis)

    IMPORTANCE_FIGURE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        IMPORTANCE_FIGURE_PATH,
        dpi=160,
        bbox_inches="tight",
        facecolor="white",
    )


def run_explainability() -> dict[str, Any]:
    """Create explanation artifacts without accessing the holdout."""
    configure_logging()

    pipeline, metadata = load_model_bundle()

    fingerprints = metadata["source_fingerprints"]

    if fingerprints["dataset_sha256"] != calculate_file_hash(
        RAW_DATA_PATH
    ):
        raise ValueError("Dataset fingerprint mismatch.")

    if fingerprints[
        "split_manifest_sha256"
    ] != calculate_file_hash(SPLIT_MANIFEST_PATH):
        raise ValueError("Split fingerprint mismatch.")

    training_data = load_training_data()

    features = select_features(
        training_data,
        metadata["features"],
    )

    target = training_data[TARGET_COLUMN]

    references = build_reference_values(features)

    importance = calculate_global_importance(
        pipeline,
        features,
        target,
    )

    report = {
        "scope": "training_only",
        "training_rows": len(features),
        "model_sha256": metadata["model_sha256"],
        "features": metadata["features"],
        **references,
        "global_importance": importance,
        "permutation_repeats": PERMUTATION_REPEATS,
        "global_method": (
            "Permutation importance using training Average Precision."
        ),
        "local_method": (
            "One-feature substitution using training reference values."
        ),
        "limitations": [
            "Global importance is calculated on training records.",
            "Importance estimates are in-sample and descriptive.",
            "Correlated features can influence permutation importance.",
            "Local score differences are not additive contributions.",
            "Model explanations do not establish causal churn drivers.",
            "Model-estimated probabilities are not calibrated.",
            "Dataset provenance remains unverified.",
            "The dataset may be synthetic or rule-generated.",
        ],
    }

    save_profile(
        report,
        EXPLANATION_REFERENCE_PATH,
    )

    plot_feature_importance(importance)

    logger.info(
        "Generated explanations for %s features.",
        len(importance),
    )

    logger.info("Holdout data was not accessed.")

    return report


if __name__ == "__main__":
    run_explainability()