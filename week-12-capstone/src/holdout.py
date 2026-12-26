"""Evaluate the frozen model on the reserved holdout partition."""

import json
import logging
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
)

from src.config import (
    FIGURE_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
    REPORT_DIR,
    TARGET_COLUMN,
    configure_logging,
)
from src.data import save_profile
from src.eda import create_figure, style_axis
from src.evaluate import evaluate_binary
from src.predict import load_model_bundle, predict_scores
from src.quality import calculate_file_hash
from src.split import (
    SPLIT_MANIFEST_PATH,
    load_holdout_data,
)
from src.tune import TUNING_REPORT_PATH

logger = logging.getLogger(__name__)

HOLDOUT_REPORT_PATH = (
    PROCESSED_DATA_DIR / "holdout_results.json"
)

HOLDOUT_MARKDOWN_PATH = (
    REPORT_DIR / "holdout_evaluation.md"
)

EVALUATION_FIGURE_DIR = (
    FIGURE_DIR / "evaluation"
)


def verify_training_provenance(
    metadata: dict[str, Any],
) -> None:
    """Verify that the model's source artifacts remain unchanged."""
    fingerprints = metadata["source_fingerprints"]

    current_sources = {
        "dataset_sha256": calculate_file_hash(
            RAW_DATA_PATH
        ),
        "split_manifest_sha256": calculate_file_hash(
            SPLIT_MANIFEST_PATH
        ),
        "tuning_report_sha256": calculate_file_hash(
            TUNING_REPORT_PATH
        ),
    }

    if current_sources != fingerprints:
        raise ValueError(
            "Training provenance fingerprint mismatch."
        )


def summarize_subgroups(
    data: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
) -> list[dict[str, Any]]:
    """Calculate descriptive performance by senior citizen status."""
    results = []

    for group in sorted(data["SeniorCitizen"].unique()):
        mask = data["SeniorCitizen"].eq(group).to_numpy()

        labels = data.loc[mask, TARGET_COLUMN].to_numpy()

        predictions = (
            scores[mask] >= threshold
        ).astype(int)

        matrix = confusion_matrix(
            labels,
            predictions,
            labels=[0, 1],
        )

        tn, fp, fn, tp = matrix.ravel().tolist()

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else None
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else None
        )

        results.append(
            {
                "senior_citizen": int(group),
                "customers": len(labels),
                "actual_churners": int(labels.sum()),
                "true_negatives": tn,
                "false_positives": fp,
                "false_negatives": fn,
                "true_positives": tp,
                "precision": precision,
                "recall": recall,
            }
        )

    return results


def generate_holdout_report(
    data: pd.DataFrame,
    scores: np.ndarray,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Calculate final metrics without fitting or changing the model."""
    target = data[TARGET_COLUMN]

    threshold = metadata["threshold"]

    metrics = evaluate_binary(
        target,
        scores,
        threshold,
    )

    precision, recall, thresholds = precision_recall_curve(
        target,
        scores,
    )

    return {
        "status": "completed",
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "evaluation_scope": "reserved_holdout_only",
        "model_id": metadata["candidate_id"],
        "model_sha256": metadata["model_sha256"],
        "source_fingerprints": metadata[
            "source_fingerprints"
        ],
        "holdout_evaluated": True,
        "training_rows": metadata["training_rows"],
        "holdout_rows": len(data),
        "features": metadata["features"],
        "fixed_threshold": threshold,
        "class_distribution": {
            str(label): int(count)
            for label, count in target.value_counts().items()
        },
        "metrics": metrics,
        "precision_recall_curve": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "thresholds": thresholds.tolist(),
            "no_skill_average_precision": float(
                target.mean()
            ),
        },
        "subgroup_analysis": summarize_subgroups(
            data,
            scores,
            threshold,
        ),
        "limitations": [
            "This is an internal holdout evaluation.",
            "Dataset provenance remains unverified.",
            "The dataset may be synthetic or rule-generated.",
            "Tenure has unusually strong target association.",
            "The holdout partition is small.",
            "Model-estimated probabilities are not calibrated.",
            "Subgroup estimates may be statistically unstable.",
            "Subgroup results do not establish model fairness.",
            "Real-world predictive performance is not established.",
            "Holdout results must not guide further model tuning.",
        ],
    }


def run_holdout_evaluation() -> dict[str, Any]:
    """Evaluate once and reuse the stored report on subsequent runs."""
    configure_logging()

    pipeline, metadata = load_model_bundle()

    verify_training_provenance(metadata)

    if HOLDOUT_REPORT_PATH.exists():
        report = json.loads(
            HOLDOUT_REPORT_PATH.read_text(encoding="utf-8")
        )

        if report.get("status") != "completed":
            raise RuntimeError(
                "A previous holdout evaluation was interrupted. "
                "Review it before taking further action."
            )

        if (
            report["model_sha256"] != metadata["model_sha256"]
            or report["source_fingerprints"]
            != metadata["source_fingerprints"]
            or report["fixed_threshold"] != metadata["threshold"]
        ):
            raise ValueError("Saved holdout report mismatch.")

        logger.info(
            "Existing holdout report reused. "
            "No new holdout predictions generated."
        )

        return report

    HOLDOUT_REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with HOLDOUT_REPORT_PATH.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "status": "started",
                "model_sha256": metadata["model_sha256"],
            },
            file,
            indent=4,
        )

    holdout_data = load_holdout_data()

    scores = predict_scores(
        holdout_data,
        pipeline,
        metadata,
    )

    report = generate_holdout_report(
        holdout_data,
        scores,
        metadata,
    )

    temporary_path = HOLDOUT_REPORT_PATH.with_suffix(
        ".tmp"
    )

    save_profile(
        report,
        temporary_path,
    )

    temporary_path.replace(HOLDOUT_REPORT_PATH)

    logger.info(
        "Final holdout evaluation completed: %s records.",
        len(holdout_data),
    )

    return report


def save_evaluation_figure(
    figure: Figure,
    filename: str,
) -> None:
    """Save an evaluation chart from previously calculated metrics."""
    EVALUATION_FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        EVALUATION_FIGURE_DIR / filename,
        dpi=160,
        bbox_inches="tight",
        facecolor="white",
    )


def plot_precision_recall(
    report: dict[str, Any],
) -> None:
    """Generate the final holdout precision-recall curve."""
    curve = report["precision_recall_curve"]

    average_precision = report["metrics"][
        "average_precision"
    ]

    figure = create_figure((8, 6))

    axis = figure.subplots()

    axis.step(
        curve["recall"],
        curve["precision"],
        where="post",
        color="#0F766E",
        linewidth=2,
        label=f"Model AP = {average_precision:.4f}",
    )

    axis.axhline(
        curve["no_skill_average_precision"],
        linestyle="--",
        color="#64748B",
        label="No-skill prevalence reference",
    )

    axis.set_title("Final Holdout Precision-Recall Curve")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_xlim(0, 1.02)
    axis.set_ylim(0, 1.05)
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)

    style_axis(axis)

    save_evaluation_figure(
        figure,
        "holdout_precision_recall.png",
    )


def plot_confusion_matrix(
    report: dict[str, Any],
) -> None:
    """Generate the frozen-threshold holdout confusion matrix."""
    matrix = np.asarray(
        report["metrics"]["confusion_matrix"]
    )

    figure = create_figure((7, 6))

    axis = figure.subplots()

    axis.imshow(
        matrix,
        cmap="Blues",
        vmin=0,
    )

    axis.set_xticks(
        [0, 1],
        labels=["Retained", "Churned"],
    )

    axis.set_yticks(
        [0, 1],
        labels=["Retained", "Churned"],
    )

    axis.set_xlabel("Predicted outcome")
    axis.set_ylabel("Actual outcome")

    axis.set_title(
        "Final Holdout Confusion Matrix\n"
        f"Frozen threshold = {report['fixed_threshold']:.4f}"
    )

    for row in range(2):
        for column in range(2):
            value = matrix[row, column]

            axis.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=18,
                fontweight="bold",
                color=(
                    "white"
                    if value > matrix.max() / 2
                    else "#1E293B"
                ),
            )

    save_evaluation_figure(
        figure,
        "holdout_confusion_matrix.png",
    )


def format_rate(value: float | None) -> str:
    """Format a proportion or indicate an undefined metric."""
    return "N/A" if value is None else f"{value:.1%}"


def write_holdout_markdown(
    report: dict[str, Any],
) -> None:
    """Create a readable evaluation report from stored results."""
    metrics = report["metrics"]

    sections = [
        "# Final Holdout Evaluation",
        "",
        f"Model: `{report['model_id']}`",
        "",
        f"- Training customers: {report['training_rows']}",
        f"- Holdout customers: {report['holdout_rows']}",
        f"- Frozen threshold: {report['fixed_threshold']:.6f}",
        "",
        "## Classification Performance",
        "",
        "| Metric | Result |",
        "|---|---:|",
    ]

    for key, label in (
        ("average_precision", "Average Precision"),
        ("roc_auc", "ROC-AUC"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-score"),
        ("accuracy", "Accuracy"),
    ):
        sections.append(
            f"| {label} | {metrics[key]:.4f} |"
        )

    sections.extend(
        [
            "",
            "## Precision-Recall Curve",
            "",
            "![Holdout PR curve]"
            "(figures/evaluation/holdout_precision_recall.png)",
            "",
            "## Confusion Matrix",
            "",
            "![Holdout confusion matrix]"
            "(figures/evaluation/holdout_confusion_matrix.png)",
            "",
            "## Business Prioritization",
            "",
            "| Budget | Churners captured | Capture rate |",
            "|---|---:|---:|",
        ]
    )

    for name, result in metrics["churn_capture"].items():
        label = name.replace("_", " ")

        sections.append(
            f"| {label} "
            f"({result['customer_budget']} customers) "
            f"| {result['churners_captured']}/"
            f"{result['total_churners']} "
            f"| {result['capture_rate']:.1%} |"
        )

    sections.extend(
        [
            "",
            "## Descriptive Subgroup Review",
            "",
            "| Senior citizen | Customers | Churners "
            "| Precision | Recall |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for group in report["subgroup_analysis"]:
        sections.append(
            f"| {group['senior_citizen']} "
            f"| {group['customers']} "
            f"| {group['actual_churners']} "
            f"| {format_rate(group['precision'])} "
            f"| {format_rate(group['recall'])} |"
        )

    sections.extend(
        [
            "",
            "## Limitations",
            "",
        ]
    )

    sections.extend(
        f"- {limitation}"
        for limitation in report["limitations"]
    )

    sections.append("")

    HOLDOUT_MARKDOWN_PATH.write_text(
        "\n".join(sections),
        encoding="utf-8",
    )


def main() -> None:
    """Evaluate or reuse the holdout report and export its charts."""
    report = run_holdout_evaluation()

    plot_precision_recall(report)
    plot_confusion_matrix(report)
    write_holdout_markdown(report)

    logger.info("Evaluation charts and documentation generated.")


if __name__ == "__main__":
    main()