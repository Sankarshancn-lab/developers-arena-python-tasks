"""
Automotive Quality Risk Intelligence.

Symptom extraction evaluation visualizations.

Version: 1.0.0

All figures are based on the frozen 30-complaint
development pilot.

No independent holdout performance is claimed.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports"

BASELINE_DIR = REPORTS_DIR / "baseline_v1"

UPGRADED_DIR = REPORTS_DIR / "evaluation_v110"

OUTPUT_DIR = (
    PROJECT_ROOT / "visualizations" / "nlp"
)

BASELINE_COLOR = "#64748B"
UPGRADED_COLOR = "#2563EB"
ERROR_COLOR = "#DC2626"

FOOTNOTE = (
    "Development pilot: 30 complaints, 600 symptom decisions. "
    "AI-assisted reference annotations; not independent validation."
)


def load_json(path):

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def configure_style():

    sns.set_theme(
        style="whitegrid",
        context="notebook",
    )

    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 15,
        "axes.labelsize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_figure(fig, filename):

    fig.text(
        0.5,
        0.025,
        FOOTNOTE,
        ha="center",
        fontsize=8,
        color="#475569",
        wrap=True,
    )

    fig.tight_layout(
        rect=[0, 0.065, 1, 0.95]
    )

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"[PASS] {filename}")


def add_bar_labels(ax, bars):

    for bar in bars:

        height = bar.get_height()

        ax.annotate(
            f"{height:.1f}%",
            (
                bar.get_x() + bar.get_width() / 2,
                height,
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )


def metric_comparison(
    baseline,
    upgraded,
    group,
    title,
    filename,
):

    keys = [
        "precision",
        "recall",
        "f1_score",
    ]

    labels = [
        "Precision",
        "Recall",
        "F1-score",
    ]

    old = [
        baseline[group][key] * 100
        for key in keys
    ]

    new = [
        upgraded[group][key] * 100
        for key in keys
    ]

    x = np.arange(len(keys))

    width = 0.34

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    old_bars = ax.bar(
        x - width / 2,
        old,
        width,
        label="Baseline v1.0.2",
        color=BASELINE_COLOR,
    )

    new_bars = ax.bar(
        x + width / 2,
        new,
        width,
        label="Upgraded v1.1.0",
        color=UPGRADED_COLOR,
    )

    add_bar_labels(ax, old_bars)
    add_bar_labels(ax, new_bars)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylim(0, 115)

    ax.set_ylabel("Performance (%)")

    ax.set_title(title, pad=18)

    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=False,
    )

    save_figure(fig, filename)


def confusion_matrix_comparison(
    baseline,
    upgraded,
):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5.5),
    )

    versions = [
        (
            "Baseline v1.0.2",
            baseline["micro_metrics"],
        ),
        (
            "Upgraded v1.1.0",
            upgraded["micro_metrics"],
        ),
    ]

    for ax, (title, metrics) in zip(
        axes,
        versions,
    ):

        matrix = np.array([
            [
                metrics["true_negative"],
                metrics["false_positive"],
            ],
            [
                metrics["false_negative"],
                metrics["true_positive"],
            ],
        ])

        annotations = np.array([
            [
                f"TN\n{matrix[0, 0]}",
                f"FP\n{matrix[0, 1]}",
            ],
            [
                f"FN\n{matrix[1, 0]}",
                f"TP\n{matrix[1, 1]}",
            ],
        ])

        sns.heatmap(
            matrix,
            annot=annotations,
            fmt="",
            cmap="Blues",
            cbar=False,
            square=True,
            vmin=0,
            vmax=580,
            linewidths=1,
            linecolor="white",
            xticklabels=[
                "Nonpositive",
                "Affirmed",
            ],
            yticklabels=[
                "Nonpositive",
                "Affirmed",
            ],
            annot_kws={
                "fontsize": 13,
                "fontweight": "bold",
            },
            ax=ax,
        )

        ax.set_title(title)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Reference label")

        ax.tick_params(
            axis="y",
            labelrotation=0,
        )

    fig.suptitle(
        "Affirmed Symptom Detection: Confusion Matrices",
        fontsize=16,
        fontweight="bold",
    )

    save_figure(
        fig,
        "02_symptom_confusion_matrix_comparison.png",
    )


def category_recall_comparison():

    data = pd.read_csv(
        UPGRADED_DIR / "category_comparison.csv"
    )

    data = data[
        data["positive_support_upgraded"] > 0
    ].copy()

    data = data.sort_values(
        [
            "recall_upgraded",
            "positive_support_upgraded",
            "symptom_name",
        ],
        ascending=[True, True, True],
    )

    labels = [
        f"{name} (n={support})"
        for name, support in zip(
            data["symptom_name"],
            data["positive_support_upgraded"],
        )
    ]

    y = np.arange(len(data))

    fig, ax = plt.subplots(
        figsize=(12, 8),
    )

    ax.barh(
        y - 0.18,
        data["recall_baseline"] * 100,
        height=0.32,
        label="Baseline v1.0.2",
        color=BASELINE_COLOR,
    )

    ax.barh(
        y + 0.18,
        data["recall_upgraded"] * 100,
        height=0.32,
        label="Upgraded v1.1.0",
        color=UPGRADED_COLOR,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)

    ax.set_xlim(0, 112)

    ax.set_xlabel("Recall (%)")

    ax.set_title(
        "Symptom Recall by Supported Category",
        pad=18,
    )

    ax.legend(
        loc="lower right",
        frameon=False,
    )

    ax.text(
        0.0,
        -0.09,
        "Eight categories without affirmed reference "
        "examples are excluded.",
        transform=ax.transAxes,
        fontsize=9,
        color="#475569",
    )

    save_figure(
        fig,
        "03_symptom_category_recall.png",
    )


def context_performance():

    data = pd.read_csv(
        UPGRADED_DIR / "symptom_context_metrics.csv"
    )

    names = {
        "A": "Affirmed",
        "N": "Negated",
        "U": "Uncertain",
        "H": "Hypothetical",
        "M": "Ambiguous",
    }

    data["context_name"] = (
        data["context_code"].map(names)
    )

    x = np.arange(len(data))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(11, 6),
    )

    reference = ax.bar(
        x - width / 2,
        data["positive_support"],
        width,
        color=BASELINE_COLOR,
        label="Reference decisions",
    )

    detected = ax.bar(
        x + width / 2,
        data["true_positive"],
        width,
        color=UPGRADED_COLOR,
        label="Correctly detected",
    )

    ax.bar_label(reference, padding=4)
    ax.bar_label(detected, padding=4)

    ax.set_xticks(x)

    ax.set_xticklabels(
        data["context_name"],
        rotation=15,
        ha="right",
    )

    ax.set_ylabel("Symptom-context decisions")

    ax.set_ylim(
        0,
        max(data["positive_support"]) * 1.3,
    )

    ax.set_title(
        "Context Classification: Reference Support "
        "versus Correct Detection",
        pad=18,
    )

    ax.legend(frameon=False)

    ax.text(
        0.02,
        0.77,
        "Negated and uncertain contexts:\n"
        "No reference examples available.",
        transform=ax.transAxes,
        fontsize=9,
        color="#475569",
    )

    save_figure(
        fig,
        "05_symptom_context_performance.png",
    )


def main():

    print("=" * 65)
    print("NLP EVALUATION VISUALIZATIONS")
    print("=" * 65)

    baseline = load_json(
        BASELINE_DIR / "symptom_evaluation_report.json"
    )

    upgraded = load_json(
        UPGRADED_DIR / "symptom_evaluation_report.json"
    )

    if upgraded["pilot_complaints"] != 30:
        raise ValueError("Unexpected pilot size")

    if upgraded["independent_holdout"] is not False:
        raise ValueError("Unexpected evaluation scope")

    if (
        baseline["micro_metrics"]["positive_support"]
        != upgraded["micro_metrics"]["positive_support"]
    ):
        raise ValueError("Reference support changed")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    configure_style()

    print("[PASS] Evaluation reports loaded")
    print("[PASS] Reference support verified")

    metric_comparison(
        baseline,
        upgraded,
        "micro_metrics",
        "Affirmed Symptom Detection Performance",
        "01_symptom_metric_comparison.png",
    )

    confusion_matrix_comparison(
        baseline,
        upgraded,
    )

    category_recall_comparison()

    metric_comparison(
        baseline,
        upgraded,
        "candidate_detection_metrics",
        "Symptom Candidate Detection Performance",
        "04_candidate_detection_comparison.png",
    )

    context_performance()

    expected_files = [
        "01_symptom_metric_comparison.png",
        "02_symptom_confusion_matrix_comparison.png",
        "03_symptom_category_recall.png",
        "04_candidate_detection_comparison.png",
        "05_symptom_context_performance.png",
    ]

    for filename in expected_files:

        path = OUTPUT_DIR / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise ValueError(f"Empty figure: {filename}")

    total_bytes = sum(
        (OUTPUT_DIR / filename).stat().st_size
        for filename in expected_files
    )

    print("\n" + "=" * 65)
    print("VISUALIZATION SUMMARY")
    print("=" * 65)

    print("Figures generated:", len(expected_files))

    print(
        "Total figure size:",
        f"{total_bytes / (1024 ** 2):.2f} MB",
    )

    print("Resolution: 300 DPI")

    print("Output directory:", OUTPUT_DIR)

    print("[PASS] All expected figure files verified")

    print("\nNLP evaluation visualizations completed.")


if __name__ == "__main__":
    main()