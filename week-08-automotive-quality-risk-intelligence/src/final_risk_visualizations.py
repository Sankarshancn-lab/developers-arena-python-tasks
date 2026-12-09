"""
Automotive Quality Risk Intelligence
Final Business-Focused Risk Visualizations

Generates five publication-ready charts from
existing validated analytical outputs.

No new analytical models or thresholds.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data" / "processed"

OUTPUT = ROOT / "visualizations" / "risk_validation"

OUTPUT.mkdir(parents=True, exist_ok=True)

BLUE = "#2563EB"
TEAL = "#0F766E"
ORANGE = "#D97706"
GRAY = "#64748B"
NAVY = "#172B4D"
LIGHT = "#E2E8F0"

plt.rcParams.update({
    "figure.figsize": (11, 6.5),
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "axes.titlecolor": NAVY,
    "xtick.labelcolor": NAVY,
    "ytick.labelcolor": NAVY,
})


# ==========================================================
# UTILITIES
# ==========================================================

def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_figure(fig, filename, note):

    path = OUTPUT / filename

    require(
        not path.exists(),
        f"Output already exists: {path}"
    )

    fig.text(
        0.02,
        0.025,
        note,
        fontsize=9,
        color=GRAY,
        wrap=True,
    )

    fig.tight_layout(
        rect=[0.02, 0.10, 0.98, 0.98]
    )

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"[PASS] {filename}")

    return path


def prepare_axes(ax):

    ax.grid(
        axis="y",
        color=LIGHT,
        linewidth=0.8,
        alpha=0.8,
    )

    ax.set_axisbelow(True)


def label_bars(ax, bars, suffix="", decimals=2):

    for bar in bars:

        height = bar.get_height()

        ax.annotate(
            f"{height:.{decimals}f}{suffix}",
            (
                bar.get_x() + bar.get_width() / 2,
                height,
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )


# ==========================================================
# INPUT VERIFICATION
# ==========================================================

def load_inputs():

    validation_report = json.loads(
        (
            REPORTS /
            "retrospective_validation_report.json"
        ).read_text(encoding="utf-8")
    )

    baseline_report = json.loads(
        (
            REPORTS /
            "baseline_comparison_report.json"
        ).read_text(encoding="utf-8")
    )

    require(
        validation_report["integrity_checks_passed"],
        "Recall validation integrity failed"
    )

    require(
        baseline_report["integrity_checks_passed"],
        "Baseline comparison integrity failed"
    )

    horizon = pd.read_csv(
        REPORTS / "recall_horizon_metrics.csv"
    )

    priority = pd.read_csv(
        REPORTS / "priority_validation_summary.csv"
    )

    baseline = pd.read_csv(
        REPORTS / "baseline_comparison_metrics.csv"
    )

    matches = pd.read_parquet(
        PROCESSED / "alert_recall_matches.parquet"
    )

    require(
        len(baseline) == 24,
        "Unexpected baseline metrics count"
    )

    require(
        validation_report[
            "primary_180_day_unique_campaigns"
        ] == 191,
        "Original recall results changed"
    )

    print("[PASS] Validated analytical inputs")

    return horizon, priority, baseline, matches


# ==========================================================
# FIGURE 21: HORIZON ASSOCIATION
# ==========================================================

def plot_horizon(data):

    data = data.loc[
        data["temporal_split"].eq("ALL")
    ]

    fig, ax = plt.subplots()

    for level, label, color in [
        (
            "COMPONENT_FAMILY",
            "Component-family matching",
            BLUE,
        ),
        (
            "VEHICLE_COHORT",
            "Vehicle-cohort matching",
            ORANGE,
        ),
    ]:

        subset = data.loc[
            data["matching_level"].eq(level)
        ].sort_values("horizon_days")

        ax.plot(
            subset["horizon_days"],
            subset["association_rate_pct"],
            marker="o",
            linewidth=2.5,
            markersize=8,
            label=label,
            color=color,
        )

        for row in subset.itertuples():

            ax.annotate(
                f"{row.association_rate_pct:.2f}%",
                (
                    row.horizon_days,
                    row.association_rate_pct,
                ),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=color,
                fontsize=10,
            )

    ax.axvline(
        180,
        linestyle="--",
        color=GRAY,
        alpha=0.6,
    )

    ax.set_title(
        "Recall Association Across Evaluation Horizons",
        loc="left"
    )

    ax.set_xlabel("Follow-up horizon (days)")
    ax.set_ylabel("Recall association rate")

    ax.set_xticks([30, 90, 180, 365])
    ax.set_ylim(0, 46)

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax.legend(frameon=False)

    prepare_axes(ax)

    return save_figure(
        fig,
        "21_recall_horizon_association.png",
        "Source: NHTSA retrospective matching. "
        "169 alerts excluded from complete-follow-up "
        "365-day rates. Matching is not defect confirmation."
    )


# ==========================================================
# FIGURE 22: PRIORITY ASSOCIATION
# ==========================================================

def plot_priority(data):

    order = [
        "P1_CRITICAL_REVIEW",
        "P2_HIGH_PRIORITY",
        "P3_MODERATE_PRIORITY",
        "P4_WATCHLIST",
    ]

    subset = (
        data.loc[data["temporal_split"].eq("ALL")]
        .set_index("priority_level")
        .reindex(order)
    )

    labels = [
        f"P1 Critical\n(n={int(subset.iloc[0].total_observations):,})",
        f"P2 High\n(n={int(subset.iloc[1].total_observations):,})",
        f"P3 Moderate\n(n={int(subset.iloc[2].total_observations):,})",
        f"P4 Watchlist\n(n={int(subset.iloc[3].total_observations):,})",
    ]

    fig, ax = plt.subplots()

    bars = ax.bar(
        labels,
        subset["association_rate_pct"],
        color=[ORANGE, BLUE, TEAL, GRAY],
        width=0.6,
    )

    label_bars(ax, bars, "%")

    ax.axhline(
        5.293578,
        linestyle="--",
        color=NAVY,
        linewidth=1.5,
        label="Overall alert association: 5.29%",
    )

    ax.set_title(
        "180-Day Recall Association by Investigation Priority",
        loc="left"
    )

    ax.set_ylabel("Recall association rate")

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax.set_ylim(0, 13)

    ax.legend(frameon=False)

    prepare_axes(ax)

    return save_figure(
        fig,
        "22_priority_recall_association.png",
        "P1 contains only 25 observations. "
        "Observed differences are descriptive, not "
        "statistically established priority effectiveness."
    )


# ==========================================================
# FIGURE 23: LEAD-TIME DISTRIBUTION
# ==========================================================

def plot_lead_time(matches):

    subset = matches.loc[
        matches["matching_level"].eq("COMPONENT_FAMILY")
        & matches["lead_days"].between(1, 180)
    ]

    leads = (
        subset.groupby("recall_campaign_id")
        ["lead_days"]
        .max()
    )

    require(
        len(leads) == 191,
        "Lead-time campaign count mismatch"
    )

    require(
        float(leads.median()) == 125.0,
        "Lead-time median mismatch"
    )

    fig, ax = plt.subplots()

    bins = np.arange(0, 181, 15)

    ax.hist(
        leads,
        bins=bins,
        color=BLUE,
        edgecolor="white",
        linewidth=1,
    )

    ax.axvline(
        leads.median(),
        color=ORANGE,
        linestyle="--",
        linewidth=2.5,
        label="Median earliest alert: 125 days",
    )

    ax.set_title(
        "Early-Warning Lead Time for 191 Matched Recall Campaigns",
        loc="left"
    )

    ax.set_xlabel(
        "Days before recall report receipt"
    )

    ax.set_ylabel("Unique recall campaigns")

    ax.set_xlim(0, 180)
    ax.set_xticks(np.arange(0, 181, 30))

    ax.legend(frameon=False)

    prepare_axes(ax)

    return save_figure(
        fig,
        "23_recall_lead_time_distribution.png",
        "Each campaign contributes once using its earliest "
        "matching alert within 180 days. Recall receipt "
        "does not represent first defect discovery."
    )


# ==========================================================
# FIGURE 24: ALERT SELECTION COMPARISON
# ==========================================================

def plot_selection(data):

    methods = [
        "CURRENT_VOLUME_BASELINE",
        "RECENT_VOLUME_BASELINE",
        "PROPOSED_QUALITY_ALERTS",
    ]

    subset = data.loc[
        data["experiment"].eq("ALERT_SELECTION")
    ]

    overall = (
        subset.loc[
            subset["temporal_split"].eq("ALL")
        ]
        .set_index("method")
        .reindex(methods)
    )

    holdout = (
        subset.loc[
            subset["temporal_split"].eq("HOLDOUT")
        ]
        .set_index("method")
        .reindex(methods)
    )

    x = np.arange(3)
    width = 0.34

    fig, ax = plt.subplots()

    bars1 = ax.bar(
        x - width / 2,
        overall["association_rate_pct"],
        width,
        color=BLUE,
        label="All observation periods",
    )

    bars2 = ax.bar(
        x + width / 2,
        holdout["association_rate_pct"],
        width,
        color=TEAL,
        label="2024 temporal holdout",
    )

    label_bars(ax, bars1, "%")
    label_bars(ax, bars2, "%")

    ax.set_xticks(x)

    ax.set_xticklabels([
        "Current complaint\nvolume",
        "Recent three-month\nvolume",
        "Proposed quality\nalerts",
    ])

    ax.set_title(
        "Equal-Budget Alert Selection: Overall vs. Holdout",
        loc="left"
    )

    ax.set_ylabel("180-day recall association rate")

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax.set_ylim(0, 8)

    ax.legend(frameon=False)

    prepare_axes(ax)

    return save_figure(
        fig,
        "24_alert_selection_baseline_comparison.png",
        "Equal workloads: 10,900 observations per method overall; "
        "2,155 per method in holdout. The proposed system "
        "does not outperform volume selection in holdout rate."
    )


# ==========================================================
# FIGURE 25: INVESTIGATION RANKING
# ==========================================================

def plot_ranking(data):

    methods = [
        "CURRENT_VOLUME_RANKING",
        "PROPOSED_PRIORITY_SCORE",
        "PROPOSED_SAFETY_FIRST",
    ]

    subset = data.loc[
        data["experiment"].eq("INVESTIGATION_RANKING")
    ]

    overall = (
        subset.loc[
            subset["temporal_split"].eq("ALL")
        ]
        .set_index("method")
        .reindex(methods)
    )

    holdout = (
        subset.loc[
            subset["temporal_split"].eq("HOLDOUT")
        ]
        .set_index("method")
        .reindex(methods)
    )

    x = np.arange(3)
    width = 0.34

    fig, ax = plt.subplots()

    bars1 = ax.bar(
        x - width / 2,
        overall["association_rate_pct"],
        width,
        color=BLUE,
        label="All observation periods",
    )

    bars2 = ax.bar(
        x + width / 2,
        holdout["association_rate_pct"],
        width,
        color=TEAL,
        label="2024 temporal holdout",
    )

    label_bars(ax, bars1, "%")
    label_bars(ax, bars2, "%")

    ax.set_xticks(x)

    ax.set_xticklabels([
        "Complaint-volume\nranking",
        "Numerical priority\nscore",
        "Safety-first\nranking",
    ])

    ax.set_title(
        "Investigation Ranking Under a Fixed Monthly Budget",
        loc="left"
    )

    ax.set_ylabel("180-day recall association rate")

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )

    ax.set_ylim(0, 11)

    ax.legend(frameon=False)

    prepare_axes(ax)

    return save_figure(
        fig,
        "25_investigation_ranking_comparison.png",
        "Illustrative budget: 20 investigations per month. "
        "1,200 selections per method overall and 240 in holdout. "
        "Safety review has objectives beyond recall association."
    )


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 70)
    print("FINAL RISK VALIDATION VISUALIZATIONS")
    print("=" * 70)

    horizon, priority, baseline, matches = load_inputs()

    outputs = [
        plot_horizon(horizon),
        plot_priority(priority),
        plot_lead_time(matches),
        plot_selection(baseline),
        plot_ranking(baseline),
    ]

    require(
        len(outputs) == 5,
        "Unexpected visualization count"
    )

    require(
        all(
            path.is_file() and path.stat().st_size > 0
            for path in outputs
        ),
        "Missing visualization outputs"
    )

    print("\nOUTPUT FILES")

    for path in outputs:

        size = path.stat().st_size / 1024

        print(f"{path.name}: {size:.2f} KiB")

    print("\nNew visualizations:", len(outputs))

    print(
        "Total PNG visualizations:",
        len(
            (ROOT / "visualizations").rglob("*.png")
            if False else
            list(
                (ROOT / "visualizations").rglob("*.png")
            )
        )
    )

    print("\n[PASS] All visualization files generated")
    print("FINAL RISK VISUALIZATIONS COMPLETED")


if __name__ == "__main__":
    main()