"""Generate training-only exploratory analysis and visualizations."""

import json
import logging
from typing import Any

import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from src.config import (
    FIGURE_DIR,
    PROCESSED_DATA_DIR,
    REPORT_DIR,
    TARGET_COLUMN,
    configure_logging,
)
from src.data import save_profile
from src.split import load_training_data

logger = logging.getLogger(__name__)

EDA_FIGURE_DIR = FIGURE_DIR / "eda"
EDA_SUMMARY_PATH = PROCESSED_DATA_DIR / "eda_summary.json"
EDA_REPORT_PATH = REPORT_DIR / "eda_findings.md"

COLORS = {
    "retained": "#2563EB",
    "churned": "#DC2626",
    "primary": "#0F766E",
    "text": "#1E293B",
    "benchmark": "#64748B",
}

NUMERIC_FEATURES = (
    "Tenure",
    "MonthlyCharges",
    "TotalCharges",
)


def create_figure(
    size: tuple[float, float] = (9, 5),
) -> Figure:
    """Create a headless figure suitable for automated export."""
    figure = Figure(
        figsize=size,
        layout="constrained",
        facecolor="white",
    )

    FigureCanvasAgg(figure)

    return figure


def style_axis(axis: Axes) -> None:
    """Apply consistent chart styling."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.set_axisbelow(True)
    axis.tick_params(colors=COLORS["text"])


def save_figure(figure: Figure, filename: str) -> str:
    """Save a chart and return its report-relative path."""
    EDA_FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    figure.savefig(
        EDA_FIGURE_DIR / filename,
        dpi=160,
        bbox_inches="tight",
        facecolor="white",
    )

    return f"figures/eda/{filename}"


def summarize_groups(
    data: pd.DataFrame,
    groups: pd.Series,
) -> pd.DataFrame:
    """Calculate customer counts and observed group churn rates."""
    analysis = pd.DataFrame(
        {
            "group": groups,
            "churn": data[TARGET_COLUMN],
        }
    )

    summary = (
        analysis.groupby(
            "group",
            observed=True,
            sort=True,
        )["churn"]
        .agg(customers="size", churners="sum")
        .reset_index()
    )

    summary["churn_rate"] = (
        summary["churners"] / summary["customers"]
    )

    summary["group"] = summary["group"].astype(str)

    return summary


def chart_record(
    title: str,
    figure_path: str,
    takeaway: str,
    chart_data: Any,
) -> dict[str, Any]:
    """Create a consistent chart metadata record."""
    return {
        "title": title,
        "figure": figure_path,
        "takeaway": takeaway,
        "data": chart_data,
    }


def plot_class_distribution(
    data: pd.DataFrame,
) -> dict[str, Any]:
    """Visualize the imbalance in the training target."""
    counts = [
        int(data[TARGET_COLUMN].eq(0).sum()),
        int(data[TARGET_COLUMN].eq(1).sum()),
    ]

    figure = create_figure((8, 5))
    axis = figure.subplots()

    bars = axis.bar(
        ["Retained", "Churned"],
        counts,
        color=[COLORS["retained"], COLORS["churned"]],
        width=0.55,
    )

    labels = [
        f"{count} ({count / len(data):.1%})"
        for count in counts
    ]

    axis.bar_label(bars, labels=labels, padding=4)
    axis.set_title("Training Customer Churn Distribution")
    axis.set_ylabel("Customers")
    axis.set_ylim(0, max(counts) * 1.2)
    axis.grid(axis="y", alpha=0.2)

    style_axis(axis)

    path = save_figure(
        figure,
        "01_class_distribution.png",
    )

    takeaway = (
        f"Only {counts[1]} of {len(data)} training customers "
        f"({counts[1] / len(data):.1%}) churned. "
        "Accuracy alone would be misleading, so retention "
        "prioritization requires precision and recall metrics."
    )

    return chart_record(
        "Customer churn distribution",
        path,
        takeaway,
        {
            "retained": counts[0],
            "churned": counts[1],
        },
    )


def plot_group_churn(
    summary: pd.DataFrame,
    title: str,
    filename: str,
    overall_rate: float,
    business_action: str,
) -> dict[str, Any]:
    """Visualize group churn rates with a training benchmark."""
    figure = create_figure((10, 5))
    axis = figure.subplots()

    rates = summary["churn_rate"] * 100

    labels = [
        f"{group} (n={count})"
        for group, count in zip(
            summary["group"],
            summary["customers"],
            strict=True,
        )
    ]

    axis.barh(
        labels,
        rates,
        color=COLORS["primary"],
        height=0.6,
    )

    maximum_rate = max(
        float(rates.max()),
        overall_rate * 100,
    )

    xmax = min(100.0, max(20.0, maximum_rate * 1.5))

    axis.set_xlim(0, xmax)

    for index, rate in enumerate(rates):
        inside = rate > xmax * 0.8

        position = rate - 0.5 if inside else rate + 0.5

        axis.text(
            position,
            index,
            f"{rate:.1f}%",
            va="center",
            ha="right" if inside else "left",
            color="white" if inside else COLORS["text"],
            fontweight="bold",
        )

    axis.axvline(
        overall_rate * 100,
        color=COLORS["benchmark"],
        linestyle="--",
        linewidth=1.5,
    )

    axis.set_title(
        f"{title}\n"
        f"Training data | Overall churn: {overall_rate:.1%}",
        loc="left",
    )

    axis.set_xlabel("Observed churn rate")
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=100))
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.2)

    style_axis(axis)

    path = save_figure(figure, filename)

    highest = summary.sort_values(
        ["churn_rate", "customers"],
        ascending=[False, False],
    ).iloc[0]

    takeaway = (
        f"{highest['group']} had the highest observed churn rate "
        f"({highest['churn_rate']:.1%}; "
        f"{highest['churners']}/{highest['customers']} customers). "
        f"{business_action} "
        "These associations are descriptive, not causal."
    )

    return chart_record(
        title,
        path,
        takeaway,
        json.loads(summary.to_json(orient="records")),
    )


def build_group_charts(
    data: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Generate categorical and numerical-band churn charts."""
    overall_rate = float(data[TARGET_COLUMN].mean())

    tenure_groups = pd.cut(
        data["Tenure"],
        bins=[-float("inf"), 12, 24, 48, float("inf")],
        labels=["<=12", ">12-24", ">24-48", ">48"],
    )

    charge_groups = pd.cut(
        data["MonthlyCharges"],
        bins=[-float("inf"), 50, 100, 150, float("inf")],
        labels=["<=50", ">50-100", ">100-150", ">150"],
    )

    senior_groups = data["SeniorCitizen"].map(
        {0: "No", 1: "Yes"}
    )

    specifications = [
        (
            data["Contract"],
            "Churn by Contract",
            "02_churn_by_contract.png",
            "Investigate retention needs within this contract segment.",
        ),
        (
            tenure_groups,
            "Churn by Tenure Band",
            "03_churn_by_tenure.png",
            "Investigate retention needs at this lifecycle stage.",
        ),
        (
            charge_groups,
            "Churn by Monthly Charge Band",
            "04_churn_by_monthly_charges.png",
            "Investigate potential pricing and service-value concerns.",
        ),
        (
            data["PaymentMethod"],
            "Churn by Payment Method",
            "05_churn_by_payment_method.png",
            "Review whether payment experience requires investigation.",
        ),
        (
            data["PaperlessBilling"],
            "Churn by Paperless Billing",
            "06_churn_by_paperless_billing.png",
            "Investigate differences in billing experience.",
        ),
        (
            senior_groups,
            "Churn by Senior Citizen Status",
            "07_churn_by_senior_status.png",
            "Review subgroup differences and potential fairness concerns.",
        ),
    ]

    results = []

    for groups, title, filename, action in specifications:
        summary = summarize_groups(data, groups)

        results.append(
            plot_group_churn(
                summary,
                title,
                filename,
                overall_rate,
                action,
            )
        )

    return results


def plot_numeric_distributions(
    data: pd.DataFrame,
) -> dict[str, Any]:
    """Compare numerical feature distributions by churn outcome."""
    figure = create_figure((13, 5))

    axes = figure.subplots(1, 3)

    medians = {}

    for axis, feature in zip(
        axes,
        NUMERIC_FEATURES,
        strict=True,
    ):
        retained = data.loc[
            data[TARGET_COLUMN].eq(0),
            feature,
        ]

        churned = data.loc[
            data[TARGET_COLUMN].eq(1),
            feature,
        ]

        boxplot = axis.boxplot(
            [retained, churned],
            tick_labels=["Retained", "Churned"],
            patch_artist=True,
            medianprops={
                "color": COLORS["text"],
                "linewidth": 1.8,
            },
        )

        for box, color in zip(
            boxplot["boxes"],
            [COLORS["retained"], COLORS["churned"]],
            strict=True,
        ):
            box.set_facecolor(color)
            box.set_alpha(0.65)

        axis.set_title(feature)
        axis.grid(axis="y", alpha=0.2)

        style_axis(axis)

        medians[feature] = {
            "retained_median": float(retained.median()),
            "churned_median": float(churned.median()),
        }

    figure.suptitle(
        "Numerical Feature Distributions by Churn — Training Data"
    )

    path = save_figure(
        figure,
        "08_numeric_distributions.png",
    )

    tenure = medians["Tenure"]
    charges = medians["MonthlyCharges"]

    takeaway = (
        f"Median tenure was {tenure['retained_median']:.1f} "
        f"for retained customers and "
        f"{tenure['churned_median']:.1f} for churned customers. "
        f"Median monthly charges were "
        f"{charges['retained_median']:.1f} and "
        f"{charges['churned_median']:.1f}, respectively. "
        "TotalCharges must be interpreted cautiously because "
        "its accounting consistency remains unverified."
    )

    return chart_record(
        "Numerical feature distributions",
        path,
        takeaway,
        medians,
    )


def write_findings(report: dict[str, Any]) -> None:
    """Write a Markdown report with charts and business takeaways."""
    sections = [
        "# Exploratory Data Analysis",
        "",
        "## Analysis Scope",
        "",
        "- Fixed training partition only.",
        f"- Customers analyzed: {report['rows']}.",
        f"- Observed churn rate: {report['churn_rate']:.1%}.",
        "- Holdout records excluded from exploratory analysis.",
        "",
    ]

    for chart in report["charts"]:
        sections.extend(
            [
                f"## {chart['title']}",
                "",
                f"![{chart['title']}]({chart['figure']})",
                "",
                f"**Business takeaway:** {chart['takeaway']}",
                "",
            ]
        )

    sections.extend(
        [
            "## Limitations",
            "",
            "- Small dataset and minority churn class.",
            "- Possible synthetic or rule-generated data.",
            "- TotalCharges consistency remains unresolved.",
            "- Observed associations do not establish causation.",
            "- Small subgroup rates may be statistically unstable.",
            "- Results do not establish real-world performance.",
            "",
        ]
    )

    EDA_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    EDA_REPORT_PATH.write_text(
        "\n".join(sections),
        encoding="utf-8",
    )


def run_eda() -> dict[str, Any]:
    """Execute the complete training-only exploratory analysis."""
    configure_logging()

    data = load_training_data()

    logger.info(
        "Running EDA on %s training customers.",
        len(data),
    )

    charts = [plot_class_distribution(data)]

    charts.extend(build_group_charts(data))
    charts.append(plot_numeric_distributions(data))

    report = {
        "analysis_scope": "training_only",
        "rows": len(data),
        "churn_rate": float(data[TARGET_COLUMN].mean()),
        "chart_count": len(charts),
        "charts": charts,
    }

    save_profile(report, EDA_SUMMARY_PATH)
    write_findings(report)

    logger.info("Generated %s visualizations.", len(charts))
    logger.info("EDA report saved to %s", EDA_REPORT_PATH)

    return report


if __name__ == "__main__":
    run_eda()