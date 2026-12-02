"""
Automotive Quality Risk Intelligence

Exploratory Data Analysis and
professional business visualizations.
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

from config import (
    PROCESSED_DIR,
    REPORTS_DIR,
    VISUALIZATIONS_DIR,
)


OUTPUT_DIR = VISUALIZATIONS_DIR / "eda"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

sns.set_theme(
    style="whitegrid",
    context="notebook"
)

plt.rcParams.update({
    "figure.figsize": (12, 7),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE = "#24557A"
TEAL = "#168C80"
RED = "#B94B51"
ORANGE = "#E69F35"
GRAY = "#697783"

SOURCE_NOTE = (
    "Source: NHTSA vehicle complaints and recalls | "
    "United States | 2020–2024"
)


def save_chart(fig, filename, note=SOURCE_NOTE):

    fig.text(
        0.02,
        0.015,
        note,
        fontsize=8,
        color=GRAY
    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 1]
    )

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Generated: {filename}")


def load_data():

    complaints = pd.read_parquet(
        PROCESSED_DIR / "complaints_cleaned.parquet",
        columns=[
            "complaint_id",
            "make",
            "model",
            "model_year",
            "complaint_received_date",
            "reported_severe_outcome",
        ]
    )

    annual_complaints = pd.read_csv(
        REPORTS_DIR /
        "annual_complaint_metrics.csv"
    )

    annual_recalls = pd.read_csv(
        REPORTS_DIR /
        "annual_recall_metrics.csv"
    )

    families = pd.read_csv(
        REPORTS_DIR /
        "component_family_metrics.csv"
    )

    matching = pd.read_csv(
        REPORTS_DIR /
        "matching_feasibility_summary.csv"
    )

    return (
        complaints,
        annual_complaints,
        annual_recalls,
        families,
        matching
    )


# V01: Annual complaint trend

def annual_complaint_trend(data):

    fig, ax = plt.subplots()

    ax.plot(
        data["analysis_year"],
        data["total_complaints"],
        marker="o",
        markersize=9,
        linewidth=3,
        color=BLUE
    )

    for _, row in data.iterrows():

        ax.annotate(
            f'{int(row["total_complaints"]):,}',
            (
                row["analysis_year"],
                row["total_complaints"]
            ),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontweight="bold"
        )

    ax.set_title(
        "Annual Vehicle Complaint Volume"
    )

    ax.set_xlabel("Year")
    ax.set_ylabel("Unique complaints")

    ax.set_xticks(
        data["analysis_year"]
    )

    ax.set_ylim(
        0,
        data["total_complaints"].max() * 1.2
    )

    ax.yaxis.set_major_formatter(
        mtick.StrMethodFormatter("{x:,.0f}")
    )

    save_chart(
        fig,
        "01_annual_complaint_trend.png"
    )


# V02: Monthly complaint trend

def monthly_complaint_trend(complaints):

    monthly = (
        complaints.set_index(
            "complaint_received_date"
        )
        .resample("MS")["complaint_id"]
        .nunique()
    )

    complete_months = pd.date_range(
        "2020-01-01",
        "2024-12-01",
        freq="MS"
    )

    monthly = monthly.reindex(
        complete_months,
        fill_value=0
    )

    rolling = monthly.rolling(
        3,
        min_periods=3
    ).mean()

    fig, ax = plt.subplots(
        figsize=(14, 7)
    )

    ax.plot(
        monthly.index,
        monthly.values,
        color=BLUE,
        linewidth=1.8,
        alpha=0.65,
        label="Monthly complaints"
    )

    ax.plot(
        rolling.index,
        rolling.values,
        color=TEAL,
        linewidth=3,
        label="Trailing 3-month average"
    )

    ax.set_title(
        "Monthly Vehicle Complaint Trends"
    )

    ax.set_xlabel("Complaint received month")
    ax.set_ylabel("Unique complaints")

    ax.set_ylim(bottom=0)

    ax.legend(frameon=False)

    ax.yaxis.set_major_formatter(
        mtick.StrMethodFormatter("{x:,.0f}")
    )

    save_chart(
        fig,
        "02_monthly_complaint_trend.png"
    )

    monthly_report = pd.DataFrame({
        "month": monthly.index,
        "unique_complaints": monthly.values,
        "rolling_3_month_average": rolling.values,
    })

    monthly_report.to_csv(
        REPORTS_DIR /
        "monthly_complaint_metrics.csv",
        index=False
    )


# V03: Top component families

def top_component_families(families):

    top = (
        families.nlargest(
            12,
            "unique_complaints"
        )
        .sort_values("unique_complaints")
    )

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    colors = [
        GRAY if name == "UNKNOWN" else BLUE
        for name in top["component_family"]
    ]

    bars = ax.barh(
        top["component_family"],
        top["unique_complaints"],
        color=colors
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:,}"
            for value in top["unique_complaints"]
        ],
        padding=5
    )

    ax.set_title(
        "Top Automotive Component Families by Complaints"
    )

    ax.set_xlabel("Unique complaints within family")

    ax.set_xlim(
        0,
        top["unique_complaints"].max() * 1.2
    )

    ax.xaxis.set_major_formatter(
        mtick.StrMethodFormatter("{x:,.0f}")
    )

    save_chart(
        fig,
        "03_top_component_families.png",
        SOURCE_NOTE +
        " | Families may overlap."
    )


# V04: Component-family Pareto chart

def component_pareto(families):

    data = families.sort_values(
        "unique_complaints",
        ascending=False
    ).copy()

    data["cumulative_percent"] = (
        data["unique_complaints"].cumsum()
        / data["unique_complaints"].sum()
        * 100
    )

    fig, ax1 = plt.subplots(
        figsize=(16, 8)
    )

    positions = np.arange(len(data))

    ax1.bar(
        positions,
        data["unique_complaints"],
        color=BLUE,
        alpha=0.9
    )

    ax1.set_ylabel(
        "Complaint-family memberships"
    )

    ax1.set_xticks(positions)

    ax1.set_xticklabels(
        data["component_family"],
        rotation=65,
        ha="right",
        fontsize=8
    )

    ax1.yaxis.set_major_formatter(
        mtick.StrMethodFormatter("{x:,.0f}")
    )

    ax2 = ax1.twinx()

    ax2.plot(
        positions,
        data["cumulative_percent"],
        color=ORANGE,
        marker="o",
        markersize=4,
        linewidth=2.5
    )

    ax2.axhline(
        80,
        linestyle="--",
        color=RED,
        linewidth=1.5,
        label="80% threshold"
    )

    ax2.set_ylim(0, 105)

    ax2.set_ylabel(
        "Cumulative membership share (%)"
    )

    ax2.legend(
        loc="lower right",
        frameon=False
    )

    ax1.set_title(
        "Pareto Analysis of Component-Family Memberships"
    )

    save_chart(
        fig,
        "04_component_pareto.png",
        SOURCE_NOTE +
        " | Denominator: complaint-family memberships, "
        "not distinct complaints."
    )

    data.to_csv(
        REPORTS_DIR /
        "component_pareto_metrics.csv",
        index=False
    )


# V05: Reported severe outcome proportions

def severity_comparison(families):

    data = families.loc[
        families["known_severity_complaints"].ge(1000)
        & ~families["component_family"].isin(
            ["UNKNOWN", "FIRE RELATED", "ROLLOVER"]
        )
    ].copy()

    data = data.sort_values(
        "severe_outcome_percent"
    )

    fig, ax = plt.subplots(
        figsize=(12, 10)
    )

    bars = ax.barh(
        data["component_family"],
        data["severe_outcome_percent"],
        color=RED
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.1f}%"
            for value in data["severe_outcome_percent"]
        ],
        padding=4
    )

    ax.set_title(
        "Reported Severe Outcomes by Component Family"
    )

    ax.set_xlabel(
        "Percentage of complaints with reported severe outcomes"
    )

    ax.set_xlim(
        0,
        data["severe_outcome_percent"].max() * 1.25
    )

    save_chart(
        fig,
        "05_component_severity.png",
        SOURCE_NOTE +
        " | Minimum 1,000 complaints with known severity."
    )


# V06: Annual recall campaigns

def annual_recall_trend(data):

    fig, ax = plt.subplots()

    bars = ax.bar(
        data["analysis_year"].astype(str),
        data["total_recall_campaigns"],
        color=TEAL,
        width=0.6
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:,}"
            for value in data["total_recall_campaigns"]
        ],
        padding=5,
        fontweight="bold"
    )

    ax.set_title(
        "Annual Vehicle Recall Campaigns"
    )

    ax.set_xlabel("Recall report receipt year")
    ax.set_ylabel("Unique recall campaigns")

    ax.set_ylim(
        0,
        data["total_recall_campaigns"].max() * 1.2
    )

    save_chart(
        fig,
        "06_annual_recall_campaigns.png"
    )


# V07: Top vehicle makes

def top_vehicle_makes(complaints):

    data = (
        complaints.dropna(subset=["make"])
        .groupby("make")["complaint_id"]
        .nunique()
        .sort_values(ascending=False)
        .reset_index(name="unique_complaints")
    )

    data = data.loc[
        ~data["make"].isin(
            [
                "UNKNOWN",
                "OTHER",
                "UNSPECIFIED",
                "N/A",
                "NONE",
            ]
        )
    ]

    top = data.head(15).sort_values(
        "unique_complaints"
    )

    fig, ax = plt.subplots(
        figsize=(12, 9)
    )

    bars = ax.barh(
        top["make"],
        top["unique_complaints"],
        color=BLUE
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:,}"
            for value in top["unique_complaints"]
        ],
        padding=5
    )

    ax.set_title(
        "Top 15 Vehicle Makes by Complaint Volume"
    )

    ax.set_xlabel("Unique complaints")

    ax.set_xlim(
        0,
        top["unique_complaints"].max() * 1.2
    )

    ax.xaxis.set_major_formatter(
        mtick.StrMethodFormatter("{x:,.0f}")
    )

    save_chart(
        fig,
        "07_top_vehicle_makes.png",
        SOURCE_NOTE +
        " | Reporting volume, not vehicle reliability rates."
    )

    data.to_csv(
        REPORTS_DIR /
        "vehicle_make_metrics.csv",
        index=False
    )


# V08: Component-outcome heatmap

def outcome_heatmap(families):

    data = (
        families.loc[
            ~families["component_family"].isin(
                ["UNKNOWN", "FIRE RELATED", "ROLLOVER"]
            )
        ]
        .nlargest(15, "unique_complaints")
        .set_index("component_family")
    )

    outcome_columns = [
        "crash_complaints",
        "fire_complaints",
        "injury_complaints",
        "fatality_complaints",
    ]

    matrix = (
        data[outcome_columns]
        .div(
            data["unique_complaints"],
            axis=0
        ) * 100
    )

    matrix.columns = [
        "Crash",
        "Fire",
        "Injury",
        "Fatality",
    ]

    fig, ax = plt.subplots(
        figsize=(11, 10)
    )

    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        linewidths=0.5,
        cbar_kws={
            "label": "% of family complaints"
        },
        ax=ax
    )

    ax.set_title(
        "Reported Safety Outcomes by Component Family"
    )

    ax.set_xlabel("Reported outcome")
    ax.set_ylabel("Component family")

    save_chart(
        fig,
        "08_component_outcome_heatmap.png",
        SOURCE_NOTE +
        " | Outcomes may overlap and are not causal attributions."
    )


# V09: Complaint volume versus severity

def volume_severity_matrix(families):

    data = families.loc[
        families["known_severity_complaints"].ge(1000)
        & ~families["component_family"].isin(
            ["UNKNOWN", "FIRE RELATED", "ROLLOVER"]
        )
    ].copy()

    volume_threshold = data[
        "unique_complaints"
    ].median()

    severity_threshold = data[
        "severe_outcome_percent"
    ].median()

    fig, ax = plt.subplots(
        figsize=(15, 9)
    )

    ax.scatter(
        data["unique_complaints"],
        data["severe_outcome_percent"],
        s=100,
        color=TEAL,
        alpha=0.8,
        edgecolor="white"
    )

    ax.axvline(
        volume_threshold,
        linestyle="--",
        color=GRAY
    )

    ax.axhline(
        severity_threshold,
        linestyle="--",
        color=GRAY
    )

    important = {
        "ENGINE",
        "ELECTRICAL SYSTEM",
        "AIR BAGS",
        "BRAKING SYSTEM",
        "POWERTRAIN",
        "VEHICLE SPEED CONTROL",
        "STEERING",
        "FORWARD COLLISION AVOIDANCE",
    }

    for _, row in data.iterrows():

        if row["component_family"] in important:

            ax.annotate(
                row["component_family"],
                (
                    row["unique_complaints"],
                    row["severe_outcome_percent"]
                ),
                xytext=(5, 7),
                textcoords="offset points",
                fontsize=9
            )

    ax.set_title(
        "Automotive Quality Prioritization: Volume vs Severity"
    )

    ax.set_xlabel("Unique complaints")
    ax.set_ylabel("Reported severe outcome proportion (%)")

    ax.xaxis.set_major_formatter(
        mtick.StrMethodFormatter("{x:,.0f}")
    )

    ax.set_xlim(
        0,
        data["unique_complaints"].max() * 1.25
    )

    ax.set_ylim(bottom=0)

    save_chart(
        fig,
        "09_volume_severity_matrix.png",
        SOURCE_NOTE +
        " | Dashed lines represent descriptive medians, "
        "not validated risk thresholds."
    )


# V10: Complaint-recall matching coverage

def matching_coverage(data):

    labels = [
        "L1: Make + Model",
        "L2: Vehicle cohort",
        "L3: Component family",
        "L4: Exact component",
    ]

    positions = np.arange(len(data))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    bars1 = ax.bar(
        positions - width / 2,
        data["unique_complaint_coverage_percent"],
        width,
        color=BLUE,
        label="Complaint coverage"
    )

    bars2 = ax.bar(
        positions + width / 2,
        data["recall_campaign_coverage_percent"],
        width,
        color=TEAL,
        label="Recall campaign coverage"
    )

    ax.bar_label(
        bars1,
        fmt="%.1f%%",
        padding=4
    )

    ax.bar_label(
        bars2,
        fmt="%.1f%%",
        padding=4
    )

    ax.set_xticks(positions)

    ax.set_xticklabels(labels)

    ax.set_ylim(0, 115)

    ax.set_ylabel("Coverage (%)")

    ax.set_title(
        "Complaint–Recall Matching Coverage by Specificity"
    )

    ax.legend(
        frameon=False,
        loc="upper right"
    )

    save_chart(
        fig,
        "10_matching_coverage.png",
        SOURCE_NOTE +
        " | Compatibility coverage, not prediction accuracy."
    )


def main():

    print("=" * 70)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    (
        complaints,
        annual_complaints,
        annual_recalls,
        families,
        matching
    ) = load_data()

    print(
        f"\nUnique complaints: {len(complaints):,}"
    )

    print(
        f"Component families: {len(families):,}"
    )

    print("\nGENERATING VISUALIZATIONS\n")

    annual_complaint_trend(
        annual_complaints
    )

    monthly_complaint_trend(
        complaints
    )

    top_component_families(
        families
    )

    component_pareto(
        families
    )

    severity_comparison(
        families
    )

    annual_recall_trend(
        annual_recalls
    )

    top_vehicle_makes(
        complaints
    )

    outcome_heatmap(
        families
    )

    volume_severity_matrix(
        families
    )

    matching_coverage(
        matching
    )

    files = sorted(
        OUTPUT_DIR.glob("*.png")
    )

    print("\nOUTPUT SUMMARY")

    print(
        f"Total PNG files in EDA directory: {len(files)}"
    )

    print(
        f"Output directory: {OUTPUT_DIR}"
    )

    print(
        "\nEXPLORATORY VISUALIZATION COMPLETED"
    )


if __name__ == "__main__":
    main()