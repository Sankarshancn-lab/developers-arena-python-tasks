"""
Automotive Quality Risk Intelligence.

Full-dataset exploratory symptom visualizations.

Version: 1.0.0

Uses aggregate reports only.
No complaint narratives or identifiers are displayed.

Detected symptoms are not verified mechanical defects.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter


# ==========================================================
# CONFIGURATION
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS_DIR = PROJECT_ROOT / "reports"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "visualizations"
    / "nlp_analysis"
)

EXPECTED_ELIGIBLE = 281446
EXPECTED_AFFIRMED_RELATIONSHIPS = 42971

MIN_COMPONENT_SUPPORT = 1000

PRIMARY_COLOR = "#2563EB"
SECONDARY_COLOR = "#64748B"
ACCENT_COLOR = "#DC2626"

FOOTNOTE = (
    "Source: NHTSA vehicle complaints, 2020–2024. "
    "Exploratory rule-based symptom detection; "
    "not verified defect prevalence."
)


# ==========================================================
# UTILITIES
# ==========================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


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
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25,
    })


def save_figure(fig, filename, note=FOOTNOTE):

    fig.text(
        0.5,
        0.025,
        note,
        ha="center",
        fontsize=8,
        color="#475569",
        wrap=True,
    )

    fig.tight_layout(
        rect=[0, 0.075, 1, 0.98]
    )

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    require(
        path.is_file()
        and path.stat().st_size > 0,
        f"Invalid figure: {filename}"
    )

    print(f"[PASS] {filename}")


# ==========================================================
# INPUT VALIDATION
# ==========================================================

def load_inputs():

    frequency = pd.read_csv(
        REPORTS_DIR
        / "symptom_frequency_summary.csv"
    )

    severity = pd.read_csv(
        REPORTS_DIR
        / "symptom_severity_summary.csv"
    )

    annual = pd.read_csv(
        REPORTS_DIR
        / "symptom_annual_summary.csv"
    )

    component = pd.read_csv(
        REPORTS_DIR
        / "symptom_component_summary.csv"
    )

    with (
        REPORTS_DIR
        / "symptom_extraction_report.json"
    ).open(encoding="utf-8") as file:

        extraction_report = json.load(file)

    require(
        extraction_report["integrity_checks_passed"],
        "Extraction integrity checks not verified"
    )

    require(
        extraction_report["eligible_complaints"]
        == EXPECTED_ELIGIBLE,
        "Eligible complaint count mismatch"
    )

    require(
        extraction_report["affirmed_relationships"]
        == EXPECTED_AFFIRMED_RELATIONSHIPS,
        "Affirmed relationship count mismatch"
    )

    require(
        len(frequency) == 20,
        "Unexpected frequency summary size"
    )

    require(
        len(severity) == 20,
        "Unexpected severity summary size"
    )

    require(
        len(annual) == 100,
        "Unexpected annual summary size"
    )

    require(
        len(component) == 420,
        "Unexpected component summary size"
    )

    require(
        component["component_family"].nunique() == 26,
        "Unexpected component family count"
    )

    require(
        frequency["symptom_id"].is_unique,
        "Duplicate frequency symptom IDs"
    )

    require(
        severity["symptom_id"].is_unique,
        "Duplicate severity symptom IDs"
    )

    require(
        not annual.duplicated(
            ["complaint_year", "symptom_id"]
        ).any(),
        "Duplicate annual symptom rows"
    )

    require(
        not component.duplicated(
            ["component_family", "symptom_id"]
        ).any(),
        "Duplicate component-symptom rows"
    )

    require(
        set(annual["complaint_year"])
        == set(range(2020, 2025)),
        "Unexpected annual date coverage"
    )

    require(
        frequency["eligible_complaints"]
        .eq(EXPECTED_ELIGIBLE).all(),
        "Frequency denominator mismatch"
    )

    require(
        int(frequency["affirmed_complaints"].sum())
        == EXPECTED_AFFIRMED_RELATIONSHIPS,
        "Frequency total does not reconcile"
    )

    require(
        int(annual["affirmed_complaints"].sum())
        == EXPECTED_AFFIRMED_RELATIONSHIPS,
        "Annual total does not reconcile"
    )

    require(
        severity["reported_severe_complaints"]
        .add(
            severity["reported_nonsevere_complaints"]
        )
        .eq(
            severity["affirmed_known_severity"]
        )
        .all(),
        "Severity counts do not reconcile"
    )

    for frame, column in [
        (frequency, "affirmed_detection_pct"),
        (severity, "reported_severe_share_pct"),
        (annual, "affirmed_detection_pct"),
        (component, "affirmed_detection_pct"),
    ]:

        require(
            frame[column].between(0, 100).all(),
            f"Invalid percentage: {column}"
        )

    expected_ids = {
        f"SYM{i:03d}"
        for i in range(1, 21)
    }

    for frame in [
        frequency,
        severity,
        annual,
    ]:

        require(
            set(frame["symptom_id"])
            == expected_ids,
            "Unexpected symptom categories"
        )

    print("[PASS] Aggregate input reports loaded")

    print("[PASS] Row counts verified")

    print("[PASS] Symptom totals reconciled")

    print("[PASS] Percentage ranges verified")

    return frequency, severity, annual, component


# ==========================================================
# FIGURE 1: TOP DETECTED SYMPTOMS
# ==========================================================

def plot_top_symptoms(frequency):

    data = (
        frequency
        .nlargest(15, "affirmed_complaints")
        .sort_values("affirmed_complaints")
    )

    fig, ax = plt.subplots(
        figsize=(12, 9)
    )

    bars = ax.barh(
        data["symptom_name"],
        data["affirmed_complaints"],
        color=PRIMARY_COLOR,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:,}"
            for value in data["affirmed_complaints"]
        ],
        padding=5,
        fontsize=9,
    )

    ax.set_xlim(
        0,
        data["affirmed_complaints"].max() * 1.18,
    )

    ax.xaxis.set_major_formatter(
        StrMethodFormatter("{x:,.0f}")
    )

    ax.set_xlabel(
        "Complaints with affirmed symptom detections"
    )

    ax.set_ylabel("")

    ax.set_title(
        "Top 15 Detected Automotive Symptoms",
        pad=18,
    )

    ax.grid(
        axis="y",
        visible=False,
    )

    save_figure(
        fig,
        "16_top_detected_symptoms.png",
    )


# ==========================================================
# FIGURE 2: REPORTED SYMPTOM SEVERITY
# ==========================================================

def plot_symptom_severity(severity):

    data = severity.sort_values(
        "reported_severe_share_pct"
    ).copy()

    labels = [
        f"{name} (n={support:,})"
        for name, support in zip(
            data["symptom_name"],
            data["affirmed_known_severity"],
        )
    ]

    colors = [
        ACCENT_COLOR if value >= 20
        else PRIMARY_COLOR
        for value in data[
            "reported_severe_share_pct"
        ]
    ]

    fig, ax = plt.subplots(
        figsize=(13, 10)
    )

    bars = ax.barh(
        labels,
        data["reported_severe_share_pct"],
        color=colors,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.1f}%"
            for value in data[
                "reported_severe_share_pct"
            ]
        ],
        padding=4,
        fontsize=9,
    )

    ax.set_xlim(0, 108)

    ax.set_xlabel(
        "Reported severe outcome share (%)"
    )

    ax.set_ylabel("")

    ax.set_title(
        "Reported Severity Among Detected Symptoms",
        pad=18,
    )

    ax.grid(
        axis="y",
        visible=False,
    )

    save_figure(
        fig,
        "17_symptom_reported_severity.png",
        note=(
            FOOTNOTE
            + " Severity shares describe associations, "
            "not causal effects or vehicle failure probabilities. "
            "Red bars indicate a descriptive 20% threshold."
        ),
    )


# ==========================================================
# FIGURE 3: VOLUME-SEVERITY MATRIX
# ==========================================================

def plot_volume_severity(
    frequency,
    severity,
):

    data = frequency.merge(
        severity[
            [
                "symptom_id",
                "reported_severe_complaints",
                "reported_severe_share_pct",
            ]
        ],
        on="symptom_id",
        validate="one_to_one",
    )

    volume_median = float(
        data["affirmed_complaints"].median()
    )

    severity_median = float(
        data["reported_severe_share_pct"].median()
    )

    fig, ax = plt.subplots(
        figsize=(13, 8)
    )

    sizes = (
        60
        + np.sqrt(
            data["reported_severe_complaints"]
        ) * 5
    )

    points = ax.scatter(
        data["affirmed_complaints"],
        data["reported_severe_share_pct"],
        s=sizes,
        c=data["reported_severe_share_pct"],
        cmap="viridis",
        alpha=0.85,
        edgecolors="white",
        linewidths=0.7,
    )

    ax.axvline(
        volume_median,
        color=SECONDARY_COLOR,
        linestyle="--",
        alpha=0.75,
    )

    ax.axhline(
        severity_median,
        color=SECONDARY_COLOR,
        linestyle="--",
        alpha=0.75,
    )

    important_ids = {
        "SYM001",
        "SYM006",
        "SYM009",
        "SYM012",
        "SYM014",
        "SYM015",
        "SYM017",
        "SYM018",
    }

    offsets = {
        "SYM001": (-15, 12),
        "SYM006": (8, 8),
        "SYM009": (8, -20),
        "SYM012": (8, 12),
        "SYM014": (8, 8),
        "SYM015": (8, 8),
        "SYM017": (8, -15),
        "SYM018": (8, 8),
    }

    for row in data.itertuples(index=False):

        if row.symptom_id in important_ids:

            ax.annotate(
                row.symptom_name,
                (
                    row.affirmed_complaints,
                    row.reported_severe_share_pct,
                ),
                xytext=offsets[row.symptom_id],
                textcoords="offset points",
                fontsize=9,
                ha=(
                    "right"
                    if row.symptom_id == "SYM001"
                    else "left"
                ),
            )

    ax.set_xscale("log")

    ax.set_xlim(300, 14000)

    ax.set_ylim(0, 100)

    ax.set_xticks(
        [500, 1000, 2000, 5000, 10000]
    )

    ax.xaxis.set_major_formatter(
        StrMethodFormatter("{x:,.0f}")
    )

    ax.set_xlabel(
        "Affirmed complaint count (log scale)"
    )

    ax.set_ylabel(
        "Reported severe outcome share (%)"
    )

    ax.set_title(
        "Automotive Symptom Volume–Severity Matrix",
        pad=18,
    )

    colorbar = fig.colorbar(
        points,
        ax=ax,
        pad=0.02,
    )

    colorbar.set_label(
        "Reported severe share (%)"
    )

    save_figure(
        fig,
        "18_symptom_volume_severity_matrix.png",
        note=(
            FOOTNOTE
            + " Dashed lines represent descriptive medians, "
            "not validated risk thresholds. "
            "Marker size reflects severe complaint count."
        ),
    )


# ==========================================================
# FIGURE 4: ANNUAL SYMPTOM TRENDS
# ==========================================================

def plot_annual_trends(
    frequency,
    annual,
):

    selected_ids = frequency.nlargest(
        6,
        "affirmed_complaints",
    )["symptom_id"].tolist()

    data = annual[
        annual["symptom_id"].isin(
            selected_ids
        )
    ].copy()

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    for symptom_id in selected_ids:

        group = data[
            data["symptom_id"] == symptom_id
        ].sort_values(
            "complaint_year"
        )

        ax.plot(
            group["complaint_year"],
            group["affirmed_detection_pct"],
            marker="o",
            markersize=6,
            linewidth=2.2,
            label=group["symptom_name"].iloc[0],
        )

    ax.set_xticks(
        range(2020, 2025)
    )

    ax.set_ylim(bottom=0)

    ax.set_xlabel(
        "Complaint receipt year"
    )

    ax.set_ylabel(
        "Affirmed detections among eligible complaints (%)"
    )

    ax.set_title(
        "Annual Detection Trends of the Six Most "
        "Frequently Detected Symptoms",
        pad=18,
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        frameon=False,
        fontsize=9,
    )

    save_figure(
        fig,
        "19_annual_symptom_detection_trends.png",
        note=(
            FOOTNOTE
            + " Annual denominators are NLP-eligible "
            "complaints received in each year."
        ),
    )


# ==========================================================
# FIGURE 5: COMPONENT-SYMPTOM HEATMAP
# ==========================================================

def plot_component_heatmap(
    frequency,
    component,
):

    family_support = (
        component[
            [
                "component_family",
                "eligible_component_complaints",
            ]
        ]
        .drop_duplicates()
    )

    require(
        family_support["component_family"]
        .is_unique,
        "Inconsistent component denominators"
    )

    selected_families = (
        family_support[
            family_support[
                "eligible_component_complaints"
            ] >= MIN_COMPONENT_SUPPORT
        ]
        .nlargest(
            12,
            "eligible_component_complaints",
        )
    )

    selected_symptoms = frequency.nlargest(
        10,
        "affirmed_complaints",
    )["symptom_name"].tolist()

    selected_names = selected_families[
        "component_family"
    ].tolist()

    require(
        len(selected_names) > 0,
        "No supported component families"
    )

    data = component[
        component["component_family"].isin(
            selected_names
        )
        & component["symptom_name"].isin(
            selected_symptoms
        )
    ].copy()

    matrix = data.pivot(
        index="component_family",
        columns="symptom_name",
        values="affirmed_detection_pct",
    ).reindex(
        index=selected_names,
        columns=selected_symptoms,
    ).fillna(0)

    require(
        matrix.notna().all().all(),
        "Incomplete heatmap matrix"
    )

    fig, ax = plt.subplots(
        figsize=(17, 9)
    )

    sns.heatmap(
        matrix,
        cmap="Blues",
        annot=True,
        fmt=".1f",
        linewidths=0.6,
        linecolor="white",
        vmin=0,
        cbar_kws={
            "label": (
                "Affirmed detection "
                "within component complaints (%)"
            )
        },
        annot_kws={
            "fontsize": 9
        },
        ax=ax,
    )

    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=40,
        ha="right",
    )

    ax.set_yticklabels(
        ax.get_yticklabels(),
        rotation=0,
    )

    ax.set_xlabel("Detected symptom")

    ax.set_ylabel("Reported component family")

    ax.set_title(
        "Component–Symptom Co-occurrence Heatmap",
        pad=18,
    )

    save_figure(
        fig,
        "20_component_symptom_cooccurrence.png",
        note=(
            FOOTNOTE
            + " Selected component families have at least "
            "1,000 eligible complaints. "
            "Co-occurrence does not establish causation."
        ),
    )

    return len(selected_names)


# ==========================================================
# MAIN
# ==========================================================

def main():

    print("=" * 70)
    print("FULL DATASET NLP ANALYSIS VISUALIZATIONS")
    print("=" * 70)

    frequency, severity, annual, component = (
        load_inputs()
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    configure_style()

    plot_top_symptoms(frequency)

    plot_symptom_severity(severity)

    plot_volume_severity(
        frequency,
        severity,
    )

    plot_annual_trends(
        frequency,
        annual,
    )

    heatmap_families = plot_component_heatmap(
        frequency,
        component,
    )

    expected_files = [
        "16_top_detected_symptoms.png",
        "17_symptom_reported_severity.png",
        "18_symptom_volume_severity_matrix.png",
        "19_annual_symptom_detection_trends.png",
        "20_component_symptom_cooccurrence.png",
    ]

    for filename in expected_files:

        path = OUTPUT_DIR / filename

        require(
            path.is_file()
            and path.stat().st_size > 0,
            f"Missing or empty figure: {filename}"
        )

    total_bytes = sum(
        (OUTPUT_DIR / filename).stat().st_size
        for filename in expected_files
    )

    print("\n" + "=" * 70)
    print("NLP VISUALIZATION SUMMARY")
    print("=" * 70)

    print("Figures generated:", len(expected_files))

    print(
        "Total figure size:",
        f"{total_bytes / (1024 ** 2):.2f} MiB"
    )

    print(
        "Heatmap component families:",
        heatmap_families,
    )

    print(
        "Minimum heatmap component support:",
        MIN_COMPONENT_SUPPORT,
    )

    print("Resolution: 300 DPI")

    print("Output directory:", OUTPUT_DIR)

    print("[PASS] All figure files verified")

    print("[PASS] Aggregate-only visualization")

    print("\nFULL DATASET NLP VISUALIZATIONS COMPLETED")


if __name__ == "__main__":

    main()