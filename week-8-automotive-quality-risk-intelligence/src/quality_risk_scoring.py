"""
Automotive Quality Risk Intelligence.

Explainable quality investigation priority scoring.

Version: 1.0.0

Scores alert candidates using complaint activity,
historical deviations, growth and reported severity.

The score is an analyst-defined prioritization index,
not a recall probability or validated safety rating.
"""

import hashlib
import json
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# ==========================================================
# CONFIGURATION
# ==========================================================

PIPELINE_VERSION = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
DOCS_DIR = PROJECT_ROOT / "docs"

INPUT_FILE = (
    PROCESSED_DIR / "quality_alert_candidates.parquet"
)

INPUT_REPORT = (
    REPORTS_DIR / "quality_alert_detection_report.json"
)

OUTPUT_FILE = (
    PROCESSED_DIR / "quality_risk_scores.parquet"
)

MONTHLY_FILE = (
    REPORTS_DIR / "monthly_risk_priority_summary.csv"
)

COMPONENT_FILE = (
    REPORTS_DIR / "component_risk_priority_summary.csv"
)

PRIORITY_FILE = (
    REPORTS_DIR / "risk_priority_distribution.csv"
)

SENSITIVITY_FILE = (
    REPORTS_DIR / "risk_score_weight_sensitivity.csv"
)

LATEST_FILE = (
    REPORTS_DIR / "latest_quality_investigation_queue.csv"
)

REPORT_FILE = (
    REPORTS_DIR / "quality_risk_scoring_report.json"
)

METHODOLOGY_FILE = (
    DOCS_DIR / "quality_risk_scoring_methodology.md"
)

EXPECTED_ALERTS = 10900

EXPECTED_GROUPS = 3121

EXPECTED_RELATIONSHIPS = 58694

EXPECTED_SEVERE_RELATIONSHIPS = 3321

DIMENSIONS = [
    "current_volume",
    "recent_volume",
    "anomaly",
    "growth",
    "severity",
    "multiple_signals",
]

PRIMARY_WEIGHTS = {
    "current_volume": 20,
    "recent_volume": 15,
    "anomaly": 20,
    "growth": 15,
    "severity": 25,
    "multiple_signals": 5,
}

WEIGHT_SCENARIOS = {
    "PRIMARY": PRIMARY_WEIGHTS,

    "SAFETY_FOCUSED": {
        "current_volume": 15,
        "recent_volume": 10,
        "anomaly": 15,
        "growth": 10,
        "severity": 45,
        "multiple_signals": 5,
    },

    "TREND_FOCUSED": {
        "current_volume": 15,
        "recent_volume": 15,
        "anomaly": 30,
        "growth": 25,
        "severity": 10,
        "multiple_signals": 5,
    },
}

PRIORITY_LEVELS = [
    "P1_CRITICAL_REVIEW",
    "P2_HIGH_PRIORITY",
    "P3_MODERATE_PRIORITY",
    "P4_WATCHLIST",
]

REQUIRED_COLUMNS = [
    "alert_id",
    "group_id",
    "make",
    "model",
    "model_year",
    "component_family",
    "availability_month",
    "month_start",
    "month_end",
    "alert_available_date",
    "temporal_split",
    "complaint_count",
    "known_severity_count",
    "severe_complaint_count",
    "crash_complaint_count",
    "fire_complaint_count",
    "injury_complaint_count",
    "fatal_complaint_count",
    "recent_3m_complaints",
    "recent_3m_severe_complaints",
    "stabilized_anomaly_score",
    "smoothed_3m_growth_ratio",
    "monitoring_status",
    "volume_anomaly_signal",
    "sustained_growth_signal",
    "emerging_cluster_signal",
    "safety_concentration_signal",
    "individual_safety_review_flag",
    "quality_alert_flag",
    "signal_count",
    "alert_category",
    "triggered_signals",
]


# ==========================================================
# UTILITIES
# ==========================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def save_json(path, content):

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            content,
            file,
            indent=4,
            allow_nan=False,
        )


def percentage(numerator, denominator):

    if denominator == 0:
        return None

    return round(
        100 * numerator / denominator,
        6,
    )


def normalize_linear(series, maximum):

    return (
        series.astype(float)
        .div(maximum)
        .clip(0, 1)
    )


# ==========================================================
# INPUT VERIFICATION
# ==========================================================

def load_inputs():

    require(
        INPUT_FILE.is_file(),
        f"Missing input: {INPUT_FILE}",
    )

    require(
        INPUT_REPORT.is_file(),
        f"Missing report: {INPUT_REPORT}",
    )

    for path in [
        OUTPUT_FILE,
        MONTHLY_FILE,
        COMPONENT_FILE,
        PRIORITY_FILE,
        SENSITIVITY_FILE,
        LATEST_FILE,
        REPORT_FILE,
        METHODOLOGY_FILE,
    ]:

        require(
            not path.exists(),
            f"Output already exists: {path}",
        )

    with INPUT_REPORT.open(
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    require(
        report["integrity_checks_passed"] is True,
        "Alert integrity not verified",
    )

    for key in [
        "recall_features_used",
        "future_complaint_features_used",
        "nlp_features_used",
    ]:

        require(
            report[key] is False,
            f"Unexpected feature source: {key}",
        )

    hashes = {
        key.replace("\\", "/"): value
        for key, value
        in report["file_sha256"].items()
    }

    relative_path = INPUT_FILE.relative_to(
        PROJECT_ROOT
    ).as_posix()

    require(
        sha256_file(INPUT_FILE)
        == hashes[relative_path],
        "Alert candidate fingerprint mismatch",
    )

    parquet = pq.ParquetFile(INPUT_FILE)

    require(
        parquet.metadata.num_rows
        == EXPECTED_ALERTS,
        "Unexpected alert count",
    )

    require(
        set(REQUIRED_COLUMNS).issubset(
            parquet.schema_arrow.names
        ),
        "Required scoring columns missing",
    )

    data = pd.read_parquet(
        INPUT_FILE
    )

    require(
        data["alert_id"].is_unique,
        "Duplicate alert IDs",
    )

    require(
        data["group_id"].nunique()
        == EXPECTED_GROUPS,
        "Unexpected alerted group count",
    )

    require(
        data["quality_alert_flag"].all(),
        "Non-alert records in candidate table",
    )

    require(
        data["complaint_count"].gt(0).all(),
        "Zero-complaint alert candidate",
    )

    require(
        int(data["complaint_count"].sum())
        == EXPECTED_RELATIONSHIPS,
        "Complaint relationship count mismatch",
    )

    require(
        int(data["severe_complaint_count"].sum())
        == EXPECTED_SEVERE_RELATIONSHIPS,
        "Severe relationship count mismatch",
    )

    require(
        data["alert_available_date"]
        .gt(data["month_end"]).all(),
        "Invalid alert timing",
    )

    for name, weights in WEIGHT_SCENARIOS.items():

        require(
            set(weights) == set(DIMENSIONS),
            f"Incomplete weight scenario: {name}",
        )

        require(
            sum(weights.values()) == 100,
            f"Weights do not sum to 100: {name}",
        )

        require(
            all(value >= 0 for value in weights.values()),
            f"Negative weight: {name}",
        )

    print("[PASS] Alert source fingerprint")
    print("[PASS] Alert and group counts")
    print("[PASS] Complaint and severity totals")
    print("[PASS] Alert timing")
    print("[PASS] Weight configuration")
    print("[PASS] Output overwrite protection")

    return data


# ==========================================================
# SCORING DIMENSIONS
# ==========================================================

def create_scoring_dimensions(data):

    result = data.copy()

    # Fixed normalization anchors.
    # No full-period maxima, percentiles or future
    # distribution statistics are used.

    result["current_volume_index"] = (
        normalize_linear(
            result["complaint_count"],
            15,
        )
    )

    result["recent_volume_index"] = (
        normalize_linear(
            result["recent_3m_complaints"],
            30,
        )
    )

    result["anomaly_index"] = (
        normalize_linear(
            result["stabilized_anomaly_score"],
            6,
        )
    )

    result["growth_index"] = (
        result["smoothed_3m_growth_ratio"]
        .astype(float)
        .sub(1)
        .div(3)
        .clip(0, 1)
    )

    current_severe = normalize_linear(
        result["severe_complaint_count"],
        3,
    )

    recent_severe = normalize_linear(
        result["recent_3m_severe_complaints"],
        6,
    )

    # Current-month severity is always retained.
    # Recent severity contributes only when available.

    result["severity_index"] = np.maximum(
        current_severe,
        recent_severe.fillna(0),
    )

    result["multiple_signals_index"] = (
        result["signal_count"]
        .astype(float)
        .sub(1)
        .div(3)
        .clip(0, 1)
    )

    result["anomaly_evidence_available"] = (
        result["anomaly_index"].notna()
    )

    result["growth_evidence_available"] = (
        result["growth_index"].notna()
    )

    result["recent_volume_evidence_available"] = (
        result["recent_volume_index"].notna()
    )

    result["recent_severity_evidence_available"] = (
        result["recent_3m_severe_complaints"].notna()
    )

    result["complete_scoring_evidence"] = (
        result[
            [
                "anomaly_evidence_available",
                "growth_evidence_available",
                "recent_volume_evidence_available",
                "recent_severity_evidence_available",
            ]
        ].all(axis=1)
    )

    for dimension in DIMENSIONS:

        column = f"{dimension}_index"

        require(
            result[column].dropna()
            .between(0, 1).all(),
            f"Invalid scoring dimension: {column}",
        )

    print("[PASS] Current complaint volume index")
    print("[PASS] Recent complaint volume index")
    print("[PASS] Anomaly intensity index")
    print("[PASS] Complaint growth index")
    print("[PASS] Reported severity index")
    print("[PASS] Multiple-signal index")
    print("[PASS] Missing-evidence tracking")

    return result


# ==========================================================
# WEIGHTED PRIORITY SCORE
# ==========================================================

def calculate_score(data, weights):

    score = pd.Series(
        0.0,
        index=data.index,
    )

    available_weight = pd.Series(
        0.0,
        index=data.index,
    )

    for dimension, weight in weights.items():

        values = data[f"{dimension}_index"]

        score += (
            values.fillna(0) * weight
        )

        available_weight += (
            values.notna().astype(float) * weight
        )

    return (
        score.clip(0, 100),
        available_weight,
    )


def classify_priority(scores):

    values = np.select(
        [
            scores.ge(80),
            scores.ge(60),
            scores.ge(40),
        ],
        [
            "P1_CRITICAL_REVIEW",
            "P2_HIGH_PRIORITY",
            "P3_MODERATE_PRIORITY",
        ],
        default="P4_WATCHLIST",
    )

    return pd.Series(
        values,
        index=scores.index,
    )


def assign_scores(data):

    result = data.copy()

    for dimension, weight in PRIMARY_WEIGHTS.items():

        result[f"{dimension}_points"] = (
            result[f"{dimension}_index"]
            .fillna(0)
            .mul(weight)
        )

    score, available_weight = calculate_score(
        result,
        PRIMARY_WEIGHTS,
    )

    result["quality_priority_score"] = score

    result["available_score_weight_pct"] = (
        available_weight
    )

    # Sensitivity upper bound assuming unavailable
    # dimensions received their maximum points.
    # Not a probability confidence interval.

    result["maximum_possible_score_with_missing_evidence"] = (
        score.add(
            100 - available_weight
        ).clip(0, 100)
    )

    result["priority_level"] = classify_priority(
        result["quality_priority_score"]
    )

    result["priority_sensitive_to_missing_evidence"] = (
        result["priority_level"].ne(
            classify_priority(
                result[
                    "maximum_possible_score_with_missing_evidence"
                ]
            )
        )
    )

    # Independent safety escalation pathway.
    # These are operational review categories,
    # not numerical score modifications.

    result["review_route"] = np.select(
        [
            result["fatal_complaint_count"].gt(0),
            result["injury_complaint_count"].gt(0),
            result["safety_concentration_signal"],
            result["individual_safety_review_flag"],
        ],
        [
            "REPORTED_FATALITY_REVIEW",
            "REPORTED_INJURY_REVIEW",
            "SAFETY_CLUSTER_REVIEW",
            "INDIVIDUAL_SAFETY_REVIEW",
        ],
        default="STANDARD_QUALITY_REVIEW",
    )

    result["safety_review_required"] = (
        result["individual_safety_review_flag"]
    )

    result["score_method"] = (
        "FIXED_WEIGHT_HEURISTIC_V100"
    )

    print("[PASS] Weighted investigation priority score")
    print("[PASS] Priority classification")
    print("[PASS] Missing-evidence sensitivity")
    print("[PASS] Independent safety review route")

    return result


# ==========================================================
# EXPLAINABILITY
# ==========================================================

def create_explanations(data):

    result = data.copy()

    point_columns = [
        f"{dimension}_points"
        for dimension in DIMENSIONS
    ]

    result["primary_score_driver"] = (
        result[point_columns]
        .idxmax(axis=1)
        .str.replace(
            "_points",
            "",
            regex=False,
        )
        .str.upper()
    )

    explanations = []

    for row in result.itertuples(index=False):

        parts = [
            f"Current complaints: {row.complaint_count}",
            f"Reported severe: {row.severe_complaint_count}",
            f"Signals: {row.triggered_signals}",
        ]

        if pd.notna(row.recent_3m_complaints):

            parts.append(
                f"Recent 3-month complaints: "
                f"{int(row.recent_3m_complaints)}"
            )

        if row.anomaly_evidence_available:

            parts.append(
                f"Anomaly index input: "
                f"{row.stabilized_anomaly_score:.2f}"
            )

        else:

            parts.append(
                "Anomaly evidence unavailable"
            )

        if row.growth_evidence_available:

            parts.append(
                f"Growth ratio: "
                f"{row.smoothed_3m_growth_ratio:.2f}"
            )

        else:

            parts.append(
                "Growth evidence unavailable"
            )

        explanations.append(
            " | ".join(parts)
        )

    result["score_explanation"] = explanations

    # Rank only against alerts available in the
    # same completed monthly reporting period.

    result = result.sort_values(
        [
            "alert_available_date",
            "safety_review_required",
            "fatal_complaint_count",
            "injury_complaint_count",
            "quality_priority_score",
            "severe_complaint_count",
            "complaint_count",
            "group_id",
        ],
        ascending=[
            True,
            False,
            False,
            False,
            False,
            False,
            False,
            True,
        ],
        kind="stable",
    ).reset_index(drop=True)

    result["monthly_investigation_rank"] = (
        result.groupby(
            "alert_available_date",
            sort=False,
        ).cumcount() + 1
    )

    print("[PASS] Human-readable alert explanations")
    print("[PASS] Safety-first monthly ranking")

    return result


# ==========================================================
# OUTPUT VALIDATION
# ==========================================================

def validate_outputs(data):

    require(
        len(data) == EXPECTED_ALERTS,
        "Scoring row count mismatch",
    )

    require(
        data["alert_id"].is_unique,
        "Duplicate scored alert IDs",
    )

    require(
        data["quality_priority_score"]
        .between(0, 100).all(),
        "Score outside 0–100 range",
    )

    require(
        data["quality_priority_score"]
        .notna().all(),
        "Missing priority scores",
    )

    point_columns = [
        f"{dimension}_points"
        for dimension in DIMENSIONS
    ]

    require(
        np.allclose(
            data[point_columns].sum(axis=1),
            data["quality_priority_score"],
            atol=1e-8,
        ),
        "Score component reconciliation failed",
    )

    for dimension, weight in PRIMARY_WEIGHTS.items():

        require(
            data[f"{dimension}_points"]
            .between(0, weight).all(),
            f"Invalid component points: {dimension}",
        )

    require(
        data["available_score_weight_pct"]
        .between(0, 100).all(),
        "Invalid evidence coverage",
    )

    require(
        data[
            "maximum_possible_score_with_missing_evidence"
        ].ge(
            data["quality_priority_score"]
        ).all(),
        "Invalid missing-evidence upper bound",
    )

    require(
        data["priority_level"].isin(
            PRIORITY_LEVELS
        ).all(),
        "Invalid priority category",
    )

    require(
        data["safety_review_required"].eq(
            data["severe_complaint_count"].gt(0)
        ).all(),
        "Safety review reconciliation failed",
    )

    require(
        data["score_explanation"]
        .str.len().gt(0).all(),
        "Missing alert explanation",
    )

    require(
        not data.duplicated(
            [
                "alert_available_date",
                "monthly_investigation_rank",
            ]
        ).any(),
        "Duplicate monthly ranks",
    )

    expected_ranks = (
        data.groupby(
            "alert_available_date",
            sort=False,
        ).cumcount() + 1
    )

    require(
        data["monthly_investigation_rank"]
        .eq(expected_ranks).all(),
        "Monthly ranking sequence invalid",
    )

    print("[PASS] Score range")
    print("[PASS] Component point reconciliation")
    print("[PASS] Evidence coverage")
    print("[PASS] Priority category validity")
    print("[PASS] Safety review preservation")
    print("[PASS] Monthly ranking consistency")


# ==========================================================
# SYNTHETIC SCORING TESTS
# ==========================================================

def run_scoring_tests():

    sample = pd.DataFrame({
        f"{dimension}_index": [0.0, 1.0, 0.5]
        for dimension in DIMENSIONS
    })

    score, coverage = calculate_score(
        sample,
        PRIMARY_WEIGHTS,
    )

    require(
        np.allclose(
            score,
            [0, 100, 50],
        ),
        "Scoring endpoint test failed",
    )

    require(
        coverage.eq(100).all(),
        "Complete evidence test failed",
    )

    sample.loc[2, "anomaly_index"] = np.nan

    score, coverage = calculate_score(
        sample,
        PRIMARY_WEIGHTS,
    )

    require(
        np.isclose(score.iloc[2], 40),
        "Missing-evidence score test failed",
    )

    require(
        coverage.iloc[2] == 80,
        "Missing-evidence coverage test failed",
    )

    priorities = classify_priority(
        pd.Series([
            0, 39.99, 40, 59.99,
            60, 79.99, 80, 100,
        ])
    )

    require(
        priorities.tolist() == [
            "P4_WATCHLIST",
            "P4_WATCHLIST",
            "P3_MODERATE_PRIORITY",
            "P3_MODERATE_PRIORITY",
            "P2_HIGH_PRIORITY",
            "P2_HIGH_PRIORITY",
            "P1_CRITICAL_REVIEW",
            "P1_CRITICAL_REVIEW",
        ],
        "Priority boundary test failed",
    )

    print("[PASS] Scoring endpoints")
    print("[PASS] Missing-evidence handling")
    print("[PASS] Eight priority boundary cases")


# ==========================================================
# PREFIX-INVARIANCE SCORING AUDIT
# ==========================================================

def audit_prefix_invariance(source, scored):

    cutoff = pd.Timestamp(
        "2024-01-01"
    )

    prefix = source[
        source["alert_available_date"].le(cutoff)
    ].copy()

    recalculated = create_explanations(
        assign_scores(
            create_scoring_dimensions(prefix)
        )
    )

    columns = [
        "alert_id",
        "quality_priority_score",
        "available_score_weight_pct",
        "priority_level",
        "review_route",
        "monthly_investigation_rank",
    ]

    expected = scored[
        scored["alert_available_date"].le(cutoff)
    ][columns].reset_index(drop=True)

    actual = recalculated[
        columns
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_exact=False,
        rtol=1e-8,
        atol=1e-8,
    )

    print(
        "[PASS] Scoring prefix invariance:",
        f"{len(actual):,} alert rows",
    )

    return len(actual)


# ==========================================================
# WEIGHT SENSITIVITY
# ==========================================================

def create_weight_sensitivity(data):

    # Development-only comparison.
    # No future recall outcomes are used.

    development = data[
        data["temporal_split"].eq("DEVELOPMENT")
    ].copy()

    primary = development[
        "quality_priority_score"
    ]

    rows = []

    for name, weights in WEIGHT_SCENARIOS.items():

        score, available = calculate_score(
            development,
            weights,
        )

        priorities = classify_priority(
            score
        )

        correlation = score.corr(
            primary,
            method="spearman",
        )

        changed = priorities.ne(
            development["priority_level"]
        )

        rows.append({
            "scenario": name,
            "temporal_split": "DEVELOPMENT",
            "alert_count": len(development),
            "mean_score": float(score.mean()),
            "median_score": float(score.median()),
            "p1_alerts": int(
                priorities.eq(
                    "P1_CRITICAL_REVIEW"
                ).sum()
            ),
            "p2_alerts": int(
                priorities.eq(
                    "P2_HIGH_PRIORITY"
                ).sum()
            ),
            "p3_alerts": int(
                priorities.eq(
                    "P3_MODERATE_PRIORITY"
                ).sum()
            ),
            "p4_alerts": int(
                priorities.eq(
                    "P4_WATCHLIST"
                ).sum()
            ),
            "priority_changes": int(
                changed.sum()
            ),
            "priority_change_pct": percentage(
                int(changed.sum()),
                len(development),
            ),
            "spearman_vs_primary": (
                float(correlation)
                if pd.notna(correlation)
                else None
            ),
            "mean_available_weight_pct": (
                float(available.mean())
            ),
        })

    result = pd.DataFrame(rows)

    require(
        len(result) == 3,
        "Incomplete weight sensitivity",
    )

    primary_row = result[
        result["scenario"].eq("PRIMARY")
    ].iloc[0]

    require(
        primary_row["priority_changes"] == 0,
        "Primary sensitivity mismatch",
    )

    print("[PASS] Three weight sensitivity scenarios")

    return result


# ==========================================================
# AGGREGATE REPORTS
# ==========================================================

def create_reports(data):

    monthly = (
        data.groupby(
            [
                "availability_month",
                "temporal_split",
                "priority_level",
            ],
            observed=True,
            as_index=False,
        )
        .agg(
            alert_count=("alert_id", "size"),
            mean_priority_score=(
                "quality_priority_score",
                "mean",
            ),
            complaint_relationships=(
                "complaint_count",
                "sum",
            ),
            severe_relationships=(
                "severe_complaint_count",
                "sum",
            ),
            safety_review_alerts=(
                "safety_review_required",
                "sum",
            ),
        )
    )

    component = (
        data.groupby(
            "component_family",
            as_index=False,
            observed=True,
        )
        .agg(
            alert_count=("alert_id", "size"),
            unique_groups=("group_id", "nunique"),
            mean_priority_score=(
                "quality_priority_score",
                "mean",
            ),
            maximum_priority_score=(
                "quality_priority_score",
                "max",
            ),
            severe_relationships=(
                "severe_complaint_count",
                "sum",
            ),
            safety_review_alerts=(
                "safety_review_required",
                "sum",
            ),
        )
    )

    component = component.sort_values(
        "alert_count",
        ascending=False,
    )

    priority = (
        data.groupby(
            [
                "temporal_split",
                "priority_level",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            alert_count=("alert_id", "size"),
            unique_groups=("group_id", "nunique"),
            mean_priority_score=(
                "quality_priority_score",
                "mean",
            ),
            safety_review_alerts=(
                "safety_review_required",
                "sum",
            ),
            incomplete_evidence_alerts=(
                "complete_scoring_evidence",
                lambda values: int((~values).sum()),
            ),
        )
    )

    latest_month = data[
        "availability_month"
    ].max()

    latest = data[
        data["availability_month"]
        .eq(latest_month)
    ].copy()

    latest_columns = [
        "monthly_investigation_rank",
        "availability_month",
        "alert_available_date",
        "make",
        "model",
        "model_year",
        "component_family",
        "quality_priority_score",
        "priority_level",
        "review_route",
        "safety_review_required",
        "available_score_weight_pct",
        "priority_sensitive_to_missing_evidence",
        "complaint_count",
        "severe_complaint_count",
        "triggered_signals",
        "primary_score_driver",
        "score_explanation",
    ]

    latest = latest[
        latest_columns
    ].sort_values(
        "monthly_investigation_rank"
    )

    for name, frame in [
        ("Monthly", monthly),
        ("Component", component),
        ("Priority", priority),
    ]:

        require(
            int(frame["alert_count"].sum())
            == len(data),
            f"{name} summary reconciliation failed",
        )

    print("[PASS] Aggregate summary reconciliation")

    return monthly, component, priority, latest


# ==========================================================
# METHODOLOGY
# ==========================================================

def write_methodology():

    content = """# Quality Investigation Priority Scoring

## Purpose

Prioritize automotive vehicle-component investigation
candidates using transparent fixed-weight heuristics.

The score is not a probability of recall, confirmed
mechanical defect or validated safety rating.

## Primary weights

- Current complaint volume: 20 points.
- Recent complaint volume: 15 points.
- Anomaly intensity: 20 points.
- Complaint growth: 15 points.
- Reported severity: 25 points.
- Multiple alert signals: 5 points.

## Fixed normalization anchors

Current complaint volume reaches its maximum index at
15 complaints.

Recent three-month complaint volume reaches its maximum
index at 30 complaints.

Positive stabilized anomaly scores reach the maximum
index at 6.

Growth ratios of 1 or below contribute zero growth
points. A ratio of 4 reaches the maximum index.

Severity uses the greater of current severe complaint
count divided by 3 and recent severe count divided
by 6, capped at 1.

Multiple-signal evidence uses the number of signals
minus one, divided by three.

All indices are bounded between zero and one.

These anchors are analyst-defined, not empirically
calibrated thresholds.

## Missing evidence

Unavailable dimensions contribute no evidence points.

The available score weight is reported separately.

A missing-evidence upper-bound score is also recorded
to identify potentially unstable priority assignments.

This upper bound is not a statistical confidence interval.

## Priority classification

- P1: score at least 80.
- P2: score at least 60 but below 80.
- P3: score at least 40 but below 60.
- P4: score below 40.

## Safety review

Reported safety outcomes are preserved independently
of numerical priority classification.

Monthly investigation ranking places safety-review
candidates first, followed by reported fatalities,
reported injuries and the numerical score.

The candidate score table covers cluster alerts only.
Individual safety reviews outside cluster alerts remain
available in the full alert panel.

## Sensitivity analysis

Primary, safety-focused and trend-focused weights are
compared using development-period alerts only.

Rank correlation and priority-category changes describe
sensitivity to subjective weighting assumptions.

They do not measure recall prediction accuracy.

## Temporal safeguards

All scores use information from the current completed
month and preceding observations.

No recall outcome labels or future complaint counts
enter score construction.

No full-period normalization statistics are used.

Ranks are calculated within individual alert dates.

NLP features are excluded from the primary score.

## Limitations

Complaint volume and anomaly dimensions are correlated.

The weighting system has not been calibrated to actual
engineering costs or confirmed defects.

Low-history groups may receive fewer evidence points.

Reported severity is affected by reporting selection
and source revisions.

There are no exposure-adjusted vehicle failure rates.

The score supports investigation decisions and must
not replace individual safety assessment.
"""

    METHODOLOGY_FILE.write_text(
        content,
        encoding="utf-8",
    )


# ==========================================================
# MAIN
# ==========================================================

def main():

    start = time.perf_counter()

    print("=" * 75)
    print("EXPLAINABLE QUALITY INVESTIGATION PRIORITY SCORING")
    print("=" * 75)

    source = load_inputs()

    print("\nBUILDING SCORING DIMENSIONS")

    scored = create_scoring_dimensions(
        source
    )

    scored = assign_scores(
        scored
    )

    scored = create_explanations(
        scored
    )

    print("\nVALIDATING SCORES")

    validate_outputs(scored)

    print("\nRUNNING SCORING TESTS")

    run_scoring_tests()

    print("\nTESTING TEMPORAL PREFIX INVARIANCE")

    prefix_rows = audit_prefix_invariance(
        source,
        scored,
    )

    print("\nGENERATING REPORTS")

    sensitivity = create_weight_sensitivity(
        scored
    )

    monthly, component, priority, latest = (
        create_reports(scored)
    )

    scored.to_parquet(
        OUTPUT_FILE,
        index=False,
        compression="snappy",
    )

    monthly.to_csv(
        MONTHLY_FILE,
        index=False,
    )

    component.to_csv(
        COMPONENT_FILE,
        index=False,
    )

    priority.to_csv(
        PRIORITY_FILE,
        index=False,
    )

    sensitivity.to_csv(
        SENSITIVITY_FILE,
        index=False,
    )

    latest.to_csv(
        LATEST_FILE,
        index=False,
    )

    write_methodology()

    require(
        pq.ParquetFile(
            OUTPUT_FILE
        ).metadata.num_rows == len(scored),
        "Saved scoring row count mismatch",
    )

    elapsed = time.perf_counter() - start

    report = {
        "pipeline_version": PIPELINE_VERSION,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "scored_alerts": len(scored),
        "unique_alert_groups": int(
            scored["group_id"].nunique()
        ),
        "primary_weights": PRIMARY_WEIGHTS,
        "weight_scenarios": WEIGHT_SCENARIOS,
        "normalization_anchors": {
            "current_complaints": 15,
            "recent_3m_complaints": 30,
            "anomaly_score": 6,
            "growth_ratio": 4,
            "current_severe_complaints": 3,
            "recent_3m_severe_complaints": 6,
        },
        "mean_priority_score": float(
            scored["quality_priority_score"].mean()
        ),
        "median_priority_score": float(
            scored["quality_priority_score"].median()
        ),
        "minimum_priority_score": float(
            scored["quality_priority_score"].min()
        ),
        "maximum_priority_score": float(
            scored["quality_priority_score"].max()
        ),
        "priority_distribution": {
            str(key): int(value)
            for key, value in scored[
                "priority_level"
            ].value_counts().items()
        },
        "review_route_distribution": {
            str(key): int(value)
            for key, value in scored[
                "review_route"
            ].value_counts().items()
        },
        "safety_review_alerts": int(
            scored["safety_review_required"].sum()
        ),
        "complete_scoring_evidence_alerts": int(
            scored["complete_scoring_evidence"].sum()
        ),
        "incomplete_scoring_evidence_alerts": int(
            (~scored["complete_scoring_evidence"]).sum()
        ),
        "priority_sensitive_to_missing_evidence": int(
            scored[
                "priority_sensitive_to_missing_evidence"
            ].sum()
        ),
        "mean_available_score_weight_pct": float(
            scored["available_score_weight_pct"].mean()
        ),
        "prefix_invariance_rows_verified": prefix_rows,
        "weight_sensitivity_scenarios": len(
            sensitivity
        ),
        "weight_sensitivity_scope": (
            "DEVELOPMENT_ONLY"
        ),
        "latest_queue_month": str(
            latest["availability_month"].max()
        ),
        "latest_queue_alerts": len(latest),
        "score_calibrated_using_recall_outcomes": False,
        "recall_probability": False,
        "future_complaint_features_used": False,
        "recall_features_used": False,
        "nlp_features_used": False,
        "execution_seconds": round(elapsed, 3),
        "file_sha256": {
            str(
                path.relative_to(PROJECT_ROOT)
            ): sha256_file(path)
            for path in [
                INPUT_FILE,
                INPUT_REPORT,
                OUTPUT_FILE,
                MONTHLY_FILE,
                COMPONENT_FILE,
                PRIORITY_FILE,
                SENSITIVITY_FILE,
                LATEST_FILE,
                METHODOLOGY_FILE,
                Path(__file__).resolve(),
            ]
        },
        "limitations": [
            "Subjective weights and normalization anchors.",
            "Not a calibrated recall probability.",
            "Correlated scoring dimensions.",
            "Incomplete evidence for low-history groups.",
            "No vehicle exposure denominators.",
            "Reported outcomes are not verified.",
            "Individual safety reviews outside cluster alerts "
            "remain in the full alert panel.",
        ],
        "integrity_checks_passed": True,
    }

    save_json(
        REPORT_FILE,
        report,
    )

    print("\n" + "=" * 75)
    print("QUALITY RISK SCORING SUMMARY")
    print("=" * 75)

    print(
        "Scored alerts:",
        f"{len(scored):,}",
    )

    print(
        "Unique alerted groups:",
        f"{scored['group_id'].nunique():,}",
    )

    print(
        "Mean priority score:",
        f"{report['mean_priority_score']:.2f}",
    )

    print(
        "Median priority score:",
        f"{report['median_priority_score']:.2f}",
    )

    print(
        "Maximum priority score:",
        f"{report['maximum_priority_score']:.2f}",
    )

    print("\nPRIORITY DISTRIBUTION")

    print(
        scored["priority_level"]
        .value_counts()
        .reindex(
            PRIORITY_LEVELS,
            fill_value=0,
        )
        .to_string()
    )

    print("\nSAFETY REVIEW ROUTES")

    print(
        scored["review_route"]
        .value_counts()
        .to_string()
    )

    print(
        "\nComplete evidence alerts:",
        report["complete_scoring_evidence_alerts"],
    )

    print(
        "Incomplete evidence alerts:",
        report["incomplete_scoring_evidence_alerts"],
    )

    print(
        "Priority sensitive to missing evidence:",
        report[
            "priority_sensitive_to_missing_evidence"
        ],
    )

    print("\nWEIGHT SENSITIVITY")

    print(
        sensitivity.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nLATEST HISTORICAL INVESTIGATION QUEUE")

    print(
        "Observation month:",
        report["latest_queue_month"],
    )

    print(
        "Alerts:",
        report["latest_queue_alerts"],
    )

    print(
        latest[
            [
                "monthly_investigation_rank",
                "make",
                "model",
                "model_year",
                "component_family",
                "quality_priority_score",
                "priority_level",
                "review_route",
            ]
        ].head(15).to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    print("\nOUTPUT FILES")

    for path in [
        OUTPUT_FILE,
        MONTHLY_FILE,
        COMPONENT_FILE,
        PRIORITY_FILE,
        SENSITIVITY_FILE,
        LATEST_FILE,
        REPORT_FILE,
        METHODOLOGY_FILE,
    ]:

        print(
            f"{path.name}: "
            f"{path.stat().st_size / (1024 ** 2):.3f} MiB"
        )

    print(
        "\nExecution seconds:",
        report["execution_seconds"],
    )

    print("\n[PASS] Score integrity validation")
    print("[PASS] Scoring boundary tests")
    print("[PASS] Prefix-invariance audit")
    print("[PASS] Weight sensitivity analysis")
    print("[PASS] Independent safety review routing")
    print("[PASS] No recall or future complaint features")
    print("[PASS] No NLP risk features")

    print("\nQUALITY RISK SCORING COMPLETED")

    print(
        "Scores represent investigation priorities, "
        "not calibrated recall probabilities."
    )


if __name__ == "__main__":

    main()