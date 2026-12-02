"""
Automotive Quality Risk Intelligence.

Interpretable emerging quality alert detection.

Version: 1.0.0

Detects abnormal complaint activity, sustained growth,
emerging clusters and reported safety concentrations.

Thresholds are preliminary analyst-defined heuristics.

Alerts are investigation candidates, not confirmed defects
or calibrated recall probabilities.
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
    PROCESSED_DIR / "temporal_risk_features.parquet"
)

INPUT_REPORT = (
    REPORTS_DIR / "temporal_feature_report.json"
)

OUTPUT_FILE = (
    PROCESSED_DIR / "quality_alert_panel.parquet"
)

CANDIDATES_FILE = (
    PROCESSED_DIR / "quality_alert_candidates.parquet"
)

MONTHLY_FILE = (
    REPORTS_DIR / "monthly_quality_alert_summary.csv"
)

SIGNAL_FILE = (
    REPORTS_DIR / "quality_alert_signal_summary.csv"
)

COMPONENT_FILE = (
    REPORTS_DIR / "quality_alert_component_summary.csv"
)

THRESHOLD_FILE = (
    REPORTS_DIR / "quality_alert_threshold_sensitivity.csv"
)

REPORT_FILE = (
    REPORTS_DIR / "quality_alert_detection_report.json"
)

METHODOLOGY_FILE = (
    DOCS_DIR / "quality_alert_methodology.md"
)

EXPECTED_ROWS = 2196860
EXPECTED_GROUPS = 58199
EXPECTED_RELATIONSHIPS = 363771
EXPECTED_MONITORING_ROWS = 106845

ANOMALY_THRESHOLD = 3.0
ANOMALY_MIN_CURRENT = 3
ANOMALY_MIN_EXCESS = 2.0

GROWTH_THRESHOLD = 2.0
GROWTH_MIN_RECENT = 6
GROWTH_MIN_CHANGE = 3
GROWTH_MIN_CURRENT = 2

SAFETY_MIN_CURRENT_SEVERE = 2

SIGNAL_COLUMNS = [
    "volume_anomaly_signal",
    "sustained_growth_signal",
    "emerging_cluster_signal",
    "safety_concentration_signal",
]

ALERT_TYPES = [
    "VOLUME_ANOMALY",
    "SUSTAINED_GROWTH",
    "EMERGING_CLUSTER",
    "SAFETY_CONCENTRATION",
]

REQUIRED_COLUMNS = [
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
    "months_since_first_observation",
    "complaint_count",
    "known_severity_count",
    "severe_complaint_count",
    "crash_complaint_count",
    "fire_complaint_count",
    "injury_complaint_count",
    "fatal_complaint_count",
    "prior_12m_mean",
    "prior_12m_std",
    "prior_12m_complaints",
    "prior_12m_active_months",
    "recent_3m_complaints",
    "preceding_3m_complaints",
    "recent_3m_severe_complaints",
    "recent_3m_known_severity",
    "recent_3m_severe_share_pct",
    "recent_3m_complaint_change",
    "smoothed_3m_growth_ratio",
    "excess_complaints",
    "stabilized_anomaly_score",
    "monitoring_status",
    "monitoring_eligible",
    "established_history_eligible",
    "emerging_low_history_eligible",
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


def percentage(numerator, denominator):

    if denominator == 0:
        return None

    return round(
        100 * numerator / denominator,
        6,
    )


def save_json(path, content):

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            content,
            file,
            indent=4,
            allow_nan=False,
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

    output_paths = [
        OUTPUT_FILE,
        CANDIDATES_FILE,
        MONTHLY_FILE,
        SIGNAL_FILE,
        COMPONENT_FILE,
        THRESHOLD_FILE,
        REPORT_FILE,
        METHODOLOGY_FILE,
    ]

    for path in output_paths:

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
        "Temporal feature integrity not established",
    )

    require(
        report["recall_features_used"] is False,
        "Unexpected recall features",
    )

    require(
        report["future_complaint_features_used"] is False,
        "Unexpected future complaint features",
    )

    require(
        report["nlp_features_used"] is False,
        "Unexpected NLP features",
    )

    hashes = {
        key.replace("\\", "/"): value
        for key, value in report["file_sha256"].items()
    }

    relative_path = INPUT_FILE.relative_to(
        PROJECT_ROOT
    ).as_posix()

    require(
        sha256_file(INPUT_FILE) == hashes[relative_path],
        "Temporal feature fingerprint mismatch",
    )

    parquet = pq.ParquetFile(INPUT_FILE)

    require(
        parquet.metadata.num_rows == EXPECTED_ROWS,
        "Unexpected input row count",
    )

    require(
        set(REQUIRED_COLUMNS).issubset(
            parquet.schema_arrow.names
        ),
        "Required alert columns missing",
    )

    data = pd.read_parquet(
        INPUT_FILE,
        columns=REQUIRED_COLUMNS,
    )

    data = data.sort_values(
        ["group_id", "month_start"],
        kind="stable",
    ).reset_index(drop=True)

    require(
        data["group_id"].nunique()
        == EXPECTED_GROUPS,
        "Unexpected group count",
    )

    require(
        not data.duplicated(
            ["group_id", "availability_month"]
        ).any(),
        "Duplicate group-month observations",
    )

    require(
        int(data["complaint_count"].sum())
        == EXPECTED_RELATIONSHIPS,
        "Complaint relationship count mismatch",
    )

    require(
        int(data["monitoring_eligible"].sum())
        == EXPECTED_MONITORING_ROWS,
        "Monitoring eligibility count mismatch",
    )

    require(
        data["alert_available_date"].eq(
            data["month_end"]
            + pd.Timedelta(days=1)
        ).all(),
        "Invalid alert availability dates",
    )

    require(
        data["severe_complaint_count"].le(
            data["known_severity_count"]
        ).all(),
        "Invalid severe complaint counts",
    )

    print("[PASS] Temporal source fingerprint")
    print("[PASS] Input row and group counts")
    print("[PASS] Group-month uniqueness")
    print("[PASS] Monitoring eligibility")
    print("[PASS] Alert timing")
    print("[PASS] Output overwrite protection")

    return data


# ==========================================================
# SIGNAL GENERATION
# ==========================================================

def volume_anomaly_signal(
    data,
    threshold=ANOMALY_THRESHOLD,
):

    return (
        data["established_history_eligible"]
        & data["stabilized_anomaly_score"].ge(
            threshold
        )
        & data["complaint_count"].ge(
            ANOMALY_MIN_CURRENT
        )
        & data["excess_complaints"].ge(
            ANOMALY_MIN_EXCESS
        )
    ).fillna(False).astype(bool)


def sustained_growth_signal(
    data,
    threshold=GROWTH_THRESHOLD,
):

    return (
        data["established_history_eligible"]
        & data["recent_3m_complaints"].ge(
            GROWTH_MIN_RECENT
        )
        & data["smoothed_3m_growth_ratio"].ge(
            threshold
        )
        & data["recent_3m_complaint_change"].ge(
            GROWTH_MIN_CHANGE
        )
        & data["complaint_count"].ge(
            GROWTH_MIN_CURRENT
        )
    ).fillna(False).astype(bool)


def emerging_cluster_signal(data):

    return (
        data["emerging_low_history_eligible"]
        .fillna(False)
        .astype(bool)
    )


def safety_concentration_signal(
    data,
    minimum=SAFETY_MIN_CURRENT_SEVERE,
):

    return (
        data["severe_complaint_count"]
        .ge(minimum)
        .fillna(False)
        .astype(bool)
    )


def generate_signals(data):

    result = data.copy()

    result["volume_anomaly_signal"] = (
        volume_anomaly_signal(result)
    )

    result["sustained_growth_signal"] = (
        sustained_growth_signal(result)
    )

    result["emerging_cluster_signal"] = (
        emerging_cluster_signal(result)
    )

    result["safety_concentration_signal"] = (
        safety_concentration_signal(result)
    )

    # Individual reported safety outcomes are retained
    # separately from automated cluster alerts.

    result["individual_safety_review_flag"] = (
        result["severe_complaint_count"].gt(0)
    )

    result["signal_count"] = (
        result[SIGNAL_COLUMNS]
        .sum(axis=1)
        .astype("int8")
    )

    result["quality_alert_flag"] = (
        result["signal_count"].gt(0)
    )

    result["statistical_trend_alert_flag"] = (
        result[
            [
                "volume_anomaly_signal",
                "sustained_growth_signal",
                "emerging_cluster_signal",
            ]
        ]
        .any(axis=1)
    )

    result["alert_category"] = np.select(
        [
            result["signal_count"].gt(1),
            result["volume_anomaly_signal"],
            result["sustained_growth_signal"],
            result["emerging_cluster_signal"],
            result["safety_concentration_signal"],
        ],
        [
            "MULTIPLE_SIGNALS",
            "VOLUME_ANOMALY",
            "SUSTAINED_GROWTH",
            "EMERGING_CLUSTER",
            "SAFETY_CONCENTRATION",
        ],
        default="NO_ALERT",
    )

    result["alert_category"] = (
        result["alert_category"].astype("category")
    )

    print("[PASS] Volume anomaly detection")
    print("[PASS] Sustained growth detection")
    print("[PASS] Emerging cluster detection")
    print("[PASS] Safety concentration detection")
    print("[PASS] Individual safety review flags")

    return result


# ==========================================================
# ALERT CANDIDATE TABLE
# ==========================================================

def create_candidates(data):

    candidates = data[
        data["quality_alert_flag"]
    ].copy()

    candidates["alert_id"] = (
        candidates["group_id"].astype(str)
        + "_"
        + candidates["availability_month"].astype(str)
    )

    candidates["triggered_signals"] = [
        ";".join(
            name
            for name, triggered in zip(
                ALERT_TYPES,
                flags,
            )
            if triggered
        )
        for flags in candidates[SIGNAL_COLUMNS]
        .itertuples(index=False, name=None)
    ]

    candidates = candidates.sort_values(
        [
            "alert_available_date",
            "signal_count",
            "severe_complaint_count",
            "complaint_count",
            "group_id",
        ],
        ascending=[
            True,
            False,
            False,
            False,
            True,
        ],
        kind="stable",
    ).reset_index(drop=True)

    require(
        candidates["alert_id"].is_unique,
        "Duplicate alert IDs",
    )

    require(
        candidates["triggered_signals"]
        .str.len().gt(0).all(),
        "Alert missing triggering signals",
    )

    return candidates


# ==========================================================
# OUTPUT VALIDATION
# ==========================================================

def validate_outputs(data, candidates):

    require(
        len(data) == EXPECTED_ROWS,
        "Alert panel row count changed",
    )

    require(
        int(data["complaint_count"].sum())
        == EXPECTED_RELATIONSHIPS,
        "Complaint counts changed",
    )

    require(
        not data.duplicated(
            ["group_id", "availability_month"]
        ).any(),
        "Duplicate alert panel rows",
    )

    require(
        data[SIGNAL_COLUMNS].notna().all().all(),
        "Missing signal values",
    )

    require(
        data["signal_count"].between(0, 4).all(),
        "Invalid signal count",
    )

    require(
        data["signal_count"].eq(
            data[SIGNAL_COLUMNS].sum(axis=1)
        ).all(),
        "Signal count reconciliation failed",
    )

    require(
        data["quality_alert_flag"].eq(
            data["signal_count"].gt(0)
        ).all(),
        "Alert flag reconciliation failed",
    )

    require(
        len(candidates)
        == int(data["quality_alert_flag"].sum()),
        "Alert candidate count mismatch",
    )

    require(
        candidates["complaint_count"].gt(0).all(),
        "Alert generated for zero-complaint month",
    )

    require(
        data.loc[
            data["volume_anomaly_signal"],
            "established_history_eligible",
        ].all(),
        "Volume anomaly lacks established history",
    )

    require(
        data.loc[
            data["sustained_growth_signal"],
            "established_history_eligible",
        ].all(),
        "Growth alert lacks established history",
    )

    require(
        data.loc[
            data["volume_anomaly_signal"],
            "stabilized_anomaly_score",
        ].ge(ANOMALY_THRESHOLD).all(),
        "Anomaly threshold violation",
    )

    require(
        data.loc[
            data["sustained_growth_signal"],
            "smoothed_3m_growth_ratio",
        ].ge(GROWTH_THRESHOLD).all(),
        "Growth threshold violation",
    )

    require(
        data.loc[
            data["safety_concentration_signal"],
            "severe_complaint_count",
        ].ge(SAFETY_MIN_CURRENT_SEVERE).all(),
        "Safety threshold violation",
    )

    require(
        data.loc[
            data["safety_concentration_signal"],
            "individual_safety_review_flag",
        ].all(),
        "Safety concentration lacks review flag",
    )

    require(
        data["individual_safety_review_flag"].eq(
            data["severe_complaint_count"].gt(0)
        ).all(),
        "Individual safety review mismatch",
    )

    require(
        data["alert_category"].eq(
            "NO_ALERT"
        ).eq(
            ~data["quality_alert_flag"]
        ).all(),
        "Alert category mismatch",
    )

    require(
        data["alert_category"].eq(
            "MULTIPLE_SIGNALS"
        ).eq(
            data["signal_count"].gt(1)
        ).all(),
        "Multiple signal classification mismatch",
    )

    require(
        candidates["alert_available_date"]
        .gt(candidates["month_end"]).all(),
        "Alert occurs before completed month",
    )

    print("[PASS] Alert panel integrity")
    print("[PASS] Signal count reconciliation")
    print("[PASS] Historical eligibility checks")
    print("[PASS] Alert threshold checks")
    print("[PASS] Safety review reconciliation")
    print("[PASS] Alert candidate uniqueness")


# ==========================================================
# SYNTHETIC BOUNDARY TESTS
# ==========================================================

def run_boundary_tests():

    sample = pd.DataFrame({
        "established_history_eligible": [
            True, True, True, False, False,
            True, False, False,
        ],
        "emerging_low_history_eligible": [
            False, False, False, True, False,
            False, False, False,
        ],
        "stabilized_anomaly_score": [
            3.0, 2.99, 10.0, np.nan,
            np.nan, 0.5, np.nan, np.nan,
        ],
        "complaint_count": [
            3, 3, 2, 3, 2, 2, 1, 0,
        ],
        "excess_complaints": [
            2.0, 2.0, 2.0, np.nan,
            np.nan, 1.0, np.nan, np.nan,
        ],
        "recent_3m_complaints": [
            6, 6, 6, 5, 2, 6, np.nan, np.nan,
        ],
        "smoothed_3m_growth_ratio": [
            2.0, 1.99, 1.5, np.nan,
            np.nan, 2.0, np.nan, np.nan,
        ],
        "recent_3m_complaint_change": [
            3, 3, 2, np.nan,
            np.nan, 3, np.nan, np.nan,
        ],
        "severe_complaint_count": [
            0, 0, 0, 0, 2, 0, 1, 0,
        ],
    })

    result = generate_signals(sample)

    expected_counts = [
        2, 0, 0, 1, 1, 1, 0, 0,
    ]

    require(
        result["signal_count"].tolist()
        == expected_counts,
        "Synthetic signal boundary test failed",
    )

    require(
        bool(
            result.loc[
                6,
                "individual_safety_review_flag",
            ]
        ),
        "Single severe complaint review test failed",
    )

    require(
        not bool(
            result.loc[
                6,
                "quality_alert_flag",
            ]
        ),
        "Single severe complaint incorrectly "
        "classified as cluster alert",
    )

    require(
        not bool(
            result.loc[
                7,
                "quality_alert_flag",
            ]
        ),
        "Zero complaint month generated an alert",
    )

    print("[PASS] Eight synthetic boundary scenarios")

    return 8


# ==========================================================
# MONTHLY SUMMARY
# ==========================================================

def create_monthly_summary(data):

    summary = (
        data.groupby(
            [
                "availability_month",
                "temporal_split",
            ],
            observed=True,
            as_index=False,
        )
        .agg(
            group_months=("group_id", "size"),
            monitoring_eligible_groups=(
                "monitoring_eligible",
                "sum",
            ),
            complaint_relationships=(
                "complaint_count",
                "sum",
            ),
            volume_anomaly_alerts=(
                "volume_anomaly_signal",
                "sum",
            ),
            sustained_growth_alerts=(
                "sustained_growth_signal",
                "sum",
            ),
            emerging_cluster_alerts=(
                "emerging_cluster_signal",
                "sum",
            ),
            safety_concentration_alerts=(
                "safety_concentration_signal",
                "sum",
            ),
            statistical_trend_alerts=(
                "statistical_trend_alert_flag",
                "sum",
            ),
            total_quality_alerts=(
                "quality_alert_flag",
                "sum",
            ),
            individual_safety_review_groups=(
                "individual_safety_review_flag",
                "sum",
            ),
        )
    )

    summary["alert_share_of_group_months_pct"] = (
        100
        * summary["total_quality_alerts"]
        / summary["group_months"]
    )

    require(
        len(summary) == 60,
        "Incomplete monthly alert summary",
    )

    require(
        int(summary["total_quality_alerts"].sum())
        == int(data["quality_alert_flag"].sum()),
        "Monthly alert counts do not reconcile",
    )

    return summary.sort_values(
        "availability_month"
    )


# ==========================================================
# SIGNAL SUMMARY
# ==========================================================

def create_signal_summary(data):

    rows = []

    for split in [
        "DEVELOPMENT",
        "VALIDATION",
        "HOLDOUT",
    ]:

        subset = data[
            data["temporal_split"].eq(split)
        ]

        for column, name in zip(
            SIGNAL_COLUMNS,
            ALERT_TYPES,
        ):

            selected = subset[
                subset[column]
            ]

            rows.append({
                "temporal_split": split,
                "alert_signal": name,
                "alert_group_months": len(selected),
                "unique_groups": int(
                    selected["group_id"].nunique()
                ),
                "complaint_relationships": int(
                    selected["complaint_count"].sum()
                ),
                "severe_relationships": int(
                    selected[
                        "severe_complaint_count"
                    ].sum()
                ),
            })

    return pd.DataFrame(rows)


# ==========================================================
# COMPONENT SUMMARY
# ==========================================================

def create_component_summary(candidates):

    summary = (
        candidates.groupby(
            "component_family",
            observed=True,
            as_index=False,
        )
        .agg(
            total_alerts=("alert_id", "size"),
            unique_groups=("group_id", "nunique"),
            volume_anomaly_alerts=(
                "volume_anomaly_signal",
                "sum",
            ),
            sustained_growth_alerts=(
                "sustained_growth_signal",
                "sum",
            ),
            emerging_cluster_alerts=(
                "emerging_cluster_signal",
                "sum",
            ),
            safety_concentration_alerts=(
                "safety_concentration_signal",
                "sum",
            ),
            alert_complaint_relationships=(
                "complaint_count",
                "sum",
            ),
            alert_severe_relationships=(
                "severe_complaint_count",
                "sum",
            ),
        )
    )

    require(
        int(summary["total_alerts"].sum())
        == len(candidates),
        "Component alert counts do not reconcile",
    )

    return summary.sort_values(
        "total_alerts",
        ascending=False,
    )


# ==========================================================
# DEVELOPMENT THRESHOLD SENSITIVITY
# ==========================================================

def create_threshold_sensitivity(data):

    # Sensitivity analysis uses development data only.
    # No recall labels or future outcomes are used.

    development = data[
        data["temporal_split"].eq("DEVELOPMENT")
    ]

    emerging = emerging_cluster_signal(
        development
    )

    safety = safety_concentration_signal(
        development
    )

    rows = []

    for anomaly_threshold in [
        2.0, 3.0, 4.0
    ]:

        anomaly = volume_anomaly_signal(
            development,
            threshold=anomaly_threshold,
        )

        for growth_threshold in [
            1.5, 2.0, 3.0
        ]:

            growth = sustained_growth_signal(
                development,
                threshold=growth_threshold,
            )

            combined = (
                anomaly
                | growth
                | emerging
                | safety
            )

            rows.append({
                "temporal_split": "DEVELOPMENT",
                "anomaly_threshold": anomaly_threshold,
                "growth_threshold": growth_threshold,
                "volume_anomaly_alerts": int(
                    anomaly.sum()
                ),
                "sustained_growth_alerts": int(
                    growth.sum()
                ),
                "emerging_cluster_alerts": int(
                    emerging.sum()
                ),
                "safety_concentration_alerts": int(
                    safety.sum()
                ),
                "total_unique_alert_group_months": int(
                    combined.sum()
                ),
                "is_primary_configuration": (
                    anomaly_threshold
                    == ANOMALY_THRESHOLD
                    and growth_threshold
                    == GROWTH_THRESHOLD
                ),
            })

    result = pd.DataFrame(rows)

    require(
        len(result) == 9,
        "Incomplete threshold sensitivity analysis",
    )

    primary = result[
        result["is_primary_configuration"]
    ]

    require(
        len(primary) == 1,
        "Primary configuration not unique",
    )

    require(
        int(
            primary[
                "total_unique_alert_group_months"
            ].iloc[0]
        )
        == int(
            development["quality_alert_flag"].sum()
        ),
        "Primary sensitivity configuration mismatch",
    )

    return result


# ==========================================================
# METHODOLOGY DOCUMENTATION
# ==========================================================

def write_methodology():

    content = """# Emerging Quality Alert Detection

## Purpose

Generate interpretable vehicle-component investigation
candidates from monthly complaint reporting activity.

## Volume anomaly

Requires established historical support and:

- Stabilized anomaly score of at least 3.
- At least 3 complaints in the current month.
- At least 2 complaints above the historical mean.

## Sustained growth

Requires established historical support and:

- At least 6 complaints in the recent 3-month window.
- Smoothed growth ratio of at least 2.
- An increase of at least 3 complaints compared with
  the preceding 3-month window.
- At least 2 current-month complaints.

## Emerging cluster

Uses the previously established emerging low-history
eligibility criteria.

## Safety concentration

At least 2 complaints with reported severe outcomes
in the current vehicle-component month.

This signal does not require established history.

## Individual safety review

Any current-month severe complaint creates a separate
review flag. A single severe complaint does not
automatically become a cluster alert.

## Combined alert

At least one of the four configured alert signals
must be triggered.

Signals may overlap, so individual signal totals
must not be interpreted as unique alert counts.

Repeated monthly alerts can occur for the same group.
Subsequent evaluation will distinguish alert-months
from distinct alert episodes.

## Timing

Alerts become available on the first day following
the completed observation month.

No recall outcomes or NLP features are used.

## Sensitivity analysis

Nine combinations of anomaly and growth thresholds
are assessed using development-period alert volumes.

The primary thresholds remain fixed. Alert counts
alone cannot establish predictive performance.

## Limitations

Thresholds are analyst-defined and not calibrated
recall probabilities.

Complaint counts lack exposure denominators.

Safety outcomes are consumer-reported.

Missing alerts do not establish vehicle safety.

A complaint can contribute to multiple component
groups.

Historical source revisions may affect the apparent
availability of information.
"""

    METHODOLOGY_FILE.write_text(
        content,
        encoding="utf-8",
    )


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():

    start = time.perf_counter()

    print("=" * 75)
    print("AUTOMOTIVE QUALITY ALERT DETECTION")
    print("=" * 75)

    data = load_inputs()

    print("\nGENERATING ALERT SIGNALS")

    alerts = generate_signals(data)

    candidates = create_candidates(alerts)

    print("\nVALIDATING ALERT OUTPUTS")

    validate_outputs(
        alerts,
        candidates,
    )

    print("\nRUNNING SYNTHETIC TESTS")

    boundary_tests = run_boundary_tests()

    print("\nGENERATING AGGREGATE REPORTS")

    monthly = create_monthly_summary(
        alerts
    )

    signals = create_signal_summary(
        alerts
    )

    components = create_component_summary(
        candidates
    )

    sensitivity = create_threshold_sensitivity(
        alerts
    )

    # Store compact alert panel for downstream joining.
    # The candidate table retains explanatory features.

    panel_columns = [
        "group_id",
        "availability_month",
        "alert_available_date",
        "temporal_split",
        *SIGNAL_COLUMNS,
        "individual_safety_review_flag",
        "statistical_trend_alert_flag",
        "signal_count",
        "quality_alert_flag",
        "alert_category",
    ]

    alert_panel = alerts[panel_columns].copy()

    alert_panel.to_parquet(
        OUTPUT_FILE,
        index=False,
        compression="snappy",
    )

    candidates.to_parquet(
        CANDIDATES_FILE,
        index=False,
        compression="snappy",
    )

    monthly.to_csv(
        MONTHLY_FILE,
        index=False,
    )

    signals.to_csv(
        SIGNAL_FILE,
        index=False,
    )

    components.to_csv(
        COMPONENT_FILE,
        index=False,
    )

    sensitivity.to_csv(
        THRESHOLD_FILE,
        index=False,
    )

    write_methodology()

    require(
        pq.ParquetFile(
            OUTPUT_FILE
        ).metadata.num_rows == len(alerts),
        "Saved alert panel row mismatch",
    )

    require(
        pq.ParquetFile(
            CANDIDATES_FILE
        ).metadata.num_rows == len(candidates),
        "Saved candidate row mismatch",
    )

    total_alerts = len(candidates)

    safety_only = (
        alerts["safety_concentration_signal"]
        & ~alerts["statistical_trend_alert_flag"]
    )

    review_without_alert = (
        alerts["individual_safety_review_flag"]
        & ~alerts["quality_alert_flag"]
    )

    elapsed = time.perf_counter() - start

    report = {
        "pipeline_version": PIPELINE_VERSION,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "input_rows": len(data),
        "alert_panel_rows": len(alert_panel),
        "input_unique_groups": EXPECTED_GROUPS,
        "total_quality_alerts": total_alerts,
        "unique_alert_groups": int(
            candidates["group_id"].nunique()
        ),
        "alert_share_of_group_months_pct": (
            percentage(total_alerts, len(alerts))
        ),
        "signal_counts": {
            column: int(alerts[column].sum())
            for column in SIGNAL_COLUMNS
        },
        "multiple_signal_alerts": int(
            alerts["signal_count"].gt(1).sum()
        ),
        "statistical_trend_alerts": int(
            alerts[
                "statistical_trend_alert_flag"
            ].sum()
        ),
        "safety_only_alerts": int(
            safety_only.sum()
        ),
        "individual_safety_review_group_months": int(
            alerts[
                "individual_safety_review_flag"
            ].sum()
        ),
        "safety_review_without_cluster_alert": int(
            review_without_alert.sum()
        ),
        "alerts_outside_monitoring_eligibility": int(
            (
                alerts["quality_alert_flag"]
                & ~alerts["monitoring_eligible"]
            ).sum()
        ),
        "alert_complaint_relationships": int(
            candidates["complaint_count"].sum()
        ),
        "alert_severe_relationships": int(
            candidates["severe_complaint_count"].sum()
        ),
        "alert_category_counts": {
            str(key): int(value)
            for key, value in alerts[
                "alert_category"
            ].value_counts().items()
        },
        "alerts_by_temporal_split": {
            str(key): int(value)
            for key, value in candidates[
                "temporal_split"
            ].value_counts().items()
        },
        "thresholds": {
            "anomaly_threshold": ANOMALY_THRESHOLD,
            "anomaly_min_current": ANOMALY_MIN_CURRENT,
            "anomaly_min_excess": ANOMALY_MIN_EXCESS,
            "growth_threshold": GROWTH_THRESHOLD,
            "growth_min_recent": GROWTH_MIN_RECENT,
            "growth_min_change": GROWTH_MIN_CHANGE,
            "growth_min_current": GROWTH_MIN_CURRENT,
            "safety_min_current_severe": (
                SAFETY_MIN_CURRENT_SEVERE
            ),
        },
        "synthetic_boundary_scenarios_passed": (
            boundary_tests
        ),
        "threshold_sensitivity_configurations": (
            len(sensitivity)
        ),
        "threshold_sensitivity_scope": "DEVELOPMENT_ONLY",
        "thresholds_calibrated_using_recalls": False,
        "future_complaint_features_used": False,
        "recall_features_used": False,
        "nlp_features_used": False,
        "independent_prediction_validation": False,
        "execution_seconds": round(elapsed, 3),
        "file_sha256": {
            str(
                path.relative_to(PROJECT_ROOT)
            ): sha256_file(path)
            for path in [
                INPUT_FILE,
                INPUT_REPORT,
                OUTPUT_FILE,
                CANDIDATES_FILE,
                MONTHLY_FILE,
                SIGNAL_FILE,
                COMPONENT_FILE,
                THRESHOLD_FILE,
                METHODOLOGY_FILE,
                Path(__file__).resolve(),
            ]
        },
        "limitations": [
            "Analyst-defined alert thresholds.",
            "No calibrated recall probabilities.",
            "Complaint exposure denominators unavailable.",
            "Alert-months are not distinct defect episodes.",
            "Reported safety outcomes are not verified.",
            "No independent recall validation yet.",
        ],
        "integrity_checks_passed": True,
    }

    save_json(
        REPORT_FILE,
        report,
    )

    print("\n" + "=" * 75)
    print("QUALITY ALERT DETECTION SUMMARY")
    print("=" * 75)

    print(
        "Input observations:",
        f"{len(data):,}",
    )

    print(
        "Total quality alerts:",
        f"{total_alerts:,}",
    )

    print(
        "Unique alert groups:",
        f"{report['unique_alert_groups']:,}",
    )

    print(
        "Multiple signal alerts:",
        f"{report['multiple_signal_alerts']:,}",
    )

    print(
        "Individual safety review group-months:",
        f"{report['individual_safety_review_group_months']:,}",
    )

    print(
        "Safety reviews without cluster alerts:",
        f"{report['safety_review_without_cluster_alert']:,}",
    )

    print("\nINDIVIDUAL SIGNAL COUNTS")

    for column, count in report[
        "signal_counts"
    ].items():

        print(
            f"{column}: {count:,}"
        )

    print("\nALERTS BY TEMPORAL SPLIT")

    print(
        candidates["temporal_split"]
        .value_counts()
        .to_string()
    )

    print("\nALERT CATEGORY DISTRIBUTION")

    print(
        alerts["alert_category"]
        .value_counts()
        .to_string()
    )

    print("\nTOP 10 COMPONENT FAMILIES")

    print(
        components.head(10).to_string(
            index=False
        )
    )

    print("\nDEVELOPMENT THRESHOLD SENSITIVITY")

    print(
        sensitivity.to_string(index=False)
    )

    print("\nOUTPUT FILES")

    for path in [
        OUTPUT_FILE,
        CANDIDATES_FILE,
        MONTHLY_FILE,
        SIGNAL_FILE,
        COMPONENT_FILE,
        THRESHOLD_FILE,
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

    print("\n[PASS] All alert integrity checks completed")
    print("[PASS] Synthetic boundary tests")
    print("[PASS] Development threshold sensitivity")
    print("[PASS] No recall or future complaint features")
    print("[PASS] No NLP risk features")

    print("\nQUALITY ALERT DETECTION COMPLETED")

    print(
        "Alerts are investigation candidates, "
        "not confirmed defects."
    )


if __name__ == "__main__":

    main()