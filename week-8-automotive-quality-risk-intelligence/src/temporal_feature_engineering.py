"""
Automotive Quality Risk Intelligence.

Sparsity-aware temporal feature engineering.

Version: 1.0.0

Constructs historical rolling baselines using strictly
prior observations.

No recall outcomes, full-period group statistics,
future complaint counts or NLP features are used.

Temporal features describe complaint reporting
activity, not vehicle failure probabilities.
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
    PROCESSED_DIR / "monthly_vehicle_component_panel.parquet"
)

INPUT_REPORT = (
    REPORTS_DIR / "monthly_aggregation_report.json"
)

OUTPUT_FILE = (
    PROCESSED_DIR / "temporal_risk_features.parquet"
)

SUMMARY_FILE = (
    REPORTS_DIR / "temporal_feature_summary.csv"
)

MONITORING_FILE = (
    REPORTS_DIR / "temporal_monitoring_summary.csv"
)

REPORT_FILE = (
    REPORTS_DIR / "temporal_feature_report.json"
)

METHODOLOGY_FILE = (
    DOCS_DIR / "temporal_feature_methodology.md"
)

EXPECTED_ROWS = 2196860

EXPECTED_GROUPS = 58199

EXPECTED_COMPLAINT_RELATIONSHIPS = 363771

MIN_HISTORY_MONTHS = 12

MIN_HISTORICAL_COMPLAINTS = 6

MIN_ACTIVE_HISTORY_MONTHS = 3

EMERGING_RECENT_COMPLAINTS = 5

EMERGING_CURRENT_COMPLAINTS = 3

GROWTH_SMOOTHING = 1.0

MIN_ANOMALY_SCALE = 1.0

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
    "is_zero_complaint_month",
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


def safe_percentage(numerator, denominator):

    if denominator == 0:
        return None

    return round(
        100 * numerator / denominator,
        6,
    )


def rolling_feature(
    values,
    groups,
    window,
    operation,
    minimum_periods=None,
):

    if minimum_periods is None:

        minimum_periods = window

    rolling = values.groupby(
        groups,
        sort=False,
    ).rolling(
        window=window,
        min_periods=minimum_periods,
    )

    if operation == "mean":

        result = rolling.mean()

    elif operation == "sum":

        result = rolling.sum()

    elif operation == "std":

        result = rolling.std(ddof=0)

    else:

        raise ValueError(
            f"Unsupported rolling operation: {operation}"
        )

    return (
        result.reset_index(
            level=0,
            drop=True,
        )
        .reindex(values.index)
    )


# ==========================================================
# INPUT VERIFICATION
# ==========================================================

def load_panel():

    require(
        INPUT_FILE.is_file(),
        f"Missing input: {INPUT_FILE}",
    )

    require(
        INPUT_REPORT.is_file(),
        f"Missing input report: {INPUT_REPORT}",
    )

    for path in [
        OUTPUT_FILE,
        SUMMARY_FILE,
        MONITORING_FILE,
        REPORT_FILE,
        METHODOLOGY_FILE,
    ]:

        require(
            not path.exists(),
            f"Output already exists: {path}",
        )

    with INPUT_REPORT.open(
        encoding="utf-8",
    ) as file:

        report = json.load(file)

    require(
        report["integrity_checks_passed"] is True,
        "Monthly panel integrity not established",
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
        "Monthly panel fingerprint mismatch",
    )

    parquet = pq.ParquetFile(INPUT_FILE)

    require(
        parquet.metadata.num_rows == EXPECTED_ROWS,
        "Unexpected panel row count",
    )

    require(
        set(REQUIRED_COLUMNS).issubset(
            parquet.schema_arrow.names
        ),
        "Required temporal columns missing",
    )

    panel = pd.read_parquet(
        INPUT_FILE,
        columns=REQUIRED_COLUMNS,
    )

    panel = panel.sort_values(
        ["group_id", "month_start"],
        kind="stable",
    ).reset_index(drop=True)

    require(
        panel["group_id"].nunique()
        == EXPECTED_GROUPS,
        "Unexpected group count",
    )

    require(
        not panel.duplicated(
            ["group_id", "availability_month"]
        ).any(),
        "Duplicate group-month records",
    )

    require(
        int(panel["complaint_count"].sum())
        == EXPECTED_COMPLAINT_RELATIONSHIPS,
        "Complaint relationship count changed",
    )

    require(
        panel["complaint_count"].notna().all(),
        "Missing complaint counts",
    )

    require(
        panel["complaint_count"].ge(0).all(),
        "Negative complaint counts",
    )

    require(
        panel["alert_available_date"].eq(
            panel["month_end"]
            + pd.Timedelta(days=1)
        ).all(),
        "Invalid alert availability dates",
    )

    sequence = panel.groupby(
        "group_id",
        sort=False,
    ).cumcount()

    require(
        sequence.eq(
            panel["months_since_first_observation"]
        ).all(),
        "Invalid group observation sequence",
    )

    month_ordinals = (
        panel["month_start"].dt.year * 12
        + panel["month_start"].dt.month
    )

    month_diff = month_ordinals.groupby(
        panel["group_id"],
        sort=False,
    ).diff().dropna()

    require(
        month_diff.eq(1).all(),
        "Noncontinuous calendar histories",
    )

    print("[PASS] Input fingerprint verified")
    print("[PASS] Input row counts verified")
    print("[PASS] Group-month uniqueness")
    print("[PASS] Continuous monthly histories")
    print("[PASS] Alert timing verified")
    print("[PASS] Output overwrite protection")

    return panel


# ==========================================================
# TEMPORAL FEATURE CONSTRUCTION
# ==========================================================

def create_temporal_features(panel):

    data = panel.copy()

    groups = data["group_id"]

    counts = data["complaint_count"]

    grouped_counts = counts.groupby(
        groups,
        sort=False,
    )

    # All historical windows start from shifted counts.
    # The current month is therefore excluded.

    prior = grouped_counts.shift(1)

    data["previous_month_complaints"] = (
        prior.astype("Int32")
    )

    for window in [3, 6, 12]:

        data[f"prior_{window}m_mean"] = (
            rolling_feature(
                prior,
                groups,
                window,
                "mean",
            ).astype("float32")
        )

        print(
            f"[PASS] Prior {window}-month mean"
        )

    data["prior_12m_std"] = rolling_feature(
        prior,
        groups,
        12,
        "std",
    ).astype("float32")

    data["prior_12m_complaints"] = rolling_feature(
        prior,
        groups,
        12,
        "sum",
    ).astype("Int32")

    prior_active = prior.gt(0).astype(float)

    prior_active = prior_active.where(
        prior.notna()
    )

    data["prior_12m_active_months"] = (
        rolling_feature(
            prior_active,
            groups,
            12,
            "sum",
        ).astype("Int8")
    )

    data["cumulative_prior_complaints"] = (
        grouped_counts.cumsum()
        .sub(counts)
        .astype("int32")
    )

    print("[PASS] Historical variability features")
    print("[PASS] Historical support features")

    # Recent window includes current month.
    # This is legitimate because alerts become available
    # only after the current month is completed.

    data["recent_3m_complaints"] = rolling_feature(
        counts,
        groups,
        3,
        "sum",
    ).astype("Int32")

    preceding_counts = grouped_counts.shift(3)

    data["preceding_3m_complaints"] = (
        rolling_feature(
            preceding_counts,
            groups,
            3,
            "sum",
        ).astype("Int32")
    )

    data["recent_3m_severe_complaints"] = (
        rolling_feature(
            data["severe_complaint_count"],
            groups,
            3,
            "sum",
        ).astype("Int32")
    )

    data["recent_3m_known_severity"] = (
        rolling_feature(
            data["known_severity_count"],
            groups,
            3,
            "sum",
        ).astype("Int32")
    )

    denominator = (
        data["recent_3m_known_severity"]
        .astype(float)
        .replace(0, np.nan)
    )

    data["recent_3m_severe_share_pct"] = (
        data["recent_3m_severe_complaints"]
        .astype(float)
        .div(denominator)
        .mul(100)
        .astype("float32")
    )

    data["recent_3m_crash_complaints"] = (
        rolling_feature(
            data["crash_complaint_count"],
            groups,
            3,
            "sum",
        ).astype("Int32")
    )

    data["recent_3m_fire_complaints"] = (
        rolling_feature(
            data["fire_complaint_count"],
            groups,
            3,
            "sum",
        ).astype("Int32")
    )

    print("[PASS] Recent complaint and severity features")

    # Smoothed growth ratio avoids infinite values
    # when the preceding window has no complaints.

    recent = (
        data["recent_3m_complaints"].astype(float)
    )

    preceding = (
        data["preceding_3m_complaints"].astype(float)
    )

    data["smoothed_3m_growth_ratio"] = (
        (recent + GROWTH_SMOOTHING)
        .div(
            preceding + GROWTH_SMOOTHING
        )
        .astype("float32")
    )

    data["recent_3m_complaint_change"] = (
        data["recent_3m_complaints"]
        .sub(
            data["preceding_3m_complaints"]
        )
        .astype("Int32")
    )

    data["excess_complaints"] = (
        counts
        .sub(data["prior_12m_mean"])
        .astype("float32")
    )

    # Variance stabilization:
    # protects against tiny or zero historical deviation.
    # This is a descriptive anomaly score, not a p-value.

    historical_mean = (
        data["prior_12m_mean"]
        .astype(float)
        .to_numpy()
    )

    historical_std = (
        data["prior_12m_std"]
        .astype(float)
        .to_numpy()
    )

    anomaly_scale = np.maximum.reduce([
        historical_std,
        np.sqrt(historical_mean),
        np.full(
            len(data),
            MIN_ANOMALY_SCALE,
        ),
    ])

    data["anomaly_scale"] = (
        anomaly_scale.astype("float32")
    )

    data["stabilized_anomaly_score"] = (
        (
            counts.to_numpy(dtype=float)
            - historical_mean
        )
        / anomaly_scale
    ).astype("float32")

    print("[PASS] Smoothed growth features")
    print("[PASS] Stabilized anomaly features")

    return data


# ==========================================================
# SPARSITY-AWARE MONITORING CLASSIFICATION
# ==========================================================

def classify_monitoring(data):

    sufficient_history = (
        data["months_since_first_observation"]
        .ge(MIN_HISTORY_MONTHS)
    )

    established = (
        sufficient_history
        & data["prior_12m_complaints"]
        .ge(MIN_HISTORICAL_COMPLAINTS)
        .fillna(False)
        & data["prior_12m_active_months"]
        .ge(MIN_ACTIVE_HISTORY_MONTHS)
        .fillna(False)
    )

    emerging = (
        ~established
        & data["recent_3m_complaints"]
        .ge(EMERGING_RECENT_COMPLAINTS)
        .fillna(False)
        & data["complaint_count"]
        .ge(EMERGING_CURRENT_COMPLAINTS)
    )

    data["monitoring_status"] = (
        "INSUFFICIENT_HISTORY"
    )

    data.loc[
        sufficient_history,
        "monitoring_status",
    ] = "SPARSE_HISTORY"

    data.loc[
        established,
        "monitoring_status",
    ] = "ESTABLISHED_HISTORY"

    data.loc[
        emerging,
        "monitoring_status",
    ] = "EMERGING_LOW_HISTORY"

    data["has_12m_baseline"] = (
        sufficient_history
    )

    data["established_history_eligible"] = (
        established.astype(bool)
    )

    data["emerging_low_history_eligible"] = (
        emerging.astype(bool)
    )

    data["monitoring_eligible"] = (
        established | emerging
    ).astype(bool)

    print("[PASS] Sparsity-aware monitoring classification")

    return data


# ==========================================================
# TEMPORAL INTEGRITY VALIDATION
# ==========================================================

def validate_temporal_features(data):

    require(
        len(data) == EXPECTED_ROWS,
        "Temporal row count changed",
    )

    require(
        data["group_id"].nunique()
        == EXPECTED_GROUPS,
        "Temporal group count changed",
    )

    require(
        int(data["complaint_count"].sum())
        == EXPECTED_COMPLAINT_RELATIONSHIPS,
        "Complaint total changed",
    )

    require(
        not data.duplicated(
            ["group_id", "availability_month"]
        ).any(),
        "Duplicate temporal observations",
    )

    history = data[
        "months_since_first_observation"
    ]

    for window in [3, 6, 12]:

        column = f"prior_{window}m_mean"

        require(
            data.loc[
                history.lt(window),
                column,
            ].isna().all(),
            f"Premature historical baseline: {column}",
        )

        require(
            data.loc[
                history.ge(window),
                column,
            ].notna().all(),
            f"Missing mature historical baseline: {column}",
        )

    require(
        data.loc[
            history.lt(12),
            "prior_12m_complaints",
        ].isna().all(),
        "Premature 12-month historical support",
    )

    require(
        data.loc[
            history.lt(12),
            "stabilized_anomaly_score",
        ].isna().all(),
        "Anomaly score without sufficient history",
    )

    require(
        data.loc[
            history.eq(0),
            "cumulative_prior_complaints",
        ].eq(0).all(),
        "Cumulative history starts above zero",
    )

    require(
        data.loc[
            history.lt(2),
            "recent_3m_complaints",
        ].isna().all(),
        "Incomplete recent window",
    )

    require(
        data.loc[
            history.lt(5),
            "preceding_3m_complaints",
        ].isna().all(),
        "Incomplete preceding window",
    )

    require(
        data["prior_12m_active_months"]
        .dropna()
        .between(0, 12)
        .all(),
        "Invalid historical active-month count",
    )

    require(
        data["prior_12m_std"]
        .dropna()
        .ge(0)
        .all(),
        "Negative historical deviation",
    )

    require(
        data["anomaly_scale"]
        .dropna()
        .ge(MIN_ANOMALY_SCALE)
        .all(),
        "Invalid anomaly denominator",
    )

    require(
        data["smoothed_3m_growth_ratio"]
        .dropna()
        .gt(0)
        .all(),
        "Invalid growth ratio",
    )

    require(
        data["recent_3m_severe_share_pct"]
        .dropna()
        .between(0, 100)
        .all(),
        "Invalid recent severity percentage",
    )

    require(
        data["recent_3m_severe_complaints"]
        .le(
            data["recent_3m_known_severity"]
        )
        .dropna()
        .all(),
        "Recent severe count exceeds known severity",
    )

    require(
        not (
            data["established_history_eligible"]
            & data["emerging_low_history_eligible"]
        ).any(),
        "Overlapping monitoring eligibility",
    )

    established = data[
        data["established_history_eligible"]
    ]

    require(
        established["prior_12m_complaints"]
        .ge(MIN_HISTORICAL_COMPLAINTS)
        .all(),
        "Established group lacks historical support",
    )

    require(
        established["prior_12m_active_months"]
        .ge(MIN_ACTIVE_HISTORY_MONTHS)
        .all(),
        "Established group lacks active months",
    )

    emerging = data[
        data["emerging_low_history_eligible"]
    ]

    require(
        emerging["recent_3m_complaints"]
        .ge(EMERGING_RECENT_COMPLAINTS)
        .all(),
        "Emerging group lacks recent support",
    )

    require(
        emerging["complaint_count"]
        .ge(EMERGING_CURRENT_COMPLAINTS)
        .all(),
        "Emerging group lacks current support",
    )

    numeric_columns = [
        "prior_3m_mean",
        "prior_6m_mean",
        "prior_12m_mean",
        "prior_12m_std",
        "smoothed_3m_growth_ratio",
        "stabilized_anomaly_score",
        "recent_3m_severe_share_pct",
    ]

    for column in numeric_columns:

        require(
            not np.isinf(
                data[column].dropna().to_numpy(
                    dtype=float
                )
            ).any(),
            f"Infinite values: {column}",
        )

    print("[PASS] Historical baseline boundaries")
    print("[PASS] Missing-history handling")
    print("[PASS] Severity denominator validity")
    print("[PASS] Monitoring classification consistency")
    print("[PASS] No infinite temporal features")


# ==========================================================
# INDEPENDENT MANUAL-WINDOW AUDIT
# ==========================================================

def audit_sampled_windows(data):

    mature = data[
        data["has_12m_baseline"]
    ]

    sample = mature.sample(
        n=min(300, len(mature)),
        random_state=42,
    )

    audited = 0

    for index, row in sample.iterrows():

        historical = data.iloc[
            index - 12:index
        ]

        require(
            len(historical) == 12,
            "Historical audit window incomplete",
        )

        require(
            historical["group_id"]
            .eq(row["group_id"])
            .all(),
            "Cross-group rolling contamination",
        )

        require(
            historical["month_start"]
            .lt(row["month_start"])
            .all(),
            "Current or future month in baseline",
        )

        counts = historical[
            "complaint_count"
        ].to_numpy(dtype=float)

        require(
            np.isclose(
                counts.mean(),
                row["prior_12m_mean"],
                atol=1e-5,
            ),
            "Historical mean audit failed",
        )

        require(
            np.isclose(
                counts.std(ddof=0),
                row["prior_12m_std"],
                atol=1e-5,
            ),
            "Historical deviation audit failed",
        )

        require(
            int(counts.sum())
            == int(row["prior_12m_complaints"]),
            "Historical sum audit failed",
        )

        require(
            int((counts > 0).sum())
            == int(row["prior_12m_active_months"]),
            "Historical activity audit failed",
        )

        recent = data.iloc[
            index - 2:index + 1
        ]

        preceding = data.iloc[
            index - 5:index - 2
        ]

        require(
            int(recent["complaint_count"].sum())
            == int(row["recent_3m_complaints"]),
            "Recent-window audit failed",
        )

        require(
            int(preceding["complaint_count"].sum())
            == int(row["preceding_3m_complaints"]),
            "Preceding-window audit failed",
        )

        audited += 1

    print(
        f"[PASS] Independently recalculated "
        f"{audited} sampled historical windows"
    )

    return audited


# ==========================================================
# PREFIX-INVARIANCE TEST
# ==========================================================

def audit_prefix_invariance(panel, features):

    # Recalculate complete group histories truncated
    # at an earlier date. Earlier feature values must
    # remain unchanged when future observations are removed.

    selected_groups = (
        panel.loc[
            panel[
                "months_since_first_observation"
            ].ge(30),
            "group_id",
        ]
        .drop_duplicates()
        .sample(
            n=50,
            random_state=42,
        )
    )

    prefix = panel[
        panel["group_id"].isin(selected_groups)
        & panel["month_start"].le(
            pd.Timestamp("2023-12-01")
        )
    ].copy().reset_index(drop=True)

    recalculated = classify_monitoring(
        create_temporal_features(prefix)
    )

    columns = [
        "group_id",
        "availability_month",
        "prior_3m_mean",
        "prior_6m_mean",
        "prior_12m_mean",
        "prior_12m_std",
        "prior_12m_complaints",
        "prior_12m_active_months",
        "cumulative_prior_complaints",
        "recent_3m_complaints",
        "preceding_3m_complaints",
        "recent_3m_severe_complaints",
        "smoothed_3m_growth_ratio",
        "stabilized_anomaly_score",
        "monitoring_status",
        "monitoring_eligible",
    ]

    expected = features[
        features["group_id"].isin(selected_groups)
        & features["month_start"].le(
            pd.Timestamp("2023-12-01")
        )
    ][columns].reset_index(drop=True)

    actual = recalculated[
        columns
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_dtype=True,
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )

    print(
        "[PASS] Prefix-invariance test: "
        f"{len(actual):,} historical rows"
    )

    return len(actual)


# ==========================================================
# AGGREGATE REPORTS
# ==========================================================

def create_reports(data):

    summary = data.groupby(
        [
            "temporal_split",
            "availability_month",
        ],
        as_index=False,
    ).agg(
        group_months=("group_id", "size"),
        complaint_relationships=(
            "complaint_count",
            "sum",
        ),
        severe_relationships=(
            "severe_complaint_count",
            "sum",
        ),
        groups_with_12m_baseline=(
            "has_12m_baseline",
            "sum",
        ),
        established_history_groups=(
            "established_history_eligible",
            "sum",
        ),
        emerging_low_history_groups=(
            "emerging_low_history_eligible",
            "sum",
        ),
        monitoring_eligible_groups=(
            "monitoring_eligible",
            "sum",
        ),
    )

    summary["monitoring_coverage_pct"] = (
        100
        * summary["monitoring_eligible_groups"]
        / summary["group_months"]
    )

    summary = summary.sort_values(
        "availability_month"
    )

    monitoring = data.groupby(
        [
            "temporal_split",
            "monitoring_status",
        ],
        as_index=False,
    ).agg(
        group_months=("group_id", "size"),
        unique_groups=("group_id", "nunique"),
        complaint_relationships=(
            "complaint_count",
            "sum",
        ),
        severe_relationships=(
            "severe_complaint_count",
            "sum",
        ),
    )

    require(
        len(summary) == 60,
        "Incomplete monthly temporal summary",
    )

    require(
        int(summary["group_months"].sum())
        == len(data),
        "Monthly feature summary mismatch",
    )

    require(
        int(monitoring["group_months"].sum())
        == len(data),
        "Monitoring summary mismatch",
    )

    require(
        int(
            monitoring[
                "complaint_relationships"
            ].sum()
        ) == EXPECTED_COMPLAINT_RELATIONSHIPS,
        "Monitoring complaint totals mismatch",
    )

    return summary, monitoring


# ==========================================================
# METHODOLOGY DOCUMENTATION
# ==========================================================

def write_methodology():

    content = """# Temporal Feature Engineering

## Historical windows

Rolling means use the preceding 3, 6 and 12 months.

The 12-month population standard deviation measures
historical complaint-count variability.

Historical windows exclude the current month and
all subsequent observations.

Incomplete historical windows remain missing.

## Recent activity

Recent activity includes the current completed month
and the previous two months.

The preceding comparison window contains the three
months before that recent window.

Growth ratio:

    (recent 3-month count + 1)
    / (preceding 3-month count + 1)

The added constant prevents division by zero.

## Stabilized anomaly score

    (current count - prior 12-month mean)
    / max(prior standard deviation,
          square root of prior mean,
          1)

The denominator floor reduces exaggerated scores
from zero or very small historical variance.

This is a descriptive anomaly index, not a calibrated
normal-distribution statistic or statistical p-value.

## Monitoring categories

Established history requires:

- At least 12 prior observation months.
- At least 6 complaints in the previous 12 months.
- At least 3 active complaint months in that window.

Emerging low-history status applies to groups not
meeting the established-history criteria when:

- The current and preceding two months contain at
  least 5 complaints in total.
- The current month contains at least 3 complaints.

These thresholds are preliminary analyst-defined
monitoring heuristics, not validated alert thresholds.

## Temporal leakage controls

No future complaint observations are used.

No recall outcomes, NLP symptoms or full-period group
summary statistics enter feature construction.

Randomly sampled historical windows are independently
recalculated.

Prefix invariance verifies that removing future rows
does not change earlier feature values.

## Limitations

Complaint reporting histories are sparse and lack
vehicle exposure denominators.

The anomaly score does not establish a defect.

Severity is based on reported outcomes.

Historical source revisions cannot be fully eliminated.

Monitoring eligibility and risk scores are different:
eligibility determines which groups receive further
assessment, not which groups are confirmed hazardous.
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
    print("SPARSITY-AWARE TEMPORAL FEATURE ENGINEERING")
    print("=" * 75)

    panel = load_panel()

    print("\nBUILDING TEMPORAL FEATURES")

    features = create_temporal_features(
        panel
    )

    features = classify_monitoring(
        features
    )

    print("\nVALIDATING TEMPORAL FEATURES")

    validate_temporal_features(
        features
    )

    sampled_windows = audit_sampled_windows(
        features
    )

    print("\nTESTING PREFIX INVARIANCE")

    prefix_rows = audit_prefix_invariance(
        panel,
        features,
    )

    summary, monitoring = create_reports(
        features
    )

    features.to_parquet(
        OUTPUT_FILE,
        index=False,
        compression="snappy",
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
        na_rep="NA",
    )

    monitoring.to_csv(
        MONITORING_FILE,
        index=False,
        na_rep="NA",
    )

    write_methodology()

    require(
        pq.ParquetFile(
            OUTPUT_FILE
        ).metadata.num_rows == len(features),
        "Saved temporal feature row count mismatch",
    )

    eligible = features[
        features["monitoring_eligible"]
    ]

    active_eligible = eligible[
        eligible["complaint_count"].gt(0)
    ]

    elapsed = time.perf_counter() - start

    report = {
        "pipeline_version": PIPELINE_VERSION,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "input_rows": len(panel),
        "output_rows": len(features),
        "unique_groups": EXPECTED_GROUPS,
        "complaint_relationships": (
            EXPECTED_COMPLAINT_RELATIONSHIPS
        ),
        "feature_columns": [
            column
            for column in features.columns
            if column not in panel.columns
        ],
        "total_columns": len(features.columns),
        "monitoring_thresholds": {
            "minimum_history_months": (
                MIN_HISTORY_MONTHS
            ),
            "minimum_prior_12m_complaints": (
                MIN_HISTORICAL_COMPLAINTS
            ),
            "minimum_prior_12m_active_months": (
                MIN_ACTIVE_HISTORY_MONTHS
            ),
            "emerging_recent_3m_complaints": (
                EMERGING_RECENT_COMPLAINTS
            ),
            "emerging_current_complaints": (
                EMERGING_CURRENT_COMPLAINTS
            ),
            "growth_smoothing": GROWTH_SMOOTHING,
            "minimum_anomaly_scale": MIN_ANOMALY_SCALE,
        },
        "rows_with_12m_baseline": int(
            features["has_12m_baseline"].sum()
        ),
        "monitoring_status_counts": {
            str(key): int(value)
            for key, value in features[
                "monitoring_status"
            ].value_counts().items()
        },
        "monitoring_eligible_rows": len(eligible),
        "monitoring_eligible_active_rows": (
            len(active_eligible)
        ),
        "monitoring_eligible_unique_groups": int(
            eligible["group_id"].nunique()
        ),
        "monitoring_eligible_complaint_relationships": int(
            eligible["complaint_count"].sum()
        ),
        "monitoring_eligible_relationship_coverage_pct": (
            safe_percentage(
                int(
                    eligible[
                        "complaint_count"
                    ].sum()
                ),
                EXPECTED_COMPLAINT_RELATIONSHIPS,
            )
        ),
        "sampled_historical_windows_verified": (
            sampled_windows
        ),
        "prefix_invariance_rows_verified": prefix_rows,
        "future_complaint_features_used": False,
        "recall_features_used": False,
        "nlp_features_used": False,
        "full_period_group_summary_used": False,
        "independent_prediction_validation": False,
        "thresholds_validated": False,
        "execution_seconds": round(elapsed, 3),
        "file_sha256": {
            str(
                path.relative_to(PROJECT_ROOT)
            ): sha256_file(path)
            for path in [
                INPUT_FILE,
                INPUT_REPORT,
                OUTPUT_FILE,
                SUMMARY_FILE,
                MONITORING_FILE,
                METHODOLOGY_FILE,
                Path(__file__).resolve(),
            ]
        },
        "limitations": [
            "Monitoring thresholds are analyst-defined.",
            "Complaint counts are reporting activity.",
            "No vehicle exposure denominators.",
            "Sparse complaint histories.",
            "Historical observations may be revised.",
            "Anomaly scores are not statistical p-values.",
            "Monitoring eligibility is not an alert.",
            "No independent recall prediction validation.",
        ],
        "integrity_checks_passed": True,
    }

    save_json(
        REPORT_FILE,
        report,
    )

    print("\n" + "=" * 75)
    print("TEMPORAL FEATURE SUMMARY")
    print("=" * 75)

    print(
        "Input panel rows:",
        f"{len(panel):,}",
    )

    print(
        "Output feature rows:",
        f"{len(features):,}",
    )

    print(
        "New feature columns:",
        len(report["feature_columns"]),
    )

    print(
        "Total columns:",
        len(features.columns),
    )

    print(
        "Rows with 12-month baseline:",
        f"{report['rows_with_12m_baseline']:,}",
    )

    print(
        "Monitoring-eligible rows:",
        f"{len(eligible):,}",
    )

    print(
        "Monitoring-eligible active rows:",
        f"{len(active_eligible):,}",
    )

    print(
        "Monitoring-eligible unique groups:",
        f"{eligible['group_id'].nunique():,}",
    )

    print(
        "Eligible complaint relationship coverage:",
        f"{report['monitoring_eligible_relationship_coverage_pct']:.2f}%",
    )

    print("\nMONITORING STATUS")

    print(
        features["monitoring_status"]
        .value_counts()
        .to_string()
    )

    print("\nMONITORING BY TEMPORAL SPLIT")

    print(
        monitoring.to_string(index=False)
    )

    print("\nEXECUTION SECONDS")

    print(
        report["execution_seconds"]
    )

    print("\nOUTPUT FILES")

    for path in [
        OUTPUT_FILE,
        SUMMARY_FILE,
        MONITORING_FILE,
        REPORT_FILE,
        METHODOLOGY_FILE,
    ]:

        print(
            f"{path.name}: "
            f"{path.stat().st_size / (1024 ** 2):.3f} MiB"
        )

    print("\n[PASS] Temporal feature integrity")

    print("[PASS] Historical-window audit")

    print("[PASS] Prefix-invariance audit")

    print("[PASS] No future complaint features")

    print("[PASS] No recall outcome features")

    print("\nTEMPORAL FEATURE ENGINEERING COMPLETED")


if __name__ == "__main__":

    main()