"""
Automotive Quality Risk Intelligence
Complaint-Volume Baseline Comparison

Version: 1.0.0

Compares the frozen quality alert system against
simple complaint-volume baselines.

Experiment 1:
Equal-budget alert selection from all active groups.

Experiment 2:
Top-20 monthly investigation ranking among
existing quality alerts.

Outcome:
Matching recall report receipt within 180 days.

No machine learning models are trained.
"""

import hashlib
import json
import time

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"

FEATURE_FILE = (
    PROCESSED / "temporal_risk_features.parquet"
)

ALERT_PANEL_FILE = (
    PROCESSED / "quality_alert_panel.parquet"
)

VALIDATION_FILE = (
    PROCESSED / "alert_validation_results.parquet"
)

RECALL_FILE = (
    PROCESSED / "recall_validation_relationships.parquet"
)

TEMPORAL_REPORT = (
    REPORTS / "temporal_feature_report.json"
)

ALERT_REPORT = (
    REPORTS / "quality_alert_detection_report.json"
)

VALIDATION_REPORT = (
    REPORTS / "retrospective_validation_report.json"
)

METRICS_FILE = (
    REPORTS / "baseline_comparison_metrics.csv"
)

MONTHLY_FILE = (
    REPORTS / "baseline_monthly_comparison.csv"
)

SELECTION_FILE = (
    PROCESSED / "baseline_selected_observations.parquet"
)

REPORT_FILE = (
    REPORTS / "baseline_comparison_report.json"
)

METHODOLOGY_FILE = (
    DOCS / "baseline_comparison_methodology.md"
)

OUTPUTS = [
    METRICS_FILE,
    MONTHLY_FILE,
    SELECTION_FILE,
    REPORT_FILE,
    METHODOLOGY_FILE,
]

KEYS = [
    "make",
    "model",
    "model_year",
    "component_family",
]

JOIN_KEYS = [
    "group_id",
    "availability_month",
]

DATE = "alert_available_date"

RECALL_DATE = "recall_report_received_date"

HORIZON = 180

TOP_K = 20

OUTCOME_END = pd.Timestamp("2025-12-31")

SPLITS = [
    "DEVELOPMENT",
    "VALIDATION",
    "HOLDOUT",
]

EXPECTED_PANEL_ROWS = 2196860
EXPECTED_ALERTS = 10900
EXPECTED_MATCHED_ALERTS = 577


# ==========================================================
# UTILITIES
# ==========================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def verify_hash(path, report):

    hashes = {
        key.replace("\\", "/"): value
        for key, value in report["file_sha256"].items()
    }

    relative = path.relative_to(ROOT).as_posix()

    require(
        sha256_file(path) == hashes[relative],
        f"Fingerprint mismatch: {path.name}",
    )


def percentage(numerator, denominator):

    if denominator == 0:
        return None

    return round(
        100 * numerator / denominator,
        6,
    )


# ==========================================================
# LOAD AND VERIFY INPUTS
# ==========================================================

def load_inputs():

    for path in OUTPUTS:

        require(
            not path.exists(),
            f"Output already exists: {path}",
        )

    temporal_report = read_json(
        TEMPORAL_REPORT
    )

    alert_report = read_json(
        ALERT_REPORT
    )

    validation_report = read_json(
        VALIDATION_REPORT
    )

    for report in [
        temporal_report,
        alert_report,
        validation_report,
    ]:

        require(
            report["integrity_checks_passed"] is True,
            "Upstream integrity check failed",
        )

    verify_hash(
        FEATURE_FILE,
        temporal_report,
    )

    verify_hash(
        ALERT_PANEL_FILE,
        alert_report,
    )

    verify_hash(
        VALIDATION_FILE,
        validation_report,
    )

    verify_hash(
        RECALL_FILE,
        validation_report,
    )

    feature_columns = [
        "group_id",
        "availability_month",
        *KEYS,
        DATE,
        "temporal_split",
        "complaint_count",
        "recent_3m_complaints",
    ]

    features = pd.read_parquet(
        FEATURE_FILE,
        columns=feature_columns,
    )

    panel = pd.read_parquet(
        ALERT_PANEL_FILE,
        columns=[
            *JOIN_KEYS,
            "quality_alert_flag",
        ],
    )

    require(
        len(features) == EXPECTED_PANEL_ROWS,
        "Temporal feature count mismatch",
    )

    require(
        len(panel) == EXPECTED_PANEL_ROWS,
        "Alert panel count mismatch",
    )

    require(
        not features.duplicated(JOIN_KEYS).any(),
        "Duplicate temporal observations",
    )

    require(
        not panel.duplicated(JOIN_KEYS).any(),
        "Duplicate alert panel observations",
    )

    # Zero-complaint observations are excluded
    # from every alert-selection method.

    active = features.loc[
        features["complaint_count"].gt(0)
    ].copy()

    active = active.merge(
        panel,
        on=JOIN_KEYS,
        how="left",
        validate="one_to_one",
    )

    require(
        active["quality_alert_flag"].notna().all(),
        "Missing alert panel linkage",
    )

    require(
        int(active["quality_alert_flag"].sum())
        == EXPECTED_ALERTS,
        "Alert universe reconciliation failed",
    )

    validated = pd.read_parquet(
        VALIDATION_FILE
    )

    require(
        len(validated) == EXPECTED_ALERTS,
        "Validation alert count mismatch",
    )

    require(
        int(validated["matched_recall_180d"].sum())
        == EXPECTED_MATCHED_ALERTS,
        "Validation outcome count mismatch",
    )

    recalls = pd.read_parquet(
        RECALL_FILE,
        columns=[
            *KEYS,
            "recall_campaign_id",
            RECALL_DATE,
        ],
    )

    require(
        not recalls.duplicated(
            ["recall_campaign_id", *KEYS]
        ).any(),
        "Duplicate recall relationship keys",
    )

    print("[PASS] Upstream source fingerprints")
    print("[PASS] Active candidate population")
    print("[PASS] Frozen alert outcomes")
    print("[PASS] Output overwrite protection")

    return active, validated, recalls


# ==========================================================
# CONSTRUCT RETROSPECTIVE OUTCOMES
# ==========================================================

def attach_recall_outcomes(active, recalls):

    require(
        (
            active[DATE]
            + pd.Timedelta(days=HORIZON)
        ).le(OUTCOME_END).all(),
        "Incomplete baseline follow-up",
    )

    # Matching outcomes are constructed separately
    # from the ranking features.

    pairs = active[
        [
            *JOIN_KEYS,
            *KEYS,
            DATE,
        ]
    ].merge(
        recalls,
        on=KEYS,
        how="inner",
        validate="many_to_many",
    )

    pairs["lead_days"] = (
        pairs[RECALL_DATE]
        - pairs[DATE]
    ).dt.days

    pairs = pairs.loc[
        pairs["lead_days"].between(1, HORIZON)
    ].copy()

    pairs = pairs.drop_duplicates(
        [
            *JOIN_KEYS,
            "recall_campaign_id",
        ]
    )

    positives = (
        pairs.groupby(JOIN_KEYS)
        .agg(
            matched_campaign_count=(
                "recall_campaign_id",
                "nunique",
            ),
            nearest_recall_lead_days=(
                "lead_days",
                "min",
            ),
        )
        .reset_index()
    )

    active = active.merge(
        positives,
        on=JOIN_KEYS,
        how="left",
        validate="one_to_one",
    )

    active["matched_campaign_count"] = (
        active["matched_campaign_count"]
        .fillna(0)
        .astype("int32")
    )

    active["matched_recall_180d"] = (
        active["matched_campaign_count"].gt(0)
    )

    require(
        int(
            active.loc[
                active["quality_alert_flag"],
                "matched_recall_180d",
            ].sum()
        ) == EXPECTED_MATCHED_ALERTS,
        "Reconstructed alert outcomes differ",
    )

    require(
        pairs["lead_days"].between(1, HORIZON).all(),
        "Temporal matching boundary violation",
    )

    print("[PASS] Complete 180-day follow-up")
    print("[PASS] Strictly subsequent recall outcomes")
    print("[PASS] Original positive alert reconciliation")

    return active, pairs


# ==========================================================
# MONTHLY SELECTION
# ==========================================================

def select_monthly(
    source,
    method,
    sort_columns,
    ascending,
    budgets,
    experiment,
):

    ranked = source.sort_values(
        [
            "availability_month",
            *sort_columns,
            "group_id",
        ],
        ascending=[
            True,
            *ascending,
            True,
        ],
        kind="stable",
    ).copy()

    ranked["selection_rank"] = (
        ranked.groupby("availability_month")
        .cumcount() + 1
    )

    ranked["monthly_budget"] = (
        ranked["availability_month"].map(budgets)
    )

    require(
        ranked["monthly_budget"].notna().all(),
        "Missing monthly selection budget",
    )

    selected = ranked.loc[
        ranked["selection_rank"]
        .le(ranked["monthly_budget"])
    ].copy()

    selected["experiment"] = experiment

    selected["method"] = method

    return selected


# ==========================================================
# EXPERIMENT 1: ALERT SELECTION
# ==========================================================

def compare_alert_selection(active):

    budgets = (
        active.groupby("availability_month")
        ["quality_alert_flag"].sum()
        .astype(int)
    )

    # For incomplete three-month histories,
    # current-month volume provides a simple,
    # observable fallback.

    active = active.copy()

    active["recent_volume_baseline"] = (
        active["recent_3m_complaints"]
        .fillna(active["complaint_count"])
    )

    proposed = active.loc[
        active["quality_alert_flag"]
    ].copy()

    proposed["method"] = "PROPOSED_QUALITY_ALERTS"

    proposed["experiment"] = "ALERT_SELECTION"

    proposed["monthly_budget"] = (
        proposed["availability_month"].map(budgets)
    )

    proposed["selection_rank"] = pd.NA

    current = select_monthly(
        active,
        "CURRENT_VOLUME_BASELINE",
        ["complaint_count"],
        [False],
        budgets,
        "ALERT_SELECTION",
    )

    recent = select_monthly(
        active,
        "RECENT_VOLUME_BASELINE",
        [
            "recent_volume_baseline",
            "complaint_count",
        ],
        [False, False],
        budgets,
        "ALERT_SELECTION",
    )

    selections = [
        proposed,
        current,
        recent,
    ]

    for data in selections:

        require(
            len(data) == EXPECTED_ALERTS,
            "Unequal total alert selection budget",
        )

        counts = (
            data.groupby("availability_month")
            .size()
            .reindex(budgets.index, fill_value=0)
        )

        require(
            counts.eq(budgets).all(),
            "Unequal monthly alert selection budget",
        )

    print("[PASS] Equal-budget alert selection")

    return selections


# ==========================================================
# EXPERIMENT 2: INVESTIGATION RANKING
# ==========================================================

def compare_investigation_ranking(validated):

    budgets = (
        validated.groupby("availability_month")
        .size()
        .clip(upper=TOP_K)
    )

    score = select_monthly(
        validated,
        "PROPOSED_PRIORITY_SCORE",
        [
            "quality_priority_score",
            "complaint_count",
        ],
        [False, False],
        budgets,
        "INVESTIGATION_RANKING",
    )

    safety = select_monthly(
        validated,
        "PROPOSED_SAFETY_FIRST",
        ["monthly_investigation_rank"],
        [True],
        budgets,
        "INVESTIGATION_RANKING",
    )

    volume = select_monthly(
        validated,
        "CURRENT_VOLUME_RANKING",
        ["complaint_count"],
        [False],
        budgets,
        "INVESTIGATION_RANKING",
    )

    selections = [
        score,
        safety,
        volume,
    ]

    expected = int(budgets.sum())

    for data in selections:

        require(
            len(data) == expected,
            "Unequal investigation ranking budget",
        )

        counts = (
            data.groupby("availability_month")
            .size()
            .reindex(budgets.index, fill_value=0)
        )

        require(
            counts.eq(budgets).all(),
            "Monthly ranking budget mismatch",
        )

    print("[PASS] Equal-budget investigation ranking")

    return selections


# ==========================================================
# COMBINE SELECTIONS
# ==========================================================

def combine_selections(selections):

    columns = [
        "experiment",
        "method",
        *JOIN_KEYS,
        *KEYS,
        DATE,
        "temporal_split",
        "complaint_count",
        "monthly_budget",
        "selection_rank",
        "matched_recall_180d",
    ]

    result = pd.concat(
        [
            data[columns].copy()
            for data in selections
        ],
        ignore_index=True,
    )

    require(
        not result.duplicated(
            [
                "experiment",
                "method",
                *JOIN_KEYS,
            ]
        ).any(),
        "Duplicate selected observations",
    )

    require(
        result["matched_recall_180d"].notna().all(),
        "Missing evaluation outcome",
    )

    result["selection_rank"] = (
        result["selection_rank"].astype("Int32")
    )

    result["matched_recall_180d"] = (
        result["matched_recall_180d"].astype(bool)
    )

    return result


# ==========================================================
# PERFORMANCE METRICS
# ==========================================================

def calculate_metrics(selections, pairs):

    rows = []

    for (experiment, method), data in selections.groupby(
        ["experiment", "method"]
    ):

        for split in ["ALL", *SPLITS]:

            subset = (
                data if split == "ALL"
                else data.loc[
                    data["temporal_split"].eq(split)
                ]
            )

            associated = int(
                subset["matched_recall_180d"].sum()
            )

            matched_pairs = subset[JOIN_KEYS].merge(
                pairs[
                    [
                        *JOIN_KEYS,
                        "recall_campaign_id",
                        "lead_days",
                    ]
                ],
                on=JOIN_KEYS,
                how="inner",
            )

            campaigns = int(
                matched_pairs[
                    "recall_campaign_id"
                ].nunique()
            )

            campaign_leads = (
                matched_pairs.groupby(
                    "recall_campaign_id"
                )["lead_days"].max()
            )

            rows.append({
                "experiment": experiment,
                "method": method,
                "temporal_split": split,
                "selected_observations": len(subset),
                "recall_associated_observations": associated,
                "unmatched_observations": (
                    len(subset) - associated
                ),
                "association_rate_pct": percentage(
                    associated,
                    len(subset),
                ),
                "unique_matched_campaigns": campaigns,
                "median_earliest_lead_days": (
                    float(campaign_leads.median())
                    if len(campaign_leads)
                    else None
                ),
            })

    result = pd.DataFrame(rows)

    result["relative_lift_vs_current_volume"] = None

    for (experiment, split), group in result.groupby(
        ["experiment", "temporal_split"]
    ):

        baseline_name = (
            "CURRENT_VOLUME_BASELINE"
            if experiment == "ALERT_SELECTION"
            else "CURRENT_VOLUME_RANKING"
        )

        baseline = group.loc[
            group["method"].eq(baseline_name),
            "association_rate_pct",
        ].iloc[0]

        if pd.notna(baseline) and baseline > 0:

            result.loc[
                group.index,
                "relative_lift_vs_current_volume",
            ] = (
                group["association_rate_pct"]
                / baseline
            ).round(6)

    return result


def calculate_monthly_metrics(selections):

    monthly = (
        selections.groupby(
            [
                "experiment",
                "method",
                "availability_month",
                "temporal_split",
            ],
            as_index=False,
        )
        .agg(
            selected_observations=(
                "group_id",
                "size",
            ),
            associated_observations=(
                "matched_recall_180d",
                "sum",
            ),
        )
    )

    monthly["association_rate_pct"] = (
        100
        * monthly["associated_observations"]
        / monthly["selected_observations"]
    )

    return monthly


# ==========================================================
# MAIN
# ==========================================================

def main():

    start = time.perf_counter()

    print("=" * 70)
    print("COMPLAINT-VOLUME BASELINE COMPARISON")
    print("=" * 70)

    active, validated, recalls = load_inputs()

    active, pairs = attach_recall_outcomes(
        active,
        recalls,
    )

    selection_results = compare_alert_selection(
        active
    )

    ranking_results = compare_investigation_ranking(
        validated
    )

    selections = combine_selections(
        selection_results + ranking_results
    )

    metrics = calculate_metrics(
        selections,
        pairs,
    )

    monthly = calculate_monthly_metrics(
        selections
    )

    primary = metrics.loc[
        metrics["method"].eq("PROPOSED_QUALITY_ALERTS")
        & metrics["temporal_split"].eq("ALL")
    ].iloc[0]

    require(
        primary["recall_associated_observations"]
        == EXPECTED_MATCHED_ALERTS,
        "Primary validation result changed",
    )

    require(
        primary["unique_matched_campaigns"] == 191,
        "Primary campaign coverage changed",
    )

    require(
        int(monthly["selected_observations"].sum())
        == len(selections),
        "Monthly selection reconciliation failed",
    )

    print("[PASS] Original results preserved")
    print("[PASS] Aggregate metric reconciliation")

    metrics.to_csv(
        METRICS_FILE,
        index=False,
    )

    monthly.to_csv(
        MONTHLY_FILE,
        index=False,
    )

    selections.to_parquet(
        SELECTION_FILE,
        index=False,
    )

    METHODOLOGY_FILE.write_text(
        """# Complaint-Volume Baseline Comparison

## Objective

Evaluate whether the proposed alert and ranking
system provides better retrospective recall
association than simple complaint-volume rules.

## Experiment 1

All active vehicle-component group-months
form a common candidate population.

The proposed system and both volume baselines
receive the same monthly alert budget.

The recent-volume baseline uses current-month
volume when a full three-month history is unavailable.

## Experiment 2

All methods rank the same existing quality alerts.

Each method selects up to 20 alerts per month.

Methods:
- Numerical priority score.
- Safety-first ranking.
- Current complaint volume.

## Outcome

Matching make, model, model year and component family.

Recall receipt must occur strictly after the alert
availability date and within 180 days.

## Metrics

Association rate, associated observations,
unique matched campaigns, earliest lead time
and relative lift against current-volume selection.

## Limitations

Recall matching is a proxy outcome.

Association rates are not confirmed defect accuracy.

Equal-budget comparisons are retrospective.

The first experiment uses the proposed system's
monthly workload as the shared comparison budget.

The second experiment evaluates ranking only
within the proposed alert candidate population.

Repeated observations may be dependent.

A maximum of 20 monthly investigations is an
illustrative business capacity assumption.

The safety-first method has a broader review
objective than recall association alone.

No model is recalibrated using recall outcomes.
""",
        encoding="utf-8",
    )

    overall = metrics.loc[
        metrics["temporal_split"].eq("ALL")
    ].copy()

    report = {
        "pipeline_version": "1.0.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "evaluation_horizon_days": HORIZON,
        "investigation_budget_per_month": TOP_K,
        "active_candidate_observations": len(active),
        "active_candidate_recall_associations": int(
            active["matched_recall_180d"].sum()
        ),
        "active_candidate_association_rate_pct": (
            percentage(
                int(active["matched_recall_180d"].sum()),
                len(active),
            )
        ),
        "original_quality_alerts": EXPECTED_ALERTS,
        "original_associated_alerts": (
            EXPECTED_MATCHED_ALERTS
        ),
        "selection_methods": 3,
        "ranking_methods": 3,
        "total_selection_records": len(selections),
        "equal_monthly_budgets_verified": True,
        "recall_outcomes_used_for_ranking": False,
        "risk_scores_modified": False,
        "thresholds_modified": False,
        "machine_learning_models_trained": False,
        "execution_seconds": round(
            time.perf_counter() - start,
            3,
        ),
        "file_sha256": {
            path.relative_to(ROOT).as_posix():
                sha256_file(path)
            for path in [
                FEATURE_FILE,
                ALERT_PANEL_FILE,
                VALIDATION_FILE,
                RECALL_FILE,
                METRICS_FILE,
                MONTHLY_FILE,
                SELECTION_FILE,
                METHODOLOGY_FILE,
                Path(__file__).resolve(),
            ]
        },
        "integrity_checks_passed": True,
    }

    REPORT_FILE.write_text(
        json.dumps(
            report,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("BASELINE COMPARISON RESULTS")
    print("=" * 70)

    print(
        "\nActive candidate observations:",
        f"{len(active):,}",
    )

    print(
        "Population recall association rate:",
        f"{report['active_candidate_association_rate_pct']:.4f}%",
    )

    print("\nOVERALL PERFORMANCE")

    print(
        overall.to_string(index=False)
    )

    print("\nTEMPORAL HOLDOUT PERFORMANCE")

    print(
        metrics.loc[
            metrics["temporal_split"].eq("HOLDOUT")
        ].to_string(index=False)
    )

    print("\nOUTPUT FILES")

    for path in OUTPUTS:

        print(
            path.name,
            "-",
            path.stat().st_size,
            "bytes",
        )

    print(
        "\nExecution seconds:",
        report["execution_seconds"],
    )

    print("\n[PASS] Equal monthly investigation budgets")
    print("[PASS] Frozen alert results preserved")
    print("[PASS] No outcome-based ranking")
    print("[PASS] No additional machine learning")

    print("\nBASELINE COMPARISON COMPLETED")


if __name__ == "__main__":
    main()