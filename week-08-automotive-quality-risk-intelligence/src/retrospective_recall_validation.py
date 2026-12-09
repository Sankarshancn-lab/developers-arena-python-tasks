"""
Automotive Quality Risk Intelligence
Retrospective Recall Validation

Version: 1.0.0

Evaluates frozen quality alerts against subsequent
NHTSA recall report receipt dates.

Primary horizon: 180 days.
Sensitivity horizons: 30, 90 and 365 days.

Matching represents historical associations,
not confirmed identical mechanical defects.
"""

import hashlib
import json
import time

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"

ALERT_FILE = (
    PROCESSED / "quality_risk_scores.parquet"
)

CAMPAIGN_FILE = (
    PROCESSED / "recall_validation_campaigns.parquet"
)

RELATIONSHIP_FILE = (
    PROCESSED / "recall_validation_relationships.parquet"
)

COHORT_FILE = (
    PROCESSED / "recall_validation_vehicle_cohorts.parquet"
)

PREPARATION_REPORT = (
    REPORTS / "recall_validation_preparation_report.json"
)

MATCH_FILE = (
    PROCESSED / "alert_recall_matches.parquet"
)

RESULT_FILE = (
    PROCESSED / "alert_validation_results.parquet"
)

EPISODE_FILE = (
    PROCESSED / "alert_episodes.parquet"
)

HORIZON_FILE = (
    REPORTS / "recall_horizon_metrics.csv"
)

CAMPAIGN_COVERAGE_FILE = (
    REPORTS / "recall_campaign_coverage.csv"
)

LEAD_TIME_FILE = (
    REPORTS / "recall_lead_time_summary.csv"
)

PRIORITY_FILE = (
    REPORTS / "priority_validation_summary.csv"
)

SIGNAL_FILE = (
    REPORTS / "signal_validation_summary.csv"
)

EPISODE_SUMMARY_FILE = (
    REPORTS / "recall_episode_validation_summary.csv"
)

HISTORY_FILE = (
    REPORTS / "previous_recall_history_summary.csv"
)

REPORT_FILE = (
    REPORTS / "retrospective_validation_report.json"
)

METHODOLOGY_FILE = (
    DOCS / "retrospective_validation_methodology.md"
)

OUTPUTS = [
    MATCH_FILE,
    RESULT_FILE,
    EPISODE_FILE,
    HORIZON_FILE,
    CAMPAIGN_COVERAGE_FILE,
    LEAD_TIME_FILE,
    PRIORITY_FILE,
    SIGNAL_FILE,
    EPISODE_SUMMARY_FILE,
    HISTORY_FILE,
    REPORT_FILE,
    METHODOLOGY_FILE,
]

GROUP_KEYS = [
    "make",
    "model",
    "model_year",
    "component_family",
]

COHORT_KEYS = [
    "make",
    "model",
    "model_year",
]

ID = "recall_campaign_id"

ALERT_DATE = "alert_available_date"

RECALL_DATE = "recall_report_received_date"

OUTCOME_END = pd.Timestamp("2025-12-31")

STUDY_START = pd.Timestamp("2020-01-01")

STUDY_END = pd.Timestamp("2024-12-31")

HORIZONS = [30, 90, 180, 365]

PRIMARY_HORIZON = 180

SIGNALS = [
    "volume_anomaly_signal",
    "sustained_growth_signal",
    "emerging_cluster_signal",
    "safety_concentration_signal",
]

SPLITS = [
    "DEVELOPMENT",
    "VALIDATION",
    "HOLDOUT",
]

EXPECTED_ALERTS = 10900

EXPECTED_CAMPAIGNS = 13045

EXPECTED_FAMILY_RELATIONSHIPS = 98487

EXPECTED_COHORT_RELATIONSHIPS = 89505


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


def percentage(numerator, denominator):

    if denominator == 0:
        return None

    return round(
        100 * numerator / denominator,
        6,
    )


def nullable_number(value):

    if pd.isna(value):
        return None

    return float(value)


def metric_row(data, horizon):

    eligible = data[
        data[f"complete_followup_{horizon}d"]
    ]

    associated = eligible[
        eligible[f"matched_recall_{horizon}d"]
        .fillna(False)
    ]

    return {
        "total_observations": len(data),
        "complete_followup": len(eligible),
        "right_censored": len(data) - len(eligible),
        "associated_observations": len(associated),
        "unmatched_observations": (
            len(eligible) - len(associated)
        ),
        "association_rate_pct": percentage(
            len(associated),
            len(eligible),
        ),
    }


# ==========================================================
# INPUT VERIFICATION
# ==========================================================

def load_inputs():

    for path in OUTPUTS:

        require(
            not path.exists(),
            f"Output already exists: {path}",
        )

    preparation = json.loads(
        PREPARATION_REPORT.read_text(
            encoding="utf-8"
        )
    )

    require(
        preparation["integrity_checks_passed"] is True,
        "Recall preparation integrity not verified",
    )

    require(
        preparation["frozen_risk_scores_preserved"] is True,
        "Frozen score preservation failed",
    )

    for path in [
        ALERT_FILE,
        CAMPAIGN_FILE,
        RELATIONSHIP_FILE,
        COHORT_FILE,
    ]:

        relative = path.relative_to(ROOT).as_posix()

        require(
            sha256_file(path)
            == preparation["file_sha256"][relative],
            f"Fingerprint mismatch: {path.name}",
        )

    alerts = pd.read_parquet(ALERT_FILE)

    campaigns = pd.read_parquet(CAMPAIGN_FILE)

    relationships = pd.read_parquet(
        RELATIONSHIP_FILE
    )

    cohorts = pd.read_parquet(COHORT_FILE)

    require(
        len(alerts) == EXPECTED_ALERTS,
        "Unexpected alert count",
    )

    require(
        len(campaigns) == EXPECTED_CAMPAIGNS,
        "Unexpected campaign count",
    )

    require(
        len(relationships)
        == EXPECTED_FAMILY_RELATIONSHIPS,
        "Unexpected family relationship count",
    )

    require(
        len(cohorts)
        == EXPECTED_COHORT_RELATIONSHIPS,
        "Unexpected cohort relationship count",
    )

    require(
        alerts["alert_id"].is_unique,
        "Duplicate alert IDs",
    )

    require(
        campaigns[ID].is_unique,
        "Duplicate campaign IDs",
    )

    require(
        not relationships.duplicated(
            [ID, *GROUP_KEYS]
        ).any(),
        "Duplicate family relationships",
    )

    require(
        not cohorts.duplicated(
            [ID, *COHORT_KEYS]
        ).any(),
        "Duplicate cohort relationships",
    )

    require(
        alerts[GROUP_KEYS + [ALERT_DATE]]
        .notna().all().all(),
        "Missing alert matching keys",
    )

    require(
        alerts[ALERT_DATE]
        .eq(alerts["month_end"] + pd.Timedelta(days=1))
        .all(),
        "Alert availability date mismatch",
    )

    require(
        campaigns[RECALL_DATE].le(OUTCOME_END).all(),
        "Recall outcome cutoff violation",
    )

    print("[PASS] Prepared dataset fingerprints")
    print("[PASS] Frozen alert integrity")
    print("[PASS] Campaign and relationship uniqueness")
    print("[PASS] Alert availability dates")
    print("[PASS] Outcome overwrite protection")

    return alerts, campaigns, relationships, cohorts


# ==========================================================
# TEMPORAL RECALL MATCHING
# ==========================================================

def match_recalls(
    alerts,
    relationships,
    keys,
    matching_level,
):

    source = alerts[
        [
            "alert_id",
            "group_id",
            ALERT_DATE,
            *keys,
        ]
    ].copy()

    outcomes = relationships[
        [
            ID,
            RECALL_DATE,
            *keys,
        ]
    ].drop_duplicates()

    matched = source.merge(
        outcomes,
        on=keys,
        how="inner",
        validate="many_to_many",
    )

    matched["lead_days"] = (
        matched[RECALL_DATE]
        - matched[ALERT_DATE]
    ).dt.days

    # Previous recall history is distinct from
    # subsequent recall associations.

    prior = matched.loc[
        matched["lead_days"].lt(0)
    ].copy()

    same_day = matched.loc[
        matched["lead_days"].eq(0)
    ].copy()

    future = matched.loc[
        matched["lead_days"].between(1, 365)
    ].copy()

    future["matching_level"] = matching_level

    future = future.drop_duplicates(
        ["alert_id", ID]
    )

    require(
        future["lead_days"].between(1, 365).all(),
        "Invalid future recall timing",
    )

    require(
        not future.duplicated(
            ["alert_id", ID]
        ).any(),
        "Duplicate alert-campaign match",
    )

    nearest_prior = (
        prior.groupby("alert_id")[RECALL_DATE]
        .max()
    )

    nearest_future = (
        future.groupby("alert_id")["lead_days"]
        .min()
    )

    results = alerts.copy()

    results["previous_recall_date"] = (
        results["alert_id"].map(nearest_prior)
    )

    results["has_previous_matched_recall"] = (
        results["previous_recall_date"].notna()
    )

    results["same_day_recall"] = (
        results["alert_id"]
        .isin(same_day["alert_id"])
    )

    results["nearest_future_recall_days"] = (
        results["alert_id"]
        .map(nearest_future)
        .astype("Int32")
    )

    for horizon in HORIZONS:

        complete = (
            results[ALERT_DATE]
            + pd.to_timedelta(horizon, unit="D")
        ).le(OUTCOME_END)

        associated = (
            results["nearest_future_recall_days"]
            .le(horizon)
            .fillna(False)
        )

        results[f"complete_followup_{horizon}d"] = (
            complete
        )

        results[f"matched_recall_{horizon}d"] = (
            associated.astype("boolean")
            .where(complete, pd.NA)
        )

    print(
        f"[PASS] {matching_level} temporal matching"
    )

    return results, future


# ==========================================================
# VALIDATION INTEGRITY
# ==========================================================

def validate_matching(results, matches):

    require(
        len(results) == EXPECTED_ALERTS,
        "Alert result count mismatch",
    )

    require(
        results["alert_id"].is_unique,
        "Duplicate result alerts",
    )

    expected_censoring = {
        30: 0,
        90: 0,
        180: 0,
        365: 169,
    }

    for horizon in HORIZONS:

        complete = results[
            f"complete_followup_{horizon}d"
        ]

        associated = results[
            f"matched_recall_{horizon}d"
        ]

        require(
            int((~complete).sum())
            == expected_censoring[horizon],
            f"Unexpected censoring: {horizon} days",
        )

        require(
            associated.isna().eq(~complete).all(),
            "Censored outcome handling mismatch",
        )

        matched_ids = set(
            matches.loc[
                matches["lead_days"].le(horizon),
                "alert_id",
            ]
        )

        expected = (
            results["alert_id"].isin(matched_ids)
        )

        require(
            associated.loc[complete]
            .eq(expected.loc[complete]).all(),
            f"Association reconciliation failed: {horizon}",
        )

    require(
        matches[RECALL_DATE]
        .gt(matches[ALERT_DATE]).all(),
        "Nonpreceding alert in recall matches",
    )

    print("[PASS] Complete-followup denominators")
    print("[PASS] Strict temporal ordering")
    print("[PASS] Horizon association reconciliation")


# ==========================================================
# HORIZON METRICS
# ==========================================================

def create_horizon_metrics(
    primary,
    secondary,
):

    rows = []

    for level, data in [
        ("COMPONENT_FAMILY", primary),
        ("VEHICLE_COHORT", secondary),
    ]:

        for split in ["ALL", *SPLITS]:

            subset = (
                data if split == "ALL"
                else data.loc[
                    data["temporal_split"].eq(split)
                ]
            )

            for horizon in HORIZONS:

                row = {
                    "matching_level": level,
                    "temporal_split": split,
                    "horizon_days": horizon,
                }

                row.update(
                    metric_row(subset, horizon)
                )

                rows.append(row)

    return pd.DataFrame(rows)


# ==========================================================
# CAMPAIGN COVERAGE
# ==========================================================

def create_campaign_coverage(
    campaigns,
    primary_matches,
    secondary_matches,
):

    rows = []

    for level, matches, eligibility in [
        (
            "COMPONENT_FAMILY",
            primary_matches,
            "family_matching_eligible",
        ),
        (
            "VEHICLE_COHORT",
            secondary_matches,
            "cohort_matching_eligible",
        ),
    ]:

        for year in range(2020, 2026):

            year_campaigns = campaigns.loc[
                campaigns["recall_year"].eq(year)
            ]

            eligible = year_campaigns.loc[
                year_campaigns[eligibility]
            ]

            for horizon in HORIZONS:

                selected = matches.loc[
                    matches["lead_days"].le(horizon)
                    & matches[RECALL_DATE]
                    .dt.year.eq(year)
                ]

                matched_campaigns = (
                    selected[ID].nunique()
                )

                # Full lookback requires the entire
                # recall lookback window to be covered
                # by our possible alert dates.

                full_lookback = eligible.loc[
                    (
                        eligible[RECALL_DATE]
                        - pd.to_timedelta(
                            horizon, unit="D"
                        )
                    ).ge(pd.Timestamp("2020-02-01"))
                    & eligible[RECALL_DATE]
                    .le(pd.Timestamp("2025-01-02"))
                ]

                matched_full = (
                    selected.loc[
                        selected[ID].isin(
                            full_lookback[ID]
                        ),
                        ID,
                    ].nunique()
                )

                rows.append({
                    "matching_level": level,
                    "recall_year": year,
                    "horizon_days": horizon,
                    "total_campaigns": len(year_campaigns),
                    "matching_eligible_campaigns": len(eligible),
                    "campaigns_with_preceding_alert": (
                        matched_campaigns
                    ),
                    "all_campaign_coverage_pct": (
                        percentage(
                            matched_campaigns,
                            len(year_campaigns),
                        )
                    ),
                    "eligible_campaign_coverage_pct": (
                        percentage(
                            matched_campaigns,
                            len(eligible),
                        )
                    ),
                    "full_lookback_campaigns": len(
                        full_lookback
                    ),
                    "full_lookback_matched_campaigns": (
                        matched_full
                    ),
                    "full_lookback_coverage_pct": (
                        percentage(
                            matched_full,
                            len(full_lookback),
                        )
                    ),
                })

    return pd.DataFrame(rows)


# ==========================================================
# LEAD-TIME SUMMARY
# ==========================================================

def create_lead_time_summary(matches):

    rows = []

    for horizon in HORIZONS:

        selected = matches.loc[
            matches["lead_days"].le(horizon)
        ]

        # Each campaign contributes once to each
        # campaign-level lead-time statistic.

        campaign_leads = (
            selected.groupby(ID)["lead_days"]
            .agg(["min", "max"])
        )

        for label, values in [
            (
                "NEAREST_PRECEDING_ALERT",
                campaign_leads["min"],
            ),
            (
                "EARLIEST_ALERT_WITHIN_HORIZON",
                campaign_leads["max"],
            ),
        ]:

            rows.append({
                "horizon_days": horizon,
                "lead_time_definition": label,
                "matched_campaigns": len(values),
                "mean_lead_days": nullable_number(
                    values.mean()
                ),
                "median_lead_days": nullable_number(
                    values.median()
                ),
                "q25_lead_days": nullable_number(
                    values.quantile(0.25)
                ),
                "q75_lead_days": nullable_number(
                    values.quantile(0.75)
                ),
                "minimum_lead_days": nullable_number(
                    values.min()
                ),
                "maximum_lead_days": nullable_number(
                    values.max()
                ),
            })

    return pd.DataFrame(rows)


# ==========================================================
# PRIORITY AND SIGNAL ANALYSIS
# ==========================================================

def create_priority_summary(data):

    rows = []

    for split in ["ALL", *SPLITS]:

        subset = (
            data if split == "ALL"
            else data.loc[
                data["temporal_split"].eq(split)
            ]
        )

        for priority, group in subset.groupby(
            "priority_level"
        ):

            row = {
                "temporal_split": split,
                "priority_level": priority,
                "horizon_days": PRIMARY_HORIZON,
                "unique_groups": int(
                    group["group_id"].nunique()
                ),
                "mean_priority_score": float(
                    group["quality_priority_score"]
                    .mean()
                ),
            }

            row.update(
                metric_row(group, PRIMARY_HORIZON)
            )

            rows.append(row)

    return pd.DataFrame(rows)


def create_signal_summary(data):

    rows = []

    for split in ["ALL", *SPLITS]:

        subset = (
            data if split == "ALL"
            else data.loc[
                data["temporal_split"].eq(split)
            ]
        )

        for signal in SIGNALS:

            selected = subset.loc[
                subset[signal]
            ]

            row = {
                "temporal_split": split,
                "signal": signal,
                "horizon_days": PRIMARY_HORIZON,
            }

            row.update(
                metric_row(
                    selected,
                    PRIMARY_HORIZON,
                )
            )

            rows.append(row)

    return pd.DataFrame(rows)


# ==========================================================
# ALERT EPISODE CONSOLIDATION
# ==========================================================

def create_episodes(data, matches):

    ordered = data.sort_values(
        ["group_id", ALERT_DATE]
    ).copy()

    dates = ordered[ALERT_DATE]

    ordered["month_number"] = (
        dates.dt.year * 12
        + dates.dt.month
    )

    previous_month = (
        ordered.groupby("group_id")
        ["month_number"].shift(1)
    )

    ordered["new_episode"] = (
        previous_month.isna()
        | ordered["month_number"]
        .sub(previous_month).ne(1)
    )

    ordered["episode_number"] = (
        ordered.groupby("group_id")
        ["new_episode"].cumsum()
    )

    ordered["episode_id"] = (
        ordered["group_id"].astype(str)
        + "_E"
        + ordered["episode_number"].astype(str)
    )

    episodes = (
        ordered.groupby(
            "episode_id",
            as_index=False,
        )
        .agg(
            group_id=("group_id", "first"),
            make=("make", "first"),
            model=("model", "first"),
            model_year=("model_year", "first"),
            component_family=("component_family", "first"),
            episode_start=(ALERT_DATE, "min"),
            episode_end=(ALERT_DATE, "max"),
            alert_months=("alert_id", "size"),
            first_alert_id=("alert_id", "first"),
            temporal_split=("temporal_split", "first"),
            initial_priority_score=(
                "quality_priority_score", "first"
            ),
            initial_priority_level=(
                "priority_level", "first"
            ),
        )
    )

    require(
        int(episodes["alert_months"].sum())
        == len(data),
        "Episode alert reconciliation failed",
    )

    require(
        episodes["episode_id"].is_unique,
        "Duplicate episode IDs",
    )

    # Evaluate using the first alert date only.
    # Later alerts must not improve the initial
    # episode's retrospective prediction window.

    first_alerts = data.loc[
        data["alert_id"].isin(
            episodes["first_alert_id"]
        ),
        [
            "alert_id",
            "nearest_future_recall_days",
            "has_previous_matched_recall",
            *[
                f"complete_followup_{h}d"
                for h in HORIZONS
            ],
            *[
                f"matched_recall_{h}d"
                for h in HORIZONS
            ],
        ],
    ].rename(
        columns={
            "alert_id": "first_alert_id"
        }
    )

    episodes = episodes.merge(
        first_alerts,
        on="first_alert_id",
        how="left",
        validate="one_to_one",
    )

    rows = []

    for split in ["ALL", *SPLITS]:

        subset = (
            episodes if split == "ALL"
            else episodes.loc[
                episodes["temporal_split"].eq(split)
            ]
        )

        for horizon in HORIZONS:

            row = {
                "temporal_split": split,
                "horizon_days": horizon,
            }

            row.update(
                metric_row(subset, horizon)
            )

            rows.append(row)

    print("[PASS] Consecutive alert episode consolidation")
    print("[PASS] Episode-start outcome evaluation")

    return episodes, pd.DataFrame(rows)


# ==========================================================
# PREVIOUS RECALL HISTORY
# ==========================================================

def create_history_summary(data):

    rows = []

    for split in ["ALL", *SPLITS]:

        subset = (
            data if split == "ALL"
            else data.loc[
                data["temporal_split"].eq(split)
            ]
        )

        for previous, group in subset.groupby(
            "has_previous_matched_recall"
        ):

            row = {
                "temporal_split": split,
                "previous_matched_recall": bool(
                    previous
                ),
                "horizon_days": PRIMARY_HORIZON,
            }

            row.update(
                metric_row(
                    group,
                    PRIMARY_HORIZON,
                )
            )

            rows.append(row)

    return pd.DataFrame(rows)


# ==========================================================
# SYNTHETIC VALIDATION TESTS
# ==========================================================

def run_boundary_tests():

    alert_date = pd.Timestamp("2024-01-01")

    dates = pd.Series([
        alert_date - pd.Timedelta(days=1),
        alert_date,
        alert_date + pd.Timedelta(days=1),
        alert_date + pd.Timedelta(days=180),
        alert_date + pd.Timedelta(days=181),
    ])

    lead = (dates - alert_date).dt.days

    require(
        lead.between(1, 180).tolist()
        == [False, False, True, True, False],
        "Recall temporal boundary test failed",
    )

    require(
        (
            pd.Timestamp("2025-01-01")
            + pd.Timedelta(days=365)
        ) > OUTCOME_END,
        "Right censoring boundary test failed",
    )

    months = pd.Series(
        [24288, 24289, 24291, 24292]
    )

    new_episode = (
        months.shift().isna()
        | months.diff().ne(1)
    )

    require(
        new_episode.cumsum().tolist()
        == [1, 1, 2, 2],
        "Episode boundary test failed",
    )

    print("[PASS] Temporal boundary tests")
    print("[PASS] Right censoring test")
    print("[PASS] Episode boundary test")


# ==========================================================
# DOCUMENTATION
# ==========================================================

def write_methodology():

    METHODOLOGY_FILE.write_text(
        """# Retrospective Recall Validation

## Objective

Evaluate whether frozen quality investigation alerts
preceded subsequent NHTSA recall report receipt.

## Matching

Primary: make, model, model year and component family.

Secondary: make, model and model year.

A matching recall must occur strictly after the alert.

## Evaluation horizons

30, 90, 180 and 365 days.

The primary evaluation horizon is 180 days.

Alert-level association rates use observations with
complete calendar follow-up through December 31, 2025.

Campaign coverage uses unique recall campaign IDs.
Campaign coverage and alert association rates have
different denominators.

Full-lookback campaign coverage is reported separately.

## Lead time

Recall report receipt date minus alert availability date.

Each campaign contributes once to the nearest and
earliest preceding-alert lead-time summaries.

## Alert episodes

Consecutive alerted months for the same vehicle-component
group form one episode.

Episode outcomes are evaluated using the first alert date.

Episode duration and later alert counts are descriptive,
not information available at episode initiation.

## Historical recall context

Previous matching recalls are identified using strictly
earlier receipt dates from 2010 onwards.

Same-day recall matches are tracked separately.

## Limitations

Recall receipt is not the first defect discovery date.

A matching vehicle-component family does not establish
an identical mechanical defect.

Unmatched alerts are not necessarily false positives.

Repeated alerts and recalls can be statistically dependent.

Recall histories are left-truncated at 2010.

The source snapshot may contain retrospective revisions.

The observation-period holdout was not entirely unseen
during earlier descriptive analysis.

Results are retrospective association metrics, not
prospectively validated recall prediction probabilities.
""",
        encoding="utf-8",
    )


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():

    start = time.perf_counter()

    print("=" * 70)
    print("RETROSPECTIVE RECALL VALIDATION")
    print("=" * 70)

    (
        alerts,
        campaigns,
        relationships,
        cohorts,
    ) = load_inputs()

    run_boundary_tests()

    primary, primary_matches = match_recalls(
        alerts,
        relationships,
        GROUP_KEYS,
        "COMPONENT_FAMILY",
    )

    secondary, secondary_matches = match_recalls(
        alerts,
        cohorts,
        COHORT_KEYS,
        "VEHICLE_COHORT",
    )

    validate_matching(
        primary,
        primary_matches,
    )

    validate_matching(
        secondary,
        secondary_matches,
    )

    # A family match must also satisfy
    # the less restrictive cohort matching.

    for horizon in HORIZONS:

        family_match = (
            primary[f"matched_recall_{horizon}d"]
            .fillna(False)
        )

        cohort_match = (
            secondary[f"matched_recall_{horizon}d"]
            .fillna(False)
        )

        require(
            (~family_match | cohort_match).all(),
            "Family match absent from cohort matching",
        )

    horizon_summary = create_horizon_metrics(
        primary,
        secondary,
    )

    coverage = create_campaign_coverage(
        campaigns,
        primary_matches,
        secondary_matches,
    )

    lead_time = create_lead_time_summary(
        primary_matches
    )

    priority = create_priority_summary(
        primary
    )

    signals = create_signal_summary(
        primary
    )

    episodes, episode_summary = create_episodes(
        primary,
        primary_matches,
    )

    history = create_history_summary(
        primary
    )

    for horizon in HORIZONS:

        primary[
            f"cohort_matched_recall_{horizon}d"
        ] = secondary[
            f"matched_recall_{horizon}d"
        ]

    combined_matches = pd.concat(
        [primary_matches, secondary_matches],
        ignore_index=True,
    )

    require(
        not combined_matches.duplicated(
            [
                "matching_level",
                "alert_id",
                ID,
            ]
        ).any(),
        "Duplicate combined matching records",
    )

    combined_matches.to_parquet(
        MATCH_FILE,
        index=False,
    )

    primary.to_parquet(
        RESULT_FILE,
        index=False,
    )

    episodes.to_parquet(
        EPISODE_FILE,
        index=False,
    )

    horizon_summary.to_csv(
        HORIZON_FILE,
        index=False,
    )

    coverage.to_csv(
        CAMPAIGN_COVERAGE_FILE,
        index=False,
    )

    lead_time.to_csv(
        LEAD_TIME_FILE,
        index=False,
    )

    priority.to_csv(
        PRIORITY_FILE,
        index=False,
    )

    signals.to_csv(
        SIGNAL_FILE,
        index=False,
    )

    episode_summary.to_csv(
        EPISODE_SUMMARY_FILE,
        index=False,
    )

    history.to_csv(
        HISTORY_FILE,
        index=False,
    )

    write_methodology()

    primary_metrics = metric_row(
        primary,
        PRIMARY_HORIZON,
    )

    primary_180_matches = primary_matches.loc[
        primary_matches["lead_days"]
        .le(PRIMARY_HORIZON)
    ]

    report = {
        "pipeline_version": "1.0.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_alerts": len(primary),
        "unique_alert_groups": int(
            primary["group_id"].nunique()
        ),
        "total_alert_episodes": len(episodes),
        "primary_horizon_days": PRIMARY_HORIZON,
        "evaluation_horizons_days": HORIZONS,
        "outcome_cutoff": "2025-12-31",
        "primary_matching_keys": GROUP_KEYS,
        "secondary_matching_keys": COHORT_KEYS,
        "primary_180_day_metrics": primary_metrics,
        "primary_180_day_unique_campaigns": int(
            primary_180_matches[ID].nunique()
        ),
        "primary_180_day_alert_campaign_pairs": len(
            primary_180_matches
        ),
        "alerts_with_previous_matched_recall": int(
            primary["has_previous_matched_recall"]
            .sum()
        ),
        "alerts_with_same_day_recall": int(
            primary["same_day_recall"].sum()
        ),
        "primary_episode_metrics": metric_row(
            episodes,
            PRIMARY_HORIZON,
        ),
        "primary_365_day_censored_alerts": int(
            (
                ~primary["complete_followup_365d"]
            ).sum()
        ),
        "frozen_risk_scores_modified": False,
        "thresholds_recalibrated": False,
        "weights_recalibrated": False,
        "machine_learning_models_trained": False,
        "execution_seconds": round(
            time.perf_counter() - start,
            3,
        ),
        "file_sha256": {
            path.relative_to(ROOT).as_posix():
                sha256_file(path)
            for path in [
                ALERT_FILE,
                CAMPAIGN_FILE,
                RELATIONSHIP_FILE,
                COHORT_FILE,
                PREPARATION_REPORT,
                *[
                    path for path in OUTPUTS
                    if path != REPORT_FILE
                ],
                Path(__file__).resolve(),
            ]
        },
        "limitations": [
            "Matching does not establish identical defects.",
            "No prospective prediction validation.",
            "Recall report receipt is not first discovery.",
            "Unmatched alerts are not confirmed false positives.",
            "Historical recall context begins in 2010.",
            "Source revisions remain possible.",
            "Repeated observations may be dependent.",
        ],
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
    print("RETROSPECTIVE VALIDATION SUMMARY")
    print("=" * 70)

    print("\nPRIMARY 180-DAY RESULTS")

    print(
        json.dumps(
            primary_metrics,
            indent=4,
        )
    )

    print(
        "\nUnique matched recall campaigns:",
        report["primary_180_day_unique_campaigns"],
    )

    print(
        "Total alert episodes:",
        len(episodes),
    )

    print("\nHORIZON COMPARISON")

    print(
        horizon_summary.loc[
            horizon_summary["temporal_split"].eq("ALL")
        ].to_string(index=False)
    )

    print("\nPRIORITY ASSOCIATIONS")

    print(
        priority.loc[
            priority["temporal_split"].eq("ALL")
        ].to_string(index=False)
    )

    print("\nSIGNAL ASSOCIATIONS")

    print(
        signals.loc[
            signals["temporal_split"].eq("ALL")
        ].to_string(index=False)
    )

    print("\nLEAD-TIME SUMMARY")

    print(
        lead_time.to_string(index=False)
    )

    print("\nEPISODE VALIDATION")

    print(
        episode_summary.loc[
            episode_summary["temporal_split"].eq("ALL")
        ].to_string(index=False)
    )

    print("\nPREVIOUS RECALL HISTORY")

    print(
        history.loc[
            history["temporal_split"].eq("ALL")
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

    print("\n[PASS] Strict alert-recall temporal ordering")
    print("[PASS] Right censoring handling")
    print("[PASS] Episode consolidation")
    print("[PASS] Campaign deduplication")
    print("[PASS] Frozen risk scores preserved")

    print("\nRETROSPECTIVE RECALL VALIDATION COMPLETED")

    print(
        "Results represent historical recall associations, "
        "not confirmed defect prediction accuracy."
    )


if __name__ == "__main__":
    main()