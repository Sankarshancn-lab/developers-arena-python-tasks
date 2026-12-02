"""
Automotive Quality Risk Intelligence.

Monthly vehicle-component complaint aggregation.

Version: 1.0.0

Creates a dynamic monthly observation panel using:

    make
    model
    model_year
    component_family
    availability_month

Only eligible vehicle-component relationships are included.

Monthly panels start at the first observed complaint for
each group and continue through December 2024.

Zero complaint months indicate no observed reports,
not an absence of automotive defects.
"""

import hashlib
import json
import re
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

PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

DOCS_DIR = PROJECT_ROOT / "docs"

INPUT_FILE = (
    PROCESSED_DIR / "complaint_family_analytics.parquet"
)

PANEL_FILE = (
    PROCESSED_DIR / "monthly_vehicle_component_panel.parquet"
)

GROUP_FILE = (
    PROCESSED_DIR / "vehicle_component_group_summary.parquet"
)

MONTHLY_SUMMARY_FILE = (
    REPORTS_DIR / "monthly_aggregation_summary.csv"
)

COVERAGE_FILE = (
    REPORTS_DIR / "vehicle_component_coverage.csv"
)

REPORT_FILE = (
    REPORTS_DIR / "monthly_aggregation_report.json"
)

METHODOLOGY_FILE = (
    DOCS_DIR / "temporal_analysis_methodology.md"
)

START_MONTH = pd.Period("2020-01", freq="M")

END_MONTH = pd.Period("2024-12", freq="M")

START_DATE = pd.Timestamp("2020-01-01")

END_DATE = pd.Timestamp("2024-12-31")

EXPECTED_RELATIONSHIPS = 405146

EXPECTED_COMPLAINTS = 290950

EXPECTED_COMPONENT_ELIGIBLE = 364096

EXPECTED_MONTHS = 60

GROUP_KEYS = [
    "make",
    "model",
    "model_year",
    "component_family",
]

PLACEHOLDERS = {
    "",
    "UNKNOWN",
    "UNSPECIFIED",
    "NOT AVAILABLE",
    "NOT APPLICABLE",
    "NONE",
    "NULL",
    "NAN",
    "<NA>",
    "N/A",
    "NA",
    "OTHER",
    "UNDEFINED",
    "NOT PROVIDED",
    "UNIDENTIFIED",
}

REQUIRED_COLUMNS = [
    "complaint_id",
    "make",
    "model",
    "model_year",
    "component_family",
    "component_match_eligible",
    "complaint_received_date",
    "availability_date",
    "availability_month",
    "reported_crash",
    "reported_fire",
    "reported_injuries",
    "reported_deaths",
    "reported_severe_outcome",
]

COUNT_COLUMNS = [
    "complaint_count",
    "known_severity_count",
    "severe_complaint_count",
    "known_crash_count",
    "crash_complaint_count",
    "known_fire_count",
    "fire_complaint_count",
    "known_injury_count",
    "injury_complaint_count",
    "known_fatal_count",
    "fatal_complaint_count",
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


def normalize_label(series):

    return (
        series.astype("string")
        .str.strip()
        .str.replace(
            r"\s+",
            " ",
            regex=True,
        )
        .str.upper()
    )


def valid_label(series):

    return (
        series.notna()
        & ~series.isin(PLACEHOLDERS)
    )


def safe_percentage(numerator, denominator):

    if denominator == 0:
        return None

    return round(
        100 * numerator / denominator,
        6,
    )


def percentage_series(numerator, denominator):

    return (
        numerator.astype(float)
        .div(
            denominator.replace(0, np.nan)
        )
        .mul(100)
    )


def group_identifier(values):

    payload = json.dumps(
        [
            str(values[0]),
            str(values[1]),
            int(values[2]),
            str(values[3]),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()[:24]


def write_json(path, content):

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
# INPUT VALIDATION
# ==========================================================

def load_inputs():

    require(
        INPUT_FILE.is_file(),
        f"Missing input: {INPUT_FILE}",
    )

    parquet = pq.ParquetFile(INPUT_FILE)

    require(
        parquet.metadata.num_rows
        == EXPECTED_RELATIONSHIPS,
        "Unexpected input relationship count",
    )

    require(
        set(REQUIRED_COLUMNS).issubset(
            parquet.schema_arrow.names
        ),
        "Required input columns missing",
    )

    for path in [
        PANEL_FILE,
        GROUP_FILE,
        MONTHLY_SUMMARY_FILE,
        COVERAGE_FILE,
        REPORT_FILE,
        METHODOLOGY_FILE,
    ]:

        require(
            not path.exists(),
            f"Output already exists: {path}",
        )

    data = pd.read_parquet(
        INPUT_FILE,
        columns=REQUIRED_COLUMNS,
    )

    require(
        data["complaint_id"].notna().all(),
        "Missing complaint IDs",
    )

    require(
        data["complaint_id"].nunique()
        == EXPECTED_COMPLAINTS,
        "Unexpected unique complaint count",
    )

    require(
        not data.duplicated(
            ["complaint_id", "component_family"]
        ).any(),
        "Duplicate complaint-family relationships",
    )

    require(
        data["component_match_eligible"]
        .notna().all(),
        "Missing component eligibility",
    )

    require(
        int(data["component_match_eligible"].sum())
        == EXPECTED_COMPONENT_ELIGIBLE,
        "Unexpected component-eligible count",
    )

    require(
        data["availability_date"].notna().all(),
        "Missing availability dates",
    )

    require(
        data["availability_date"].between(
            START_DATE,
            END_DATE,
        ).all(),
        "Availability date outside study period",
    )

    require(
        data["complaint_received_date"].notna().all(),
        "Missing complaint receipt dates",
    )

    require(
        data["availability_date"].ge(
            data["complaint_received_date"]
        ).all(),
        "Availability date precedes complaint receipt",
    )

    expected_month = (
        data["availability_date"]
        .dt.to_period("M")
        .astype(str)
    )

    require(
        data["availability_month"]
        .eq(expected_month).all(),
        "Availability month mismatch",
    )

    require(
        data["availability_month"].nunique()
        == EXPECTED_MONTHS,
        "Unexpected monthly coverage",
    )

    for column in [
        "reported_crash",
        "reported_fire",
        "reported_severe_outcome",
    ]:

        known = data[column].dropna()

        require(
            known.isin([0, 1]).all(),
            f"Invalid binary values: {column}",
        )

    for column in [
        "reported_injuries",
        "reported_deaths",
    ]:

        require(
            data[column].dropna().ge(0).all(),
            f"Negative count: {column}",
        )

    print("[PASS] Input schema verified")

    print("[PASS] Complaint counts verified")

    print("[PASS] Component relationship uniqueness")

    print("[PASS] Date availability consistency")

    print("[PASS] All 60 study months represented")

    print("[PASS] Severity indicator validity")

    print("[PASS] Output overwrite protection")

    return data


# ==========================================================
# ELIGIBILITY FILTERING
# ==========================================================

def prepare_eligible_relationships(data):

    data = data.copy()

    for column in [
        "make",
        "model",
        "component_family",
    ]:

        data[column] = normalize_label(
            data[column]
        )

    model_year = pd.to_numeric(
        data["model_year"],
        errors="coerce",
    )

    valid_year = (
        model_year.notna()
        & model_year.between(1886, 2027)
        & model_year.mod(1).eq(0)
    ).fillna(False)

    valid_make = valid_label(
        data["make"]
    )

    valid_model = valid_label(
        data["model"]
    )

    valid_family = valid_label(
        data["component_family"]
    )

    component_eligible = (
        data["component_match_eligible"]
        .eq(True)
    )

    # Mutually exclusive sequential exclusion reasons.

    conditions = [
        ~component_eligible,
        ~valid_make,
        ~valid_model,
        ~valid_year,
        ~valid_family,
    ]

    reasons = [
        "COMPONENT_NOT_MATCHABLE",
        "INVALID_MAKE",
        "INVALID_MODEL",
        "INVALID_MODEL_YEAR",
        "INVALID_COMPONENT_FAMILY",
    ]

    status = pd.Series(
        "ELIGIBLE",
        index=data.index,
        dtype="string",
    )

    for condition, reason in zip(
        conditions,
        reasons,
    ):

        mask = (
            status.eq("ELIGIBLE")
            & condition
        ).fillna(False)

        status.loc[mask] = reason

    data["aggregation_status"] = status

    exclusion_counts = {
        str(key): int(value)
        for key, value in status.value_counts().items()
    }

    eligible = data[
        status.eq("ELIGIBLE")
    ].copy()

    eligible["model_year"] = (
        model_year.loc[eligible.index]
        .astype("int32")
    )

    eligible["month"] = (
        eligible["availability_date"]
        .dt.to_period("M")
    )

    before_deduplication = len(eligible)

    eligible = eligible.drop_duplicates(
        ["complaint_id", *GROUP_KEYS]
    ).copy()

    normalization_duplicates = (
        before_deduplication - len(eligible)
    )

    require(
        not eligible.duplicated(
            ["complaint_id", *GROUP_KEYS]
        ).any(),
        "Duplicate eligible complaint-group relationships",
    )

    require(
        len(eligible) > 0,
        "No eligible relationships",
    )

    # Complaint-level outcomes are converted to explicit
    # known and positive indicators.

    for source, prefix in [
        ("reported_severe_outcome", "severity"),
        ("reported_crash", "crash"),
        ("reported_fire", "fire"),
        ("reported_injuries", "injury"),
        ("reported_deaths", "fatal"),
    ]:

        eligible[f"{prefix}_known"] = (
            eligible[source].notna().astype("int8")
        )

        eligible[f"{prefix}_positive"] = (
            eligible[source].gt(0)
            .fillna(False)
            .astype("int8")
        )

    require(
        sum(exclusion_counts.values()) == len(data),
        "Eligibility counts do not reconcile",
    )

    print("\nELIGIBILITY RESULTS")

    for status_name, count in exclusion_counts.items():

        print(
            f"{status_name}: {count:,}"
        )

    print(
        "Normalization duplicates removed:",
        f"{normalization_duplicates:,}",
    )

    print(
        "Eligible relationships:",
        f"{len(eligible):,}",
    )

    print(
        "Unique eligible complaints:",
        f"{eligible['complaint_id'].nunique():,}",
    )

    return (
        eligible,
        exclusion_counts,
        normalization_duplicates,
    )


# ==========================================================
# VEHICLE-COMPONENT GROUP REGISTRY
# ==========================================================

def create_group_registry(eligible):

    groups = (
        eligible.groupby(
            GROUP_KEYS,
            sort=True,
            observed=True,
            as_index=False,
        )
        .agg(
            first_observed_month=("month", "min"),
            last_observed_month=("month", "max"),
            total_complaints=("complaint_id", "nunique"),
            total_severe_complaints=(
                "severity_positive",
                "sum",
            ),
        )
    )

    groups["group_id"] = [
        group_identifier(values)
        for values in groups[GROUP_KEYS]
        .itertuples(index=False, name=None)
    ]

    require(
        groups["group_id"].is_unique,
        "Group identifier collision",
    )

    require(
        not groups.duplicated(
            GROUP_KEYS
        ).any(),
        "Duplicate vehicle-component groups",
    )

    eligible = eligible.merge(
        groups[
            [*GROUP_KEYS, "group_id"]
        ],
        on=GROUP_KEYS,
        how="left",
        validate="many_to_one",
    )

    require(
        eligible["group_id"].notna().all(),
        "Unassigned vehicle-component group",
    )

    require(
        int(groups["total_complaints"].sum())
        == len(eligible),
        "Group complaint counts do not reconcile",
    )

    print("\nGROUP REGISTRY")

    print(
        "Unique vehicle-component groups:",
        f"{len(groups):,}",
    )

    print(
        "Unique vehicle makes:",
        f"{groups['make'].nunique():,}",
    )

    print(
        "Unique make-model combinations:",
        f"{groups[['make', 'model']].drop_duplicates().shape[0]:,}",
    )

    print(
        "Component families:",
        groups["component_family"].nunique(),
    )

    return eligible, groups


# ==========================================================
# OBSERVED MONTHLY AGGREGATION
# ==========================================================

def aggregate_observed_months(eligible):

    observed = (
        eligible.groupby(
            ["group_id", "month"],
            observed=True,
            as_index=False,
        )
        .agg(
            complaint_count=(
                "complaint_id",
                "nunique",
            ),
            known_severity_count=(
                "severity_known",
                "sum",
            ),
            severe_complaint_count=(
                "severity_positive",
                "sum",
            ),
            known_crash_count=(
                "crash_known",
                "sum",
            ),
            crash_complaint_count=(
                "crash_positive",
                "sum",
            ),
            known_fire_count=(
                "fire_known",
                "sum",
            ),
            fire_complaint_count=(
                "fire_positive",
                "sum",
            ),
            known_injury_count=(
                "injury_known",
                "sum",
            ),
            injury_complaint_count=(
                "injury_positive",
                "sum",
            ),
            known_fatal_count=(
                "fatal_known",
                "sum",
            ),
            fatal_complaint_count=(
                "fatal_positive",
                "sum",
            ),
        )
    )

    require(
        not observed.duplicated(
            ["group_id", "month"]
        ).any(),
        "Duplicate observed group-month rows",
    )

    require(
        int(observed["complaint_count"].sum())
        == len(eligible),
        "Observed monthly totals do not reconcile",
    )

    require(
        observed["complaint_count"].gt(0).all(),
        "Observed aggregation contains empty months",
    )

    print(
        "\nObserved group-month combinations:",
        f"{len(observed):,}",
    )

    return observed


# ==========================================================
# DYNAMIC MONTHLY PANEL
# ==========================================================

def create_monthly_panel(groups, observed):

    # Vectorized expansion from first observed month
    # through the end of the study period.

    first_ordinals = (
        groups["first_observed_month"]
        .astype("int64")
        .to_numpy()
    )

    end_ordinal = END_MONTH.ordinal

    lengths = (
        end_ordinal - first_ordinals + 1
    ).astype(np.int64)

    require(
        np.all(lengths > 0),
        "Invalid group observation lengths",
    )

    total_rows = int(lengths.sum())

    require(
        total_rows <= len(groups) * EXPECTED_MONTHS,
        "Panel exceeds maximum possible row count",
    )

    repeated_indices = np.repeat(
        np.arange(len(groups)),
        lengths,
    )

    group_offsets = (
        np.cumsum(lengths) - lengths
    )

    within_group_month = (
        np.arange(total_rows)
        - np.repeat(
            group_offsets,
            lengths,
        )
    )

    month_ordinals = (
        np.repeat(
            first_ordinals,
            lengths,
        )
        + within_group_month
    )

    panel = pd.DataFrame({
        "group_id": groups["group_id"]
        .to_numpy()[repeated_indices],
        "month": pd.PeriodIndex.from_ordinals(
            month_ordinals,
            freq="M",
        ),
        "months_since_first_observation": (
            within_group_month.astype(np.int16)
        ),
    })

    panel = panel.merge(
        observed,
        on=["group_id", "month"],
        how="left",
        validate="one_to_one",
    )

    for column in COUNT_COLUMNS:

        panel[column] = (
            panel[column]
            .fillna(0)
            .astype("int32")
        )

    panel = panel.merge(
        groups[
            [
                "group_id",
                *GROUP_KEYS,
                "first_observed_month",
            ]
        ],
        on="group_id",
        how="left",
        validate="many_to_one",
    )

    panel["is_zero_complaint_month"] = (
        panel["complaint_count"].eq(0)
    )

    panel["has_reported_severe_complaint"] = (
        panel["severe_complaint_count"].gt(0)
    )

    panel["severe_share_pct"] = percentage_series(
        panel["severe_complaint_count"],
        panel["known_severity_count"],
    )

    panel["month_start"] = (
        panel["month"]
        .dt.to_timestamp(how="start")
    )

    panel["month_end"] = (
        panel["month"]
        .dt.to_timestamp(how="end")
        .dt.normalize()
    )

    # A completed calendar-month signal cannot be
    # considered available before the next month.

    panel["alert_available_date"] = (
        panel["month_end"]
        + pd.Timedelta(days=1)
    )

    panel["availability_month"] = (
        panel["month"].astype(str)
    )

    panel["calendar_year"] = (
        panel["month_start"]
        .dt.year.astype("int16")
    )

    panel["calendar_month"] = (
        panel["month_start"]
        .dt.month.astype("int8")
    )

    panel["temporal_split"] = np.select(
        [
            panel["calendar_year"].le(2022),
            panel["calendar_year"].eq(2023),
        ],
        [
            "DEVELOPMENT",
            "VALIDATION",
        ],
        default="HOLDOUT",
    )

    panel["first_observed_month"] = (
        panel["first_observed_month"]
        .astype(str)
    )

    panel = panel.drop(
        columns=["month"]
    )

    panel = panel.sort_values(
        ["group_id", "month_start"],
        kind="stable",
    ).reset_index(drop=True)

    ordered_columns = [
        "group_id",
        *GROUP_KEYS,
        "availability_month",
        "month_start",
        "month_end",
        "alert_available_date",
        "calendar_year",
        "calendar_month",
        "temporal_split",
        "first_observed_month",
        "months_since_first_observation",
        *COUNT_COLUMNS,
        "severe_share_pct",
        "is_zero_complaint_month",
        "has_reported_severe_complaint",
    ]

    return panel[ordered_columns]


# ==========================================================
# GROUP-LEVEL DESCRIPTIVE SUMMARY
# ==========================================================

def create_group_summary(groups, panel):

    summary = (
        panel.groupby(
            "group_id",
            as_index=False,
        )
        .agg(
            observation_months=(
                "availability_month",
                "size",
            ),
            zero_complaint_months=(
                "is_zero_complaint_month",
                "sum",
            ),
            panel_total_complaints=(
                "complaint_count",
                "sum",
            ),
            known_severity_count=(
                "known_severity_count",
                "sum",
            ),
            panel_severe_complaints=(
                "severe_complaint_count",
                "sum",
            ),
            mean_monthly_complaints=(
                "complaint_count",
                "mean",
            ),
            peak_monthly_complaints=(
                "complaint_count",
                "max",
            ),
        )
    )

    result = groups.merge(
        summary,
        on="group_id",
        validate="one_to_one",
    )

    require(
        result["total_complaints"].eq(
            result["panel_total_complaints"]
        ).all(),
        "Group-level complaint reconciliation failed",
    )

    require(
        result["total_severe_complaints"].eq(
            result["panel_severe_complaints"]
        ).all(),
        "Group-level severity reconciliation failed",
    )

    result["active_complaint_months"] = (
        result["observation_months"]
        - result["zero_complaint_months"]
    )

    result["zero_month_share_pct"] = percentage_series(
        result["zero_complaint_months"],
        result["observation_months"],
    )

    result["reported_severe_share_pct"] = (
        percentage_series(
            result["total_severe_complaints"],
            result["known_severity_count"],
        )
    )

    result["first_observed_month"] = (
        result["first_observed_month"].astype(str)
    )

    result["last_observed_month"] = (
        result["last_observed_month"].astype(str)
    )

    result = result.drop(
        columns=[
            "panel_total_complaints",
            "panel_severe_complaints",
        ]
    )

    return result.sort_values(
        [
            "total_complaints",
            "total_severe_complaints",
        ],
        ascending=False,
    ).reset_index(drop=True)


# ==========================================================
# MONTHLY COVERAGE REPORT
# ==========================================================

def create_monthly_summary(data, eligible, panel):

    all_monthly = (
        data.groupby("availability_month")
        ["complaint_id"]
        .nunique()
        .rename("all_unique_complaints")
    )

    eligible_monthly = (
        eligible.groupby("availability_month")
        ["complaint_id"]
        .nunique()
        .rename("eligible_unique_complaints")
    )

    monthly_panel = (
        panel.groupby(
            "availability_month"
        )
        .agg(
            observed_vehicle_component_groups=(
                "group_id",
                "nunique",
            ),
            zero_complaint_groups=(
                "is_zero_complaint_month",
                "sum",
            ),
            complaint_group_relationships=(
                "complaint_count",
                "sum",
            ),
            severe_group_relationships=(
                "severe_complaint_count",
                "sum",
            ),
            known_severity_relationships=(
                "known_severity_count",
                "sum",
            ),
        )
    )

    months = pd.period_range(
        START_MONTH,
        END_MONTH,
        freq="M",
    ).astype(str)

    result = pd.DataFrame(
        index=pd.Index(
            months,
            name="availability_month",
        )
    )

    result = (
        result.join(all_monthly)
        .join(eligible_monthly)
        .join(monthly_panel)
        .fillna(0)
        .reset_index()
    )

    count_columns = [
        column
        for column in result.columns
        if column != "availability_month"
    ]

    result[count_columns] = (
        result[count_columns].astype("int64")
    )

    result["active_complaint_groups"] = (
        result["observed_vehicle_component_groups"]
        - result["zero_complaint_groups"]
    )

    result["eligible_complaint_coverage_pct"] = (
        percentage_series(
            result["eligible_unique_complaints"],
            result["all_unique_complaints"],
        )
    )

    result["reported_severe_relationship_share_pct"] = (
        percentage_series(
            result["severe_group_relationships"],
            result["known_severity_relationships"],
        )
    )

    return result


# ==========================================================
# GROUP COVERAGE REPORT
# ==========================================================

def create_group_coverage(group_summary):

    total_groups = len(group_summary)

    conditions = {
        "ALL_GROUPS": pd.Series(
            True,
            index=group_summary.index,
        ),
        "ONE_COMPLAINT_ONLY": (
            group_summary["total_complaints"].eq(1)
        ),
        "AT_LEAST_5_COMPLAINTS": (
            group_summary["total_complaints"].ge(5)
        ),
        "AT_LEAST_10_COMPLAINTS": (
            group_summary["total_complaints"].ge(10)
        ),
        "AT_LEAST_20_COMPLAINTS": (
            group_summary["total_complaints"].ge(20)
        ),
        "AT_LEAST_50_COMPLAINTS": (
            group_summary["total_complaints"].ge(50)
        ),
        "AT_LEAST_6_OBSERVATION_MONTHS": (
            group_summary["observation_months"].ge(6)
        ),
        "AT_LEAST_12_OBSERVATION_MONTHS": (
            group_summary["observation_months"].ge(12)
        ),
        "AT_LEAST_24_OBSERVATION_MONTHS": (
            group_summary["observation_months"].ge(24)
        ),
        "AT_LEAST_6_ACTIVE_COMPLAINT_MONTHS": (
            group_summary["active_complaint_months"].ge(6)
        ),
        "AT_LEAST_12_ACTIVE_COMPLAINT_MONTHS": (
            group_summary["active_complaint_months"].ge(12)
        ),
    }

    rows = []

    for category, condition in conditions.items():

        selected = group_summary.loc[condition]

        rows.append({
            "coverage_category": category,
            "vehicle_component_groups": len(selected),
            "group_share_pct": safe_percentage(
                len(selected),
                total_groups,
            ),
            "complaint_relationships": int(
                selected["total_complaints"].sum()
            ),
        })

    return pd.DataFrame(rows)


# ==========================================================
# OUTPUT INTEGRITY VALIDATION
# ==========================================================

def validate_outputs(
    data,
    eligible,
    observed,
    panel,
    group_summary,
    monthly_summary,
):

    require(
        panel["group_id"].notna().all(),
        "Missing panel group IDs",
    )

    require(
        not panel.duplicated(
            ["group_id", "availability_month"]
        ).any(),
        "Duplicate panel group-month rows",
    )

    require(
        panel[COUNT_COLUMNS]
        .notna().all().all(),
        "Missing monthly count values",
    )

    require(
        panel[COUNT_COLUMNS]
        .ge(0).all().all(),
        "Negative monthly count values",
    )

    require(
        int(panel["complaint_count"].sum())
        == len(eligible),
        "Panel complaint totals do not reconcile",
    )

    require(
        panel["is_zero_complaint_month"].eq(
            panel["complaint_count"].eq(0)
        ).all(),
        "Zero-month classification mismatch",
    )

    require(
        int(
            (~panel["is_zero_complaint_month"]).sum()
        ) == len(observed),
        "Observed month count mismatch",
    )

    require(
        panel["severe_complaint_count"].le(
            panel["known_severity_count"]
        ).all(),
        "Severe count exceeds known severity count",
    )

    for known, positive in [
        (
            "known_severity_count",
            "severe_complaint_count",
        ),
        (
            "known_crash_count",
            "crash_complaint_count",
        ),
        (
            "known_fire_count",
            "fire_complaint_count",
        ),
        (
            "known_injury_count",
            "injury_complaint_count",
        ),
        (
            "known_fatal_count",
            "fatal_complaint_count",
        ),
    ]:

        require(
            panel[known].le(
                panel["complaint_count"]
            ).all(),
            f"{known} exceeds complaint count",
        )

        require(
            panel[positive].le(
                panel[known]
            ).all(),
            f"{positive} exceeds known count",
        )

    require(
        panel.loc[
            panel["known_severity_count"].eq(0),
            "severe_share_pct",
        ].isna().all(),
        "Undefined severity shares should be missing",
    )

    require(
        panel["severe_share_pct"].dropna()
        .between(0, 100).all(),
        "Invalid severity percentage",
    )

    require(
        panel["alert_available_date"].gt(
            panel["month_end"]
        ).all(),
        "Alert availability precedes completed month",
    )

    require(
        panel["month_start"].ge(
            START_DATE
        ).all(),
        "Panel precedes study start",
    )

    require(
        panel["month_end"].le(
            END_DATE
        ).all(),
        "Panel exceeds study end",
    )

    require(
        panel["availability_month"].ge(
            panel["first_observed_month"]
        ).all(),
        "Panel begins before first observation",
    )

    first_rows = (
        panel.groupby("group_id")
        .head(1)
    )

    require(
        first_rows["complaint_count"].gt(0).all(),
        "Group history begins without an observation",
    )

    require(
        first_rows["months_since_first_observation"]
        .eq(0).all(),
        "Group history index does not begin at zero",
    )

    month_differences = (
        panel.groupby("group_id")
        ["months_since_first_observation"]
        .diff()
        .dropna()
    )

    require(
        month_differences.eq(1).all(),
        "Noncontinuous group observation history",
    )

    last_rows = (
        panel.groupby("group_id")
        .tail(1)
    )

    require(
        last_rows["availability_month"]
        .eq(str(END_MONTH)).all(),
        "Group panel does not reach study end",
    )

    require(
        len(group_summary)
        == panel["group_id"].nunique(),
        "Group summary count mismatch",
    )

    require(
        int(
            group_summary[
                "observation_months"
            ].sum()
        ) == len(panel),
        "Group observation counts do not reconcile",
    )

    require(
        len(monthly_summary) == EXPECTED_MONTHS,
        "Monthly summary is incomplete",
    )

    require(
        int(
            monthly_summary[
                "all_unique_complaints"
            ].sum()
        ) == data["complaint_id"].nunique(),
        "Global complaint totals do not reconcile",
    )

    require(
        int(
            monthly_summary[
                "eligible_unique_complaints"
            ].sum()
        ) == eligible["complaint_id"].nunique(),
        "Eligible unique complaints do not reconcile",
    )

    require(
        int(
            monthly_summary[
                "complaint_group_relationships"
            ].sum()
        ) == len(eligible),
        "Monthly relationship totals do not reconcile",
    )

    source_indicators = {
        "known_severity_count": "severity_known",
        "severe_complaint_count": "severity_positive",
        "known_crash_count": "crash_known",
        "crash_complaint_count": "crash_positive",
        "known_fire_count": "fire_known",
        "fire_complaint_count": "fire_positive",
        "known_injury_count": "injury_known",
        "injury_complaint_count": "injury_positive",
        "known_fatal_count": "fatal_known",
        "fatal_complaint_count": "fatal_positive",
    }

    for target, source in source_indicators.items():

        require(
            int(panel[target].sum())
            == int(eligible[source].sum()),
            f"Outcome reconciliation failed: {target}",
        )

    print("\nINTEGRITY VALIDATION")

    print("[PASS] Group-month uniqueness")

    print("[PASS] Complaint count reconciliation")

    print("[PASS] Outcome count reconciliation")

    print("[PASS] Valid severity denominators")

    print("[PASS] Zero-month consistency")

    print("[PASS] Continuous group histories")

    print("[PASS] First observation boundaries")

    print("[PASS] Alert availability timing")

    print("[PASS] Monthly and group summary reconciliation")


# ==========================================================
# METHODOLOGY DOCUMENTATION
# ==========================================================

def write_methodology():

    content = """# Temporal Analysis Methodology

## Objective

Identify emerging patterns in vehicle-component complaint
reporting activity using historical monthly observations.

## Study period

January 2020 through December 2024.

## Analytical unit

A vehicle-component group is defined by normalized vehicle
make, model, model year and harmonized component family.

Each complaint is counted once within a group. A complaint
may belong to multiple component families, so counts summed
across groups are complaint-group relationships rather than
unique complaints.

## Availability timing

Monthly aggregation uses the availability date constructed
during data cleaning as the later of complaint receipt and
record addition dates.

A completed monthly signal becomes eligible for evaluation
on the first calendar day of the following month.

For conservative recall comparisons, an alert must precede
the recall report receipt date.

Availability dates are historical proxies. The available
dataset does not reconstruct every historical source revision.

## Eligibility

The primary panel requires a matchable component family,
non-placeholder vehicle make and model, and valid model year.

Groups are not selected based on future recall occurrence.

## Dynamic observation panel

Each group begins in its first observed complaint month and
continues through December 2024. Months without observed
complaints are explicitly represented by zero counts.

Months preceding the first observed complaint are excluded.

Zero counts indicate no observed complaint reports in the
source, not absence of mechanical problems.

## Severity

Severe complaints report at least one crash, fire, injury
or fatality according to the cleaned source indicators.

Severity shares use complaints with known severity values.
A zero denominator produces a missing percentage.

## Temporal partitions

- Development: 2020–2022.
- Validation: 2023.
- Temporal holdout: 2024.

These are calendar partitions, not evidence of independent
blind testing. Aggregate historical patterns have already
been inspected during exploratory analysis.

## Subsequent risk modeling requirements

Rolling baselines must use prior months only.

Group eligibility for an alert must depend only on information
available by the alert date.

Full-period group summaries must not be used to select or
score historical alerts.

Recall outcomes, future complaint counts and NLP symptom
features must not enter the primary risk score.

## Limitations

Complaint counts are reporting activity, not exposure-adjusted
vehicle failure rates.

Complaint histories are left-truncated at January 2020.

Historical source revisions and changes in reporting behavior
may influence observed trends.

The panel cannot determine when a vehicle was introduced,
sold, retired or no longer exposed to use.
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
    print("MONTHLY VEHICLE-COMPONENT COMPLAINT AGGREGATION")
    print("=" * 75)

    data = load_inputs()

    (
        eligible,
        exclusions,
        duplicates_removed,
    ) = prepare_eligible_relationships(data)

    eligible, groups = create_group_registry(
        eligible
    )

    observed = aggregate_observed_months(
        eligible
    )

    print("\nBUILDING DYNAMIC MONTHLY PANEL")

    panel = create_monthly_panel(
        groups,
        observed,
    )

    print(
        "Panel rows:",
        f"{len(panel):,}",
    )

    group_summary = create_group_summary(
        groups,
        panel,
    )

    monthly_summary = create_monthly_summary(
        data,
        eligible,
        panel,
    )

    coverage = create_group_coverage(
        group_summary
    )

    validate_outputs(
        data,
        eligible,
        observed,
        panel,
        group_summary,
        monthly_summary,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DOCS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    panel.to_parquet(
        PANEL_FILE,
        index=False,
        compression="snappy",
    )

    group_summary.to_parquet(
        GROUP_FILE,
        index=False,
        compression="snappy",
    )

    monthly_summary.to_csv(
        MONTHLY_SUMMARY_FILE,
        index=False,
        na_rep="NA",
    )

    coverage.to_csv(
        COVERAGE_FILE,
        index=False,
        na_rep="NA",
    )

    write_methodology()

    require(
        pq.ParquetFile(
            PANEL_FILE
        ).metadata.num_rows == len(panel),
        "Saved panel row count mismatch",
    )

    require(
        pq.ParquetFile(
            GROUP_FILE
        ).metadata.num_rows == len(group_summary),
        "Saved group summary row count mismatch",
    )

    zero_months = int(
        panel["is_zero_complaint_month"].sum()
    )

    eligible_complaints = int(
        eligible["complaint_id"].nunique()
    )

    total_groups = len(group_summary)

    elapsed = time.perf_counter() - start

    report = {
        "pipeline_version": PIPELINE_VERSION,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "study_start": str(START_MONTH),
        "study_end": str(END_MONTH),
        "study_months": EXPECTED_MONTHS,
        "group_keys": GROUP_KEYS,
        "input_relationships": len(data),
        "input_unique_complaints": (
            int(data["complaint_id"].nunique())
        ),
        "component_match_eligible_relationships": (
            EXPECTED_COMPONENT_ELIGIBLE
        ),
        "sequential_eligibility_counts": exclusions,
        "normalization_duplicates_removed": (
            duplicates_removed
        ),
        "eligible_relationships": len(eligible),
        "eligible_unique_complaints": (
            eligible_complaints
        ),
        "eligible_complaint_coverage_pct": (
            safe_percentage(
                eligible_complaints,
                EXPECTED_COMPLAINTS,
            )
        ),
        "vehicle_component_groups": total_groups,
        "vehicle_makes": int(
            groups["make"].nunique()
        ),
        "component_families": int(
            groups["component_family"].nunique()
        ),
        "observed_group_months": len(observed),
        "monthly_panel_rows": len(panel),
        "zero_complaint_months": zero_months,
        "zero_complaint_month_share_pct": (
            safe_percentage(
                zero_months,
                len(panel),
            )
        ),
        "median_group_complaints": float(
            group_summary["total_complaints"].median()
        ),
        "median_observation_months": float(
            group_summary["observation_months"].median()
        ),
        "groups_with_at_least_12_observation_months": int(
            group_summary["observation_months"]
            .ge(12).sum()
        ),
        "groups_with_at_least_10_complaints": int(
            group_summary["total_complaints"]
            .ge(10).sum()
        ),
        "panel_temporal_split_rows": {
            str(key): int(value)
            for key, value in panel[
                "temporal_split"
            ].value_counts().items()
        },
        "output_rows": {
            PANEL_FILE.name: len(panel),
            GROUP_FILE.name: len(group_summary),
            MONTHLY_SUMMARY_FILE.name: len(
                monthly_summary
            ),
            COVERAGE_FILE.name: len(coverage),
        },
        "alert_timing": (
            "FIRST_DAY_AFTER_COMPLETED_MONTH"
        ),
        "future_recall_features_used": False,
        "nlp_features_used": False,
        "full_period_group_summary_for_scoring": False,
        "execution_seconds": round(elapsed, 3),
        "file_sha256": {
            str(
                path.relative_to(PROJECT_ROOT)
            ): sha256_file(path)
            for path in [
                INPUT_FILE,
                PANEL_FILE,
                GROUP_FILE,
                MONTHLY_SUMMARY_FILE,
                COVERAGE_FILE,
                METHODOLOGY_FILE,
                Path(__file__).resolve(),
            ]
        },
        "limitations": [
            "Complaint counts are not vehicle failure rates.",
            "Component memberships may overlap.",
            "Zero months indicate no observed reports.",
            "Observation starts at first reported complaint.",
            "Historical data is left-truncated at 2020.",
            "Availability dates are retrospective proxies.",
            "Source revisions may affect historical values.",
            "Full-period group summaries are descriptive only.",
            "Temporal partitions are not independent blind tests.",
            "Risk thresholds are not established by this module.",
        ],
        "integrity_checks_passed": True,
    }

    write_json(
        REPORT_FILE,
        report,
    )

    print("\n" + "=" * 75)
    print("MONTHLY AGGREGATION SUMMARY")
    print("=" * 75)

    print(
        "Input complaint-family relationships:",
        f"{len(data):,}",
    )

    print(
        "Eligible complaint-group relationships:",
        f"{len(eligible):,}",
    )

    print(
        "Unique eligible complaints:",
        f"{eligible_complaints:,}",
    )

    print(
        "Eligible complaint coverage:",
        f"{report['eligible_complaint_coverage_pct']:.2f}%",
    )

    print(
        "Vehicle-component groups:",
        f"{total_groups:,}",
    )

    print(
        "Observed group-months:",
        f"{len(observed):,}",
    )

    print(
        "Total monthly panel rows:",
        f"{len(panel):,}",
    )

    print(
        "Zero complaint months:",
        f"{zero_months:,}",
    )

    print(
        "Zero complaint month share:",
        f"{report['zero_complaint_month_share_pct']:.2f}%",
    )

    print(
        "Median complaints per group:",
        report["median_group_complaints"],
    )

    print(
        "Median observation months:",
        report["median_observation_months"],
    )

    print(
        "Execution seconds:",
        report["execution_seconds"],
    )

    print("\nGROUP COVERAGE")

    print(
        coverage.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nTOP 10 VEHICLE-COMPONENT GROUPS")

    print(
        group_summary[
            [
                "make",
                "model",
                "model_year",
                "component_family",
                "total_complaints",
                "total_severe_complaints",
                "observation_months",
            ]
        ].head(10).to_string(
            index=False
        )
    )

    print("\nTEMPORAL PANEL DISTRIBUTION")

    print(
        panel["temporal_split"]
        .value_counts()
        .to_string()
    )

    print("\nOUTPUT FILES")

    for path in [
        PANEL_FILE,
        GROUP_FILE,
        MONTHLY_SUMMARY_FILE,
        COVERAGE_FILE,
        REPORT_FILE,
        METHODOLOGY_FILE,
    ]:

        print(
            f"{path.name}: "
            f"{path.stat().st_size / (1024 ** 2):.3f} MiB"
        )

    print("\n[PASS] All aggregation checks completed")

    print("[PASS] No recall outcome features used")

    print("[PASS] No NLP features used")

    print("[PASS] Temporal methodology documented")

    print("\nMONTHLY COMPLAINT AGGREGATION COMPLETED")


if __name__ == "__main__":

    main()