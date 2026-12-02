"""
Automotive Quality Risk Intelligence
Historical Recall Validation Preparation

Version: 1.0.0

Historical context: 2010-2019
Primary study: 2020-2024
Extended follow-up: 2025

Reuses existing cleaning and component harmonization.
Preserves existing datasets and frozen risk scores.
"""

import hashlib
import json
import time
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from config import RECALLS_FILE
from data_loader import load_recalls

from cleaning_utils import (
    normalize_category,
    normalize_campaign_id,
    parse_date,
    clean_model_year,
    clean_nonnegative_numeric,
)

from harmonize_components import harmonize


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
DOCS = ROOT / "docs"

START = pd.Timestamp("2010-01-01")
STUDY_START = pd.Timestamp("2020-01-01")
STUDY_END = pd.Timestamp("2024-12-31")
OUTCOME_END = pd.Timestamp("2025-12-31")

HORIZONS = [30, 90, 180, 365]

ID = "recall_campaign_id"
DATE = "recall_report_received_date"

COHORT_KEYS = ["make", "model", "model_year"]

GROUP_KEYS = [
    "make",
    "model",
    "model_year",
    "component_family",
]

PLACEHOLDERS = {
    "", "UNKNOWN", "UNSPECIFIED", "NOT AVAILABLE",
    "NOT APPLICABLE", "NONE", "NULL", "NAN",
    "<NA>", "N/A", "NA", "OTHER", "UNDEFINED",
    "NOT PROVIDED", "UNIDENTIFIED",
}

EXPECTED_ANNUAL_COUNTS = {
    2010: 647,
    2011: 597,
    2012: 583,
    2013: 627,
    2014: 770,
    2015: 863,
    2016: 919,
    2017: 810,
    2018: 912,
    2019: 879,
    2020: 782,
    2021: 988,
    2022: 933,
    2023: 894,
    2024: 950,
    2025: 891,
    2026: 738,
}

ORIGINAL_CAMPAIGNS = (
    PROCESSED / "recall_campaigns.parquet"
)

ORIGINAL_RELATIONSHIPS = (
    PROCESSED / "recall_vehicles_harmonized.parquet"
)

RISK_FILE = (
    PROCESSED / "quality_risk_scores.parquet"
)

RISK_REPORT = (
    REPORTS / "quality_risk_scoring_report.json"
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

ANNUAL_FILE = (
    REPORTS / "recall_validation_annual_summary.csv"
)

COMPONENT_FILE = (
    REPORTS / "recall_validation_component_summary.csv"
)

REPORT_FILE = (
    REPORTS / "recall_validation_preparation_report.json"
)

METHODOLOGY_FILE = (
    DOCS / "recall_validation_data_methodology.md"
)

OUTPUTS = [
    CAMPAIGN_FILE,
    RELATIONSHIP_FILE,
    COHORT_FILE,
    ANNUAL_FILE,
    COMPONENT_FILE,
    REPORT_FILE,
    METHODOLOGY_FILE,
]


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


def normalize_label(series):
    return normalize_category(series)


def valid_label(series):
    return (
        series.notna()
        & ~series.isin(PLACEHOLDERS)
    ).fillna(False)


def assign_period(dates):

    period = pd.Series(
        "PRIMARY_STUDY",
        index=dates.index,
        dtype="string",
    )

    period.loc[
        dates.lt(STUDY_START)
    ] = "HISTORICAL_CONTEXT"

    period.loc[
        dates.gt(STUDY_END)
    ] = "EXTENDED_FOLLOWUP"

    return period


def normalize_keys(data):

    data = data.copy()

    data[ID] = normalize_campaign_id(data[ID])

    for column in ["make", "model", "component_family"]:

        if column in data.columns:
            data[column] = normalize_label(
                data[column]
            )

    data["model_year"] = clean_model_year(
        data["model_year"]
    )

    return data


def cohort_eligibility(data):

    return (
        valid_label(data["make"])
        & valid_label(data["model"])
        & data["model_year"].notna()
    ).fillna(False)


def family_eligibility(data):

    return (
        cohort_eligibility(data)
        & data["component_match_eligible"]
        & valid_label(data["component_family"])
    ).fillna(False)


def compare_keys(old, new, keys, description):

    comparison = old[keys].drop_duplicates().merge(
        new[keys].drop_duplicates(),
        on=keys,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    missing = int(
        comparison["_merge"].eq("left_only").sum()
    )

    unexpected = int(
        comparison["_merge"].eq("right_only").sum()
    )

    require(
        missing == 0 and unexpected == 0,
        f"{description}: {missing} missing keys, "
        f"{unexpected} unexpected keys",
    )

    print(f"[PASS] {description}")

    return {
        "original_keys": len(old[keys].drop_duplicates()),
        "reconstructed_keys": len(
            new[keys].drop_duplicates()
        ),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }


# ==========================================================
# INPUT VERIFICATION
# ==========================================================

def verify_inputs():

    for path in [
        RECALLS_FILE,
        ORIGINAL_CAMPAIGNS,
        ORIGINAL_RELATIONSHIPS,
        RISK_FILE,
        RISK_REPORT,
    ]:

        require(
            Path(path).is_file(),
            f"Missing input: {path}",
        )

    for path in OUTPUTS:

        require(
            not path.exists(),
            f"Output already exists: {path}",
        )

    risk_report = json.loads(
        RISK_REPORT.read_text(encoding="utf-8")
    )

    require(
        risk_report["integrity_checks_passed"] is True,
        "Risk scoring integrity not established",
    )

    for flag in [
        "recall_features_used",
        "future_complaint_features_used",
        "score_calibrated_using_recall_outcomes",
    ]:

        require(
            risk_report[flag] is False,
            f"Unexpected risk scoring dependency: {flag}",
        )

    hashes = {
        key.replace("\\", "/"): value
        for key, value in
        risk_report["file_sha256"].items()
    }

    expected_hash = hashes[
        "data/processed/quality_risk_scores.parquet"
    ]

    risk_hash = sha256_file(RISK_FILE)

    require(
        risk_hash == expected_hash,
        "Frozen risk scores changed",
    )

    alerts = pd.read_parquet(
        RISK_FILE,
        columns=["alert_id", "alert_available_date"],
    )

    require(
        len(alerts) == 10900,
        "Unexpected number of frozen alerts",
    )

    require(
        alerts["alert_id"].is_unique,
        "Duplicate alert identifiers",
    )

    require(
        alerts["alert_available_date"].notna().all(),
        "Missing alert availability dates",
    )

    print("[PASS] All required input files")
    print("[PASS] Frozen risk score fingerprint")
    print("[PASS] Output overwrite protection")

    return alerts, risk_hash


# ==========================================================
# RAW RECALL PREPARATION
# ==========================================================

def prepare_raw_recalls():

    columns = [
        "CAMPNO",
        "MAKETXT",
        "MODELTXT",
        "YEARTXT",
        "COMPNAME",
        "RCLTYPECD",
        "POTAFF",
        "RCDATE",
        "INFLUENCED_BY",
    ]

    raw = pd.concat(
        load_recalls(usecols=columns),
        ignore_index=True,
    )

    require(
        len(raw) == 248685,
        "Unexpected raw recall count",
    )

    vehicles = raw.loc[
        normalize_category(
            raw["RCLTYPECD"]
        ).eq("V")
    ].copy()

    require(
        len(vehicles) == 221862,
        "Unexpected vehicle recall count",
    )

    vehicles = vehicles.rename(columns={
        "CAMPNO": ID,
        "MAKETXT": "make",
        "MODELTXT": "model",
        "YEARTXT": "model_year",
        "COMPNAME": "component",
        "POTAFF": "potential_units_affected",
        "RCDATE": DATE,
        "INFLUENCED_BY": "recall_initiated_by",
    })

    vehicles = normalize_keys(vehicles)

    vehicles["component"] = normalize_category(
        vehicles["component"]
    )

    vehicles[DATE] = parse_date(
        vehicles[DATE]
    )

    vehicles["potential_units_affected"] = (
        clean_nonnegative_numeric(
            vehicles["potential_units_affected"]
        )
    )

    vehicles["recall_initiated_by"] = (
        normalize_category(
            vehicles["recall_initiated_by"]
        )
    )

    require(
        vehicles[DATE].notna().all(),
        "Invalid recall receipt dates",
    )

    require(
        vehicles[ID].notna().all(),
        "Missing recall campaign IDs",
    )

    annual = (
        vehicles.groupby(
            vehicles[DATE].dt.year
        )[ID].nunique().to_dict()
    )

    require(
        annual == EXPECTED_ANNUAL_COUNTS,
        "Annual recall campaign counts changed",
    )

    require(
        vehicles[DATE].max() > OUTCOME_END,
        "Source does not extend beyond outcome cutoff",
    )

    selected = vehicles.loc[
        vehicles[DATE].between(
            START, OUTCOME_END
        )
    ].copy()

    date_conflicts = (
        selected.groupby(ID)[DATE].nunique()
    )

    require(
        date_conflicts.le(1).all(),
        "Conflicting dates within recall campaigns",
    )

    print("[PASS] Raw recall counts")
    print("[PASS] Annual campaign counts")
    print("[PASS] Recall receipt dates")
    print("[PASS] Historical and follow-up coverage")

    audit = {
        "raw_records": len(raw),
        "vehicle_records": len(vehicles),
        "selected_vehicle_records": len(selected),
        "excluded_after_2025": int(
            vehicles[DATE].gt(OUTCOME_END).sum()
        ),
        "raw_date_min": str(
            vehicles[DATE].min().date()
        ),
        "raw_date_max": str(
            vehicles[DATE].max().date()
        ),
    }

    return selected, audit


# ==========================================================
# CAMPAIGN MASTER TABLE
# ==========================================================

def create_campaigns(data):

    campaigns = (
        data.groupby(ID, as_index=False)
        .agg(
            recall_report_received_date=(DATE, "first"),
            potential_units_affected=(
                "potential_units_affected", "first"
            ),
            recall_initiated_by=(
                "recall_initiated_by", "first"
            ),
            source_vehicle_records=(ID, "size"),
        )
    )

    conflicts = {}

    for column in [
        "potential_units_affected",
        "recall_initiated_by",
    ]:

        counts = (
            data.groupby(ID)[column].nunique()
        )

        conflicting_ids = counts[
            counts.gt(1)
        ].index

        conflicts[column] = len(conflicting_ids)

        campaigns.loc[
            campaigns[ID].isin(conflicting_ids),
            column,
        ] = pd.NA

    campaigns["recall_year"] = (
        campaigns[DATE].dt.year
    )

    campaigns["recall_period"] = assign_period(
        campaigns[DATE]
    )

    campaigns["recall_month"] = (
        campaigns[DATE]
        .dt.to_period("M")
        .astype(str)
    )

    expected = sum(
        count
        for year, count in EXPECTED_ANNUAL_COUNTS.items()
        if year <= 2025
    )

    require(
        len(campaigns) == expected,
        "Validation campaign count mismatch",
    )

    require(
        campaigns[ID].is_unique,
        "Duplicate campaigns",
    )

    print("[PASS] Campaign master table")

    return campaigns, conflicts


# ==========================================================
# RECALL MATCHING RELATIONSHIPS
# ==========================================================

def create_relationships(data, campaigns):

    exact = data[
        [
            ID,
            "make",
            "model",
            "model_year",
            "component",
        ]
    ].drop_duplicates()

    mapped = harmonize(exact)

    mapped = normalize_keys(mapped)

    valid_cohort = cohort_eligibility(mapped)
    valid_family = family_eligibility(mapped)

    relationships = mapped.loc[
        valid_family,
        [ID, *GROUP_KEYS],
    ].drop_duplicates().copy()

    cohorts = mapped.loc[
        valid_cohort,
        [ID, *COHORT_KEYS],
    ].drop_duplicates().copy()

    metadata = campaigns[
        [ID, DATE, "recall_year", "recall_period"]
    ]

    relationships = relationships.merge(
        metadata,
        on=ID,
        how="left",
        validate="many_to_one",
    )

    cohorts = cohorts.merge(
        metadata,
        on=ID,
        how="left",
        validate="many_to_one",
    )

    for frame, keys in [
        (relationships, GROUP_KEYS),
        (cohorts, COHORT_KEYS),
    ]:

        frame["model_year"] = (
            frame["model_year"].astype("int32")
        )

        require(
            not frame.duplicated([ID, *keys]).any(),
            "Duplicate matching relationships",
        )

        require(
            frame[DATE].notna().all(),
            "Missing campaign receipt date",
        )

    campaigns = campaigns.join(
        relationships.groupby(ID).size().rename(
            "eligible_family_relationships"
        ),
        on=ID,
    ).join(
        cohorts.groupby(ID).size().rename(
            "eligible_vehicle_cohorts"
        ),
        on=ID,
    )

    for column in [
        "eligible_family_relationships",
        "eligible_vehicle_cohorts",
    ]:

        campaigns[column] = (
            campaigns[column].fillna(0).astype("int32")
        )

    campaigns["family_matching_eligible"] = (
        campaigns["eligible_family_relationships"].gt(0)
    )

    campaigns["cohort_matching_eligible"] = (
        campaigns["eligible_vehicle_cohorts"].gt(0)
    )

    require(
        campaigns["eligible_family_relationships"].sum()
        == len(relationships),
        "Family relationship totals mismatch",
    )

    require(
        campaigns["eligible_vehicle_cohorts"].sum()
        == len(cohorts),
        "Cohort relationship totals mismatch",
    )

    audit = {
        "source_exact_relationships": len(exact),
        "invalid_vehicle_relationships": int(
            (~valid_cohort).sum()
        ),
        "eligible_exact_relationships": int(
            valid_family.sum()
        ),
        "unique_campaign_family_relationships": len(
            relationships
        ),
        "unique_campaign_cohort_relationships": len(
            cohorts
        ),
        "unmapped_component_roots": sorted(
            mapped.loc[
                mapped["mapping_status"].eq("UNMAPPED_ROOT"),
                "component_root",
            ].dropna().unique().tolist()
        ),
    }

    print("[PASS] Existing component mapping reused")
    print("[PASS] Vehicle and component eligibility")
    print("[PASS] Relationship deduplication")
    print("[PASS] Campaign metadata linkage")

    return campaigns, relationships, cohorts, audit


# ==========================================================
# RECONCILIATION
# ==========================================================

def reconcile_original(campaigns, relationships):

    original_campaigns = pd.read_parquet(
        ORIGINAL_CAMPAIGNS,
        columns=[ID, DATE],
    )

    original_campaigns[ID] = normalize_campaign_id(
        original_campaigns[ID]
    )

    require(
        len(original_campaigns) == 4547
        and original_campaigns[ID].is_unique,
        "Original campaign dataset integrity changed",
    )

    study_campaigns = campaigns.loc[
        campaigns["recall_period"].eq("PRIMARY_STUDY")
    ]

    campaign_audit = compare_keys(
        original_campaigns,
        study_campaigns,
        [ID, DATE],
        "Original campaign IDs and receipt dates",
    )

    original = pd.read_parquet(
        ORIGINAL_RELATIONSHIPS
    )

    require(
        len(original) == 36780,
        "Original recall relationship count changed",
    )

    original = normalize_keys(original)

    original = original.loc[
        family_eligibility(original),
        [ID, *GROUP_KEYS],
    ].drop_duplicates()

    study_relationships = relationships.loc[
        relationships["recall_period"].eq("PRIMARY_STUDY")
    ]

    relationship_audit = compare_keys(
        original,
        study_relationships,
        [ID, *GROUP_KEYS],
        "Original component-family matching keys",
    )

    return {
        "campaign_reconciliation": campaign_audit,
        "relationship_reconciliation": relationship_audit,
    }


# ==========================================================
# FOLLOW-UP COVERAGE
# ==========================================================

def audit_followup(alerts):

    rows = []

    for horizon in HORIZONS:

        end_dates = (
            alerts["alert_available_date"]
            + pd.to_timedelta(horizon, unit="D")
        )

        complete = end_dates.le(OUTCOME_END)

        rows.append({
            "horizon_days": horizon,
            "total_alerts": len(alerts),
            "complete_followup_alerts": int(
                complete.sum()
            ),
            "right_censored_alerts": int(
                (~complete).sum()
            ),
            "latest_required_date": str(
                end_dates.max().date()
            ),
        })

    primary = next(
        row for row in rows
        if row["horizon_days"] == 180
    )

    require(
        primary["right_censored_alerts"] == 0,
        "Primary horizon has incomplete follow-up",
    )

    print("[PASS] Complete 180-day follow-up")

    return rows


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():

    start = time.perf_counter()

    print("=" * 70)
    print("RECALL VALIDATION DATA PREPARATION")
    print("=" * 70)

    alerts, risk_hash = verify_inputs()

    data, raw_audit = prepare_raw_recalls()

    campaigns, conflicts = create_campaigns(data)

    (
        campaigns,
        relationships,
        cohorts,
        relationship_audit,
    ) = create_relationships(data, campaigns)

    reconciliation = reconcile_original(
        campaigns, relationships
    )

    followup = audit_followup(alerts)

    annual = (
        campaigns.groupby(
            ["recall_year", "recall_period"],
            as_index=False,
        )
        .agg(
            total_campaigns=(ID, "nunique"),
            family_eligible_campaigns=(
                "family_matching_eligible", "sum"
            ),
            cohort_eligible_campaigns=(
                "cohort_matching_eligible", "sum"
            ),
            family_relationships=(
                "eligible_family_relationships", "sum"
            ),
            vehicle_cohort_relationships=(
                "eligible_vehicle_cohorts", "sum"
            ),
        )
    )

    component = (
        relationships.groupby(
            ["recall_period", "component_family"],
            as_index=False,
        )
        .agg(
            unique_campaigns=(ID, "nunique"),
            campaign_family_relationships=(ID, "size"),
        )
    )

    require(
        annual["total_campaigns"].sum() == len(campaigns),
        "Annual summary reconciliation failed",
    )

    require(
        component["campaign_family_relationships"].sum()
        == len(relationships),
        "Component summary reconciliation failed",
    )

    require(
        sha256_file(RISK_FILE) == risk_hash,
        "Frozen risk scores changed",
    )

    campaigns.to_parquet(
        CAMPAIGN_FILE, index=False
    )

    relationships.to_parquet(
        RELATIONSHIP_FILE, index=False
    )

    cohorts.to_parquet(
        COHORT_FILE, index=False
    )

    annual.to_csv(
        ANNUAL_FILE, index=False
    )

    component.to_csv(
        COMPONENT_FILE, index=False
    )

    METHODOLOGY_FILE.write_text(
        """# Recall Validation Data Methodology

## Scope
- Historical recall context: 2010-2019.
- Primary complaint study: 2020-2024.
- Extended recall outcomes: through December 31, 2025.

## Matching
Primary: make, model, model year and component family.
Secondary: make, model and model year.

## Evaluation
Primary horizon: 180 days.
Sensitivity horizons: 30, 90 and 365 days.

Recall report receipt is the outcome date.
Alerts must strictly precede that date.
Incomplete follow-up must be identified.

## Safeguards
Original campaign dates and matching keys are reconciled.
Existing risk scores are fingerprint verified.
Campaign and relationship duplicates are removed.
Conflicting nonessential campaign attributes become missing.

## Limitations
Matching does not confirm identical mechanical defects.
Historical recall context begins in 2010.
Source records may contain retrospective revisions.
No subsequent recall does not prove an alert incorrect.
Follow-up coverage assumes source reporting completeness.
""",
        encoding="utf-8",
    )

    period_counts = {
        str(key): int(value)
        for key, value in
        campaigns["recall_period"].value_counts().items()
    }

    report = {
        "pipeline_version": "1.0.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "history_start": "2010-01-01",
        "study_start": "2020-01-01",
        "study_end": "2024-12-31",
        "outcome_cutoff": "2025-12-31",
        "primary_horizon_days": 180,
        "evaluation_horizons_days": HORIZONS,
        "total_validation_campaigns": len(campaigns),
        "campaigns_by_period": period_counts,
        "family_relationships": len(relationships),
        "cohort_relationships": len(cohorts),
        "family_matching_eligible_campaigns": int(
            campaigns["family_matching_eligible"].sum()
        ),
        "cohort_matching_eligible_campaigns": int(
            campaigns["cohort_matching_eligible"].sum()
        ),
        "raw_data_audit": raw_audit,
        "campaign_attribute_conflicts": conflicts,
        "relationship_audit": relationship_audit,
        "original_dataset_reconciliation": reconciliation,
        "followup_coverage": followup,
        "frozen_alerts": len(alerts),
        "frozen_risk_scores_preserved": True,
        "primary_matching_keys": GROUP_KEYS,
        "secondary_matching_keys": COHORT_KEYS,
        "execution_seconds": round(
            time.perf_counter() - start, 3
        ),
        "file_sha256": {
            Path(path).relative_to(ROOT).as_posix():
                sha256_file(path)
            for path in [
                RECALLS_FILE,
                ORIGINAL_CAMPAIGNS,
                ORIGINAL_RELATIONSHIPS,
                RISK_FILE,
                RISK_REPORT,
                CAMPAIGN_FILE,
                RELATIONSHIP_FILE,
                COHORT_FILE,
                ANNUAL_FILE,
                COMPONENT_FILE,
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
    print("VALIDATION DATA SUMMARY")
    print("=" * 70)

    print(
        "Total campaigns:",
        f"{len(campaigns):,}",
    )

    print(
        "Campaign-family relationships:",
        f"{len(relationships):,}",
    )

    print(
        "Campaign-cohort relationships:",
        f"{len(cohorts):,}",
    )

    print("\nCAMPAIGNS BY PERIOD")
    print(
        campaigns["recall_period"]
        .value_counts()
        .to_string()
    )

    print("\nANNUAL COVERAGE")
    print(annual.to_string(index=False))

    print("\nFOLLOW-UP COVERAGE")
    print(
        pd.DataFrame(followup).to_string(index=False)
    )

    print("\nOUTPUT FILES")

    for path in OUTPUTS:
        print(path.name, "-", path.stat().st_size, "bytes")

    print(
        "\nExecution seconds:",
        report["execution_seconds"],
    )

    print("\n[PASS] Original datasets reconciled")
    print("[PASS] Frozen risk scores preserved")
    print("[PASS] All integrity checks")

    print("\nRECALL VALIDATION PREPARATION COMPLETED")


if __name__ == "__main__":
    main()