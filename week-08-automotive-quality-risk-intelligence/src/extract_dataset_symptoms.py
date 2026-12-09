"""
Automotive Quality Risk Intelligence.

Full dataset context-aware automotive symptom extraction.

Pipeline version: 1.0.0
Dictionary version: 1.1.0
Extraction version: 1.0.0

Symptom outputs are exploratory indicators of consumer-reported
mentions, not verified mechanical defects.

NLP outputs are supplementary and are not used in the primary
quality risk score.
"""

import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.symptom_dictionary import (
    DICTIONARY_VERSION,
    compile_dictionary,
)

from src.symptom_extraction import (
    EXTRACTION_VERSION,
    extract_complaint_symptoms,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

PIPELINE_VERSION = "1.0.0"

BATCH_SIZE = 5000

EXPECTED_COMPLAINTS = 290950

EXPECTED_ELIGIBLE = 281446

EXPECTED_INELIGIBLE = 9504

EXPECTED_DICTIONARY_PATTERNS = 175

PROCESSED_DIR = (
    PROJECT_ROOT / "data" / "processed"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

INPUT_FILE = (
    PROCESSED_DIR / "complaint_nlp_local.parquet"
)

OUTPUT_DIR = (
    PROCESSED_DIR / "symptom_features_local"
)

FEATURES_FILE = (
    OUTPUT_DIR / "complaint_symptom_features.parquet"
)

RELATIONSHIPS_FILE = (
    OUTPUT_DIR / "complaint_symptom_relationships.parquet"
)

EVALUATION_REPORT = (
    REPORTS_DIR
    / "evaluation_v110"
    / "symptom_evaluation_report.json"
)

REPORT_FILE = (
    REPORTS_DIR / "symptom_extraction_report.json"
)

COMPONENT_FILE = (
    PROCESSED_DIR
    / "complaint_components_harmonized.parquet"
)

REQUIRED_COLUMNS = [
    "complaint_id",
    "complaint_received_date",
    "availability_date",
    "reported_severe_outcome",
    "masked_text",
    "nlp_eligible",
    "temporal_split",
    "availability_month",
]

SYMPTOM_IDS = [
    f"SYM{i:03d}"
    for i in range(1, 21)
]

CONTEXT_STATUSES = [
    "AFFIRMED",
    "NEGATED",
    "UNCERTAIN",
    "HYPOTHETICAL",
    "AMBIGUOUS",
]

CONTEXT_COLUMNS = {
    "AFFIRMED": "has_affirmed_mention",
    "NEGATED": "has_negated_mention",
    "UNCERTAIN": "has_uncertain_mention",
    "HYPOTHETICAL": "has_hypothetical_mention",
    "AMBIGUOUS": "has_ambiguous_mention",
}

FEATURE_COLUMNS = [
    "complaint_id",
    "complaint_received_date",
    "availability_date",
    "availability_month",
    "temporal_split",
    "reported_severe_outcome",
    "nlp_eligible",
    "nlp_processed",
    "processing_status",
    "candidate_symptom_count",
    "affirmed_symptom_count",
    "total_mention_count",
    "has_candidate_symptom",
    "has_affirmed_symptom",
    "has_mixed_context",
    "dictionary_version",
    "extraction_version",
]

RELATIONSHIP_COLUMNS = [
    "complaint_id",
    "symptom_id",
    "symptom_name",
    "context_statuses",
    "has_affirmed_mention",
    "has_negated_mention",
    "has_uncertain_mention",
    "has_hypothetical_mention",
    "has_ambiguous_mention",
    "has_mixed_context",
    "mention_count",
    "rule_ids",
    "dictionary_version",
    "extraction_version",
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
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def safe_percentage(numerator, denominator):

    if denominator == 0:
        return None

    return round(
        100 * numerator / denominator,
        6
    )


def format_duration(seconds):

    seconds = int(seconds)

    hours, remainder = divmod(seconds, 3600)

    minutes, seconds = divmod(remainder, 60)

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{seconds:02d}"
    )


def save_json(path, content):

    with path.open(
        "w",
        encoding="utf-8"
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

def verify_inputs():

    for path in [
        INPUT_FILE,
        EVALUATION_REPORT,
        COMPONENT_FILE,
    ]:

        require(
            path.is_file(),
            f"Required input missing: {path}"
        )

    require(
        DICTIONARY_VERSION == "1.1.0",
        "Unexpected dictionary version"
    )

    require(
        EXTRACTION_VERSION == "1.0.0",
        "Unexpected extraction version"
    )

    compiled = compile_dictionary()

    require(
        set(compiled) == set(SYMPTOM_IDS),
        "Unexpected symptom categories"
    )

    pattern_count = sum(
        len(item["patterns"])
        for item in compiled.values()
    )

    require(
        pattern_count == EXPECTED_DICTIONARY_PATTERNS,
        "Unexpected dictionary pattern count"
    )

    parquet = pq.ParquetFile(INPUT_FILE)

    require(
        parquet.metadata.num_rows
        == EXPECTED_COMPLAINTS,
        "Unexpected input complaint count"
    )

    require(
        set(REQUIRED_COLUMNS).issubset(
            parquet.schema_arrow.names
        ),
        "Required input columns missing"
    )

    with EVALUATION_REPORT.open(
        encoding="utf-8"
    ) as file:

        evaluation = json.load(file)

    require(
        evaluation["dictionary_version"]
        == DICTIONARY_VERSION,
        "Evaluation dictionary version mismatch"
    )

    require(
        evaluation["extraction_version"]
        == EXTRACTION_VERSION,
        "Evaluation extraction version mismatch"
    )

    require(
        evaluation["frozen_reference_verified"] is True,
        "Evaluation reference not verified"
    )

    hashes = {
        key.replace("\\", "/"): value
        for key, value
        in evaluation["file_sha256"].items()
    }

    for relative_path in [
        "src/symptom_dictionary.py",
        "src/symptom_extraction.py",
    ]:

        require(
            relative_path in hashes,
            f"Missing evaluated fingerprint: {relative_path}"
        )

        require(
            sha256_file(
                PROJECT_ROOT / relative_path
            ) == hashes[relative_path],
            f"Evaluated source has changed: {relative_path}"
        )

    output_paths = [
        FEATURES_FILE,
        RELATIONSHIPS_FILE,
        REPORT_FILE,
        REPORTS_DIR / "symptom_frequency_summary.csv",
        REPORTS_DIR / "symptom_context_summary.csv",
        REPORTS_DIR / "symptom_annual_summary.csv",
        REPORTS_DIR / "symptom_severity_summary.csv",
        REPORTS_DIR / "symptom_component_summary.csv",
    ]

    for path in output_paths:

        require(
            not path.exists(),
            f"Output already exists: {path}"
        )

    symptom_names = {
        symptom_id: item["name"]
        for symptom_id, item in compiled.items()
    }

    return parquet, symptom_names, pattern_count


# ==========================================================
# COMPLAINT EXTRACTION
# ==========================================================

def process_complaint(row):

    eligible = bool(row.nlp_eligible)

    feature = {
        "complaint_id": str(row.complaint_id),
        "complaint_received_date": (
            row.complaint_received_date
        ),
        "availability_date": row.availability_date,
        "availability_month": row.availability_month,
        "temporal_split": row.temporal_split,
        "reported_severe_outcome": (
            row.reported_severe_outcome
        ),
        "nlp_eligible": eligible,
        "nlp_processed": eligible,
        "processing_status": "EXCLUDED_INELIGIBLE",
        "candidate_symptom_count": None,
        "affirmed_symptom_count": None,
        "total_mention_count": None,
        "has_candidate_symptom": None,
        "has_affirmed_symptom": None,
        "has_mixed_context": None,
        "dictionary_version": DICTIONARY_VERSION,
        "extraction_version": EXTRACTION_VERSION,
    }

    relationships = []

    if not eligible:

        return feature, relationships

    require(
        isinstance(row.masked_text, str)
        and bool(row.masked_text.strip()),
        f"Eligible complaint has invalid text: "
        f"{row.complaint_id}"
    )

    result = extract_complaint_symptoms(
        row.masked_text
    )

    require(
        result["text_available"],
        "Extraction unexpectedly rejected eligible text"
    )

    require(
        result["dictionary_version"]
        == DICTIONARY_VERSION,
        "Result dictionary version mismatch"
    )

    require(
        result["extraction_version"]
        == EXTRACTION_VERSION,
        "Result extraction version mismatch"
    )

    summary = result["symptom_summary"]

    mentions = result["mentions"]

    candidate_count = result["candidate_symptom_count"]

    affirmed_count = result["affirmed_symptom_count"]

    require(
        candidate_count == len(summary),
        "Candidate count mismatch"
    )

    require(
        0 <= affirmed_count <= candidate_count <= 20,
        "Invalid symptom counts"
    )

    mention_counts = Counter(
        item["symptom_id"]
        for item in mentions
    )

    seen_symptoms = set()

    for item in summary:

        symptom_id = item["symptom_id"]

        require(
            symptom_id in SYMPTOM_IDS,
            "Unknown symptom ID"
        )

        require(
            symptom_id not in seen_symptoms,
            "Duplicate complaint-symptom relationship"
        )

        seen_symptoms.add(symptom_id)

        statuses = set(
            item["context_statuses"]
        )

        require(
            bool(statuses)
            and statuses.issubset(CONTEXT_STATUSES),
            "Invalid context classification"
        )

        relationship = {
            "complaint_id": str(row.complaint_id),
            "symptom_id": symptom_id,
            "symptom_name": item["symptom_name"],
            "context_statuses": ";".join(
                sorted(statuses)
            ),
            "has_affirmed_mention": bool(
                item["has_affirmed_mention"]
            ),
            "has_negated_mention": bool(
                item["has_negated_mention"]
            ),
            "has_uncertain_mention": bool(
                item["has_uncertain_mention"]
            ),
            "has_hypothetical_mention": bool(
                item["has_hypothetical_mention"]
            ),
            "has_ambiguous_mention": bool(
                item["has_ambiguous_mention"]
            ),
            "has_mixed_context": bool(
                item["has_mixed_context"]
            ),
            "mention_count": mention_counts[symptom_id],
            "rule_ids": ";".join(
                sorted(item["rule_ids"])
            ),
            "dictionary_version": DICTIONARY_VERSION,
            "extraction_version": EXTRACTION_VERSION,
        }

        for status, column in CONTEXT_COLUMNS.items():

            require(
                relationship[column]
                == (status in statuses),
                "Context flag mismatch"
            )

        require(
            relationship["has_mixed_context"]
            == (len(statuses) > 1),
            "Mixed context flag mismatch"
        )

        relationships.append(relationship)

    require(
        sum(
            item["has_affirmed_mention"]
            for item in relationships
        ) == affirmed_count,
        "Affirmed count mismatch"
    )

    require(
        {
            item["symptom_id"]
            for item in relationships
            if item["has_affirmed_mention"]
        } == set(result["affirmed_symptom_ids"]),
        "Affirmed symptom ID mismatch"
    )

    require(
        sum(
            item["mention_count"]
            for item in relationships
        ) == len(mentions),
        "Mention count mismatch"
    )

    feature.update({
        "processing_status": (
            "PROCESSED_WITH_CANDIDATE"
            if candidate_count > 0
            else "PROCESSED_NO_CANDIDATE"
        ),
        "candidate_symptom_count": candidate_count,
        "affirmed_symptom_count": affirmed_count,
        "total_mention_count": len(mentions),
        "has_candidate_symptom": candidate_count > 0,
        "has_affirmed_symptom": affirmed_count > 0,
        "has_mixed_context": any(
            item["has_mixed_context"]
            for item in relationships
        ),
    })

    return feature, relationships


# ==========================================================
# BATCH PROCESSING
# ==========================================================

def process_dataset(parquet):

    features = []

    relationships = []

    seen_ids = set()

    total = parquet.metadata.num_rows

    start = time.perf_counter()

    processed_rows = 0

    eligible_rows = 0

    for batch_number, batch in enumerate(
        parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=REQUIRED_COLUMNS,
        ),
        start=1,
    ):

        frame = batch.to_pandas()

        require(
            frame["complaint_id"].notna().all(),
            "Missing complaint ID"
        )

        require(
            frame["nlp_eligible"].notna().all(),
            "Missing NLP eligibility"
        )

        for row in frame.itertuples(index=False):

            complaint_id = str(row.complaint_id)

            require(
                complaint_id.strip() != "",
                "Blank complaint ID"
            )

            require(
                complaint_id not in seen_ids,
                f"Duplicate complaint ID: {complaint_id}"
            )

            seen_ids.add(complaint_id)

            feature, symptom_rows = process_complaint(
                row
            )

            features.append(feature)

            relationships.extend(symptom_rows)

            eligible_rows += int(row.nlp_eligible)

        processed_rows += len(frame)

        elapsed = time.perf_counter() - start

        rate = processed_rows / max(elapsed, 0.001)

        remaining = (
            (total - processed_rows) / rate
        )

        print(
            f"Batch {batch_number:03d} | "
            f"{processed_rows:,}/{total:,} | "
            f"{100 * processed_rows / total:6.2f}% | "
            f"Eligible: {eligible_rows:,} | "
            f"Relationships: {len(relationships):,} | "
            f"{rate:,.1f} rows/s | "
            f"Elapsed: {format_duration(elapsed)} | "
            f"ETA: {format_duration(remaining)}",
            flush=True,
        )

    features = pd.DataFrame(
        features,
        columns=FEATURE_COLUMNS,
    )

    relationships = pd.DataFrame(
        relationships,
        columns=RELATIONSHIP_COLUMNS,
    )

    for column in [
        "candidate_symptom_count",
        "affirmed_symptom_count",
        "total_mention_count",
    ]:

        features[column] = features[column].astype(
            "Int32"
        )

    for column in [
        "has_candidate_symptom",
        "has_affirmed_symptom",
        "has_mixed_context",
    ]:

        features[column] = features[column].astype(
            "boolean"
        )

    relationships["mention_count"] = (
        relationships["mention_count"].astype("int32")
    )

    for column in [
        *CONTEXT_COLUMNS.values(),
        "has_mixed_context",
    ]:

        relationships[column] = (
            relationships[column].astype(bool)
        )

    return (
        features,
        relationships,
        time.perf_counter() - start,
    )


# ==========================================================
# INTEGRITY VALIDATION
# ==========================================================

def validate_outputs(features, relationships):

    require(
        len(features) == EXPECTED_COMPLAINTS,
        "Output complaint count mismatch"
    )

    require(
        features["complaint_id"].is_unique,
        "Duplicate output complaint IDs"
    )

    eligible = features[
        features["nlp_eligible"]
    ]

    excluded = features[
        ~features["nlp_eligible"]
    ]

    require(
        len(eligible) == EXPECTED_ELIGIBLE,
        "Eligible complaint count mismatch"
    )

    require(
        len(excluded) == EXPECTED_INELIGIBLE,
        "Ineligible complaint count mismatch"
    )

    require(
        features["nlp_processed"].eq(
            features["nlp_eligible"]
        ).all(),
        "Processing and eligibility mismatch"
    )

    require(
        excluded["processing_status"]
        .eq("EXCLUDED_INELIGIBLE").all(),
        "Incorrect excluded complaint status"
    )

    count_columns = [
        "candidate_symptom_count",
        "affirmed_symptom_count",
        "total_mention_count",
    ]

    require(
        excluded[count_columns].isna().all().all(),
        "Excluded complaints have extraction counts"
    )

    require(
        eligible[count_columns].notna().all().all(),
        "Processed complaints have missing counts"
    )

    require(
        eligible["candidate_symptom_count"]
        .between(0, 20).all(),
        "Invalid candidate counts"
    )

    require(
        eligible["affirmed_symptom_count"].le(
            eligible["candidate_symptom_count"]
        ).all(),
        "Affirmed count exceeds candidate count"
    )

    require(
        not relationships.duplicated(
            ["complaint_id", "symptom_id"]
        ).any(),
        "Duplicate symptom relationships"
    )

    require(
        relationships["complaint_id"].isin(
            eligible["complaint_id"]
        ).all(),
        "Relationship belongs to excluded complaint"
    )

    require(
        relationships["symptom_id"].isin(
            SYMPTOM_IDS
        ).all(),
        "Invalid symptom relationship ID"
    )

    require(
        len(relationships)
        == int(
            eligible["candidate_symptom_count"].sum()
        ),
        "Total candidate relationships mismatch"
    )

    require(
        int(
            relationships["has_affirmed_mention"].sum()
        )
        == int(
            eligible["affirmed_symptom_count"].sum()
        ),
        "Total affirmed relationships mismatch"
    )

    require(
        int(relationships["mention_count"].sum())
        == int(eligible["total_mention_count"].sum()),
        "Total mention count mismatch"
    )

    require(
        relationships["mention_count"].gt(0).all(),
        "Relationship has no mention"
    )

    grouped = relationships.groupby(
        "complaint_id"
    ).agg(
        candidates=("symptom_id", "size"),
        affirmed=("has_affirmed_mention", "sum"),
        mentions=("mention_count", "sum"),
    )

    reconciliation = eligible[
        ["complaint_id", *count_columns]
    ].merge(
        grouped,
        left_on="complaint_id",
        right_index=True,
        how="left",
        validate="one_to_one",
    )

    for actual, expected in [
        ("candidates", "candidate_symptom_count"),
        ("affirmed", "affirmed_symptom_count"),
        ("mentions", "total_mention_count"),
    ]:

        require(
            reconciliation[actual].fillna(0).eq(
                reconciliation[expected]
            ).all(),
            f"Complaint-level reconciliation failed: "
            f"{actual}"
        )

    expected_status = (
        eligible["candidate_symptom_count"]
        .gt(0)
        .map({
            True: "PROCESSED_WITH_CANDIDATE",
            False: "PROCESSED_NO_CANDIDATE",
        })
    )

    require(
        eligible["processing_status"]
        .eq(expected_status).all(),
        "Processed status mismatch"
    )

    expected_splits = {
        "DEVELOPMENT": 155873,
        "VALIDATION": 60783,
        "HOLDOUT": 64790,
    }

    require(
        eligible["temporal_split"]
        .value_counts().to_dict()
        == expected_splits,
        "Eligible temporal split counts changed"
    )

    print("[PASS] Complaint count and uniqueness")

    print("[PASS] Eligibility and processing status")

    print("[PASS] Relationship uniqueness")

    print("[PASS] Candidate count reconciliation")

    print("[PASS] Affirmed count reconciliation")

    print("[PASS] Mention count reconciliation")

    print("[PASS] Temporal split consistency")


# ==========================================================
# SYMPTOM FREQUENCY REPORT
# ==========================================================

def create_frequency_summary(
    relationships,
    symptom_names,
):

    rows = []

    for symptom_id in SYMPTOM_IDS:

        group = relationships[
            relationships["symptom_id"] == symptom_id
        ]

        candidates = len(group)

        affirmed = int(
            group["has_affirmed_mention"].sum()
        )

        rows.append({
            "symptom_id": symptom_id,
            "symptom_name": symptom_names[symptom_id],
            "eligible_complaints": EXPECTED_ELIGIBLE,
            "candidate_complaints": candidates,
            "affirmed_complaints": affirmed,
            "total_mentions": int(
                group["mention_count"].sum()
            ),
            "candidate_detection_pct": safe_percentage(
                candidates,
                EXPECTED_ELIGIBLE,
            ),
            "affirmed_detection_pct": safe_percentage(
                affirmed,
                EXPECTED_ELIGIBLE,
            ),
        })

    return pd.DataFrame(rows).sort_values(
        "affirmed_complaints",
        ascending=False,
    )


# ==========================================================
# CONTEXT REPORT
# ==========================================================

def create_context_summary(relationships):

    rows = []

    for status, column in CONTEXT_COLUMNS.items():

        count = int(
            relationships[column].sum()
        )

        rows.append({
            "context_status": status,
            "complaint_symptom_relationships": count,
            "share_of_candidate_relationships_pct": (
                safe_percentage(
                    count,
                    len(relationships),
                )
            ),
        })

    rows.append({
        "context_status": "MIXED_CONTEXT",
        "complaint_symptom_relationships": int(
            relationships["has_mixed_context"].sum()
        ),
        "share_of_candidate_relationships_pct": (
            safe_percentage(
                int(
                    relationships[
                        "has_mixed_context"
                    ].sum()
                ),
                len(relationships),
            )
        ),
    })

    return pd.DataFrame(rows)


# ==========================================================
# ANNUAL SYMPTOM REPORT
# ==========================================================

def create_annual_summary(
    eligible,
    affirmed,
    symptom_names,
):

    rows = []

    eligible = eligible.copy()

    eligible["complaint_year"] = (
        eligible["complaint_received_date"].dt.year
    )

    linked = affirmed.merge(
        eligible[
            ["complaint_id", "complaint_year"]
        ],
        on="complaint_id",
        how="inner",
        validate="many_to_one",
    )

    counts = linked.groupby(
        ["complaint_year", "symptom_id"]
    ).size()

    for year in range(2020, 2025):

        denominator = int(
            eligible["complaint_year"].eq(year).sum()
        )

        for symptom_id in SYMPTOM_IDS:

            count = int(
                counts.get((year, symptom_id), 0)
            )

            rows.append({
                "complaint_year": year,
                "symptom_id": symptom_id,
                "symptom_name": symptom_names[symptom_id],
                "eligible_complaints": denominator,
                "affirmed_complaints": count,
                "affirmed_detection_pct": safe_percentage(
                    count,
                    denominator,
                ),
            })

    return pd.DataFrame(rows)


# ==========================================================
# SEVERITY REPORT
# ==========================================================

def create_severity_summary(
    eligible,
    affirmed,
    symptom_names,
):

    known = eligible[
        eligible["reported_severe_outcome"].isin([0, 1])
    ]

    linked = affirmed.merge(
        known[
            [
                "complaint_id",
                "reported_severe_outcome",
            ]
        ],
        on="complaint_id",
        how="inner",
        validate="many_to_one",
    )

    rows = []

    for symptom_id in SYMPTOM_IDS:

        group = linked[
            linked["symptom_id"] == symptom_id
        ]

        severe = int(
            group["reported_severe_outcome"].eq(1).sum()
        )

        nonsevere = int(
            group["reported_severe_outcome"].eq(0).sum()
        )

        rows.append({
            "symptom_id": symptom_id,
            "symptom_name": symptom_names[symptom_id],
            "affirmed_known_severity": len(group),
            "reported_severe_complaints": severe,
            "reported_nonsevere_complaints": nonsevere,
            "reported_severe_share_pct": safe_percentage(
                severe,
                len(group),
            ),
        })

    return pd.DataFrame(rows)


# ==========================================================
# COMPONENT CO-OCCURRENCE REPORT
# ==========================================================

def create_component_summary(
    eligible,
    affirmed,
):

    components = pd.read_parquet(
        COMPONENT_FILE,
        columns=[
            "complaint_id",
            "component_family",
            "component_match_eligible",
        ],
    )

    components["complaint_id"] = (
        components["complaint_id"].astype(str)
    )

    components = components[
        components["component_match_eligible"]
        & components["complaint_id"].isin(
            eligible["complaint_id"]
        )
    ][
        ["complaint_id", "component_family"]
    ].drop_duplicates()

    denominators = (
        components.groupby("component_family")
        ["complaint_id"]
        .nunique()
        .rename("eligible_component_complaints")
        .reset_index()
    )

    linked = affirmed[
        [
            "complaint_id",
            "symptom_id",
            "symptom_name",
        ]
    ].merge(
        components,
        on="complaint_id",
        how="inner",
        validate="many_to_many",
    )

    linked = linked.drop_duplicates(
        [
            "complaint_id",
            "symptom_id",
            "component_family",
        ]
    )

    summary = linked.groupby(
        [
            "component_family",
            "symptom_id",
            "symptom_name",
        ],
        as_index=False,
    ).agg(
        affirmed_complaints=("complaint_id", "nunique")
    )

    summary = summary.merge(
        denominators,
        on="component_family",
        how="left",
        validate="many_to_one",
    )

    summary["affirmed_detection_pct"] = (
        100
        * summary["affirmed_complaints"]
        / summary["eligible_component_complaints"]
    )

    require(
        summary["affirmed_detection_pct"]
        .between(0, 100).all(),
        "Invalid component symptom detection rate"
    )

    return summary.sort_values(
        [
            "component_family",
            "affirmed_complaints",
        ],
        ascending=[True, False],
    )


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():

    total_start = time.perf_counter()

    print("=" * 80)
    print("FULL DATASET AUTOMOTIVE SYMPTOM EXTRACTION")
    print("=" * 80)

    parquet, symptom_names, pattern_count = verify_inputs()

    print("[PASS] Input dataset verified")

    print("[PASS] Evaluated source fingerprints verified")

    print("[PASS] Output overwrite protection")

    print(f"\nDictionary version: {DICTIONARY_VERSION}")

    print(f"Extraction version: {EXTRACTION_VERSION}")

    print(f"Dictionary patterns: {pattern_count}")

    print(f"Batch size: {BATCH_SIZE:,}")

    print(f"Total complaints: {EXPECTED_COMPLAINTS:,}")

    print(f"Eligible complaints: {EXPECTED_ELIGIBLE:,}")

    print("\nPROCESSING DATASET")

    print("-" * 80)

    features, relationships, extraction_seconds = (
        process_dataset(parquet)
    )

    print("\nVALIDATING OUTPUTS")

    validate_outputs(features, relationships)

    eligible = features[
        features["nlp_processed"]
    ].copy()

    affirmed = relationships[
        relationships["has_affirmed_mention"]
    ].copy()

    print("\nGENERATING AGGREGATE REPORTS")

    frequency = create_frequency_summary(
        relationships,
        symptom_names,
    )

    context = create_context_summary(
        relationships
    )

    annual = create_annual_summary(
        eligible,
        affirmed,
        symptom_names,
    )

    severity = create_severity_summary(
        eligible,
        affirmed,
        symptom_names,
    )

    component = create_component_summary(
        eligible,
        affirmed,
    )

    require(
        len(frequency) == 20,
        "Incomplete frequency summary"
    )

    require(
        len(annual) == 100,
        "Incomplete annual summary"
    )

    require(
        int(frequency["affirmed_complaints"].sum())
        == len(affirmed),
        "Frequency summary reconciliation failed"
    )

    require(
        int(annual["affirmed_complaints"].sum())
        == len(affirmed),
        "Annual summary reconciliation failed"
    )

    print("[PASS] Aggregate report reconciliation")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    features.to_parquet(
        FEATURES_FILE,
        index=False,
        compression="snappy",
    )

    relationships.to_parquet(
        RELATIONSHIPS_FILE,
        index=False,
        compression="snappy",
    )

    summaries = {
        "symptom_frequency_summary.csv": frequency,
        "symptom_context_summary.csv": context,
        "symptom_annual_summary.csv": annual,
        "symptom_severity_summary.csv": severity,
        "symptom_component_summary.csv": component,
    }

    for filename, frame in summaries.items():

        frame.to_csv(
            REPORTS_DIR / filename,
            index=False,
            na_rep="NA",
        )

        print(f"[PASS] Saved {filename}")

    require(
        pq.ParquetFile(
            FEATURES_FILE
        ).metadata.num_rows == len(features),
        "Saved feature row count mismatch"
    )

    require(
        pq.ParquetFile(
            RELATIONSHIPS_FILE
        ).metadata.num_rows == len(relationships),
        "Saved relationship row count mismatch"
    )

    candidate_complaints = int(
        eligible["has_candidate_symptom"].sum()
    )

    affirmed_complaints = int(
        eligible["has_affirmed_symptom"].sum()
    )

    total_seconds = (
        time.perf_counter() - total_start
    )

    report = {
        "pipeline_version": PIPELINE_VERSION,
        "dictionary_version": DICTIONARY_VERSION,
        "extraction_version": EXTRACTION_VERSION,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "analysis_scope": "EXPLORATORY_SUPPLEMENTARY",
        "independent_holdout_validated": False,
        "used_in_primary_risk_score": False,
        "dictionary_patterns": pattern_count,
        "symptom_categories": len(SYMPTOM_IDS),
        "batch_size": BATCH_SIZE,
        "total_complaints": len(features),
        "eligible_complaints": len(eligible),
        "excluded_complaints": (
            len(features) - len(eligible)
        ),
        "complaints_with_candidate_symptoms": (
            candidate_complaints
        ),
        "complaints_without_candidate_symptoms": (
            len(eligible) - candidate_complaints
        ),
        "complaints_with_affirmed_symptoms": (
            affirmed_complaints
        ),
        "candidate_detection_pct": safe_percentage(
            candidate_complaints,
            len(eligible),
        ),
        "affirmed_detection_pct": safe_percentage(
            affirmed_complaints,
            len(eligible),
        ),
        "candidate_relationships": len(relationships),
        "affirmed_relationships": len(affirmed),
        "total_regex_mentions": int(
            relationships["mention_count"].sum()
        ),
        "mixed_context_relationships": int(
            relationships["has_mixed_context"].sum()
        ),
        "extraction_seconds": round(
            extraction_seconds,
            3,
        ),
        "total_pipeline_seconds": round(
            total_seconds,
            3,
        ),
        "processing_status_counts": {
            str(key): int(value)
            for key, value in features[
                "processing_status"
            ].value_counts().items()
        },
        "eligible_temporal_split_counts": {
            str(key): int(value)
            for key, value in eligible[
                "temporal_split"
            ].value_counts().items()
        },
        "output_rows": {
            "complaint_symptom_features": len(features),
            "complaint_symptom_relationships": (
                len(relationships)
            ),
            **{
                filename: len(frame)
                for filename, frame in summaries.items()
            },
        },
        "file_sha256": {
            str(
                path.relative_to(PROJECT_ROOT)
            ): sha256_file(path)
            for path in [
                INPUT_FILE,
                COMPONENT_FILE,
                EVALUATION_REPORT,
                FEATURES_FILE,
                RELATIONSHIPS_FILE,
                PROJECT_ROOT / "src" / "symptom_dictionary.py",
                PROJECT_ROOT / "src" / "symptom_extraction.py",
                Path(__file__).resolve(),
            ]
        },
        "limitations": [
            "No independent symptom extraction validation.",
            "Development pilot affirmed recall was 50 percent.",
            "Development pilot contained only 30 complaints.",
            "Undetected symptoms may still be present.",
            "Excluded complaints are not symptom-negative cases.",
            "Detection percentages are not true symptom prevalence.",
            "Overlapping regex matches may inflate mention counts.",
            "Context categories are not mutually exclusive.",
            "Component and symptom co-occurrence does not establish "
            "a causal or direct mechanical relationship.",
            "Duplicate narratives may influence aggregate counts.",
            "Annual summaries use complaint receipt year.",
            "Current snapshot does not reconstruct historical "
            "point-in-time narrative availability.",
            "Reported symptoms are not confirmed mechanical defects.",
            "No NLP feature is used in the primary risk score.",
        ],
        "integrity_checks_passed": True,
    }

    save_json(
        REPORT_FILE,
        report,
    )

    print("\n" + "=" * 80)
    print("EXTRACTION SUMMARY")
    print("=" * 80)

    print(
        f"Total complaints: "
        f"{len(features):,}"
    )

    print(
        f"Processed complaints: "
        f"{len(eligible):,}"
    )

    print(
        f"Excluded complaints: "
        f"{len(features) - len(eligible):,}"
    )

    print(
        f"Complaints with candidate symptoms: "
        f"{candidate_complaints:,}"
    )

    print(
        f"Complaints with affirmed symptoms: "
        f"{affirmed_complaints:,}"
    )

    print(
        f"Candidate relationships: "
        f"{len(relationships):,}"
    )

    print(
        f"Affirmed relationships: "
        f"{len(affirmed):,}"
    )

    print(
        f"Candidate detection rate: "
        f"{report['candidate_detection_pct']:.2f}%"
    )

    print(
        f"Affirmed detection rate: "
        f"{report['affirmed_detection_pct']:.2f}%"
    )

    print(
        f"Extraction duration: "
        f"{format_duration(extraction_seconds)}"
    )

    print(
        f"Pipeline duration: "
        f"{format_duration(total_seconds)}"
    )

    print("\nTOP 10 DETECTED SYMPTOMS")

    print(
        frequency[
            [
                "symptom_id",
                "symptom_name",
                "candidate_complaints",
                "affirmed_complaints",
                "affirmed_detection_pct",
            ]
        ].head(10).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nPROCESSING STATUS")

    print(
        features["processing_status"]
        .value_counts().to_string()
    )

    print("\nOUTPUT FILES")

    for path in [
        FEATURES_FILE,
        RELATIONSHIPS_FILE,
        REPORT_FILE,
    ]:

        print(
            f"{path.name}: "
            f"{path.stat().st_size / (1024 ** 2):.2f} MiB"
        )

    print("\n[PASS] All integrity checks completed")

    print("[PASS] No narrative text included in outputs")

    print("[PASS] Aggregate reports generated")

    print("\nFULL DATASET SYMPTOM EXTRACTION COMPLETED")

    print(
        "Results are exploratory symptom detections, "
        "not verified defect prevalence."
    )


if __name__ == "__main__":

    main()