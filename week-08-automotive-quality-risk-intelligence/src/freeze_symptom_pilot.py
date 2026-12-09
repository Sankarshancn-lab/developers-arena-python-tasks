"""
Freeze the completed development symptom annotation pilot.

Purpose:
    Validate annotation integrity, verify sample alignment,
    record evaluation scope and preserve reproducibility.

Version: 1.0.0
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOCAL_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "symptom_validation_local"
)

REPORTS_DIR = PROJECT_ROOT / "reports"
DOCS_DIR = PROJECT_ROOT / "docs"

ANNOTATION_FILE = LOCAL_DIR / "development_annotation.csv"

MANIFEST_FILE = LOCAL_DIR / "development_sample_manifest.csv"

NLP_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "complaint_nlp_local.parquet"
)

DICTIONARY_FILE = PROJECT_ROOT / "src" / "symptom_dictionary.py"

EXTRACTION_FILE = PROJECT_ROOT / "src" / "symptom_extraction.py"

GUIDELINES_FILE = DOCS_DIR / "symptom_annotation_guidelines.md"

REFERENCE_FILE = DOCS_DIR / "symptom_annotation_reference.csv"

FROZEN_FILE = LOCAL_DIR / "development_pilot_frozen.csv"

REPORT_FILE = REPORTS_DIR / "symptom_pilot_freeze_report.json"

METHODOLOGY_FILE = DOCS_DIR / "symptom_validation_methodology.md"

PILOT_SIZE = 30
EXPECTED_SAMPLE_SIZE = 100

SYMPTOM_IDS = [
    f"SYM{i:03d}"
    for i in range(1, 21)
]

CONTEXT_ORDER = ["A", "N", "U", "H", "M"]


def sha256_file(path):
    """Calculate SHA-256 without loading the whole file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def require(condition, message):
    """Raise an error when an integrity check fails."""

    if not condition:
        raise ValueError(message)


def valid_label(value):
    """Validate completed annotation labels."""

    if value == "X":
        return True

    parts = value.split(";")

    if not parts:
        return False

    if any(part not in CONTEXT_ORDER for part in parts):
        return False

    if len(parts) != len(set(parts)):
        return False

    expected_order = [
        code for code in CONTEXT_ORDER
        if code in parts
    ]

    return parts == expected_order


def main():

    print("=" * 65)
    print("SYMPTOM PILOT FREEZE")
    print("=" * 65)

    required_files = [
        ANNOTATION_FILE,
        MANIFEST_FILE,
        NLP_FILE,
        DICTIONARY_FILE,
        EXTRACTION_FILE,
        GUIDELINES_FILE,
        REFERENCE_FILE,
    ]

    for path in required_files:
        require(
            path.is_file(),
            f"Required file missing: {path}"
        )

    print("[PASS] Required files available")

    for path in [
        FROZEN_FILE,
        REPORT_FILE,
        METHODOLOGY_FILE,
    ]:
        require(
            not path.exists(),
            f"Freeze output already exists: {path}"
        )

    annotations = pd.read_csv(
        ANNOTATION_FILE,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    manifest = pd.read_csv(
        MANIFEST_FILE,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )

    required_columns = [
        "annotation_id",
        "masked_text",
        "annotation_status",
        "annotator_id",
        *SYMPTOM_IDS,
        "annotation_notes",
        "review_required",
    ]

    require(
        list(annotations.columns) == required_columns,
        "Unexpected annotation schema"
    )

    require(
        len(annotations) == EXPECTED_SAMPLE_SIZE,
        "Unexpected annotation sample size"
    )

    require(
        len(manifest) == EXPECTED_SAMPLE_SIZE,
        "Unexpected manifest sample size"
    )

    require(
        annotations["annotation_id"].is_unique,
        "Duplicate annotation IDs"
    )

    require(
        manifest["annotation_id"].is_unique,
        "Duplicate manifest annotation IDs"
    )

    require(
        manifest["complaint_id"].is_unique,
        "Duplicate complaint IDs in manifest"
    )

    require(
        manifest["complaint_id"].str.strip().ne("").all(),
        "Missing complaint IDs"
    )

    require(
        annotations["annotation_id"].tolist()
        == manifest["annotation_id"].tolist(),
        "Annotation and manifest order mismatch"
    )

    expected_ids = [
        f"DEV-{i:04d}"
        for i in range(1, EXPECTED_SAMPLE_SIZE + 1)
    ]

    require(
        annotations["annotation_id"].tolist()
        == expected_ids,
        "Unexpected annotation ID sequence"
    )

    require(
        manifest["temporal_split"].eq("DEVELOPMENT").all(),
        "Unexpected temporal split"
    )

    print("[PASS] Sample and manifest integrity")

    pilot = annotations.iloc[:PILOT_SIZE].copy()

    remaining = annotations.iloc[PILOT_SIZE:].copy()

    require(
        pilot["annotation_status"].eq("COMPLETED").all(),
        "Pilot contains incomplete annotations"
    )

    require(
        remaining["annotation_status"].eq("PENDING").all(),
        "Unexpected annotations outside pilot"
    )

    require(
        remaining[SYMPTOM_IDS].eq("").all().all(),
        "Pending records contain symptom labels"
    )

    require(
        pilot["review_required"].eq("NO").all(),
        "Pilot contains unresolved reviews"
    )

    require(
        pilot["annotator_id"].str.strip().ne("").all(),
        "Missing annotator identifiers"
    )

    require(
        pilot["masked_text"].str.strip().ne("").all(),
        "Missing complaint narratives"
    )

    require(
        pilot[SYMPTOM_IDS].ne("").all().all(),
        "Missing symptom labels"
    )

    invalid_labels = [
        (annotation_id, symptom_id, value)
        for annotation_id, *values in pilot[
            ["annotation_id", *SYMPTOM_IDS]
        ].itertuples(index=False, name=None)
        for symptom_id, value in zip(SYMPTOM_IDS, values)
        if not valid_label(value)
    ]

    require(
        not invalid_labels,
        f"Invalid labels: {invalid_labels}"
    )

    print("[PASS] Annotation status and label integrity")

    source = pd.read_parquet(
        NLP_FILE,
        columns=[
            "complaint_id",
            "masked_text",
            "availability_date",
            "temporal_split",
        ]
    )

    source["complaint_id"] = source["complaint_id"].astype(str)

    require(
        source["complaint_id"].is_unique,
        "Duplicate source complaint IDs"
    )

    pilot_manifest = manifest.iloc[:PILOT_SIZE].copy()

    linked = pilot.merge(
        pilot_manifest[
            [
                "annotation_id",
                "complaint_id",
                "availability_date",
                "temporal_split",
            ]
        ],
        on="annotation_id",
        how="left",
        validate="one_to_one"
    )

    source_check = linked.merge(
        source,
        on="complaint_id",
        how="left",
        suffixes=("_annotation", "_source"),
        validate="one_to_one",
        indicator=True
    )

    require(
        source_check["_merge"].eq("both").all(),
        "Some pilot complaints are missing from source data"
    )

    require(
        source_check["masked_text_annotation"]
        .eq(source_check["masked_text_source"])
        .all(),
        "Annotated narratives differ from source narratives"
    )

    require(
        source_check["temporal_split_source"]
        .eq("DEVELOPMENT")
        .all(),
        "Non-development complaint detected"
    )

    require(
        pd.to_datetime(
            source_check["availability_date_annotation"]
        ).eq(
            pd.to_datetime(
                source_check["availability_date_source"]
            )
        ).all(),
        "Availability date mismatch"
    )

    print("[PASS] Source narrative and temporal alignment")

    label_distribution = {
        str(label): int(count)
        for label, count in
        pilot[SYMPTOM_IDS].stack().value_counts().items()
    }

    positive_support = {
        symptom_id: int(
            pilot[symptom_id].map(
                lambda value: "A" in value.split(";")
            ).sum()
        )
        for symptom_id in SYMPTOM_IDS
    }

    total_decisions = PILOT_SIZE * len(SYMPTOM_IDS)

    total_positive = sum(positive_support.values())

    supported_categories = [
        symptom_id
        for symptom_id, count in positive_support.items()
        if count > 0
    ]

    unsupported_categories = [
        symptom_id
        for symptom_id, count in positive_support.items()
        if count == 0
    ]

    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    linked.to_csv(
        FROZEN_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("[PASS] Frozen pilot dataset created")

    file_hashes = {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path)
        for path in [*required_files, FROZEN_FILE]
    }

    report = {
        "freeze_version": "1.0.0",
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "evaluation_type": "PRELIMINARY_DEVELOPMENT_PILOT",
        "annotation_method": (
            "AI-assisted annotation with human review confirmation"
        ),
        "independent_ground_truth": False,
        "sample": {
            "original_development_sample": EXPECTED_SAMPLE_SIZE,
            "pilot_sample_size": PILOT_SIZE,
            "pending_outside_pilot": len(remaining),
            "selection_method": (
                "First 30 records of the previously "
                "randomly ordered development sample"
            ),
            "temporal_split": "DEVELOPMENT",
            "annotation_ids": pilot["annotation_id"].tolist(),
        },
        "integrity": {
            "completed": PILOT_SIZE,
            "missing_labels": 0,
            "duplicate_annotation_ids": 0,
            "unresolved_reviews": 0,
            "source_alignment_verified": True,
            "manifest_alignment_verified": True,
        },
        "label_distribution": label_distribution,
        "total_symptom_decisions": total_decisions,
        "affirmed_symptom_decisions": total_positive,
        "nonpositive_symptom_decisions": (
            total_decisions - total_positive
        ),
        "affirmed_support_by_category": positive_support,
        "supported_categories": supported_categories,
        "unsupported_categories": unsupported_categories,
        "all_nonpositive_baseline_accuracy": (
            (total_decisions - total_positive)
            / total_decisions
        ),
        "file_sha256": file_hashes,
        "limitations": [
            "Small development-only pilot sample.",
            "Annotations were AI-assisted and human-reviewed.",
            "No independent second annotator.",
            "No inter-annotator agreement measurement.",
            "No independent validation or holdout evaluation.",
            "Pilot size was reduced from the original plan.",
            "Rare symptom categories have limited or zero support.",
            "Complaint narratives do not establish confirmed defects.",
            "Privacy masking does not guarantee anonymization.",
        ],
    }

    with REPORT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    methodology = """# Symptom Extraction Validation Methodology

## 1. Objective

Conduct a preliminary evaluation of the rule-based automotive
symptom extraction pipeline against reviewed complaint annotations.

## 2. Evaluation Scope

The original sampling plan included 100 development,
100 validation and 200 holdout complaints.

Due to annotation effort and the broader business analysis
objectives, the current evaluation was reduced to a pilot
of 30 development complaints.

The first 30 records from the previously randomly ordered
development sample were selected.

The remaining 70 development records remain pending.

No independent validation or holdout accuracy is claimed.

## 3. Annotation Procedure

Each complaint was reviewed against 20 predefined automotive
symptom categories using annotation protocol version 1.1.0.

Annotation suggestions were generated with AI assistance
and reviewed through the local annotation application.

The resulting labels are preliminary reference annotations,
not independently established ground truth.

## 4. Annotation Labels

- A: Affirmed
- N: Negated
- U: Uncertain
- H: Hypothetical
- M: Ambiguous
- X: Not supported
- R: Review required

Multiple context labels may be assigned when supported
by the same complaint.

The primary binary evaluation treats any label containing
A as positive. Other completed labels are nonpositive.

Nonpositive labels do not prove that a symptom was absent
from the actual vehicle.

## 5. Evaluation Metrics

The evaluation will report:

- True positives, false positives and false negatives
- True negatives
- Precision, recall and F1-score
- Micro-averaged metrics
- Macro-averaged metrics across supported categories
- Per-category support
- Context classification performance
- Error analysis
- All-nonpositive baseline accuracy

Undefined metrics will be explicitly identified.

## 6. Reproducibility

The pilot annotations, sample manifest, source data,
symptom dictionary, extraction algorithm and annotation
guidelines are recorded using SHA-256 fingerprints.

The extraction algorithm must not be modified before
the initial pilot evaluation.

Any subsequent modifications must be reported separately
from the frozen baseline.

## 7. Limitations

- Small sample size.
- Development-only evaluation.
- AI-assisted annotation.
- No independent second annotator.
- No inter-annotator agreement measurement.
- Limited positive examples.
- Severe class imbalance.
- Some symptom categories have no positive examples.
- No independent holdout performance estimate.
- Reported symptoms are not confirmed mechanical defects.

## 8. Privacy

Complaint-level narratives and frozen annotations remain
in the local ignored data directory.

Only aggregate evaluation results should be published
in the project repository.
"""

    METHODOLOGY_FILE.write_text(
        methodology,
        encoding="utf-8"
    )

    print("[PASS] Reproducibility report created")
    print("[PASS] Validation methodology documented")

    print("\n" + "=" * 65)
    print("PILOT FREEZE SUMMARY")
    print("=" * 65)

    print(f"Pilot complaints: {PILOT_SIZE}")
    print(f"Pending complaints: {len(remaining)}")
    print(f"Total symptom decisions: {total_decisions}")
    print(f"Affirmed decisions: {total_positive}")

    print(
        f"Supported symptom categories: "
        f"{len(supported_categories)}/20"
    )

    print(
        f"Unsupported symptom categories: "
        f"{len(unsupported_categories)}/20"
    )

    print(
        "All-nonpositive baseline accuracy: "
        f"{report['all_nonpositive_baseline_accuracy']:.2%}"
    )

    print("\nLabel distribution:")

    for label, count in label_distribution.items():
        print(f"  {label}: {count}")

    print("\nGenerated files:")

    for path in [
        FROZEN_FILE,
        REPORT_FILE,
        METHODOLOGY_FILE,
    ]:
        print(f"  {path.relative_to(PROJECT_ROOT)}")

    print("\nAll pilot freeze checks passed.")
    print("No extraction predictions have been generated.")
    print("Pilot is ready for baseline evaluation.")


if __name__ == "__main__":
    main()