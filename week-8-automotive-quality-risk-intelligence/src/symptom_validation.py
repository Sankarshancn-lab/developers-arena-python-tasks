"""
Automotive Quality Risk Intelligence.

Reproducible manual annotation sample generation
for automotive symptom extraction validation.

Version: 1.0.0

Manual annotation files contain masked narratives
and must remain local.

Engine predictions are deliberately excluded
from manual annotation files.
"""

import argparse
import hashlib
import json

from pathlib import Path

import pandas as pd

from symptom_dictionary import (
    DICTIONARY_VERSION,
    compile_dictionary,
)

from symptom_extraction import EXTRACTION_VERSION


# ==========================================================
# CONFIGURATION
# ==========================================================

VALIDATION_VERSION = "1.0.0"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "complaint_nlp_local.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "symptom_validation_local"
)

REPORTS_DIR = PROJECT_ROOT / "reports"

DOCS_DIR = PROJECT_ROOT / "docs"

RANDOM_STATE = 42

SAMPLE_SIZES = {
    "DEVELOPMENT": 100,
    "VALIDATION": 100,
    "HOLDOUT": 200,
}

SPLIT_SEEDS = {
    "DEVELOPMENT": 42,
    "VALIDATION": 43,
    "HOLDOUT": 44,
}

EXPECTED_POPULATIONS = {
    "DEVELOPMENT": 160730,
    "VALIDATION": 62775,
    "HOLDOUT": 67445,
}

REQUIRED_COLUMNS = [
    "complaint_id",
    "availability_date",
    "masked_text",
    "nlp_eligible",
    "temporal_split",
    "duplicate_cleaned_narrative",
]

COMPILED_DICTIONARY = compile_dictionary()

SYMPTOM_IDS = sorted(COMPILED_DICTIONARY)


# ==========================================================
# ANNOTATION LABELS
# ==========================================================

ANNOTATION_LABELS = {
    "A": "AFFIRMED",
    "N": "NEGATED",
    "U": "UNCERTAIN",
    "H": "HYPOTHETICAL",
    "M": "AMBIGUOUS",
    "X": "NOT_MENTIONED",
    "R": "REVIEW_REQUIRED",
}


# ==========================================================
# FILE INTEGRITY
# ==========================================================

def calculate_sha256(file_path):

    digest = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


# ==========================================================
# LOAD AND VALIDATE INPUT
# ==========================================================

def load_dataset():

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    data = pd.read_parquet(
        INPUT_FILE,
        columns=REQUIRED_COLUMNS,
    )

    assert len(data) == 290950, (
        "Unexpected complaint population."
    )

    assert data["complaint_id"].notna().all()

    assert data["complaint_id"].is_unique

    assert data["availability_date"].notna().all()

    assert set(
        data["temporal_split"].unique()
    ) == set(SAMPLE_SIZES)

    actual_populations = (
        data["temporal_split"]
        .value_counts()
        .to_dict()
    )

    assert actual_populations == EXPECTED_POPULATIONS, (
        "Unexpected temporal split populations."
    )

    expected_split = (
        data["availability_date"]
        .dt.year
        .map({
            2020: "DEVELOPMENT",
            2021: "DEVELOPMENT",
            2022: "DEVELOPMENT",
            2023: "VALIDATION",
            2024: "HOLDOUT",
        })
    )

    assert expected_split.eq(
        data["temporal_split"]
    ).all(), (
        "Temporal split assignment mismatch."
    )

    return data


# ==========================================================
# GENERATE SYMPTOM REFERENCE
# ==========================================================

def generate_symptom_reference():

    records = []

    for symptom_id in SYMPTOM_IDS:

        definition = COMPILED_DICTIONARY[
            symptom_id
        ]

        records.append({
            "symptom_id": symptom_id,
            "symptom_name": definition["name"],
        })

    reference = pd.DataFrame(records)

    output_file = (
        DOCS_DIR
        / "symptom_annotation_reference.csv"
    )

    reference.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig",
    )

    return reference


# ==========================================================
# RANDOM SAMPLE GENERATION
# ==========================================================

def generate_sample(data, split):

    population = data.loc[
        data["temporal_split"].eq(split)
    ].copy()

    population = population.sort_values(
        "complaint_id"
    ).reset_index(drop=True)

    sample_size = SAMPLE_SIZES[split]

    if len(population) < sample_size:

        raise ValueError(
            f"Insufficient records for {split}"
        )

    sample = population.sample(
        n=sample_size,
        replace=False,
        random_state=SPLIT_SEEDS[split],
    ).reset_index(drop=True)

    prefix = {
        "DEVELOPMENT": "DEV",
        "VALIDATION": "VAL",
        "HOLDOUT": "HLD",
    }[split]

    sample.insert(
        0,
        "annotation_id",
        [
            f"{prefix}-{index:04d}"
            for index in range(
                1,
                len(sample) + 1,
            )
        ],
    )

    assert sample["complaint_id"].is_unique

    assert len(sample) == sample_size

    assert sample["temporal_split"].eq(
        split
    ).all()

    return sample


# ==========================================================
# CREATE BLIND ANNOTATION TEMPLATE
# ==========================================================

def create_annotation_template(sample):

    annotation = sample[
        [
            "annotation_id",
            "masked_text",
        ]
    ].copy()

    annotation["annotation_status"] = "PENDING"

    annotation["annotator_id"] = ""

    for symptom_id in SYMPTOM_IDS:

        annotation[symptom_id] = ""

    annotation["annotation_notes"] = ""

    annotation["review_required"] = ""

    return annotation


# ==========================================================
# SAVE LOCAL ANNOTATION FILES
# ==========================================================

def save_sample(sample, annotation, split):

    split_name = split.lower()

    annotation_file = (
        OUTPUT_DIR
        / f"{split_name}_annotation.csv"
    )

    manifest_file = (
        OUTPUT_DIR
        / f"{split_name}_sample_manifest.csv"
    )

    if annotation_file.exists() or manifest_file.exists():

        raise FileExistsError(
            f"Sample files already exist for {split}. "
            "Existing annotations will not be overwritten."
        )

    manifest = sample[
        [
            "annotation_id",
            "complaint_id",
            "availability_date",
            "temporal_split",
            "nlp_eligible",
            "duplicate_cleaned_narrative",
        ]
    ].copy()

    # Guard against accidentally including predictions
    # or additional private information.

    forbidden_columns = {
        "affirmed_symptom_ids",
        "predicted_symptoms",
        "reported_severe_outcome",
        "cleaned_text",
    }

    assert not (
        forbidden_columns
        & set(annotation.columns)
    )

    assert len(annotation) == len(manifest)

    assert annotation["annotation_id"].is_unique

    assert manifest["annotation_id"].is_unique

    assert annotation["annotation_id"].equals(
        manifest["annotation_id"]
    )

    annotation.to_csv(
        annotation_file,
        index=False,
        encoding="utf-8-sig",
    )

    manifest.to_csv(
        manifest_file,
        index=False,
        encoding="utf-8-sig",
    )

    return annotation_file, manifest_file


# ==========================================================
# SAVE REPRODUCIBILITY REPORT
# ==========================================================

def save_report(
    sample,
    split,
    annotation_file,
    manifest_file,
):

    report = {

        "validation_version": VALIDATION_VERSION,

        "dictionary_version": DICTIONARY_VERSION,

        "extraction_version": EXTRACTION_VERSION,

        "temporal_split": split,

        "population_size": EXPECTED_POPULATIONS[split],

        "sample_size": int(len(sample)),

        "random_seed": SPLIT_SEEDS[split],

        "sampling_method": (
            "Simple random sampling without replacement"
        ),

        "sampling_unit": "Unique complaint ID",

        "symptom_categories": len(SYMPTOM_IDS),

        "annotation_labels": ANNOTATION_LABELS,

        "nlp_eligible_records": int(
            sample["nlp_eligible"].sum()
        ),

        "duplicate_narrative_records": int(
            sample[
                "duplicate_cleaned_narrative"
            ].sum()
        ),

        "available_narratives": int(
            sample["masked_text"]
            .fillna("")
            .str.strip()
            .ne("")
            .sum()
        ),

        "predictions_excluded": True,

        "annotation_completed": False,

        "annotation_file_sha256_at_creation": (
            calculate_sha256(annotation_file)
        ),

        "manifest_file_sha256": (
            calculate_sha256(manifest_file)
        ),

        "input_dataset_sha256": (
            calculate_sha256(INPUT_FILE)
        ),

        "limitations": [
            "Sample size is a practical design choice.",
            "Rare symptoms may have insufficient support.",
            "Masked text is not guaranteed anonymous.",
            "Manual labels are not engineering diagnoses.",
            "Single annotator bias may remain.",
            "Duplicate narratives may reduce independence.",
        ],

    }

    report_file = (
        REPORTS_DIR
        / f"symptom_validation_{split.lower()}_report.json"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    return report


# ==========================================================
# MAIN PIPELINE
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate blind manual symptom annotation samples."
        )
    )

    parser.add_argument(
        "--split",
        choices=list(SAMPLE_SIZES),
        default="DEVELOPMENT",
    )

    args = parser.parse_args()

    split = args.split

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    DOCS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 75)

    print("MANUAL SYMPTOM VALIDATION SAMPLE GENERATION")

    print("=" * 75)

    print(
        f"Validation version: {VALIDATION_VERSION}"
    )

    print(
        f"Dictionary version: {DICTIONARY_VERSION}"
    )

    print(
        f"Extraction version: {EXTRACTION_VERSION}"
    )

    print(
        f"Requested split: {split}"
    )

    print("\nLoading NLP dataset...")

    data = load_dataset()

    print(
        f"Total complaint records: {len(data):,}"
    )

    print("\nTemporal split populations:")

    print(
        data["temporal_split"]
        .value_counts()
        .to_string()
    )

    reference = generate_symptom_reference()

    sample = generate_sample(
        data,
        split,
    )

    annotation = create_annotation_template(
        sample
    )

    annotation_file, manifest_file = save_sample(
        sample,
        annotation,
        split,
    )

    report = save_report(
        sample,
        split,
        annotation_file,
        manifest_file,
    )

    print("\n" + "=" * 75)

    print("SAMPLE GENERATION RESULTS")

    print("=" * 75)

    print(
        f"Population size: "
        f"{report['population_size']:,}"
    )

    print(
        f"Sample size: "
        f"{report['sample_size']}"
    )

    print(
        f"Random seed: "
        f"{report['random_seed']}"
    )

    print(
        f"Symptom categories: "
        f"{len(reference)}"
    )

    print(
        f"Available narratives: "
        f"{report['available_narratives']}"
    )

    print(
        f"NLP-eligible records: "
        f"{report['nlp_eligible_records']}"
    )

    print(
        f"Duplicate narrative records: "
        f"{report['duplicate_narrative_records']}"
    )

    print(
        "\nPredictions excluded from annotation: PASSED"
    )

    print(
        "Complaint ID uniqueness: PASSED"
    )

    print(
        "Temporal split integrity: PASSED"
    )

    print(
        "Annotation-manifest alignment: PASSED"
    )

    print(
        "Existing annotation overwrite protection: ENABLED"
    )

    print("\nGENERATED FILES")

    print(
        f"Annotation file: {annotation_file}"
    )

    print(
        f"Sample manifest: {manifest_file}"
    )

    print(
        f"Reference file: "
        f"{DOCS_DIR / 'symptom_annotation_reference.csv'}"
    )

    print(
        f"Report file: "
        f"{REPORTS_DIR / f'symptom_validation_{split.lower()}_report.json'}"
    )

    print("\nANNOTATION LABELS")

    for code, meaning in ANNOTATION_LABELS.items():

        print(
            f"{code}: {meaning}"
        )

    print(
        "\nSAMPLE GENERATION COMPLETED"
    )


if __name__ == "__main__":

    main()