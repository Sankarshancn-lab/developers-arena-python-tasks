"""
AQRI - Submission Dataset Export

Exports:
    data/raw_data.csv
    data/cleaned_data.csv

Original source datasets and processed analytical
datasets remain unchanged.
"""

from pathlib import Path
import csv
import json
import pandas as pd


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
PROCESSED = DATA / "processed"
REPORTS = ROOT / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)

RAW_SOURCE = (
    DATA
    / "raw"
    / "complaints"
    / "COMPLAINTS_RECEIVED_2020-2024.txt"
)

CLEAN_SOURCE = (
    PROCESSED / "complaints_cleaned.parquet"
)

RAW_OUTPUT = DATA / "raw_data.csv"
CLEAN_OUTPUT = DATA / "cleaned_data.csv"

RAW_TEMP = DATA / "raw_data.csv.tmp"
CLEAN_TEMP = DATA / "cleaned_data.csv.tmp"

REPORT_PATH = (
    REPORTS / "submission_dataset_export.json"
)

EXPECTED_RAW_ROWS = 413239
EXPECTED_CLEAN_ROWS = 290950
EXPECTED_SOURCE_COLUMNS = 51


# ==========================================================
# SOURCE COLUMN CONFIGURATION
# ==========================================================

# Original NHTSA column positions.
# Zero-based indexing.
#
# DEALER_ZIP = 44
# PROD_TYPE  = 45

raw_fields = {
    "ODINO": 1,
    "MAKETXT": 3,
    "MODELTXT": 4,
    "YEARTXT": 5,
    "CRASH": 6,
    "FAILDATE": 7,
    "FIRE": 8,
    "INJURED": 9,
    "DEATHS": 10,
    "COMPDESC": 11,
    "DATEA": 15,
    "LDATE": 16,
    "PROD_TYPE": 45
}

PRODUCT_TYPE_INDEX = raw_fields["PROD_TYPE"]

clean_columns = [
    "complaint_id",
    "make",
    "model",
    "model_year",
    "complaint_received_date",
    "incident_date",
    "availability_date",
    "reported_crash",
    "reported_fire",
    "reported_injuries",
    "reported_deaths",
    "reported_severe_outcome",
    "component_count",
    "multiple_components",
    "complaint_year",
    "reporting_delay_days"
]


# ==========================================================
# INPUT VALIDATION
# ==========================================================

print("=" * 65)
print("AQRI SUBMISSION DATASET EXPORT")
print("=" * 65)

if not RAW_SOURCE.is_file():
    raise FileNotFoundError(
        f"Raw complaint source missing:\n{RAW_SOURCE}"
    )

if not CLEAN_SOURCE.is_file():
    raise FileNotFoundError(
        f"Cleaned complaint source missing:\n{CLEAN_SOURCE}"
    )

print("[PASS] Original complaint source found")
print("[PASS] Cleaned complaint source found")

if RAW_OUTPUT.exists() or CLEAN_OUTPUT.exists():
    raise FileExistsError(
        "CSV exports already exist.\n"
        "Remove or archive the previous exports "
        "before regenerating them."
    )

# Remove temporary files from interrupted executions.

for temp_file in [RAW_TEMP, CLEAN_TEMP]:

    if temp_file.exists():
        temp_file.unlink()

print("[PASS] Output locations validated")
print("[PASS] Product type column index:", PRODUCT_TYPE_INDEX)


# ==========================================================
# EXPORT DATASETS
# ==========================================================

raw_count = 0
source_count = 0
excluded_count = 0
product_type_counts = {}

try:

    # ======================================================
    # RAW VEHICLE COMPLAINT EXPORT
    # ======================================================

    print("\n[STEP 1] Exporting raw vehicle complaint records")

    with open(
        RAW_SOURCE,
        encoding="utf-8-sig",
        newline=""
    ) as source:

        reader = csv.reader(
            source,
            delimiter="\t",
            quoting=csv.QUOTE_NONE
        )

        with open(
            RAW_TEMP,
            "w",
            encoding="utf-8",
            newline=""
        ) as output:

            writer = csv.writer(output)

            writer.writerow(raw_fields.keys())

            for row in reader:

                source_count += 1

                if len(row) != EXPECTED_SOURCE_COLUMNS:

                    raise ValueError(
                        f"Unexpected source record width "
                        f"at record {source_count:,}. "
                        f"Expected {EXPECTED_SOURCE_COLUMNS}, "
                        f"received {len(row)}."
                    )

                # Correct NHTSA product type index.

                product_type = (
                    row[PRODUCT_TYPE_INDEX]
                    .strip()
                    .upper()
                )

                product_type_counts[product_type] = (
                    product_type_counts.get(
                        product_type, 0
                    ) + 1
                )

                # Retain vehicle complaint records only.

                if product_type != "V":

                    excluded_count += 1

                    continue

                writer.writerow([
                    row[index]
                    for index in raw_fields.values()
                ])

                raw_count += 1

                if raw_count % 100000 == 0:

                    print(
                        f"  Exported "
                        f"{raw_count:,} vehicle records"
                    )

    print("\nSource record summary")

    print(
        "  Total source records:",
        f"{source_count:,}"
    )

    print(
        "  Vehicle complaint records:",
        f"{raw_count:,}"
    )

    print(
        "  Excluded non-vehicle records:",
        f"{excluded_count:,}"
    )

    print("\nProduct type distribution")

    for product_type, count in sorted(
        product_type_counts.items()
    ):

        print(
            f"  {product_type or 'EMPTY'}: "
            f"{count:,}"
        )

    # Validate before creating final output.

    if raw_count != EXPECTED_RAW_ROWS:

        raise ValueError(
            f"Raw vehicle record count mismatch.\n"
            f"Expected: {EXPECTED_RAW_ROWS:,}\n"
            f"Actual:   {raw_count:,}"
        )

    if source_count != raw_count + excluded_count:

        raise ValueError(
            "Source record reconciliation failed."
        )

    print("[PASS] Raw vehicle record count verified")


    # ======================================================
    # CLEANED COMPLAINT EXPORT
    # ======================================================

    print("\n[STEP 2] Exporting cleaned complaint records")

    cleaned = pd.read_parquet(
        CLEAN_SOURCE,
        columns=clean_columns
    )

    clean_count = len(cleaned)

    if clean_count != EXPECTED_CLEAN_ROWS:

        raise ValueError(
            f"Cleaned complaint count mismatch.\n"
            f"Expected: {EXPECTED_CLEAN_ROWS:,}\n"
            f"Actual:   {clean_count:,}"
        )

    if cleaned["complaint_id"].isna().any():

        raise ValueError(
            "Missing complaint identifiers detected."
        )

    if not cleaned["complaint_id"].is_unique:

        raise ValueError(
            "Duplicate complaint identifiers detected."
        )

    cleaned.to_csv(
        CLEAN_TEMP,
        index=False,
        encoding="utf-8"
    )

    print(
        "[PASS] Cleaned complaint records:",
        f"{clean_count:,}"
    )

    print("[PASS] Complaint identifiers are unique")
    print("[PASS] Cleaned record count verified")


    # ======================================================
    # FINAL EXPORT VALIDATION
    # ======================================================

    print("\n[STEP 3] Validating CSV export files")

    def validate_csv(path, expected_columns):

        with open(
            path,
            encoding="utf-8",
            newline=""
        ) as file:

            reader = csv.reader(file)

            header = next(reader)

            if header != list(expected_columns):

                raise ValueError(
                    f"Unexpected CSV header: {path.name}"
                )

            count = 0

            for row in reader:

                if len(row) != len(expected_columns):

                    raise ValueError(
                        f"Invalid CSV record width: "
                        f"{path.name}, row {count + 2}"
                    )

                count += 1

        return count

    verified_raw_count = validate_csv(
        RAW_TEMP,
        raw_fields.keys()
    )

    verified_clean_count = validate_csv(
        CLEAN_TEMP,
        clean_columns
    )

    if verified_raw_count != EXPECTED_RAW_ROWS:

        raise ValueError(
            "Raw CSV verification failed."
        )

    if verified_clean_count != EXPECTED_CLEAN_ROWS:

        raise ValueError(
            "Cleaned CSV verification failed."
        )

    print("[PASS] Raw CSV structure and row count verified")
    print("[PASS] Cleaned CSV structure and row count verified")

    # Publish final files only after validation.

    RAW_TEMP.replace(RAW_OUTPUT)
    CLEAN_TEMP.replace(CLEAN_OUTPUT)

    print("[PASS] Final CSV files created")


except Exception:

    # Remove incomplete temporary files.

    for temp_file in [RAW_TEMP, CLEAN_TEMP]:

        if temp_file.exists():

            temp_file.unlink()

    raise


# ==========================================================
# FILE SIZE CALCULATION
# ==========================================================

raw_size_mb = round(
    RAW_OUTPUT.stat().st_size / 1024**2,
    2
)

clean_size_mb = round(
    CLEAN_OUTPUT.stat().st_size / 1024**2,
    2
)


# ==========================================================
# EXPORT REPORT
# ==========================================================

print("\n[STEP 4] Generating export documentation")

report = {

    "project": "Automotive Quality Risk Intelligence",

    "source": (
        "National Highway Traffic Safety Administration"
    ),

    "study_period": {
        "start": "2020-01-01",
        "end": "2024-12-31"
    },

    "source_summary": {
        "total_source_records": source_count,
        "vehicle_records": raw_count,
        "excluded_non_vehicle_records": excluded_count,
        "product_type_counts": product_type_counts,
        "source_column_count": EXPECTED_SOURCE_COLUMNS,
        "product_type_column_index": PRODUCT_TYPE_INDEX
    },

    "raw_export": {
        "filename": "data/raw_data.csv",
        "rows": raw_count,
        "column_count": len(raw_fields),
        "columns": list(raw_fields),
        "size_mib": raw_size_mb,
        "description": (
            "Column-selected original vehicle complaint "
            "records. Repeated complaint identifiers "
            "are intentionally retained."
        )
    },

    "cleaned_export": {
        "filename": "data/cleaned_data.csv",
        "rows": clean_count,
        "column_count": len(clean_columns),
        "columns": clean_columns,
        "size_mib": clean_size_mb,
        "unique_complaint_identifiers": True,
        "description": (
            "Deduplicated complaint-level analytical "
            "records with selected cleaned fields."
        )
    },

    "validation": {
        "raw_expected_rows": EXPECTED_RAW_ROWS,
        "raw_verified_rows": verified_raw_count,
        "cleaned_expected_rows": EXPECTED_CLEAN_ROWS,
        "cleaned_verified_rows": verified_clean_count,
        "source_record_reconciliation": True,
        "csv_structure_verified": True
    },

    "privacy": {
        "narrative_columns_excluded": True,
        "vin_column_excluded": True,
        "dealer_contact_columns_excluded": True,
        "direct_personal_fields_excluded": True,
        "complaint_identifiers_retained": True,
        "complete_anonymization_guaranteed": False,
        "public_release_review_required": True
    },

    "original_analytical_datasets_modified": False,

    "export_status": "SUCCESS"
}

REPORT_PATH.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print(
    "[CREATED]",
    REPORT_PATH.relative_to(ROOT)
)


# ==========================================================
# DATASET DOCUMENTATION
# ==========================================================

documentation = f"""
# AQRI Submission Dataset Exports

## Overview

These CSV files are submission-oriented exports from
the Automotive Quality Risk Intelligence project.

Source: National Highway Traffic Safety Administration
(NHTSA).

Primary study period: 2020-2024.

Market: United States.

## Dataset Summary

| Dataset | Records | Columns | Size |
|---|---:|---:|---:|
| raw_data.csv | {raw_count:,} | {len(raw_fields)} | {raw_size_mb:.2f} MiB |
| cleaned_data.csv | {clean_count:,} | {len(clean_columns)} | {clean_size_mb:.2f} MiB |

## raw_data.csv

Contains {raw_count:,} original vehicle complaint source
records with selected original NHTSA fields.

Repeated complaint identifiers are intentionally retained
because a complaint may involve multiple components.

Non-vehicle product records are excluded.

The exported field values retain their original source
representation.

## cleaned_data.csv

Contains {clean_count:,} deduplicated complaint-level
records with selected analytical fields.

The cleaned export includes standardized vehicle
identifiers, dates, reported safety outcomes, component
counts and reporting-delay information.

## Source Record Reconciliation

- Original source records: {source_count:,}
- Vehicle complaint records: {raw_count:,}
- Excluded non-vehicle records: {excluded_count:,}
- Unique cleaned complaints: {clean_count:,}

## Important Notes

These files are submission-oriented complaint dataset
exports, not replacements for the complete relational
analytical datasets.

Recall, investigation and supporting document data
remain in the original pipeline structure.

The original source data and processed Parquet files
remain unchanged.

## Privacy

Narrative descriptions, VIN fields and dealer contact
fields are excluded.

Complaint identifiers and selected vehicle and incident
attributes remain present.

Column selection does not guarantee complete
anonymization.

Public distribution requires a separate privacy review.

## Reproducibility

Dataset export script:

    python src/export_submission_datasets.py

Validation report:

    reports/submission_dataset_export.json

Official source:

https://www.nhtsa.gov/nhtsa-datasets-and-apis
"""

documentation_path = DATA / "README.md"

documentation_path.write_text(
    documentation.strip() + "\n",
    encoding="utf-8"
)

print(
    "[CREATED]",
    documentation_path.relative_to(ROOT)
)


# ==========================================================
# FINAL OUTPUT SUMMARY
# ==========================================================

print("\n" + "=" * 65)
print("FINAL DATASET EXPORT SUMMARY")
print("=" * 65)

print(
    "Original source records:",
    f"{source_count:,}"
)

print(
    "Raw vehicle records:",
    f"{raw_count:,}"
)

print(
    "Excluded non-vehicle records:",
    f"{excluded_count:,}"
)

print(
    "Cleaned complaint records:",
    f"{clean_count:,}"
)

print("\nOUTPUT FILES")

for path in [
    RAW_OUTPUT,
    CLEAN_OUTPUT,
    REPORT_PATH,
    documentation_path
]:

    size = path.stat().st_size / 1024**2

    print(
        "[PASS]",
        path.relative_to(ROOT),
        f"({size:.2f} MiB)"
    )

print("\n[PASS] Raw record count verified")
print("[PASS] Cleaned record count verified")
print("[PASS] CSV structures verified")
print("[PASS] Original analytical datasets preserved")

print("\nDATASET EXPORT COMPLETED SUCCESSFULLY")
print("=" * 65)