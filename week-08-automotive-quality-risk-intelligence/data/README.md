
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
| raw_data.csv | 413,239 | 13 | 32.97 MiB |
| cleaned_data.csv | 290,950 | 16 | 24.37 MiB |

## raw_data.csv

Contains 413,239 original vehicle complaint source
records with selected original NHTSA fields.

Repeated complaint identifiers are intentionally retained
because a complaint may involve multiple components.

Non-vehicle product records are excluded.

The exported field values retain their original source
representation.

## cleaned_data.csv

Contains 290,950 deduplicated complaint-level
records with selected analytical fields.

The cleaned export includes standardized vehicle
identifiers, dates, reported safety outcomes, component
counts and reporting-delay information.

## Source Record Reconciliation

- Original source records: 418,884
- Vehicle complaint records: 413,239
- Excluded non-vehicle records: 5,645
- Unique cleaned complaints: 290,950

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
