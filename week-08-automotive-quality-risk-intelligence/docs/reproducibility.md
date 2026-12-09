# AQRI Reproducibility Guide

## Environment

Use Python 3.10 and requirements.txt.

Official data source:

https://www.nhtsa.gov/nhtsa-datasets-and-apis

Consult src/config.py for expected input file locations.

## Core processing order

Run the scripts from the project root in this order.
Use a fresh working copy for full regeneration.

    python src/data_validator.py
    python src/data_profiler.py
    python src/complaint_consistency.py
    python src/recall_consistency.py
    python src/investigation_consistency.py
    python src/clean_complaints.py
    python src/clean_recalls.py
    python src/clean_investigations.py
    python src/clean_recall_documents.py
    python src/component_audit.py
    python src/harmonize_components.py
    python src/matching_feasibility.py
    python src/prepare_analytics.py
    python src/eda_visualizations.py
    python src/statistical_analysis.py
    python src/narrative_profiler.py
    python src/nlp_preprocessing.py
    python src/tfidf_features.py
    python src/component_terminology.py
    python src/automotive_term_audit.py
    python src/extract_dataset_symptoms.py
    python src/symptom_analysis_visualizations.py
    python src/monthly_complaint_aggregation.py
    python src/temporal_feature_engineering.py
    python src/quality_alert_detection.py
    python src/quality_risk_scoring.py
    python src/prepare_recall_validation_data.py
    python src/retrospective_recall_validation.py
    python src/recall_baseline_comparison.py
    python src/final_risk_visualizations.py

## Execution Notes

Several scripts protect existing outputs against overwriting
and verify upstream file fingerprints.

Exact reproduction requires the original source snapshots,
mapping files and script versions.

The original symptom evaluation additionally requires
local pilot annotations and historical dictionary versions.

Updated NHTSA downloads may contain revised records.

## Dashboard

    streamlit run dashboard/app.py

## Privacy

Do not publish unreviewed narratives, VINs, phone numbers
or private annotation artifacts.

Published notebooks and aggregate reports support review
of existing results without distributing raw narratives.
