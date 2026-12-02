# AQRI | Consolidated methodology

## Objective and scope
Identify emerging vehicle-component complaint trends and prioritize engineering review using NHTSA US vehicle complaints received in 2020–2024. Recall reports through 2025 provide subsequent outcomes; 2010–2019 recalls provide historical context. Source: https://www.nhtsa.gov/nhtsa-datasets-and-apis

## Data engineering
1. Validate flat-file widths and CSV schemas using `src/data_validator.py`; profile sources and audit identifiers.
2. Clean vehicle complaints into one row per complaint and a separate complaint-component bridge (`clean_complaints.py`). Retain availability proxy max(receipt, record addition). Clean recall campaigns and vehicle relationships separately (`clean_recalls.py`); do not sum repeated campaign affected-unit counts.
3. Clean investigations and recall documents for supplementary context. Harmonize component roots using deterministic mappings (`harmonize_components.py`). Exclude unknown and non-matchable categories from primary matching.
4. Build complaint-family and recall-family tables (`prepare_analytics.py`). Distinguish unique complaints from overlapping memberships.

## Analysis
- Descriptive EDA: annual/monthly trends, Pareto concentration, component severity, vehicle counts (`eda_visualizations.py`).
- Exploratory inference: chi-square, relative risks, binomial regression and Mann–Whitney with Holm adjustment (`statistical_analysis.py`). Association is not causation; clustering and selection effects remain.
- Supplementary NLP: mask selected privacy patterns, fit TF-IDF on 2020–2022 only, extract distinctive terms, and use a versioned symptom dictionary. The 30-document AI-assisted development pilot was reused for revision and evaluation; F1 improved from 0.182 to 0.667 but independent accuracy remains unknown. Masking is not anonymization.
- Temporal monitoring: monthly make/model/model-year/component-family panel begins at first observation. Prior 12-month baseline excludes current month. Detect volume anomalies, sustained growth, emerging low-history clusters and safety concentration (`temporal_feature_engineering.py`, `quality_alert_detection.py`).
- Risk scoring: weighted, capped volume, anomaly, growth, severity and signal indices; independent safety-first review route. Missing evidence contributes zero and is disclosed (`quality_risk_scoring.py`).
- Retrospective evaluation: exact normalized vehicle cohort plus component family; strictly subsequent recall report receipt within 30/90/180/365 days. Exclude incomplete follow-up from rates. Vehicle-cohort-only matching is a broader secondary measure. Compare equal monthly workloads against current and recent complaint volume (`recall_baseline_comparison.py`).

## Results and limitations
290,950 complaints; 4,547 study recall campaigns; 2,196,860 group-month observations; 10,900 alerts; 577 associated alerts within 180 days (5.29%); 191 distinct matched campaigns; median earliest matching alert 125 days before receipt. Overall alert association exceeded current volume (4.83%) but 2024 holdout underperformed (4.78% vs 5.66%). The composite ranking also underperformed volume ranking overall. Counts lack exposure denominators; matching is not defect confirmation; recall receipt is not first awareness; unmatched alerts are not proven false positives. Historical revisions may affect point-in-time fidelity. The holdout was previously examined descriptively. No prospective benefits established.

Detailed module methods and audit outputs remain in docs/ and reports/. The notebooks reuse frozen outputs and independently recompute selected summaries; they do not overwrite the pipeline. Raw source acquisition and full rebuilding require the original inputs and module sequence.
