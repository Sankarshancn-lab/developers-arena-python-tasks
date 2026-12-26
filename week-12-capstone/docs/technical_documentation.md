# Technical documentation

## Objectives

Binary churn classification, descriptive explanation and risk ranking.
Average Precision is the primary ranking metric.

## Dataset and data quality

500 records, nine columns, 53 churners. Training: 400 records, 42 churners.
Holdout: 100 records, 11 churners.

The data dictionary and quality reports document TotalCharges inconsistency.

## Model development

A fixed stratified 80/20 split preceded feature selection and tuning.
Preprocessing was fitted inside five-fold training cross-validation.

Baseline comparison, feature ablation, hyperparameter tuning and
threshold optimization used training data only.

Candidate: random_forest__without_total_charges_and_senior_citizen

Features: Tenure, MonthlyCharges, Contract, PaymentMethod, PaperlessBilling

Tuned parameters: {"model__max_depth": 3, "model__min_samples_leaf": 8}

Mean CV AP: 0.958106

Frozen threshold: 0.621278518746

CustomerID and Churn are excluded. TotalCharges and SeniorCitizen are
excluded from the final candidate. Strong tenure association warrants
investigation of data generation and availability at prediction time.

## Final holdout evidence

| Metric | Final holdout |
|---|---:|
| Average Precision | 0.9528 |
| ROC-AUC | 0.9918 |
| Precision | 0.8182 |
| Recall | 0.8182 |
| F1-score | 0.8182 |
| Accuracy | 96.0% |
| Top 10% capture | 81.8% |
| Top 20% capture | 100.0% |

| Actual / predicted | Retained | Churned |
|---|---:|---:|
| Retained | 87 | 2 |
| Churned | 2 | 9 |

No new holdout evaluation was performed by the documentation generator.

## Deployment

A shared prediction service validates the frozen model and returns
individual scores and rankings.

FastAPI exposes /health, /model-info, /predict and /rank.

Streamlit provides four interactive pages. Historical cohort ranking and
ROI are illustrative.

## Quality

Recorded tests passed: 104.

Model SHA-256: 14892cdf419219bb1521c647c77ca567e707b1cfae21797e08b8817fc0e8d9a6

## Requirements mapping

| Requirement | Evidence |
|---|---|
| Business objectives | README and business report |
| Data validation | Data dictionary and quality reports |
| EDA | Executed notebook and figures |
| Model selection | Baseline and model-comparison reports |
| Final evaluation | Frozen holdout report and model metadata |
| Deployment | FastAPI and Streamlit |
| Testing | Test suite and QA evidence |
| Screenshots | reports/screenshots |
| Recommendations | Business report and presentation |

## Limitations

Dataset provenance and prediction horizon are unverified. The data may be synthetic or rule-generated. Scores are uncalibrated. Internal holdout results do not establish real-world performance.

Feature explanations are descriptive, not causal. The ROI calculation
uses assumptions, not measured financial impact. Production hosting and
external validation remain unverified.
