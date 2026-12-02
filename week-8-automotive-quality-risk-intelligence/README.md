# Automotive Quality Risk Intelligence (AQRI)

<!-- AQRI_FINAL_SUBMISSION_START -->

## Week 8 Submission Deliverables

| Deliverable | File |
|---|---|
| Consolidated analysis | [Notebook](capstone_analysis.ipynb) |
| Executive summary | [PDF](reports/executive_summary.pdf) |
| Technical report | [PDF](reports/technical_report.pdf) |
| Business presentation | [PowerPoint](presentations/business_presentation.pptx) |
| Dataset documentation | [Data directory](data/README.md) |
| Technical compliance | [Requirements mapping](docs/technical_requirements.md) |
| Application screenshots | [Screenshot gallery](docs/application_screenshots.md) |
| Business recommendations | [Documentation](docs/business_recommendations.md) |
| Implementation plan | [Roadmap](docs/business_implementation_plan.md) |
| Reproducibility | [Setup guide](docs/reproducibility.md) |
| Portfolio | [Case study](portfolio/index.html) |

## Working Application Screenshots

The project includes 22 captured application screenshots.

View the [complete application screenshot gallery](docs/application_screenshots.md).

![Screenshot 2026-12-02 171559](screenshots/Screenshot%202026-12-02%20171559.png)

![Screenshot 2026-12-02 171613](screenshots/Screenshot%202026-12-02%20171613.png)

![Screenshot 2026-12-02 171623](screenshots/Screenshot%202026-12-02%20171623.png)

![Screenshot 2026-12-02 171634](screenshots/Screenshot%202026-12-02%20171634.png)

## Technical Requirements Summary

| Requirement | Achievement |
|---|---|
| Minimum dataset size | 290,950 cleaned complaints |
| At least 3 analytical techniques | More than 3 implemented |
| At least 5 visualizations | 25 visualizations |
| Statistical analysis | 6 exploratory hypotheses |
| Business recommendations | Completed |
| Implementation plan | Completed |
| Working application screenshots | Included |
| Consolidated notebook | Included |
| Automated tests | 247 passed |

**Dataset note:** The two submission CSV exports are retained locally pending public-distribution review. See [dataset documentation](data/README.md).

<!-- AQRI_FINAL_SUBMISSION_END -->

Historical complaint analytics for emerging vehicle quality
concerns and explainable investigation prioritization.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Plotly](https://img.shields.io/badge/Plotly-Interactive-blue)
![Status](https://img.shields.io/badge/Status-Capstone-green)

## Overview

AQRI is an end-to-end business analytics project developed
for The Developers Arena Week 8 Capstone.

It investigates whether historical vehicle complaints
provide useful investigation signals before subsequent
recall report receipt.

## Business Problem

Automotive quality teams need to distinguish isolated
consumer complaints from emerging and recurring quality
concerns while prioritizing limited investigation resources.

## Key Results

| Metric | Result |
|---|---:|
| Parsed source records | 1,038,278 |
| Unique vehicle complaints | 290,950 |
| Primary recall campaigns | 4,547 |
| Extended validation campaigns | 13,045 |
| Monthly analytical observations | 2,196,860 |
| Vehicle-component groups | 58,199 |
| Statistical hypotheses evaluated | 6 |
| Quality alerts | 10,900 |
| Alerted groups | 3,121 |
| Alert episodes | 6,591 |
| Recall-associated alerts within 180 days | 577 |
| Unique matched campaigns | 191 |
| Median earliest matching alert lead | 125 days |
| Recall association rate | 5.29% |
| Analytical visualizations | 25 |

## Dataset

Source: National Highway Traffic Safety Administration (NHTSA).

https://www.nhtsa.gov/nhtsa-datasets-and-apis

- Consumer complaints
- Recall campaigns
- Investigations
- Recall supporting documents

Primary study period: 2020-2024.

Extended recall validation: 2010-2025.

Market: United States.

Raw records are not equivalent to independent incidents.

## Analytical Methodology

1. Source validation and profiling.
2. Data cleaning and relational deduplication.
3. Component-family harmonization.
4. Exploratory and Pareto analysis.
5. Statistical hypothesis testing.
6. TF-IDF and rule-based symptom extraction.
7. Monthly temporal feature engineering.
8. Emerging quality alert detection.
9. Explainable investigation scoring.
10. Retrospective recall validation.
11. Equal-budget baseline comparison.
12. Business recommendations.

## Baseline Evaluation

### Alert Selection

| Method | Overall | 2024 Holdout |
|---|---:|---:|
| Current complaint volume | 4.83% | 5.66% |
| Recent complaint volume | 4.93% | 5.20% |
| Proposed quality alerts | 5.29% | 4.78% |

The proposed method covered 191 campaigns compared
with 156 for current-volume selection at equal workload.

However, its holdout association rate was lower.

### Investigation Ranking

| Method | Overall | 2024 Holdout |
|---|---:|---:|
| Current volume | 8.08% | 7.50% |
| Priority score | 6.92% | 5.83% |
| Safety first | 6.42% | 8.33% |

Simple volume-based methods remain competitive.

## Interactive Dashboard

Four analytical sections:

- Executive Command Center
- Vehicle Quality Intelligence
- Emerging Risk Intelligence
- Recall Validation and Strategy

Features include dynamic filters, interactive charts,
investigation queues, explainable priority scores,
historical drill-down and CSV exports.

Run the application after preparing the processed data:

    streamlit run dashboard/app.py

## Selected Visualizations

### Annual Complaint Trends

![Annual trends](visualizations/eda/01_annual_complaint_trend.png)

### Component Severity

![Severity](visualizations/eda/05_component_severity.png)

### Recall Association

![Recall association](visualizations/risk_validation/21_recall_horizon_association.png)

### Baseline Comparison

![Baseline](visualizations/risk_validation/24_alert_selection_baseline_comparison.png)

## Technology Stack

Python, Pandas, NumPy, SciPy, Statsmodels,
Scikit-learn, PyArrow, Matplotlib, Seaborn,
Streamlit, Plotly, Jupyter and Pytest.

## Project Structure

| Directory | Purpose |
|---|---|
| src/ | Modular analytical pipeline |
| dashboard/ | Interactive application |
| data/ | Local source and processed data |
| notebooks/ | Executed analytical notebooks |
| reports/ | Results and PDF reports |
| presentations/ | Business presentation |
| visualizations/ | Analytical charts |
| docs/ | Methodology and business documentation |
| portfolio/ | Project case study |
| tests/ | Automated tests |

## Installation

For a new installation:

    python -m venv .venv
    .venv/Scripts/activate
    pip install -r requirements.txt

Existing environments do not need to be recreated.

See [Reproducibility Guide](docs/reproducibility.md).

## Deliverables

- [Capstone Notebook](capstone_analysis.ipynb)
- [Data Cleaning](notebooks/1_data_cleaning.ipynb)
- [Exploratory Analysis](notebooks/2_eda.ipynb)
- [Advanced Analysis](notebooks/3_analysis.ipynb)
- [Executive Summary](reports/executive_summary.pdf)
- [Technical Report](reports/technical_report.pdf)
- [Business Presentation](presentations/business_presentation.pptx)
- [Business Recommendations](docs/business_recommendations.md)
- [Implementation Plan](docs/business_implementation_plan.md)
- [Methodology](docs/project_methodology.md)
- [Portfolio Case Study](portfolio/index.html)

## Business Recommendations

- Retain complaint-volume benchmarks.
- Monitor emerging complaint clusters.
- Preserve independent safety review.
- Use risk scores as decision support.
- Consolidate repeated investigation alerts.
- Conduct prospective validation before deployment.

## Limitations

- Complaints do not establish confirmed defects.
- Vehicle exposure denominators are unavailable.
- Component memberships may overlap.
- Recall matching does not establish identical defects.
- Recall receipt is not first defect discovery.
- Historical records may contain retrospective revisions.
- NLP evaluation used a small reused development pilot.
- Holdout aggregates were previously examined during EDA.
- Unmatched alerts are not confirmed false positives.
- Risk scores are not calibrated recall probabilities.
- Prospective business effectiveness is unverified.

## Conclusion

AQRI demonstrates interpretable automotive quality
investigation decision support.

The proposed alerts achieved broader historical campaign
coverage but did not consistently outperform simpler
complaint-volume benchmarks.

No operational savings or defect prevention have been
established.
