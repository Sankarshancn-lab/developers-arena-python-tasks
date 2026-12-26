# Python & Data Science Internship Portfolio

**The Developers Arena · 12 weeks · 12 projects**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

Twelve projects that progress from Python fundamentals to an end-to-end customer churn risk system with a REST API, an interactive dashboard and automated tests.

[Featured capstone](#featured-capstone) · [All projects](#weekly-projects) · [Technical skills](#technical-skills) · [Getting started](#getting-started)

---

## Featured Capstone

### Customer Churn Risk and Retention Intelligence

Subscription businesses need to spot at-risk customers before they leave, and to spend limited outreach effort where it matters. This application scores and ranks customers by churn risk, explains the model's behaviour and evaluates illustrative retention scenarios.

![Customer overview dashboard](week-12-capstone/reports/screenshots/01_customer_overview.png)

**Highlights**

- Data validation, exploratory analysis and leakage-aware model development
- Model comparison and hyperparameter optimization, evaluated on a frozen holdout set
- Individual risk scoring, outreach prioritization, and global and individual explanations
- FastAPI prediction service and Streamlit dashboard sharing the same prediction logic
- Retention campaign and ROI scenario analysis
- 104 automated tests passed (unit, integration, API and dashboard) and Ruff checks passed, as recorded in local runs

### Model Performance

Selected model: **Random Forest**, evaluated on a frozen internal holdout of 100 records, 11 of them churners.

| Metric | Result |
|---|---:|
| Average Precision | 0.9528 |
| ROC-AUC | 0.9918 |
| Accuracy | 96.00% |
| Precision | 81.82% |
| Recall | 81.82% |
| F1-score | 81.82% |
| Churners captured in top 10% | 81.82% |
| Churners captured in top 20% | 100.00% |

> **Interpret with care.** The holdout is small, dataset provenance is unverified, and the data may be synthetic or rule-generated. Scores are uncalibrated and are not verified real-world churn probabilities.

### Application Preview

**Individual prediction**

![Individual prediction form](week-12-capstone/reports/screenshots/04_individual_prediction_form.png)

**Holdout performance**

![Holdout performance](week-12-capstone/reports/screenshots/07_holdout_performance.png)

**Retention scenario**

![Retention ROI scenario](week-12-capstone/reports/screenshots/10_retention_roi_scenario.png)

The scenario estimates campaign cost, expected saves, net value and ROI from stated assumptions. It is not evidence of realized business profit.

### Deliverables

| Area | Resources |
|---|---|
| Documentation | [README](week-12-capstone/README.md) · [Technical guide](week-12-capstone/docs/technical_documentation.md) |
| Analysis | [Notebook](week-12-capstone/capstone_public.ipynb) · [Business report](week-12-capstone/reports/business_report.pdf) · [Presentation](week-12-capstone/presentation/capstone_presentation.pptx) |
| Application | [Streamlit dashboard](week-12-capstone/deployment/app.py) · [FastAPI service](week-12-capstone/deployment/api.py) |
| Evidence | [Test suite](week-12-capstone/tests/) · [Evaluation results](week-12-capstone/reports/public_results.json) · [Progress tracker](week-12-capstone/reports/project_tracker.md) |

---

## Weekly Projects

| Week | Project | Focus |
|---:|---|---|
| 01 | [Personal Introduction Program](week-01/) | Variables, user input and output |
| 02 | [Student Grade Calculator](week-02/) | Conditionals, input processing, testing |
| 03 | [Sales Data Analysis](week-03/) | Pandas, data cleaning, business metrics |
| 04 | [E-commerce Sales Analysis and Visualization](week-04/) | Exploratory analysis, charts, reporting |
| 05 | [Customer Sales Analysis & Business Intelligence](week-05/) | Customer and product analytics |
| 06 | [Interactive Sales Analytics Dashboard](week-06-interactive-sales-dashboard/) | Streamlit, Plotly |
| 07 | [Statistical Business Analysis](week-07-statistical-business-analysis/) | Confidence intervals, hypothesis testing, regression |
| 08 | [Automotive Quality Risk Intelligence](week-08-automotive-quality-risk-intelligence/) | Quality analytics, risk assessment |
| 09 | [House Price Prediction](week-09-house-price-prediction/) | Regression, model comparison |
| 10 | [Customer Churn Prediction](week-10-customer-churn-prediction/) | Classification, preprocessing pipelines |
| 11 | [Customer Segmentation & Prediction](week-11-customer-segmentation/) | Clustering, customer profiling |
| 12 | [Customer Churn Risk and Retention Intelligence](week-12-capstone/) | End-to-end ML, API, dashboard, testing |

---

## Technical Skills

| Domain | Tools and concepts |
|---|---|
| Programming | Python, modular design, exception handling |
| Data processing | Pandas, NumPy, data cleaning, feature engineering |
| Visualization | Matplotlib, Seaborn, Plotly |
| Statistics | SciPy, Statsmodels, descriptive and inferential statistics |
| Machine learning | Scikit-learn: regression, classification, ensembles, clustering |
| Model evaluation | Cross-validation, precision, recall, F1-score, ROC-AUC, Average Precision |
| Business intelligence | KPI analysis, customer analytics, dashboards, reporting |
| Application development | Streamlit, FastAPI |
| Quality and tooling | Pytest, Ruff, Git, GitHub |

---

## Getting Started

```bash
git clone https://github.com/Sankarshancn-lab/developers-arena-python-tasks.git
cd developers-arena-python-tasks
```

Each `week-*` directory has its own README and project-specific setup instructions. Some projects require original datasets or generated local artifacts. To set up a project on Windows (Command Prompt), replace `week-03` with the project you want:

```bat
cd week-03
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

For macOS or Linux:

    cd week-03
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

Run the Week 3 example from that directory:

    python sales_analysis.py

### Capstone Reproducibility

The public capstone release contains source code, aggregate results, documentation and selected screenshots. The customer dataset and serialized model artifacts are kept locally because redistribution rights are unverified. They are required to run the complete application and the artifact-dependent tests, so a fresh clone cannot reproduce everything. The recorded 104-test result comes from the complete local project. Continuous integration runs a separate public subset that requires no private artifacts.

See the [capstone setup guide](week-12-capstone/README.md) for details.

---

### Continuous Integration

GitHub Actions runs a Week 4 Linux smoke test, Ruff code quality checks and selected artifact-independent capstone tests.

[View CI runs](https://github.com/Sankarshancn-lab/developers-arena-python-tasks/actions).

---

## Data Usage and Limitations

This is an educational portfolio. Check dataset ownership and redistribution permissions before reusing any data or derived artifacts. Model results apply only to their original experiments and do not imply production readiness.

---

## Author

**Sankarshan C N** · M.Tech in Data Science · [GitHub](https://github.com/Sankarshancn-lab)

Interested in data science, machine learning, artificial intelligence and business intelligence.

*Thanks to The Developers Arena for the structured, project-based internship.*
