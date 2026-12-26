# Customer Churn Risk and Retention Intelligence

## Business problem

Identify customers at risk of leaving, explain model behavior, and
prioritize limited retention resources in a subscription business.

## Results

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

Selected model: random_forest__without_total_charges_and_senior_citizen.

Frozen threshold: 0.621279.

Dataset provenance and prediction horizon are unverified. The data may be synthetic or rule-generated. Scores are uncalibrated. Internal holdout results do not establish real-world performance.

## Installation and execution

From the project directory in Windows CMD:

    python -m venv .venv
    call .venv\Scripts\activate.bat
    python -m pip install -r requirements.txt
    python -m pip install -r deployment/requirements.txt
    python -m pip install pytest ruff httpx
    python -m uvicorn deployment.api:app --host 127.0.0.1 --port 8000

In a second activated CMD:

    python -m streamlit run deployment\app.py --server.address 127.0.0.1

API: http://127.0.0.1:8000/docs

Dashboard: http://127.0.0.1:8501

Compatible saved model artifacts and the supplied dataset are required.

## Structure

- src/: data validation, EDA, model development and prediction.
- deployment/: FastAPI service and Streamlit user interface.
- tests/: unit, integration and dashboard tests.
- data/: dataset and data-quality evidence.
- models/: frozen pipeline and metadata.
- reports/: figures, documentation and screenshots.

## Quality assurance

104 recorded tests passed with no failures, errors or skips.

## Deliverables

- [Technical documentation](docs/technical_documentation.md)
- [Business report](reports/business_report.pdf)
- [Public aggregate notebook](capstone_public.ipynb)
- [Presentation](presentation/capstone_presentation.pptx)
- [QA evidence](reports/public_results.json)
- [Progress tracker](reports/project_tracker.md)

## Working application

![01_customer_overview](reports/screenshots/01_customer_overview.png)
![02_cohort_filters_and_patterns](reports/screenshots/02_cohort_filters_and_patterns.png)
![04_individual_prediction_form](reports/screenshots/04_individual_prediction_form.png)
![07_holdout_performance](reports/screenshots/07_holdout_performance.png)
![08_precision_recall_and_confusion](reports/screenshots/08_precision_recall_and_confusion.png)
![09_global_feature_importance](reports/screenshots/09_global_feature_importance.png)
![10_retention_roi_scenario](reports/screenshots/10_retention_roi_scenario.png)

Do not publish raw data or customer-level evidence without confirming
redistribution rights. Historical screenshots are excluded above.

## Public release and reproducibility

Customer-level data, partition identifiers, processed artifacts,
serialized models, customer-ranking screenshots and the full local
executed notebook are withheld because redistribution rights are
unverified. The original files are retained locally.

The published notebook contains aggregate results and visualizations.

The full application and artifact-dependent tests require the authorized
dataset and corresponding local artifacts. Reported test results are
from the complete local project, not a fresh public clone.
