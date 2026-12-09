# Week 11 - Customer Segmentation & Prediction

The Developers Arena Internship Project

## Project Overview

An end-to-end customer analytics project combining unsupervised customer segmentation and supervised customer churn prediction.

## Objectives

- Identify meaningful customer segments.
- Compare K-Means, Agglomerative Clustering and DBSCAN.
- Develop customer segment profiles.
- Build global and segment-specific prediction models.
- Evaluate and optimize predictive performance.
- Develop actionable customer retention recommendations.

## Dataset

| Attribute | Value |
|---|---:|
| Customers | 500 |
| Original features | 9 |
| Churned customers | 53 |
| Overall churn rate | 10.60% |
| Training customers | 375 |
| Test customers | 125 |

The original customer dataset is preserved in `segmentation_data.csv`.

## Technology Stack

- Python 3.11
- Jupyter Notebook
- NumPy and Pandas
- SciPy and Scikit-learn
- Matplotlib, Seaborn and Plotly
- ReportLab

## Methodology

1. Dataset validation and exploratory data analysis.
2. Stratified 75:25 train-test split.
3. Training-only financial feature standardization.
4. Comparison of three clustering algorithms.
5. Customer segmentation and business profiling.
6. Global and segment-specific predictive modeling.
7. Repeated stratified cross-validation.
8. Nested hyperparameter optimization.
9. Final model selection using Average Precision.
10. Reserved test evaluation and feature interpretation.
11. Business recommendations and reporting.

## Clustering Results

| Algorithm | Configuration | Silhouette | Davies-Bouldin |
|---|---|---:|---:|
| K-Means | K=4 | 0.4084 | 0.7799 |
| Agglomerative | average, K=4 | 0.3573 | 0.8599 |
| DBSCAN | eps=0.25, min_samples=4 | 0.0718 | 0.9185 |

**Selected algorithm:** K-Means with four clusters.

## Customer Segment Profiles

| Segment | Customers | Churn Rate | Priority |
|---|---:|---:|---|
| S0 - High Monthly / Low Total Charges | 97 | 12.37% | High |
| S1 - Low Monthly / High Total Charges | 90 | 6.67% | Standard |
| S2 - Low Monthly / Low Total Charges | 90 | 6.67% | Standard |
| S3 - High Monthly / High Total Charges | 98 | 16.33% | High |

Segment profiles are calculated using training customers.

## Predictive Model Comparison

| Rank | Model | Strategy | Configuration | Mean AP |
|---:|---|---|---|---:|
| 1 | Random Forest | Global | Optimized | 0.9338 |
| 2 | Random Forest | Global | Baseline | 0.9207 |
| 3 | Random Forest | Segment-Specific | Optimized | 0.8716 |
| 4 | Random Forest | Segment-Specific | Baseline | 0.8635 |
| 5 | Decision Tree | Global | Optimized | 0.8532 |
| 6 | Decision Tree | Global | Baseline | 0.7687 |
| 7 | Decision Tree | Segment-Specific | Optimized | 0.7002 |
| 8 | Decision Tree | Segment-Specific | Baseline | 0.6552 |
| 9 | Dummy Classifier | Segment-Specific | Baseline | 0.1405 |
| 10 | Dummy Classifier | Global | Baseline | 0.1067 |

## Final Model

- Model: Random Forest
- Strategy: Global
- Configuration: Optimized

### Final Hyperparameters

- `max_depth`: 5
- `min_samples_leaf`: 4
- `n_estimators`: 100

## Final Evaluation

| Metric | Cross-validation | Final Test |
|---|---:|---:|
| Accuracy | 0.9564 | 0.9840 |
| Precision | 0.7361 | 0.8667 |
| Recall | 0.9408 | 1.0000 |
| F1 | 0.8226 | 0.9286 |
| ROC AUC | 0.9913 | 1.0000 |
| Average Precision | 0.9338 | 1.0000 |
| Balanced Accuracy | 0.9495 | 0.9911 |

### Confusion Matrix

| Outcome | Customers |
|---|---:|
| True Negatives | 110 |
| False Positives | 2 |
| False Negatives | 0 |
| True Positives | 13 |

## Feature Importance

| Feature | RF Importance | Permutation Importance |
|---|---:|---:|
| Tenure | 0.6728 | 0.8371 |
| Contract | 0.1363 | 0.2200 |
| MonthlyCharges | 0.0882 | 0.1448 |
| TotalCharges | 0.0546 | 0.0084 |
| PaymentMethod | 0.0235 | 0.0015 |
| PaperlessBilling | 0.0141 | -0.0000 |
| SeniorCitizen | 0.0105 | 0.0000 |

## Key Business Findings

- S0 and S3 account for 52.0% of training customers and 70.0% of observed training churners.
- Tenure is the strongest predictive feature.
- Global Random Forest outperformed the evaluated segment-specific Random Forest configurations.
- Customer segmentation supports targeted retention planning.

## Visualizations

### Customer Segmentation Dashboard

![Customer Segmentation](screenshots/25_customer_segment_dashboard.png)

### Cross-Validation Performance

![Cross Validation](screenshots/30_cross_validation_performance_dashboard.png)

### Final Model Evaluation

![Final Evaluation](screenshots/37_final_model_evaluation_dashboard.png)

### Feature Importance

![Feature Importance](screenshots/38_feature_importance_analysis.png)

## Project Structure

```text
week-11-customer-segmentation/
|-- customer_segmentation.ipynb
|-- segmentation_data.csv
|-- segment_profiles.md
|-- model_evaluation_results.csv
|-- business_recommendations.pdf
|-- requirements.txt
|-- README.md
|-- .gitignore
`-- screenshots/
```

## Installation and Execution

Run the following commands from the project directory:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m ipykernel install --user --name week11-segmentation --display-name "Python (Week 11 - Segmentation)"
python -m notebook
```

Open `customer_segmentation.ipynb`, select the Week 11 kernel and execute the notebook sequentially.

## Limitations

- The dataset contains only 500 customers and 53 churners.
- Unusually strong tenure-related churn patterns may indicate synthetic or simplified data generation.
- Exploratory analysis was performed before splitting, so the test evaluation is not fully independent of earlier analytical decisions.
- Clustering assignments were fixed during predictive cross-validation. This evaluates conditional routing rather than the complete segmentation pipeline.
- Recorded TotalCharges values show weak consistency with a simple tenure multiplied by monthly charges calculation.
- Individual customer segments contain limited churn examples, making segment-level estimates uncertain.
- Prediction scores have not been calibrated as real-world churn probabilities.
- No external dataset or prospective business trial was used to validate generalization.
- Business recommendations and retention scenarios require controlled testing before implementation.
- Feature importance does not establish causality.

## Deliverables

- [Analysis Notebook](customer_segmentation.ipynb)
- [Customer Dataset](segmentation_data.csv)
- [Segment Profiles](segment_profiles.md)
- [Model Evaluation Results](model_evaluation_results.csv)
- [Business Recommendations](business_recommendations.pdf)

## Conclusion

The project demonstrates customer segmentation, predictive modeling, model optimization and business recommendation development in a reproducible workflow.

The observed predictive performance is dataset-specific and requires independent validation before production use.

## Code Structure Explanation

| File or Directory | Purpose |
|---|---|
| `customer_segmentation.ipynb` | Complete analytical workflow, including preprocessing, clustering, profiling, prediction, optimization and evaluation. |
| `segmentation_data.csv` | Original customer dataset containing 500 customer records. |
| `segment_profiles.md` | Detailed customer segment characteristics and business interpretations. |
| `model_evaluation_results.csv` | Consolidated baseline, optimized and final test evaluation results. |
| `business_recommendations.pdf` | Business recommendations, retention strategies, implementation roadmap and limitations. |
| `requirements.txt` | Pinned Python dependencies for reproducibility. |
| `screenshots/` | Analytical dashboards and evidence of successful notebook execution. |
| `.gitignore` | Excludes virtual environments and unnecessary generated files. |

### Notebook Organization

| Phase | Implementation |
|---|---|
| Day 1 | Environment setup, dataset validation, EDA and K-Means evaluation. |
| Day 2 | Hierarchical clustering, DBSCAN and clustering comparison. |
| Day 3 | Final customer segmentation and segment profiling. |
| Day 4 | Global and segment-specific predictive model development. |
| Day 5 | Repeated cross-validation and predictive model comparison. |
| Day 6 | Nested hyperparameter optimization and final test evaluation. |
| Day 7 | Feature interpretation, business recommendations, documentation and verification. |

## Technical Requirements Fulfillment

| Requirement | Implementation | Status |
|---|---|---|
| Customer data preprocessing | Dataset validation, exploratory analysis, standardization and categorical encoding | Completed |
| K-Means clustering | Comparison of cluster counts from 2 to 8 | Completed |
| Hierarchical clustering | Ward, complete, average and single linkage evaluation | Completed |
| DBSCAN clustering | Evaluation of epsilon and minimum sample configurations | Completed |
| Optimal segmentation | Four clusters selected using clustering quality, stability and feasibility metrics | Completed |
| Customer profiling | Detailed financial, demographic and behavioral segment profiles | Completed |
| Predictive modeling | Dummy Classifier, Decision Tree and Random Forest | Completed |
| Segment-specific prediction | Separate predictive models for each customer segment | Completed |
| Cross-validation | Repeated stratified three-fold cross-validation with nine validation rounds | Completed |
| Hyperparameter optimization | Nested GridSearchCV using Average Precision | Completed |
| Model evaluation | Accuracy, precision, recall, F1, ROC-AUC, Average Precision and balanced accuracy | Completed |
| Feature interpretation | Random Forest impurity importance and permutation importance | Completed |
| Business recommendations | Segment-specific retention strategies, KPIs and illustrative impact scenarios | Completed |
| Documentation | README, segment profiles, evaluation CSV and business recommendations PDF | Completed |
| Submission verification | All 35 automated verification checks passed | Completed |

## Execution Evidence

The screenshots directory contains analytical dashboards
and notebook execution evidence demonstrating the working
customer segmentation and prediction workflow.

The project is implemented as a Jupyter Notebook application.
A separate web interface is not part of the implemented scope.

The reported predictive performance is specific to the supplied
dataset and does not guarantee equivalent real-world performance.
