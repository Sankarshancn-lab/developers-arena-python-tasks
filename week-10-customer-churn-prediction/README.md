# Customer Churn Prediction

The Developers Arena — Week 10

Data Preprocessing and Feature Engineering

## Project Overview

This project develops an end-to-end customer churn
prediction pipeline using Python and scikit-learn.

The primary focus is data preprocessing, categorical
encoding, feature scaling, outlier detection, feature
engineering and feature selection.

The final classification model predicts whether a customer
is likely to discontinue their service.

## Project Objectives

- Examine customer data quality and churn distribution.
- Implement and compare three categorical encoding techniques.
- Implement and compare two feature scaling techniques.
- Detect potential outliers using IQR and Z-score methods.
- Generate meaningful customer-related features.
- Compare feature selection approaches.
- Construct a complete machine learning preprocessing pipeline.
- Train and evaluate customer churn classification models.

## Dataset Overview

| Parameter | Result |
| --- | --- |
| Total records | 500 |
| Original predictive features | 7 |
| Engineered features | 7 |
| Training records | 400 |
| Testing records | 100 |
| Target variable | Churn |
| Problem type | Binary classification |

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Setup and Installation

### Prerequisites

Python 3 and Git.

### Installation Instructions

1. Clone this GitHub repository.
2. Navigate to the Week 10 project directory.
3. Create a virtual environment using `python -m venv .venv`.
4. Activate the environment on Windows using `.venv/Scripts/activate.bat`.
5. Install dependencies using `pip install -r requirements.txt`.
6. Launch Jupyter using `jupyter notebook`.
7. Open `churn_prediction_pipeline.ipynb`.
8. Run all notebook cells sequentially.

## Project Workflow

1. Dataset exploration and quality assessment
2. Categorical encoding
3. Feature scaling
4. Outlier detection and optional treatment
5. Feature engineering
6. Feature selection
7. Complete preprocessing pipeline
8. Model comparison using cross-validation
9. Final held-out test evaluation
10. Feature importance and customer prediction

## Code Structure Explanation

| File or Directory | Purpose |
| --- | --- |
| churn_prediction_pipeline.ipynb | Complete project implementation |
| churn_data.csv | Original customer dataset |
| preprocessing_report.md | Preprocessing methods, rationale and experimental results |
| feature_engineering_documentation.md | Engineered feature formulas and explanations |
| requirements.txt | Python dependencies |
| README.md | Project overview and execution instructions |
| reports/ | Exported analytical results |
| visualizations/ | Model evaluation visualizations |
| screenshots/ | Evidence of working notebook implementation |

## Preprocessing Techniques

### Encoding

- One-Hot Encoding
- Ordinal Encoding
- Frequency Encoding

### Scaling

- StandardScaler
- MinMaxScaler

### Outlier Detection

- Interquartile Range
- Z-Score

### Feature Selection

- Correlation-based selection
- Feature importance-based selection
- All-features baseline comparison

## Engineered Features

| Feature | Description |
| --- | --- |
| CLV_Proxy_12M | Annualized customer revenue proxy |
| PaymentEfficiency_Proxy | Recorded-to-expected charge ratio |
| AverageMonthlySpend | Historical monthly spending |
| MonthlyChargeDeviation | Difference from historical spending |
| TenureGroup | Customer lifecycle category |
| ContractCommitmentMonths | Nominal contract duration |
| TenureContractRatio | Tenure relative to contract duration |

Seven engineered features were implemented, exceeding the
minimum requirement of five.

## Complete Machine Learning Pipeline

The pipeline combines optional outlier handling, feature
engineering, numerical and categorical preprocessing,
feature selection and classification.

Preprocessing is fitted inside cross-validation to reduce
the risk of data leakage.

## Classification Models

- Dummy Classifier
- Logistic Regression
- Random Forest
- Gradient Boosting

## Final Model Configuration

| Configuration | Selected Method |
| --- | --- |
| Classification model | Random Forest |
| Payment encoding | onehot |
| Numerical scaling | MinMaxScaler |
| Feature selection | All Features |
| Cross-validation | Five-fold |
| Selection metric | Average Precision |

## Cross-Validation Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC (AP) | AP Std | Runtime (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 0.9675 | 0.8600 | 0.8361 | 0.8439 | 0.9942 | 0.9577 | 0.0352 | 3.7538 |
| Gradient Boosting | 0.9600 | 0.8260 | 0.8139 | 0.8116 | 0.9917 | 0.9424 | 0.0455 | 1.3294 |
| Logistic Regression | 0.9375 | 0.6371 | 0.9778 | 0.7695 | 0.9895 | 0.9327 | 0.0301 | 0.4244 |
| Dummy Classifier | 0.8950 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1050 | 0.0061 | 0.5041 |

## Final Test Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC (AP) | Balanced Accuracy | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 0.9800 | 1.0000 | 0.8182 | 0.9000 | 1.0000 | 1.0000 | 0.9091 | 0.8945 |

## Key Findings

- The selected model achieved 98.00%
  accuracy on the held-out dataset.
- Test recall was 81.82%.
- The model correctly identified 9 of 11 churn cases.
- Leading predictive features included Tenure, Contract, MonthlyCharges, TotalCharges, PaymentMethod.
- Perfect ranking metrics do not establish perfect
  classification or real-world generalization.

## Performance Visualizations

### Confusion Matrix

![Confusion Matrix](visualizations/final_confusion_matrix.png)

### Model Comparison

![Model Comparison](visualizations/final_model_comparison_heatmap.png)

### ROC and Precision-Recall Curves

![ROC and PR Curves](visualizations/roc_precision_recall_curves.png)

### Cross-Validation vs Test Performance

![Performance Comparison](visualizations/cv_vs_test_performance.png)

### Feature Importance

![Feature Importance](visualizations/final_feature_importance.png)

## Technical Requirements Compliance

| Technical Requirement | Implementation |
| --- | --- |
| Three encoding techniques | One-hot, ordinal and frequency encoding |
| Two scaling techniques | StandardScaler and MinMaxScaler |
| Scaling comparison | Cross-validation performance comparison |
| At least five engineered features | Seven engineered features implemented |
| Customer Lifetime Value feature | CLV_Proxy_12M |
| Payment Efficiency feature | PaymentEfficiency_Proxy |
| IQR outlier detection | Implemented |
| Z-score outlier detection | Implemented |
| Correlation-based feature selection | Implemented and evaluated |
| Feature importance-based selection | Implemented and evaluated |
| Complete preprocessing pipeline | Scikit-learn Pipeline and ColumnTransformer |
| Churn prediction model | Random Forest selected through cross-validation |
| Preprocessing documentation | preprocessing_report.md |
| Feature engineering documentation | feature_engineering_documentation.md |

## Detailed Documentation

- [Preprocessing Report](preprocessing_report.md)
- [Feature Engineering Documentation](feature_engineering_documentation.md)

## Limitations

- The dataset contains a limited number of customer records.
- The test set contains relatively few churned customers.
- No external dataset validation was performed.
- CLV and Payment Efficiency features are proxies.
- Performance is specific to the supplied dataset.

## Conclusion

This project demonstrates a complete customer churn
prediction workflow with an emphasis on preprocessing,
feature engineering and feature selection.

The selected classification model achieved strong
predictive performance on the supplied dataset.

## Internship

The Developers Arena

Week 10 — Data Preprocessing and Feature Engineering

## Working Application Screenshots

The project is implemented as an executable Jupyter Notebook.

The following execution screenshots demonstrate the complete
implementation, including dataset preparation, categorical
encoding, feature scaling, outlier detection, feature
engineering, feature selection, model training, evaluation
and pipeline validation.

### Dataset Overview

![Dataset Overview](screenshots/01_dataset_overview.png)

### Data Quality

![Data Quality](screenshots/02_data_quality.png)

### Churn Distribution

![Churn Distribution](screenshots/03_churn_distribution.png)

### Onehot Encoding

![Onehot Encoding](screenshots/04_onehot_encoding.png)

### Ordinal Encoding

![Ordinal Encoding](screenshots/05_ordinal_encoding.png)

### Frequency Encoding

![Frequency Encoding](screenshots/06_frequency_encoding.png)

### Scaling Comparison

![Scaling Comparison](screenshots/07_scaling_comparison.png)

### Iqr Outlier Detection

![Iqr Outlier Detection](screenshots/08_iqr_outlier_detection.png)

### Zscore Outlier Detection

![Zscore Outlier Detection](screenshots/09_zscore_outlier_detection.png)

### Feature Engineering

![Feature Engineering](screenshots/10_feature_engineering.png)

### Feature Selection

![Feature Selection](screenshots/11_feature_selection.png)

### Complete Pipeline

![Complete Pipeline](screenshots/12_complete_pipeline.png)

### Model Comparison

![Model Comparison](screenshots/13_model_comparison.png)

### Confusion Matrix

![Confusion Matrix](screenshots/14_confusion_matrix.png)

### Roc Pr Curves

![Roc Pr Curves](screenshots/15_roc_pr_curves.png)

### Feature Importance

![Feature Importance](screenshots/16_feature_importance.png)

### Prediction Demo

![Prediction Demo](screenshots/17_prediction_demo.png)

### Final Results

![Final Results](screenshots/18_final_results.png)

### Pipeline Validation

![Pipeline Validation](screenshots/19_pipeline_validation.png)

### Numerical Distributions

![Numerical Distributions](screenshots/20_numerical_distributions.png)

### Categorical Churn Analysis

![Categorical Churn Analysis](screenshots/21_categorical_churn_analysis.png)

### Encoding Summary

![Encoding Summary](screenshots/22_encoding_summary.png)

### Numerical Statistics

![Numerical Statistics](screenshots/23_numerical_statistics.png)

### Scaling Distributions

![Scaling Distributions](screenshots/24_scaling_distributions.png)

### Engineered Feature Distributions

![Engineered Feature Distributions](screenshots/25_engineered_feature_distributions.png)

### Customer Lifecycle Analysis

![Customer Lifecycle Analysis](screenshots/26_customer_lifecycle_analysis.png)

### Engineered Feature Contribution

![Engineered Feature Contribution](screenshots/27_engineered_feature_contribution.png)

### Correlation Heatmap

![Correlation Heatmap](screenshots/28_correlation_heatmap.png)

### Feature Churn Correlation

![Feature Churn Correlation](screenshots/29_feature_churn_correlation.png)

### Random Forest Feature Importance

![Random Forest Feature Importance](screenshots/30_random_forest_feature_importance.png)

### Final Feature Groups

![Final Feature Groups](screenshots/31_final_feature_groups.png)

### Classification Performance Heatmap

![Classification Performance Heatmap](screenshots/32_classification_performance_heatmap.png)

### Model Ranking And Stability

![Model Ranking And Stability](screenshots/33_model_ranking_and_stability.png)

### Heldout Test Performance

![Heldout Test Performance](screenshots/34_heldout_test_performance.png)

### Final Model Benchmark

![Final Model Benchmark](screenshots/35_final_model_benchmark.png)

### Cv Vs Test Comparison

![Cv Vs Test Comparison](screenshots/36_cv_vs_test_comparison.png)

### Engineered Feature Verification

![Engineered Feature Verification](screenshots/37_engineered_feature_verification.png)

### Final Preprocessing Verification

![Final Preprocessing Verification](screenshots/38_final_preprocessing_verification.png)
