# Customer Churn Prediction — Preprocessing Report

The Developers Arena — Week 10

## 1. Project Overview

This project investigates customer churn prediction with an
emphasis on data preprocessing, feature engineering, feature
selection and machine learning pipeline development.

The objective is to transform raw customer records into
meaningful predictive features and identify customers who
may discontinue their services.

## 2. Dataset Overview

- Total customer records: 500
- Original predictive features: 7
- Training records: 400
- Testing records: 100
- Target variable: Churn
- Problem type: Binary classification
- Positive class: Churned (1)
- Negative class: Retained (0)

## 3. Data Quality Assessment

The dataset was examined for missing values, duplicate
records, inconsistent data types, class distribution and
potential numerical anomalies.

The target variable and non-predictive identifiers were
excluded from the model input.

Rationale: Data quality assessment helps identify problems
that could affect preprocessing and model reliability.

## 4. Train-Test Split

An 80:20 train-test split was used.

- Training records: 400
- Testing records: 100
- Random state: 42

Cross-validation was performed using training data.
The held-out test dataset was used for final evaluation.

Rationale: Separating training and testing records provides
an assessment of performance on unseen observations.

## 5. Missing Value Treatment

Numerical features use median imputation.

Categorical and binary features use most-frequent
imputation.

Rationale: Median imputation is less sensitive to extreme
values, while most-frequent imputation preserves valid
categorical representations.

Imputation is included inside the preprocessing pipeline.

## 6. Categorical Encoding

Three encoding techniques were implemented and evaluated.

### 6.1 One-Hot Encoding

Used to represent nominal categories without introducing
an artificial numerical ordering.

Applied to PaymentMethod in the selected pipeline and
to the engineered TenureGroup feature.

### 6.2 Ordinal Encoding

Used for Contract and PaperlessBilling.

Contract ordering:

- Month-to-month
- One year
- Two year

PaperlessBilling ordering:

- No
- Yes

Rationale: Contract categories represent increasing nominal
commitment duration. PaperlessBilling is a binary category.

### 6.3 Frequency Encoding

PaymentMethod categories were represented using frequencies
learned from the training data.

Rationale: Frequency encoding provides a compact numerical
representation of categorical prevalence.

### Encoding Comparison Results

| Encoding | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC (AP) | AP Std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| onehot | 0.9375 | 0.6371 | 0.9778 | 0.7695 | 0.9895 | 0.9327 | 0.0301 |
| frequency | 0.9400 | 0.6426 | 1.0000 | 0.7806 | 0.9899 | 0.9325 | 0.0316 |

Selected payment encoding: onehot

Selection criterion: Mean cross-validation Average Precision.

## 7. Feature Scaling

Two scaling techniques were implemented and compared.

### StandardScaler

Centers numerical features using the training mean and
scales them using the training standard deviation.

### MinMaxScaler

Transforms numerical features using the training minimum
and maximum values.

### Selected Scaling Method

MinMaxScaler was selected following the scaling comparison.

Rationale: Numerical scaling prevents features with large
measurement ranges from unnecessarily dominating
scale-sensitive classification algorithms.

Random Forest itself does not require feature scaling,
but the selected preprocessing strategy provides a
consistent workflow for model comparison.

## 8. Outlier Detection and Treatment

Two outlier detection methods were implemented.

### Interquartile Range (IQR)

Potential outliers are identified using:

- Lower bound = Q1 - 1.5 * IQR
- Upper bound = Q3 + 1.5 * IQR
- IQR = Q3 - Q1

### Z-Score

Observations are assessed according to their standardized
distance from the feature mean.

### Outlier Treatment

An optional OutlierCapper transformer was implemented
to support IQR-based numerical capping.

The final pipeline uses the following outlier step:

passthrough

Rationale: Extreme observations may represent legitimate
customer behavior. Outlier treatment should therefore be
evaluated rather than applied indiscriminately.

## 9. Feature Engineering

Seven customer-related features were generated:

| Engineered Feature | Data Type | Missing Values | Unique Values |
| --- | --- | --- | --- |
| CLV_Proxy_12M | int64 | 0.0000 | 160.0000 |
| PaymentEfficiency_Proxy | float64 | 0.0000 | 400.0000 |
| AverageMonthlySpend | float64 | 0.0000 | 399.0000 |
| MonthlyChargeDeviation | float64 | 0.0000 | 398.0000 |
| TenureGroup | object | 0.0000 | 4.0000 |
| ContractCommitmentMonths | int64 | 0.0000 | 3.0000 |
| TenureContractRatio | float64 | 0.0000 | 145.0000 |

The feature engineering transformer is included directly
inside the machine learning pipeline.

Detailed formulas and justifications are provided in
feature_engineering_documentation.md.

## 10. Feature Selection

The following feature selection approaches were evaluated:

- Correlation-based feature selection
- Feature importance-based selection
- All-features baseline

Rationale: Feature selection can reduce redundancy,
improve interpretability and potentially improve
generalization.

The previously conducted comparison identified All Features
as the preferred feature configuration.

The final selection step is:

passthrough

## 11. Final Preprocessing Configuration

### Numerical Features

Tenure, MonthlyCharges, TotalCharges, CLV_Proxy_12M, PaymentEfficiency_Proxy, AverageMonthlySpend, MonthlyChargeDeviation, ContractCommitmentMonths, TenureContractRatio

### Ordinal Features

Contract, PaperlessBilling

### Binary Features

SeniorCitizen

### Separately Encoded Features

PaymentMethod and TenureGroup.

## 12. Complete Pipeline Structure

1. Optional outlier handling
2. Feature engineering
3. Numerical and categorical preprocessing
4. Feature selection configuration
5. Classification model

Preprocessing transformations are fitted inside the
cross-validation pipeline to reduce the risk of
preprocessing-related data leakage.

## 13. Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC (AP) | AP Std | Runtime (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 0.9675 | 0.8600 | 0.8361 | 0.8439 | 0.9942 | 0.9577 | 0.0352 | 3.7538 |
| Gradient Boosting | 0.9600 | 0.8260 | 0.8139 | 0.8116 | 0.9917 | 0.9424 | 0.0455 | 1.3294 |
| Logistic Regression | 0.9375 | 0.6371 | 0.9778 | 0.7695 | 0.9895 | 0.9327 | 0.0301 | 0.4244 |
| Dummy Classifier | 0.8950 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1050 | 0.0061 | 0.5041 |

The best model was selected using mean cross-validation
Average Precision rather than final test performance.

## 14. Final Held-Out Test Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC (AP) | Balanced Accuracy | MCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 0.9800 | 1.0000 | 0.8182 | 0.9000 | 1.0000 | 1.0000 | 0.9091 | 0.8945 |

Selected classification model: Random Forest

## 15. Classification Error Analysis

- True negatives: 89
- False positives: 0
- False negatives: 2
- True positives: 9

The model correctly classified 98 of
100 held-out customer records.

## 16. Feature Importance

| Feature | Importance | Standard Deviation |
| --- | --- | --- |
| Tenure | 0.8413 | 0.0589 |
| Contract | 0.2364 | 0.0670 |
| MonthlyCharges | 0.1108 | 0.0194 |
| TotalCharges | 0.0140 | 0.0126 |
| PaymentMethod | 0.0023 | 0.0035 |
| PaperlessBilling | 0.0000 | 0.0000 |
| SeniorCitizen | 0.0000 | 0.0000 |

Permutation importance measures the reduction in predictive
performance after disrupting individual input features.

These results indicate predictive contribution, not
causal relationships.

## 17. Limitations

- The dataset contains only 500 records.
- The test dataset contains a limited number of churn cases.
- Perfect ROC-AUC and Average Precision do not imply perfect
  classification at the default decision threshold.
- Dataset provenance and real-world representativeness
  have not been independently established.
- No external dataset validation was performed.
- Engineered CLV and Payment Efficiency values are proxies.

## 18. Conclusion

The project demonstrates a complete customer churn
prediction workflow with categorical encoding, feature
scaling, outlier detection, feature engineering, feature
selection and classification.

The selected Random Forest model achieved a held-out
test accuracy of 98.00%
and an F1 score of 0.9000.

The results demonstrate performance on the supplied
educational dataset rather than guaranteed performance
on real-world customer populations.
