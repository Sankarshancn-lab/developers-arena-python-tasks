# Customer Segmentation — Segment Profiles

## 1. Executive Summary

This project applies unsupervised machine learning to identify financially distinct customer segments and establish a foundation for segment-specific churn prediction.

- Total dataset customers: 500
- Training customers: 375
- Testing customers: 125
- Selected clustering algorithm: K-Means
- Number of customer segments: 4
- Overall training churn rate: 10.67%

## 2. Segmentation Methodology

- Clustering features: MonthlyCharges and TotalCharges.
- Feature scaling: StandardScaler.
- Random state: 42.
- Training and testing split: 75:25, stratified by churn.
- Alternative algorithms: Agglomerative Clustering and DBSCAN.
- Scaling and clustering models are fitted on training data only.
- Unseen customers are assigned using the fitted K-Means model.
- Segment profiles are calculated using training customers only.

### Business Naming Criteria

- Monthly charge threshold: 115.00
- Total charge threshold: 4,220.00
- Thresholds represent training-set medians.
- Segment names compare segment means against these thresholds.

## 3. Clustering Algorithm Comparison

| Algorithm | Configuration | Silhouette | Davies-Bouldin | Calinski-Harabasz | Coverage |
|---|---|---:|---:|---:|---:|
| K-Means | K=4 | 0.4084 | 0.7799 | 382.95 | 100.00% |
| Agglomerative | average, K=4 | 0.3573 | 0.8599 | 277.09 | 100.00% |
| DBSCAN | eps=0.25, min_samples=4 | 0.0718 | 0.9185 | 36.80 | 97.60% |

K-Means was selected based on clustering quality, customer coverage, segment support and native prediction capability.

DBSCAN quality metrics exclude noise observations.

## 4. Customer Segment Overview

| Segment | Customers | Population Share | Churned | Churn Rate | Relative Risk | Retention Priority |
|---|---:|---:|---:|---:|---:|---|
| S0 - High Monthly / Low Total Charges | 97 | 25.87% | 12 | 12.37% | 1.16x | High |
| S1 - Low Monthly / High Total Charges | 90 | 24.00% | 6 | 6.67% | 0.62x | Standard |
| S2 - Low Monthly / Low Total Charges | 90 | 24.00% | 6 | 6.67% | 0.62x | Standard |
| S3 - High Monthly / High Total Charges | 98 | 26.13% | 16 | 16.33% | 1.53x | High |

## 5. Detailed Customer Segment Profiles

### S0 - High Monthly / Low Total Charges

#### Population and Financial Characteristics

- Customers: 97
- Population share: 25.87%
- Average tenure: 35.67 months
- Median tenure: 37.00 months
- Average monthly charges: 156.02
- Average total charges: 2,143.57
- Monthly charge share: 35.22%
- Senior citizen percentage: 43.30%

#### Behavioural Characteristics

- Most common contract: Month-to-month (37.11%)
- Most common payment method: Electronic Check (36.08%)
- Most common paperless billing preference: No (60.82%)

#### Churn and Retention Characteristics

- Retained customers: 85
- Churned customers: 12
- Observed churn rate: 12.37%
- Relative churn risk: 1.16x
- Difference from overall churn: +1.70 percentage points
- Retention priority: High

### S1 - Low Monthly / High Total Charges

#### Population and Financial Characteristics

- Customers: 90
- Population share: 24.00%
- Average tenure: 38.37 months
- Median tenure: 41.00 months
- Average monthly charges: 69.41
- Average total charges: 6,556.08
- Monthly charge share: 14.54%
- Senior citizen percentage: 56.67%

#### Behavioural Characteristics

- Most common contract: Month-to-month (35.56%)
- Most common payment method: Electronic Check (38.89%)
- Most common paperless billing preference: No (53.33%)

#### Churn and Retention Characteristics

- Retained customers: 84
- Churned customers: 6
- Observed churn rate: 6.67%
- Relative churn risk: 0.62x
- Difference from overall churn: -4.00 percentage points
- Retention priority: Standard

### S2 - Low Monthly / Low Total Charges

#### Population and Financial Characteristics

- Customers: 90
- Population share: 24.00%
- Average tenure: 36.48 months
- Median tenure: 35.50 months
- Average monthly charges: 66.86
- Average total charges: 2,485.74
- Monthly charge share: 14.00%
- Senior citizen percentage: 53.33%

#### Behavioural Characteristics

- Most common contract: One year (42.22%)
- Most common payment method: Credit Card (40.00%)
- Most common paperless billing preference: No (53.33%)

#### Churn and Retention Characteristics

- Retained customers: 84
- Churned customers: 6
- Observed churn rate: 6.67%
- Relative churn risk: 0.62x
- Difference from overall churn: -4.00 percentage points
- Retention priority: Standard

### S3 - High Monthly / High Total Charges

#### Population and Financial Characteristics

- Customers: 98
- Population share: 26.13%
- Average tenure: 35.22 months
- Median tenure: 34.00 months
- Average monthly charges: 158.94
- Average total charges: 5,877.74
- Monthly charge share: 36.25%
- Senior citizen percentage: 48.98%

#### Behavioural Characteristics

- Most common contract: One year (40.82%)
- Most common payment method: Bank Transfer (34.69%)
- Most common paperless billing preference: Yes (51.02%)

#### Churn and Retention Characteristics

- Retained customers: 82
- Churned customers: 16
- Observed churn rate: 16.33%
- Relative churn risk: 1.53x
- Difference from overall churn: +5.66 percentage points
- Retention priority: High

## 6. Key Business Findings

- Highest observed churn risk: S3 - High Monthly / High Total Charges.
- High-priority segments represent 52.00% of training customers.
- These segments account for 70.00% of training churn cases.
- Segment-specific prediction will investigate whether specialized models outperform a global predictive model.

## 7. Visualizations

### Customer Segment Intelligence Dashboard

![Customer Segment Dashboard](screenshots/25_customer_segment_dashboard.png)

### Comparative Segment Characteristics

![Segment Characteristic Heatmap](screenshots/26_segment_characteristic_heatmap.png)

## 8. Limitations

- The dataset contains only 500 customer records.
- Some segments contain relatively few churn observations.
- Segment profiles are descriptive rather than causal.
- Financial charges do not establish customer profitability.
- Retention priorities are exploratory business heuristics.
- Full-dataset exploratory analysis preceded the final split, so the holdout evaluation is not completely independent of exploratory decisions.
- Predictive performance must be established through cross-validation and holdout evaluation.

## 9. Next Phase

Develop and compare global and segment-specific churn prediction models, followed by hyperparameter tuning, feature importance analysis and business recommendations.
