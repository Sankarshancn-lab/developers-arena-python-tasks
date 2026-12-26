\# Customer Churn Dataset — Data Dictionary



\## 1. Dataset Overview



| Property | Value |

|---|---|

| Dataset | customer\_churn.csv |

| Records | 500 |

| Attributes | 9 |

| Potential predictive attributes | 7 |

| Identifier | CustomerID |

| Target | Churn |

| Problem type | Binary classification |

| Missing values | 0 |

| Duplicate records | 0 |

| Duplicate customer identifiers | 0 |

| Unique feature patterns | 500 |

| Churned customers | 53 |

| Retained customers | 447 |

| Churn rate | 10.6% |



The dataset was supplied for an academic customer churn

classification project. Its original collection process,

billing definitions and label-generation rules are unverified.



\## 2. Attribute Dictionary



| Column | Logical Data Type | Description | Observed Values | Modelling Role |

|---|---|---|---|---|

| `CustomerID` | String | Unique customer identifier | 500 unique identifiers | Identifier; exclude from model |

| `Tenure` | Integer | Customer relationship duration | 1–71 | Numerical candidate feature |

| `MonthlyCharges` | Numeric | Reported recurring monthly charge | 20–199 | Numerical candidate feature |

| `TotalCharges` | Numeric | Reported cumulative customer charges | 159–7,992 | Numerical candidate feature; quality concern |

| `Contract` | Categorical | Customer contract arrangement | Month-to-month, One year, Two year | Categorical candidate feature |

| `PaymentMethod` | Categorical | Customer payment method | Bank Transfer, Credit Card, Electronic Check | Categorical candidate feature |

| `PaperlessBilling` | Categorical | Paperless billing indicator | No, Yes | Categorical candidate feature |

| `SeniorCitizen` | Binary integer | Senior citizen indicator | 0, 1 | Binary candidate feature |

| `Churn` | Binary integer | Customer churn outcome | 0, 1 | Prediction target |



\## 3. Numerical Attributes



| Attribute | Minimum | Maximum | Mean | Median |

|---|---:|---:|---:|---:|

| Tenure | 1 | 71 | 36.532 | 37 |

| MonthlyCharges | 20 | 199 | 113.636 | 115 |

| TotalCharges | 159 | 7992 | 4237.882 | 4182.5 |



No negative values were detected in these attributes.



The observed ranges describe this dataset only and should

not automatically be treated as universal business limits.



Tenure is conventionally interpreted as months in churn

datasets, but its unit has not been independently confirmed.



The currency and accounting definitions of the charge

attributes have not been supplied.



\## 4. Categorical Attributes



\### Contract



| Category | Customers |

|---|---:|

| Month-to-month | 170 |

| One year | 186 |

| Two year | 144 |

| Total | 500 |



\### Payment Method



| Category | Customers |

|---|---:|

| Bank Transfer | 159 |

| Credit Card | 178 |

| Electronic Check | 163 |

| Total | 500 |



\### Paperless Billing



| Category | Customers |

|---|---:|

| No | 257 |

| Yes | 243 |

| Total | 500 |



\### Senior Citizen



| Value | Interpretation |

|---|---|

| 0 | Not classified as a senior citizen |

| 1 | Classified as a senior citizen |



The original age threshold used to define senior citizenship

has not been provided.



SeniorCitizen is an age-related attribute. Its use and

potential subgroup performance differences should be

considered during model evaluation.



\## 5. Target Variable



| Value | Interpretation | Customers | Percentage |

|---|---|---:|---:|

| 0 | Retained customer | 447 | 89.4% |

| 1 | Churned customer | 53 | 10.6% |



The target distribution indicates class imbalance.



Average Precision will be the primary model-selection metric.



The exact churn definition and prediction time horizon

have not been independently verified.



\## 6. Data Quality Investigation



\### TotalCharges Inconsistency



TotalCharges was compared with the arithmetic product:



&#x20;   Tenure × MonthlyCharges



The results were:



| Quality metric | Verified result |

|---|---:|

| Pearson correlation | -0.036681 |

| Exact matches | 0 |

| Mismatches | 500 |

| Mismatch percentage | 100% |

| Mean absolute difference | 3095.084 |

| Median absolute difference | 2532 |

| Maximum absolute difference | 11796 |



The near-zero correlation and lack of exact matches raise

concerns about the consistency of the billing attributes.



However, the arithmetic product is not a verified accounting

formula. Undocumented changes in prices, billing history or

data-generation processes may explain some differences.



\### Handling Decision



\- Preserve the original TotalCharges values.

\- Do not replace values using Tenure × MonthlyCharges.

\- Do not create features that assume mathematical consistency.

\- Evaluate the usefulness of TotalCharges using training data.

\- Document the concern in all relevant project reports.



\## 7. Planned Preprocessing and Modelling Policy



| Attribute group | Proposed handling |

|---|---|

| CustomerID | Exclude from the predictive pipeline |

| Numerical features | Scaling where required by the model |

| Categorical features | One-hot encoding |

| SeniorCitizen | Retain binary representation if selected |

| Churn | Separate from input features |

| Unknown categories | Handle safely during inference |

| Missing values | Validate and define an explicit handling policy |



All fitted preprocessing must be performed inside the

scikit-learn Pipeline using training data only.



Final feature selection will depend on training-data

investigation rather than holdout performance.



\## 8. Dataset Limitations



1\. The dataset contains only 500 customers.

2\. Only 53 customers belong to the positive churn class.

3\. TotalCharges has an unresolved consistency concern.

4\. Data provenance and churn-generation rules are unverified.

5\. The dataset may be synthetic or rule-generated.

6\. unusually high model scores must be investigated for

&#x20;  leakage or simple deterministic rules.

7\. Evaluation results cannot establish real-world performance.

8\. Customer lifetime value, retention cost and campaign

&#x20;  effectiveness are unavailable.



Financial and retention estimates must therefore use

explicitly labelled, adjustable assumptions.



\## 9. Dataset Reproducibility



SHA-256 fingerprint:



&#x20;   cce0f1b7d01e5e6b0af23cbf8cea5e52163b108eb2cd87fcd230d7c4532c9fdf



Supporting evidence:



\- `data/processed/data\_validation.json`

\- `data/processed/data\_quality.json`

\- `src/data.py`

\- `src/quality.py`



The raw dataset is preserved without modification.

