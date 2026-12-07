# Feature Engineering Documentation

The Developers Arena — Week 10

## 1. Objective

Feature engineering transforms existing customer attributes
into additional representations of spending behavior,
customer lifecycle and contractual commitment.

The engineered features are intended to provide useful
predictive information for customer churn classification.

## 2. Feature Engineering Summary

- Original predictive features: 7
- New engineered features: 7
- Total features before encoding: 14
- Minimum required engineered features: 5

Seven engineered features were implemented through a
custom scikit-learn-compatible FeatureEngineer transformer.

## 3. Engineered Feature Definitions

### 3.1 CLV_Proxy_12M

**Formula:**

CLV_Proxy_12M = MonthlyCharges * 12

**Purpose:**

Estimate annualized customer revenue under the assumption
that the current monthly charge remains unchanged.

**Rationale:**

Provides a customer revenue-scale representation that
may be relevant to customer retention analysis.

**Limitation:**

This is an annual revenue proxy, not a true customer
lifetime value estimate. It excludes profit margins,
future retention probabilities and discounting.

It is also a direct linear transformation of MonthlyCharges
and therefore may not provide independent information.

### 3.2 PaymentEfficiency_Proxy

**Formula:**

PaymentEfficiency_Proxy =
TotalCharges / (Tenure * MonthlyCharges)

**Purpose:**

Compare recorded historical charges against estimated
charges based on current monthly pricing and tenure.

**Rationale:**

May capture differences between historical spending
and expected charges.

**Limitation:**

The ratio does not establish whether a customer paid
on time or failed to make payments. Actual payment
transactions are not available.

### 3.3 AverageMonthlySpend

**Formula:**

AverageMonthlySpend = TotalCharges / Tenure

**Purpose:**

Calculate historical average monthly customer charges.

**Rationale:**

Represents historical spending behavior rather than
relying exclusively on current monthly charges.

### 3.4 MonthlyChargeDeviation

**Formula:**

MonthlyChargeDeviation =
MonthlyCharges - AverageMonthlySpend

**Purpose:**

Measure the difference between current monthly charges
and historical average monthly charges.

**Rationale:**

May represent pricing changes or changes in service usage.

The feature does not independently establish the cause
of any observed charge difference.

### 3.5 TenureGroup

**Transformation:**

| Customer lifecycle stage | Tenure range |
| --- | --- |
| New | Up to 12 months |
| Developing | More than 12 and up to 24 months |
| Established | More than 24 and up to 48 months |
| Long-term | More than 48 months |

**Purpose:**

Represent customer lifecycle stages using tenure ranges.

**Rationale:**

Allows the model to capture differences in churn behavior
across different stages of the customer relationship.

**Encoding:**

One-hot encoding.

### 3.6 ContractCommitmentMonths

**Transformation:**

| Contract category | Nominal duration |
| --- | --- |
| Month-to-month | 1 |
| One year | 12 |
| Two year | 24 |

**Purpose:**

Convert contractual commitment into a numerical feature.

**Rationale:**

Represents the nominal duration of customer contracts.

**Limitation:**

Nominal contract duration does not necessarily represent
the remaining duration of the customer's current contract.

### 3.7 TenureContractRatio

**Formula:**

TenureContractRatio =
Tenure / ContractCommitmentMonths

**Purpose:**

Measure customer tenure relative to nominal contract duration.

**Rationale:**

Provides a representation of relationship duration
relative to contractual commitment.

## 4. Division-by-Zero Handling

The FeatureEngineer transformer implements safe division.

Zero denominators are replaced with missing values.
Positive and negative infinity values are also replaced
with missing values.

Any resulting numerical missing values are handled
through median imputation within the preprocessing pipeline.

## 5. Feature Verification Results

| Engineered Feature | Data Type | Missing Values | Unique Values |
| --- | --- | --- | --- |
| CLV_Proxy_12M | int64 | 0.0000 | 160.0000 |
| PaymentEfficiency_Proxy | float64 | 0.0000 | 400.0000 |
| AverageMonthlySpend | float64 | 0.0000 | 399.0000 |
| MonthlyChargeDeviation | float64 | 0.0000 | 398.0000 |
| TenureGroup | object | 0.0000 | 4.0000 |
| ContractCommitmentMonths | int64 | 0.0000 | 3.0000 |
| TenureContractRatio | float64 | 0.0000 | 145.0000 |

All seven engineered features were available in the
feature-engineered training dataset.

## 6. Data Leakage Prevention

The FeatureEngineer transformer uses existing customer
attributes without directly accessing the Churn target.

Feature engineering is performed inside the complete
machine learning pipeline.

This design reduces preprocessing leakage risk, although
it does not establish that every source feature would
be available at a real-world prediction time.

## 7. Feature Selection

Correlation analysis and feature importance-based selection
were evaluated against an all-features baseline.

Engineered features may be correlated with original
features because they are derived from existing attributes.

The final pipeline retains the selected all-features
configuration.

## 8. Final Feature Importance

| Feature | Importance | Standard Deviation |
| --- | --- | --- |
| Tenure | 0.8413 | 0.0589 |
| Contract | 0.2364 | 0.0670 |
| MonthlyCharges | 0.1108 | 0.0194 |
| TotalCharges | 0.0140 | 0.0126 |
| PaymentMethod | 0.0023 | 0.0035 |
| PaperlessBilling | 0.0000 | 0.0000 |
| SeniorCitizen | 0.0000 | 0.0000 |

The importance results above refer to original customer
features supplied to the complete fitted pipeline.

They do not independently establish the contribution
of each engineered feature.

## 9. Limitations

Engineered features are mathematical representations
of existing data rather than independently collected
customer information.

Some engineered features are correlated or redundant.

The CLV and Payment Efficiency features should be
interpreted as approximations, not verified business KPIs.

## 10. Conclusion

Seven meaningful customer-related features were implemented,
exceeding the minimum requirement of five.

The implementation demonstrates numerical transformations,
ratio-based features, lifecycle categorization, contract
mapping and integration into a reproducible preprocessing
pipeline.
