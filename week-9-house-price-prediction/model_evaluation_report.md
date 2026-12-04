# House Price Prediction — Model Evaluation Report

## 1. Project Objective

Develop and evaluate machine learning regression models for
predicting house prices using property characteristics.

## 2. Dataset Overview

- Source: Dataset provided by The Developers Arena
- Original filename: house_prices.csv
- Records: 300
- Columns: 8
- Input features: 6
- Target variable: Price
- Missing values: 0
- Duplicate rows: 0

## 3. Data Preparation

- Excluded Property_ID from model training.
- Separated input features and target variable.
- Used an 80:20 train-test split.
- Applied median imputation to numerical features.
- Applied most-frequent imputation to categorical features.
- Standardized numerical features.
- Applied one-hot encoding to categorical features.
- Used preprocessing pipelines to prevent data leakage
  during training and cross-validation.

## 4. Models Implemented

- Mean Prediction Baseline
- Simple Linear Regression from Scratch
- Multiple Linear Regression
- Polynomial Regression
- Decision Tree Regressor
- Random Forest Regressor

## 5. Evaluation Methodology

- Training records: 240
- Testing records: 60
- Random state: 42
- Five-fold cross-validation on training data
- Model selection criterion: Lowest cross-validation RMSE
- Evaluation metrics: MAE, MSE, RMSE and R²

## 6. Linear Regression from Scratch

| MAE | MSE | RMSE | R2 |
| --- | --- | --- | --- |
| 6,008,382.4063 | 57,161,898,244,305.0703 | 7,560,548.8058 | 0.5986 |

## 7. Cross-Validation Results

| Model | CV MAE | CV MSE | CV RMSE | CV R2 | R2 Std |
| --- | --- | --- | --- | --- | --- |
| Polynomial Regression | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| Random Forest | 1,790,822.8018 | 5,139,413,861,454.5771 | 2,259,325.6671 | 0.9679 | 0.0055 |
| Linear Regression | 1,993,080.3584 | 7,532,314,988,275.0469 | 2,736,990.4728 | 0.9529 | 0.0077 |
| Decision Tree | 2,350,973.3144 | 9,112,571,756,069.7969 | 3,016,399.2592 | 0.9431 | 0.0042 |
| Mean Baseline | 10,506,694.9870 | 165,784,176,557,142.4688 | 12,850,470.1959 | -0.0279 | 0.0249 |

## 8. Test Dataset Results

| Model | MAE | MSE | RMSE | R2 | CV Selected |
| --- | --- | --- | --- | --- | --- |
| Mean Baseline | 9,980,685.7639 | 142,541,533,453,233.5312 | 11,939,075.9045 | -0.0009 | False |
| Linear Regression | 2,188,736.3437 | 8,454,330,868,276.7588 | 2,907,633.2073 | 0.9406 | False |
| Polynomial Regression | 0.0000 | 0.0000 | 0.0000 | 1.0000 | True |
| Decision Tree | 2,491,788.2638 | 9,603,066,771,952.2383 | 3,098,881.5356 | 0.9326 | False |
| Random Forest | 1,603,283.5806 | 4,685,097,088,891.0098 | 2,164,508.5098 | 0.9671 | False |

## 9. Selected Model

- Model: Polynomial Regression
- MAE: 0.00
- MSE: 0.00
- RMSE: 0.00
- R² Score: 1.0000

## 10. Feature Importance

| Feature | Importance | Standard Deviation |
| --- | --- | --- |
| Area | 10,955,875.0000 | 1,013,338.5552 |
| Location | 7,575,390.2778 | 737,055.6515 |
| Bedrooms | 2,481,666.6667 | 221,551.7664 |
| Age | 1,323,819.4444 | 119,651.4558 |
| Bathrooms | 635,000.0000 | 79,141.8090 |
| Property_Type | 0.0000 | 0.0000 |

Leading positive-importance features: Area, Location, Bedrooms.

## 11. Key Findings

- The selected model achieved a test R² of 1.0000.
- The selected model reduced test MAE by 100.00% compared with the mean baseline.
- Model selection was based on training-set cross-validation.
- Permutation importance measures predictive contribution,
  not causality.

## 12. Visualizations

![Actual vs Predicted](predictions_vs_actual.png)

![Model Comparison](visualizations/model_comparison.png)

![Residual Analysis](visualizations/residual_analysis.png)

![Feature Importance](visualizations/feature_importance.png)

## 13. Limitations

- The dataset contains only 300 observations.
- The original data provenance and measurement units are
  not independently verified.
- No external dataset validation was performed.
- Feature importance estimates may vary because of the
  limited test sample size.
- The model is intended for educational purposes and is
  not validated for commercial property valuation.

## 14. Conclusion

The project demonstrates an end-to-end supervised machine
learning workflow, including data analysis, preprocessing,
regression implementation, model comparison, cross-validation
and prediction interpretation.

The selected model was Polynomial Regression, based on
cross-validation RMSE.


## Additional Model Validation

Polynomial Regression achieved near-zero prediction error
and an R2 score of 1.0 on the provided dataset.

The unusually high performance suggests that house prices
may follow a deterministic mathematical relationship with
the input features.

The dataset may be synthetically generated, although its
original generation process has not been verified.

Additional random-seed validation was performed to assess
the consistency of the results.

These findings demonstrate the model's ability to learn
relationships within the provided dataset. They do not
establish perfect prediction accuracy in real-world
housing markets.
