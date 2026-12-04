# House Price Prediction Using Machine Learning

The Developers Arena - Week 9

## Project Overview

A supervised machine learning project that predicts house
prices using property characteristics and compares multiple
regression algorithms.

## Dataset

- Total records: 300
- Total columns: 8
- Input features: 6
- Target variable: Price
- Source: The Developers Arena

### Input Features

- Area
- Bedrooms
- Bathrooms
- Age
- Location
- Property Type

## Models Implemented

- Mean Prediction Baseline
- Simple Linear Regression from Scratch
- Linear Regression
- Polynomial Regression
- Decision Tree Regressor
- Random Forest Regressor

## Methodology

1. Dataset understanding
2. Data quality assessment
3. Exploratory data analysis
4. Data preprocessing
5. Train-test split
6. Linear regression from scratch
7. Scikit-learn model training
8. Five-fold cross-validation
9. Model evaluation and comparison
10. Feature importance and interpretation
11. House price prediction

## Model Performance

| Metric | Result |
| --- | --- |
| Selected Model | Polynomial Regression |
| Training Records | 240 |
| Testing Records | 60 |
| MAE | 0.00 |
| MSE | 0.00 |
| RMSE | 0.00 |
| R2 Score | 1.0000 |
| Leading Features | Area, Location, Bedrooms |

## Visualizations

### Actual vs Predicted Prices

![Predictions](predictions_vs_actual.png)

### Model Performance Comparison

![Model Comparison](visualizations/model_comparison.png)

### Feature Importance

![Feature Importance](visualizations/feature_importance.png)

### Residual Analysis

![Residual Analysis](visualizations/residual_analysis.png)

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## How to Run

1. Clone the repository.
2. Navigate to the Week 9 project directory.
3. Install dependencies using `pip install -r requirements.txt`.
4. Launch Jupyter using `jupyter notebook`.
5. Open `house_price_prediction.ipynb`.
6. Run all notebook cells sequentially.

## Project Files

- house_price_prediction.ipynb
- house_prices.csv
- house_data.csv
- model_evaluation_report.md
- requirements.txt
- predictions_vs_actual.png
- visualizations/
- README.md

## Limitations

- The dataset contains a limited number of observations.
- Dataset provenance and measurement units are not verified.
- No external dataset validation was performed.
- The model is intended for educational purposes.

## Conclusion

This project demonstrates a complete machine learning
workflow covering data analysis, preprocessing, regression,
cross-validation, model evaluation and feature interpretation.

The selected model was Polynomial Regression, based on the
lowest mean cross-validation RMSE.

## Internship

The Developers Arena

Week 9 - Introduction to Machine Learning Concepts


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
