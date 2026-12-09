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


## Project Objectives

- Understand and analyse the provided housing dataset.
- Implement simple linear regression from scratch.
- Develop regression models using scikit-learn.
- Compare model performance using cross-validation.
- Evaluate predictions using appropriate regression metrics.
- Identify influential property characteristics.

## Detailed Setup and Installation

### Prerequisites

- Python 3
- Git
- Jupyter Notebook

### Installation Steps

1. Clone the GitHub repository.
2. Navigate to the week-09-house-price-prediction directory.
3. Create a virtual environment using `python -m venv .venv`.
4. Activate the environment on Windows using `.venv/Scripts/activate`.
5. Install dependencies using `pip install -r requirements.txt`.
6. Launch Jupyter Notebook using `jupyter notebook`.
7. Open house_price_prediction.ipynb.
8. Run all notebook cells sequentially.

## Code Structure Explanation

| File / Directory | Description |
| --- | --- |
| house_price_prediction.ipynb | Complete machine learning implementation |
| house_prices.csv | Original housing dataset |
| house_data.csv | Identical dataset copy for internship submission |
| model_evaluation_report.md | Detailed model evaluation, findings and limitations |
| requirements.txt | Python dependencies for reproducibility |
| predictions_vs_actual.png | Comparison of actual and predicted house prices |
| visualizations/ | Exploratory analysis and model evaluation charts |
| screenshots/ | Screenshots demonstrating notebook execution |
| README.md | Project documentation and execution instructions |
| .gitignore | Excludes virtual environments and temporary files |

## Notebook Workflow

| Section | Description |
| --- | --- |
| Dataset Understanding | Loads and examines the housing dataset |
| Data Quality Assessment | Checks missing values, duplicates and anomalies |
| Exploratory Data Analysis | Examines distributions and feature relationships |
| Data Preparation | Encodes categorical features and splits the dataset |
| Regression from Scratch | Implements simple linear regression using NumPy |
| Model Development | Trains regression models using scikit-learn |
| Model Evaluation | Calculates regression metrics and cross-validation scores |
| Model Interpretation | Analyses residuals, coefficients and feature importance |
| Prediction Demonstration | Estimates the price of an example property |
| Additional Validation | Investigates near-perfect prediction performance |

## Technical Requirements Compliance

| Technical Requirement | Implementation |
| --- | --- |
| Use scikit-learn | Implemented Linear, Polynomial, Decision Tree and Random Forest regression |
| Proper train-test split | Used an 80:20 split with 240 training and 60 testing records |
| Minimum three evaluation metrics | Calculated MAE, MSE, RMSE and R2 |
| Visualize predictions vs actual values | Generated predictions_vs_actual.png |
| Document model performance and insights | Created model_evaluation_report.md |
| Linear regression from scratch | Implemented a custom NumPy regression model |
| Cross-validation | Used five-fold cross-validation on training data |
| Model improvement | Compared linear and nonlinear regression models |
| Feature interpretation | Used permutation importance and coefficient analysis |
| Reproducibility | Used fixed random seeds and preprocessing pipelines |

## Working Application Screenshots

The project is implemented as an executable Jupyter Notebook.
The following screenshots demonstrate its working stages.

### 1. Dataset Overview

![Dataset Overview](screenshots/01_dataset_overview.png)

### 2. Model Training

![Model Training](screenshots/02_model_training.png)

### 3. Model Evaluation

![Model Evaluation](screenshots/03_model_evaluation.png)

### 4. House Price Prediction

![Prediction Demo](screenshots/04_prediction_demo.png)

### 5. Final Model Results

![Final Results](screenshots/05_final_results.png)
