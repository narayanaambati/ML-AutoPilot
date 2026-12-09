# 🤖 ML AutoPilot – Machine Learning Automation Platform

## 📌 Project Overview

ML AutoPilot is an interactive Machine Learning Automation Platform built using Python and Streamlit. It helps users perform the complete machine learning workflow, from dataset upload and exploratory data analysis to model training, hyperparameter optimization, evaluation, and model download.

The application supports both Classification and Regression problems through a simple and user-friendly interface.

## 🎯 Project Objectives

- Automate the machine learning workflow.
- Simplify dataset analysis and preprocessing.
- Support multiple machine learning algorithms.
- Optimize model performance using GridSearchCV.
- Evaluate trained models using appropriate metrics.
- Allow users to download trained models and reports.

## 🚀 Key Features

### 1. Dataset Upload
- Upload CSV datasets.
- Display dataset preview.
- Show rows, columns, missing values, and duplicate records.

### 2. Data Overview
- Dataset summary.
- Descriptive statistics.
- Missing value analysis.
- Data type information.
- Unique value analysis.

### 3. Exploratory Data Analysis (EDA)
- Categorical distribution using Pie Charts.
- Numerical distribution using Histograms.
- Feature relationships using Scatter Plots.
- Correlation Heatmap.

### 4. Data Cleaning
- Handle missing values.
- Mean, Median, and Mode imputation.
- Remove duplicate records.
- Remove unwanted columns.
- Download cleaned datasets.

### 5. Data Preprocessing
- Numerical feature scaling.
- StandardScaler.
- MinMaxScaler.
- Categorical feature encoding using OneHotEncoder.
- Missing value handling using SimpleImputer.

### 6. Train-Test Split
- Select target column.
- Configure training and testing percentages.
- Set random state.
- Choose Classification or Regression.

### 7. Model Selection

**Classification Algorithms**
- Random Forest Classifier
- Decision Tree Classifier
- Logistic Regression
- K-Nearest Neighbors
- Support Vector Machine

**Regression Algorithms**
- Random Forest Regressor
- Decision Tree Regressor
- Linear Regression
- K-Nearest Neighbors Regressor
- Support Vector Regressor

### 8. Model Optimization
- Hyperparameter tuning using GridSearchCV.
- Cross-validation.
- Best parameter selection.
- Best cross-validation score.

### 9. Model Evaluation

**Classification Metrics**
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

**Regression Metrics**
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### 10. Download Results
- Download cleaned dataset.
- Download processed features.
- Download model predictions.
- Download model evaluation report in JSON.
-