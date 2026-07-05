# Feature Engineering Report: Smart Agriculture Pest Management

## 1. Overview
The goal of feature engineering in this project was to transform raw agricultural data into more informative predictors for pest and disease occurrence. We focused on creating interaction terms and domain-specific indices.

## 2. Implemented Features

| Feature Name | Description | Rationale |
| :--- | :--- | :--- |
| **NPK_Total** | Sum of Nitrogen, Phosphorus, and Potassium levels. | Represents the overall soil fertility and nutrient availability. |
| **Temp_Humidity_Index** | Interaction of Temperature and Humidity (Temp * Humidity / 100). | Pests and diseases often thrive in specific temperature-humidity combinations. |

## 3. Data Preprocessing Steps
- **Duplicate Removal**: 50 duplicate rows were identified and removed.
- **Missing Value Imputation**: 
  - Numerical features (Temperature, Humidity, pH_Level) were imputed using the **median**.
  - Categorical features were imputed using the **mode**.
- **Outlier Handling**: Applied **IQR capping** to numerical features to reduce the impact of extreme values (e.g., Rainfall and Temperature outliers introduced for robustness).
- **Categorical Encoding**: Used **Label Encoding** for `Crop_Type`, `Soil_Type`, and `Irrigation_Type`.
- **Scaling**: Applied **StandardScaler** to all features to ensure models like Logistic Regression and SVM perform optimally.

## 4. Class Imbalance Handling
- **SMOTE (Synthetic Minority Over-sampling Technique)** was applied to the training set to address the imbalance between "Pest Occurrence" and "No Occurrence".
- Original Train Size: 1,400
- Resampled Train Size: 2,456

## 5. Impact Analysis
The engineered features, particularly the `Temp_Humidity_Index`, showed significant correlation with the target variable during EDA, validating their inclusion in the model.
