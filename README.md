# Smart Agriculture: Pest and Disease Management

## Project Objective
This project aims to develop a classification model that predicts crop pest or disease occurrence using structured agricultural data. By leveraging machine learning techniques, we can provide farmers with early warning systems, enabling proactive pest and disease management and ultimately improving crop yield and reducing losses.

## Project Structure
```
smart_agriculture_pest_mgmt/
├── data/
│   ├── pest_disease_data.csv         # Raw synthetic dataset
│   └── processed_data.npz            # Processed data (train, val, test sets, features)
├── notebooks/
│   ├── smart_agriculture_pest_mgmt.ipynb # Baseline Notebook
│   └── optimized_smart_agriculture_pest_mgmt.ipynb # Advanced Notebook with Tuning & SHAP
├── scripts/
│   ├── eda_preprocessing.py          # Script for EDA, preprocessing, and feature engineering
│   ├── model_training.py             # Script for model training, comparison, and evaluation
│   └── advanced_model_training.py    # Script for SMOTE, Hyperparameter Tuning, and SHAP
├── models/
│   ├── best_model.joblib             # Baseline model
│   ├── best_tuned_model.joblib       # Best model after tuning and SMOTE
│   └── scaler.joblib                 # Saved StandardScaler object
├── reports/
│   ├── figures/                      # Directory for plots and visualizations
│   │   ├── target_distribution.png
│   │   ├── correlation_heatmap.png
│   │   ├── confusion_matrix.png
│   │   ├── roc_curve.png
│   │   ├── feature_importance.png
│   │   ├── shap_summary.png
│   │   └── shap_feature_importance.png
│   ├── classification_report.txt     # Classification report of the best model
│   ├── model_comparison.csv          # Comparison of baseline models
│   ├── advanced_model_comparison.csv # Comparison of tuned models
│   └── feature_engineering_report.md # Detailed report on features and preprocessing
├── README.md                         # Project README file
└── requirements.txt                  # Python dependencies
```

## Requirements
- Python 3.x
- Libraries listed in `requirements.txt`

## Installation
1. Clone the repository:
   ```bash
   git clone <repository_url>
   cd smart_agriculture_pest_mgmt
   ```
2. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Data Generation (if starting from scratch)
Run the `eda_preprocessing.py` script to generate a synthetic dataset, perform EDA, preprocess the data, and save the processed data and scaler.
```bash
python scripts/eda_preprocessing.py
```

### 2. Model Training and Evaluation
Run the `model_training.py` script to train and compare various classification models, select the best one, and generate evaluation artifacts.
```bash
python scripts/model_training.py
```

### 3. Jupyter Notebook
For a step-by-step walkthrough and interactive analysis, open the Jupyter Notebook:
```bash
jupyter notebook notebooks/smart_agriculture_pest_mgmt.ipynb
```

## Deliverables
- **Jupyter Notebook**: `notebooks/smart_agriculture_pest_mgmt.ipynb`
- **Python Scripts**: `scripts/eda_preprocessing.py`, `scripts/model_training.py`
- **Saved Model**: `models/best_model.joblib`
- **Feature Importance Visualization**: `reports/figures/feature_importance.png`
- **Confusion Matrix**: `reports/figures/confusion_matrix.png`
- **ROC Curve**: `reports/figures/roc_curve.png`
- **Classification Report**: `reports/figures/classification_report.txt`
- **README**: `README.md`
- **requirements.txt**: `requirements.txt`

## Models Compared
- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- Gradient Boosting

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

## Author
Manus AI
