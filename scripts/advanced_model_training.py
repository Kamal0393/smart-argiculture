import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import shap
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report)

def load_processed_data(path):
    data = np.load(path, allow_pickle=True)
    return (data['X_train'], data['X_val'], data['X_test'], 
            data['y_train'], data['y_val'], data['y_test'], 
            data['features'])

def handle_imbalance(X_train, y_train):
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    return X_res, y_res

def perform_tuning(X_train, y_train):
    # Gradient Boosting Tuning (RandomizedSearch for efficiency)
    gb_params = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 4, 5, 6],
        'subsample': [0.8, 0.9, 1.0]
    }
    
    gb = GradientBoostingClassifier(random_state=42)
    gb_random = RandomizedSearchCV(gb, param_distributions=gb_params, 
                                   n_iter=10, cv=3, scoring='f1', 
                                   random_state=42, n_jobs=-1)
    gb_random.fit(X_train, y_train)
    
    # Random Forest Tuning (GridSearch)
    rf_params = {
        'n_estimators': [100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5]
    }
    
    rf = RandomForestClassifier(random_state=42)
    rf_grid = GridSearchCV(rf, param_grid=rf_params, cv=3, scoring='f1', n_jobs=-1)
    rf_grid.fit(X_train, y_train)
    
    return gb_random.best_estimator_, rf_grid.best_estimator_

def evaluate_and_compare(models, X_val, y_val, X_test, y_test):
    results = []
    for name, model in models.items():
        # Validation Metrics
        y_pred = model.predict(X_val)
        y_prob = model.predict_proba(X_val)[:, 1]
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_val, y_val, cv=5, scoring='f1')
        
        results.append({
            'Model': name,
            'Val Accuracy': accuracy_score(y_val, y_pred),
            'Val F1': f1_score(y_val, y_pred),
            'Val ROC-AUC': roc_auc_score(y_val, y_prob),
            'CV F1 Mean': cv_scores.mean(),
            'CV F1 Std': cv_scores.std()
        })
    return pd.DataFrame(results)

def generate_shap_plots(model, X_test, features, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # Use SHAP TreeExplainer for tree-based models
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # SHAP Summary Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, feature_names=features, show=False)
    plt.title('SHAP Summary Plot')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'shap_summary.png'))
    plt.close()
    
    # SHAP Bar Plot (Feature Importance)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, feature_names=features, plot_type="bar", show=False)
    plt.title('SHAP Feature Importance (Bar)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'shap_feature_importance.png'))
    plt.close()

if __name__ == "__main__":

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    processed_data_path = os.path.join(BASE_DIR, "data", "processed_data.npz")
    output_dir = os.path.join(BASE_DIR, "reports", "figures")
    model_dir = os.path.join(BASE_DIR, "models")
    reports_dir = os.path.join(BASE_DIR, "reports")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test, features = load_processed_data(
        processed_data_path
    )

    print(f"Original train size: {len(y_train)}")

    X_train_res, y_train_res = handle_imbalance(X_train, y_train)

    print(f"Resampled train size: {len(y_train_res)}")

    print("\nPerforming Hyperparameter Tuning...\n")

    best_gb, best_rf = perform_tuning(X_train_res, y_train_res)

    baseline_gb = GradientBoostingClassifier(random_state=42)
    baseline_gb.fit(X_train, y_train)

    models_to_compare = {
        "Baseline GB": baseline_gb,
        "Tuned GB (SMOTE)": best_gb,
        "Tuned RF (SMOTE)": best_rf,
    }

    comparison_df = evaluate_and_compare(
        models_to_compare,
        X_val,
        y_val,
        X_test,
        y_test,
    )

    print("\n========== ADVANCED MODEL COMPARISON ==========")
    print(comparison_df)

    best_model_name = comparison_df.sort_values(
        by="Val F1",
        ascending=False,
    ).iloc[0]["Model"]

    best_model = models_to_compare[best_model_name]

    joblib.dump(
        best_model,
        os.path.join(model_dir, "best_tuned_model.joblib"),
    )

    print(f"\nBest Tuned Model : {best_model_name}")

    print("\nGenerating SHAP Visualizations...")

    generate_shap_plots(
        best_model,
        X_test,
        features,
        output_dir,
    )

    comparison_df.to_csv(
        os.path.join(
            reports_dir,
            "advanced_model_comparison.csv",
        ),
        index=False,
    )

    print("\n===========================================")
    print("Advanced Model Training Completed")
    print("===========================================")
    print(f"Best Model Saved : {os.path.join(model_dir, 'best_tuned_model.joblib')}")
    print(f"Comparison CSV   : {os.path.join(reports_dir, 'advanced_model_comparison.csv')}")
    print(f"SHAP Reports     : {output_dir}")
    print("===========================================")