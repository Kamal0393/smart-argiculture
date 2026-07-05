import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report,
)


def load_processed_data(path):
    data = np.load(path, allow_pickle=True)

    return (
        data["X_train"],
        data["X_val"],
        data["X_test"],
        data["y_train"],
        data["y_val"],
        data["y_test"],
        data["features"],
    )


def train_and_evaluate(X_train, X_val, y_train, y_val):

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
        ),
        "SVM": SVC(
            probability=True,
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=42,
        ),
    }

    results = []
    trained_models = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        y_prob = model.predict_proba(X_val)[:, 1]

        results.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_val, y_pred),
                "Precision": precision_score(y_val, y_pred),
                "Recall": recall_score(y_val, y_pred),
                "F1 Score": f1_score(y_val, y_pred),
                "ROC-AUC": roc_auc_score(y_val, y_prob),
            }
        )

        trained_models[name] = model

    return pd.DataFrame(results), trained_models


def save_artifacts(
    best_model,
    X_test,
    y_test,
    features,
    output_dir,
    model_dir,
):

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    joblib.dump(
        best_model,
        os.path.join(model_dir, "best_model.joblib"),
    )

    y_pred = best_model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "confusion_matrix.png")
    )
    plt.close()

    y_prob = best_model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(
        y_test,
        y_prob,
    )

    plt.figure(figsize=(8, 6))
    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {roc_auc_score(y_test, y_prob):.3f}",
    )
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "roc_curve.png")
    )
    plt.close()

    if hasattr(best_model, "feature_importances_"):

        importance = best_model.feature_importances_

        idx = np.argsort(importance)[::-1]

        plt.figure(figsize=(12, 7))
        plt.bar(
            range(len(importance)),
            importance[idx],
        )
        plt.xticks(
            range(len(importance)),
            [features[i] for i in idx],
            rotation=90,
        )
        plt.title("Feature Importance")
        plt.tight_layout()
        plt.savefig(
            os.path.join(
                output_dir,
                "feature_importance.png",
            )
        )
        plt.close()

    report = classification_report(
        y_test,
        y_pred,
    )

    with open(
        os.path.join(
            os.path.dirname(output_dir),
            "classification_report.txt",
        ),
        "w",
    ) as f:
        f.write(report)


if __name__ == "__main__":

    BASE_DIR = os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )

    processed_data_path = os.path.join(
        BASE_DIR,
        "data",
        "processed_data.npz",
    )

    output_dir = os.path.join(
        BASE_DIR,
        "reports",
        "figures",
    )

    model_dir = os.path.join(
        BASE_DIR,
        "models",
    )

    X_train, X_val, X_test, y_train, y_val, y_test, features = load_processed_data(
        processed_data_path
    )

    comparison_df, trained_models = train_and_evaluate(
        X_train,
        X_val,
        y_train,
        y_val,
    )

    print("\n==============================")
    print("MODEL COMPARISON")
    print("==============================")
    print(comparison_df)

    best_model_name = comparison_df.sort_values(
        by="F1 Score",
        ascending=False,
    ).iloc[0]["Model"]

    print(f"\nBest Model : {best_model_name}")

    best_model = trained_models[
        best_model_name
    ]

    save_artifacts(
        best_model,
        X_test,
        y_test,
        features,
        output_dir,
        model_dir,
    )

    comparison_df.to_csv(
        os.path.join(
            BASE_DIR,
            "reports",
            "model_comparison.csv",
        ),
        index=False,
    )

    print("\n===================================")
    print("Training Completed Successfully")
    print("===================================")
    print(f"Model  : {os.path.join(model_dir,'best_model.joblib')}")
    print(f"Reports: {output_dir}")
    print("===================================")