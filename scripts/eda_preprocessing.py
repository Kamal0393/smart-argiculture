import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_data(path):
    return pd.read_csv(path)


def perform_eda(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "data_info.txt"), "w") as f:
        f.write(f"Dataset Shape: {df.shape}\n")
        f.write("\nMissing Values:\n")
        f.write(df.isnull().sum().to_string())
        f.write("\n\nData Types:\n")
        f.write(df.dtypes.to_string())
        f.write("\n\nTarget Distribution:\n")
        f.write(df["Pest_Disease_Occurrence"].value_counts().to_string())

    plt.figure(figsize=(10, 6))
    sns.countplot(x="Pest_Disease_Occurrence", data=df)
    plt.title("Distribution of Pest/Disease Occurrence")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "target_distribution.png"))
    plt.close()

    plt.figure(figsize=(12, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_heatmap.png"))
    plt.close()


def preprocess_data(df):
    df = df.drop_duplicates()

    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype == "object":
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna(df[col].median())

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if "Pest_Disease_Occurrence" in numeric_cols:
        numeric_cols.remove("Pest_Disease_Occurrence")

    for col in numeric_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        df[col] = np.clip(df[col], lower, upper)

    df["NPK_Total"] = (
        df["Nitrogen_Level"]
        + df["Phosphorus_Level"]
        + df["Potassium_Level"]
    )

    df["Temp_Humidity_Index"] = (
        df["Temperature"] * df["Humidity"] / 100
    )

    encoder = LabelEncoder()

    categorical = df.select_dtypes(include=["object"]).columns

    for col in categorical:
        df[col] = encoder.fit_transform(df[col])

    return df


def split_and_scale(df):
    X = df.drop("Pest_Disease_Occurrence", axis=1)
    y = df["Pest_Disease_Occurrence"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp,
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        X.columns,
        scaler,
    )


if __name__ == "__main__":

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    data_path = os.path.join(BASE_DIR, "data", "pest_disease_data.csv")
    output_dir = os.path.join(BASE_DIR, "reports", "figures")
    processed_path = os.path.join(BASE_DIR, "data", "processed_data.npz")
    scaler_path = os.path.join(BASE_DIR, "models", "scaler.joblib")

    df = load_data(data_path)

    perform_eda(df, output_dir)

    df = preprocess_data(df)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        features,
        scaler,
    ) = split_and_scale(df)

    np.savez(
        processed_path,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        features=features,
    )

    joblib.dump(scaler, scaler_path)

    print("====================================")
    print("EDA & Preprocessing Completed")
    print(f"Processed Data : {processed_path}")
    print(f"Scaler Saved   : {scaler_path}")
    print(f"Reports Saved  : {output_dir}")
    print("====================================")