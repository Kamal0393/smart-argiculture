import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_data(path):
    return pd.read_csv(path)

def perform_eda(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # Basic info
    with open(os.path.join(output_dir, 'data_info.txt'), 'w') as f:
        f.write("Dataset Shape: {}\n".format(df.shape))
        f.write("\nMissing Values:\n")
        f.write(df.isnull().sum().to_string())
        f.write("\n\nData Types:\n")
        f.write(df.dtypes.to_string())
        f.write("\n\nTarget Distribution:\n")
        f.write(df['Pest_Disease_Occurrence'].value_counts().to_string())

    # Visualizations
    plt.figure(figsize=(10, 6))
    sns.countplot(x='Pest_Disease_Occurrence', data=df)
    plt.title('Distribution of Pest/Disease Occurrence')
    plt.savefig(os.path.join(output_dir, 'target_distribution.png'))
    plt.close()

    plt.figure(figsize=(12, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
    plt.close()

def preprocess_data(df):
    # 1. Remove duplicates
    df = df.drop_duplicates()
    
    # 2. Handle missing values
    for col in df.columns:
        if df[col].isnull().any():
            if df[col].dtype == 'object':
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna(df[col].median())
                
    # 3. Handle outliers (using IQR)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols.remove('Pest_Disease_Occurrence')
    
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[col] = np.clip(df[col], lower_bound, upper_bound)
        
    # 4. Feature Engineering
    df['NPK_Total'] = df['Nitrogen_Level'] + df['Phosphorus_Level'] + df['Potassium_Level']
    df['Temp_Humidity_Index'] = df['Temperature'] * df['Humidity'] / 100
    
    # 5. Encode categorical variables
    le = LabelEncoder()
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])
        
    return df

def split_and_scale(df):
    X = df.drop('Pest_Disease_Occurrence', axis=1)
    y = df['Pest_Disease_Occurrence']
    
    # Split: Train (70%), Val (15%), Test (15%)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, X.columns, scaler

if __name__ == "__main__":
    data_path = 'smart_agriculture_pest_mgmt/data/pest_disease_data.csv'
    output_dir = 'smart_agriculture_pest_mgmt/reports/figures'
    
    df = load_data(data_path)
    perform_eda(df, output_dir)
    df_processed = preprocess_data(df)
    
    X_train, X_val, X_test, y_train, y_val, y_test, features, scaler = split_and_scale(df_processed)
    
    # Save processed data for next stage
    np.savez('smart_agriculture_pest_mgmt/data/processed_data.npz', 
             X_train=X_train, X_val=X_val, X_test=X_test, 
             y_train=y_train, y_val=y_val, y_test=y_test, 
             features=features)
    import joblib
    joblib.dump(scaler, 'smart_agriculture_pest_mgmt/models/scaler.joblib')
    print("EDA and Preprocessing completed.")
