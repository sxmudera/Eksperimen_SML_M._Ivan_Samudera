import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os

def load_data(path):
    return pd.read_csv(path)

def preprocess_data(df):
    # Standarisasi
    scaler = StandardScaler()
    features = ['age', 'creatinine_phosphokinase', 'ejection_fraction', 'platelets', 'serum_creatinine', 'serum_sodium', 'time']
    df[features] = scaler.fit_transform(df[features])
    return df

def save_data(df, output_path):
    train, test = train_test_split(df, test_size=0.2, random_state=42)
    os.makedirs(output_path, exist_ok=True)
    train.to_csv(f'{output_path}/train_data.csv', index=False)
    test.to_csv(f'{output_path}/test_data.csv', index=False)
    print(f"Data saved to {output_path}")

if __name__ == "__main__":
    raw_path = '../heart_failure_raw/heart_failure_clinical_records_dataset.csv'
    output_folder = 'preprocessing/heart_failure_preprocessing'
    
    df = load_data(raw_path)
    df_clean = preprocess_data(df)
    save_data(df_clean, output_folder)