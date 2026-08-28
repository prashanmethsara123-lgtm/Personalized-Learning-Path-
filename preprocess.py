#!/usr/bin/env python3
"""
Intelligent Systems - IT41043
Milestone 2: Data Preprocessing Pipeline
Personalized Learning Path Recommender System

Authors: ITBIN-2313-0100, ITBIN-2313-0099
Horizon Campus
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

def clean_data(df):
    """
    Cleans raw student academic log records.
    - Fills missing numeric values with the median of their columns.
    - Imputes missing categorical attributes with mode.
    - Corrects data entry typos or ranges (e.g. scores > 100 capped).
    """
    print("[INFO] Starting data cleaning...")
    
    # Handle missing quiz/assignment marks (numeric)
    numeric_cols = ['quiz_avg', 'assignment_avg', 'attendance_rate', 'lms_clicks']
    for col in numeric_cols:
        if col in df.columns:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            # Cap any anomalous data entry errors
            if 'rate' in col or 'attendance' in col:
                df[col] = df[col].clip(0.0, 1.0)
            elif 'avg' in col:
                df[col] = df[col].clip(0.0, 100.0)
                
    # Handle categorical variables (e.g., student division, major)
    cat_cols = ['learning_style_preference', 'preferred_format']
    for col in cat_cols:
        if col in df.columns:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            
    print("[INFO] Data cleaning completed.")
    return df

def normalize_features(df):
    """
    Applies Min-Max Scaling to student numeric scores to bound them in [0, 1] range.
    Ensures that high-volume clicks do not dwarf academic scores in distances.
    """
    print("[INFO] Normalizing numeric features...")
    scaler = MinMaxScaler()
    numeric_cols = ['quiz_avg', 'assignment_avg', 'attendance_rate', 'lms_clicks']
    
    # Check present columns
    cols_to_scale = [col for col in numeric_cols if col in df.columns]
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
    
    print("[INFO] Feature normalization completed.")
    return df

def encode_categorical(df):
    """
    Applies One-Hot Encoding to categorical variables such as VARK learning style preferences.
    """
    print("[INFO] Encoding categorical variables...")
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    cat_cols = ['learning_style_preference', 'preferred_format']
    
    cols_to_encode = [col for col in cat_cols if col in df.columns]
    if cols_to_encode:
        encoded_arr = encoder.fit_transform(df[cols_to_encode])
        encoded_df = pd.DataFrame(encoded_arr, columns=encoder.get_feature_names_out(cols_to_encode))
        
        # Drop original columns and concatenate encoded columns
        df = df.drop(columns=cols_to_encode).reset_index(drop=True)
        df = pd.concat([df, encoded_df], axis=1)
        
    print("[INFO] Categorical encoding completed.")
    return df

def run_preprocessing(input_path, output_path):
    """
    Executes the entire end-to-end preprocessing pipeline.
    """
    if not os.path.exists(input_path):
        print(f"[ERROR] Input file {input_path} not found. Creating a mock student dataset.")
        create_mock_dataset(input_path)

    df = pd.read_csv(input_path)
    print(f"[INFO] Loaded raw dataset of shape: {df.shape}")
    
    df = clean_data(df)
    df = normalize_features(df)
    df = encode_categorical(df)
    
    # Save target directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[SUCCESS] Preprocessed data saved to: {output_path} (shape: {df.shape})")

def create_mock_dataset(path):
    """
    Generates a mock student log dataset to test the pipeline.
    """
    np.random.seed(42)
    n_samples = 500
    
    data = {
        'student_id': [f"ITBIN-2313-{i:04d}" for i in range(1, n_samples + 1)],
        'quiz_avg': np.random.normal(70, 15, n_samples),
        'assignment_avg': np.random.normal(75, 12, n_samples),
        'attendance_rate': np.random.uniform(0.6, 1.0, n_samples),
        'lms_clicks': np.random.poisson(120, n_samples),
        'learning_style_preference': np.random.choice(['Visual', 'Auditory', 'Reading', 'Kinesthetic'], n_samples, p=[0.3, 0.2, 0.2, 0.3]),
        'preferred_format': np.random.choice(['Video', 'PDF', 'Interactive', 'Quiz'], n_samples, p=[0.4, 0.3, 0.2, 0.1]),
        'risk_label': np.random.choice([0, 1, 2], n_samples, p=[0.7, 0.2, 0.1]) # 0=Low, 1=Medium, 2=High
    }
    
    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[INFO] Mock raw dataset created at {path}")

if __name__ == "__main__":
    raw_csv = "data/raw/student_academic_records.csv"
    processed_csv = "data/processed/preprocessed_student_records.csv"
    run_preprocessing(raw_csv, processed_csv)
