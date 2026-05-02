# src/preprocess.py

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def load_data(path):
    df = pd.read_csv(path)
    return df


def preprocess_data(df):
    # Convert categorical
    if 'location' in df.columns:
        df = pd.get_dummies(df, columns=['location'], drop_first=True)

    # Drop timestamp
    if 'timestamp' in df.columns:
        df = df.drop(columns=['timestamp'])

    X = df.drop('Class', axis=1)
    y = df['Class']

    return X, y


def scale_data(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def handle_imbalance(X, y):
    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X, y)
    return X_res, y_res