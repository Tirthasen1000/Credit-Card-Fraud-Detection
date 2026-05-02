import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from src.preprocess import load_data, preprocess_data, scale_data, handle_imbalance
from src.train import train_models
from src.utils import risk_engine, save_confusion_matrix, save_roc_curve, save_predictions

# =========================
# LOAD DATA
# =========================
df = load_data("data/synthetic_fraud_data.csv")

print("\n✅ Dataset Loaded Successfully!\n")

# =========================
# 🔥 DATA PREVIEW (FOR SCREENSHOT)
# =========================
print("📊 DATASET PREVIEW:\n")
print(df.head())

print("\n📊 CLASS DISTRIBUTION:\n")
print(df['Class'].value_counts())

# =========================
# PREPROCESS
# =========================
X, y = preprocess_data(df)

# 🔥 SAVE FEATURE COLUMNS (IMPORTANT FIX)
feature_columns = X.columns.tolist()

os.makedirs("models", exist_ok=True)
joblib.dump(feature_columns, "models/feature_columns.pkl")

# SCALE + SMOTE
X_scaled, scaler = scale_data(X)
X_res, y_res = handle_imbalance(X_scaled, y)

print("\n⚖️ AFTER SMOTE BALANCING:\n")
print(np.bincount(y_res))

# =========================
# SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42
)

# =========================
# TRAIN
# =========================
print("\n🚀 TRAINING MODELS...\n")
model, model_name = train_models(X_train, y_train, X_test, y_test)

# =========================
# PREDICT
# =========================
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob > 0.5).astype(int)

risks = [risk_engine(p) for p in y_prob]

# =========================
# EVALUATE
# =========================
print("\n📈 CLASSIFICATION REPORT:\n")
print(classification_report(y_test, y_pred))

# =========================
# SAVE OUTPUTS
# =========================
save_confusion_matrix(y_test, y_pred)
save_roc_curve(y_test, y_prob)
save_predictions(y_test, y_pred, y_prob, risks)

# =========================
# SAVE MODEL
# =========================
joblib.dump(model, "models/fraud_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\n✅ MODEL + FEATURES SAVED SUCCESSFULLY")

print("\n🎉 PIPELINE EXECUTION COMPLETE!")