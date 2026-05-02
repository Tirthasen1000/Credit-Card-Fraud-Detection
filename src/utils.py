# src/utils.py

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve


def risk_engine(prob):
    if prob > 0.7:
        return "HIGH RISK 🚨"
    elif prob > 0.3:
        return "MEDIUM RISK ⚠️"
    else:
        return "LOW RISK ✅"


def save_confusion_matrix(y_test, y_pred):
    os.makedirs("images", exist_ok=True)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title("Confusion Matrix")
    plt.savefig("images/confusion_matrix.png")
    plt.close()


def save_roc_curve(y_test, y_prob):
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    plt.figure()
    plt.plot(fpr, tpr)
    plt.title("ROC Curve")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.savefig("images/roc_curve.png")
    plt.close()


def save_predictions(y_test, y_pred, y_prob, risks):
    os.makedirs("outputs", exist_ok=True)

    df = pd.DataFrame({
        "Actual": y_test,
        "Predicted": y_pred,
        "Probability": y_prob,
        "Risk": risks
    })

    df.to_csv("outputs/predictions.csv", index=False)