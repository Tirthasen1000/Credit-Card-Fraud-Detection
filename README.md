# 💳 Credit Card Fraud Detection System (Advanced ML Project)

## 🚀 Overview
This project is an industry-oriented **Credit Card Fraud Detection System** designed to identify fraudulent transactions using Machine Learning.

It simulates real-world banking scenarios by combining:
- Synthetic transaction data generation
- Advanced feature engineering
- Imbalanced data handling (SMOTE)
- Multiple ML model comparison
- Risk-based fraud scoring
- Interactive Streamlit dashboard

---

## 🎯 Problem Statement
Credit card fraud is a major challenge in the financial industry, causing billions in losses every year.

The goal of this project is to:
- Detect fraudulent transactions
- Minimize false positives
- Build a scalable and realistic fraud detection pipeline

---

## 🧠 Solution Approach

### 🔄 Workflow
Transaction Data → Preprocessing → Feature Engineering → Model Training → Risk Scoring → Prediction → Dashboard

---

## ⚙️ Tech Stack
- Python  
- Pandas, NumPy  
- Scikit-learn  
- Imbalanced-learn (SMOTE)  
- Matplotlib, Seaborn  
- Joblib  
- Streamlit  

---

## 🧪 Key Features
- Synthetic fraud data generator  
- Realistic behavioral features (amount, time, velocity, location)  
- Multi-model comparison (Logistic, Random Forest, Gradient Boosting)  
- ROC-AUC based model selection  
- Risk-based scoring system:
  - Low Risk
  - Medium Risk
  - High Risk  
- Confusion Matrix & ROC Curve evaluation  
- Feature importance analysis  
- Real-time fraud prediction dashboard  

---

## 📁 Project Structure

```
Credit-Card-Fraud-Detection/
│
├── data/
│   └── synthetic_fraud_data.csv
│
├── images/
│   ├── dataset_preview.png
│   ├── class_distribution.png
│   ├── synthetic_data_generation.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── feature_importance.png
│   ├── prediction_output.png
│   ├── dashboard_ui.png
│   ├── high_risk_prediction.png
│   ├── low_risk_prediction.png
│   └── project_structure.png
│
├── models/
│   ├── fraud_model.pkl
│   ├── scaler.pkl
│   └── feature_columns.pkl
│
├── notebooks/
│
├── outputs/
│   └── predictions.csv
│
├── src/
│   ├── generate_data.py
│   ├── preprocess.py
│   ├── train.py
│   └── utils.py
│
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run the Project

1. Install dependencies  
```
pip install -r requirements.txt
```

2. Generate dataset  
```
python src/generate_data.py
```

3. Train model  
```
python main.py
```

4. Run dashboard  
```
streamlit run app.py
```

---

## 📊 Results & Outputs

### Dataset Preview
![Dataset Preview](images/dataset_preview.png)

### Class Distribution
![Class Distribution](images/class_distribution.png)

### Model Comparison
![Model Comparison](images/model_comparison.png)

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

### ROC Curve
![ROC Curve](images/roc_curve.png)

### Feature Importance
![Feature Importance](images/feature_importance.png)

### Prediction Output
![Prediction Output](images/prediction_output.png)

---

## 🖥️ Dashboard Preview

### User Interface
![Dashboard UI](images/dashboard_ui.png)

### High Risk Transaction
![High Risk](images/high_risk_prediction.png)

### Low Risk Transaction
![Low Risk](images/low_risk_prediction.png)

---

## 🧠 Key Learnings
- Handling highly imbalanced datasets using SMOTE  
- Understanding precision-recall tradeoff  
- Feature engineering for fraud detection  
- Model evaluation using ROC-AUC  
- Building modular ML pipelines  
- Deploying models using Streamlit  

---

## 🏆 Highlights
- End-to-end ML pipeline  
- Industry-style modular structure  
- Real-time fraud simulation  
- Risk-based decision system  
- Deployment-ready project  

---

## 📌 Future Improvements
- Real-time streaming (Kafka)  
- API deployment (FastAPI)  
- Cloud deployment (AWS / Render)  
- Deep learning-based fraud detection  

---

## 🙏 Acknowledgement
Special thanks to **Umesh Yadav Sir** for guidance, mentorship, and continuous support throughout this project.

---

## ⭐ Final Note
This project demonstrates practical skills in:
- Data Science  
- Machine Learning  
- Banking Analytics  

If you found this useful, feel free to explore and build on top of it!