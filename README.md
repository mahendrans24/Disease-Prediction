# 🏥 Multiple Disease Prediction System

A machine learning web application that predicts the likelihood of **Parkinson's Disease**, **Chronic Kidney Disease**, and **Liver Disease** using patient test data. Built with Python, Scikit-learn, and Streamlit.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Datasets](#datasets)
- [Model Results](#model-results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Tech Stack](#tech-stack)
- [Screenshots](#screenshots)
- [Disclaimer](#disclaimer)

---

## 📖 Overview

The **Multiple Disease Prediction System** is an AI-powered tool designed to assist in early detection of three major diseases using clinical and voice measurement data. The system uses trained machine learning models to predict whether a patient is likely to have a disease based on their test results.

### Objective
- Assist in **early disease detection**
- Provide **decision support** for healthcare providers
- Reduce **diagnostic time and cost**
- Deliver **risk level classification** (Low / Moderate / High / Critical)

---

## ✨ Features

| Feature | Description |
|---|---|
| Multi-disease prediction | Parkinson's, Kidney and Liver disease |
| 4 ML algorithms | Random Forest, SVM, Logistic Regression, XGBoost |
| Risk classification | Low / Moderate / High / Critical |
| Gauge chart | Visual probability meter |
| Feature profile | Bar chart of key input features |
| Model reports | Accuracy comparison across all models |
| Patient history | Recent prediction records |
| Local inference | No data sent to any server |

---

## 📊 Datasets

| Disease | Dataset | Source | Rows | Features |
|---|---|---|---|---|
| Parkinson's | UCI Parkinson's Dataset | Kaggle / UCI | 195 | 22 voice features |
| Kidney | UCI Chronic Kidney Disease | Kaggle / UCI | 400 | 24 clinical features |
| Liver | Indian Liver Patient Records | Kaggle / UCI | 583 | 10 blood test features |

---

## 🏆 Model Results

### Parkinson's Disease

| Model | Accuracy |
|---|---|
| Logistic Regression | 89.74% |
| **Random Forest** | **94.87%** ✅ |
| SVM | 89.74% |
| XGBoost | 94.87% |

### Kidney Disease

| Model | Accuracy |
|---|---|
| Logistic Regression | 100% |
| **Random Forest** | **100%** ✅ |
| SVM | 98.75% |
| XGBoost | 98.75% |

### Liver Disease (after SMOTE balancing)

| Model | Accuracy |
|---|---|
| Logistic Regression | 74.85% |
| **Random Forest** | **83.23%** ✅ |
| SVM | 73.65% |
| XGBoost | 82.04% |

> ✅ **Random Forest** was selected as the best model for all three diseases.

---

## 📁 Project Structure

```
Diesease Prediction/
│
├── Disease_Prediction.ipynb    ← Jupyter notebook (training)
├── Disease_Prediction.py       ← Streamlit web app
│
├── data/
│   ├── parkinsons.csv
│   ├── kidney_disease.csv
│   └── indian_liver_patient.csv
│
├── models/
│   ├── parkinsons_model.pkl
│   ├── parkinsons_scaler.pkl
│   ├── kidney_model.pkl
│   ├── kidney_scaler.pkl
│   ├── liver_model.pkl
│   └── liver_scaler.pkl
│
└── README.md
```

---

## ⚙️ Installation

### Step 1 — Clone the repository
```bash
git clone https://github.com/yourusername/disease-prediction.git
cd disease-prediction
```

### Step 2 — Create a virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac / Linux
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Step 1 — Train the models
Open `Disease_Prediction.ipynb` in Jupyter and run all cells top to bottom. This will save trained models to the `models/` folder.

### Step 2 — Launch the app
```bash
streamlit run Disease_Prediction.py
```

### Step 3 — Open in browser
```
http://localhost:8501
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.x |
| Frontend | Streamlit |
| ML Models | Scikit-learn, XGBoost |
| Data handling | Pandas, NumPy |
| Visualizations | Matplotlib |
| Imbalance fix | imbalanced-learn (SMOTE) |
| Model saving | Pickle |

### Requirements
```
pandas
numpy
scikit-learn
streamlit
xgboost
matplotlib
imbalanced-learn
jupyter
```

---

## 🔬 Methodology

### 1. Data Preprocessing
- Dropped non-useful columns (`name`, `id`)
- Filled missing numerical values with **median**
- Filled missing categorical values with **mode**
- Encoded text columns using **LabelEncoder**
- Scaled features using **MinMaxScaler** / **StandardScaler**

### 2. Class Imbalance (Liver dataset)
The liver dataset had 71% positive cases and 29% negative cases.
Applied **SMOTE (Synthetic Minority Oversampling Technique)** to balance the classes before training — improved Random Forest accuracy from 73.5% to 83.23%.

### 3. Model Training
- Trained 4 algorithms per disease
- Used **5-fold cross-validation** for robust evaluation
- Selected best model based on highest **ROC-AUC** score

### 4. Evaluation Metrics
- Accuracy
- Precision, Recall, F1-Score
- ROC-AUC score
- Confusion Matrix

---

## ⚠️ Disclaimer

This tool is for **educational purposes only**. It does not constitute medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical decisions.

---

## 👤 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- LinkedIn: [Your LinkedIn](https://linkedin.com/in/yourprofile)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
