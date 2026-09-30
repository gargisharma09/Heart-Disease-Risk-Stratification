# 🫀 Heart Disease Risk Stratification & Clinical Decision Support Suite (v2.0)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.59%2B-FF4B4B.svg)](https://streamlit.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7%2B-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-yellow.svg)](https://catboost.ai/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.3%2B-orange.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainable_AI-SHAP-purple.svg)](https://shap.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An enterprise-grade **Heart Disease Risk Stratification Platform** combining state-of-the-art **Gradient Boosting Classifiers (LightGBM, CatBoost, XGBoost)**, **Extra Trees**, **Neural Networks (MLP)**, and a **Stacked Super Ensemble Classifier** paired with **Explainable AI (SHAP)**. 

Designed to empower clinicians with transparent, interpretable, and quantitative cardiovascular disease risk assessment.

---

## 🌟 Key Features

- **🤖 7-Model State-of-the-Art Machine Learning Suite**:
  - **👑 Stacked Super Ensemble**: Meta-classifier combining outputs of all base models for maximum clinical sensitivity (**ROC-AUC: 0.961**).
  - **⚡ LightGBM Classifier**: Ultra-fast histogram gradient boosting (**ROC-AUC: 0.960**, Log Loss: 0.271).
  - **🌴 Extra Trees Classifier**: Extremely randomized tree bagging (**Accuracy: 90.2%**, Recall: 96.4%).
  - **🐱 CatBoost Classifier**: Categorical-aware symmetric tree boosting (**Recall: 96.4%**).
  - **🌲 Random Forest Classifier**: Tuned ensemble decision tree bagging.
  - **🧠 Multi-Layer Perceptron (MLP)**: Deep neural network non-linear feature extractor.
  - **🚀 XGBoost Classifier**: Extreme gradient boosting with regularized depth control.
- **🔬 Explainable AI (SHAP)**: Local patient-level SHAP Waterfall breakdown explaining exact feature contributions (positive/negative impact on patient risk).
- **🎨 Interactive Streamlit Workstation Dashboard**:
  - **Plotly Risk Probability Dial Gauge** (0–100%).
  - **Multi-Model Consensus Agreement View**: Side-by-side comparison across all 7 models.
  - **Preset Patient Selector**: One-click testing for *Healthy Adult*, *Hypertensive Patient*, or *High-Risk Elderly Patient*.
  - **Printable Clinical Summary & HTML Diagnostic Report Download**.

---

## 📊 Model Leaderboard Benchmarks

Evaluated on the UCI Heart Disease benchmark dataset:

| Model Name | ROC-AUC | Accuracy | Recall (Sensitivity) | Precision | F1-Score | Log Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 👑 **Stacked Super Ensemble** | **0.961** | **90.2%** | **96.4%** | **84.4%** | **0.900** | **0.323** |
| ⚡ **LightGBM Classifier** | **0.960** | **88.5%** | **89.3%** | **86.2%** | **0.877** | **0.271** |
| 🌴 **Extra Trees Classifier** | **0.956** | **90.2%** | **96.4%** | **84.4%** | **0.900** | **0.338** |
| 🐱 **CatBoost Classifier** | **0.952** | **90.2%** | **96.4%** | **84.4%** | **0.900** | **0.298** |
| 🌲 **Random Forest Classifier** | **0.952** | **88.5%** | **92.9%** | **83.9%** | **0.881** | **0.344** |
| 🧠 **Neural Network (MLP)** | **0.937** | **80.3%** | **96.4%** | **71.1%** | **0.818** | **0.837** |
| 🚀 **XGBoost Classifier** | **0.933** | **83.6%** | **92.9%** | **76.5%** | **0.839** | **0.359** |

---

## 📁 Repository Structure

```
Heart-Disease-Risk-Stratification-main/
│
├── app/
│   └── app.py                  # Streamlit Multi-Tab Clinical Dashboard
├── data/
│   ├── heart.csv               # Raw UCI Heart Disease Dataset
│   ├── X_train_scaled.csv      # Scaled Training Features
│   ├── X_test_scaled.csv       # Scaled Testing Features
│   ├── y_train.csv             # Training Labels
│   └── y_test.csv              # Testing Labels
├── models/                     # Saved Model Artifacts (.pkl & metrics)
│   ├── scaler.pkl              # StandardScaler checkpoint
│   ├── stacking.pkl            # Stacked Super Ensemble model
│   ├── lightgbm.pkl            # Trained LightGBM model
│   ├── catboost.pkl            # Trained CatBoost model
│   ├── xgboost.pkl             # Trained XGBoost model
│   ├── extra_trees.pkl         # Trained Extra Trees model
│   ├── random_forest.pkl       # Trained Random Forest model
│   ├── neural_network_mlp.pkl  # Trained MLP Neural Network model
│   └── model_metrics.json      # Benchmark Metrics JSON
├── notebooks/                  # Upgraded Jupyter Notebooks
│   ├── 01_EDA.ipynb            # Exploratory Data Analysis & Plots
│   ├── 02_Preprocessing.ipynb  # Data Imputation & Scaler Pipeline
│   ├── 03_Advanced_ModelBuilding.ipynb # Training & Benchmark Curves
│   └── 04_SHAP_Explainability.ipynb   # SHAP Feature Interpretability
├── train_models.py             # Script to train & benchmark all models
├── generate_notebooks.py       # Script to generate Jupyter Notebooks
├── download_data.py            # UCI Repository Data Fetcher
├── requirements.txt            # Project Dependencies
└── README.md                   # Project Documentation
```

---

## 🚀 Quickstart Guide

### 1. Clone & Set Up Environment

```bash
# Clone the repository
git clone https://github.com/your-username/Heart-Disease-Risk-Stratification.git
cd Heart-Disease-Risk-Stratification

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Fetch Data & Train All Advanced Models

```bash
# Download raw UCI dataset
python download_data.py

# Train LightGBM, CatBoost, XGBoost, Extra Trees, Random Forest, MLP & Stacking Ensemble
python train_models.py

# Generate Jupyter Notebooks (Optional)
python generate_notebooks.py
```

### 4. Launch Streamlit Clinical Web Workstation

```bash
streamlit run app/app.py
```
Open **`http://localhost:8501`** in your browser.

---

## 🔬 Explainable AI (SHAP)

Understanding why a prediction was made is critical in clinical settings:
- **Global Interpretability**: Identifies top risk indicators across population cohorts (`cp` chest pain type, `thalach` max heart rate, `ca` vessels colored, `oldpeak` ST depression).
- **Local Patient Waterfall Interpretability**: Renders exact positive (+) and negative (-) feature force values for individual patient decision support.

---

## 📜 License

This project is licensed under the **MIT License**.
