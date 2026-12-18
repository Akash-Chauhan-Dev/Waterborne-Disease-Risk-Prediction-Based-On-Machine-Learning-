# Waterborne-Disease-Risk-Prediction-Based-On-Machine-Learning-
Leakage-free ML pipeline for early waterborne disease risk prediction using physicochemical water-quality and lagged weather features. Benchmarks Logistic Regression, SVM, MLP, Random Forest, and Gradient Boosting with chronological splits and validation threshold tuning

## Overview
Conventional epidemiological surveillance reacts only after hospital admissions rise. This project builds a reproducible prototype pipeline that combines daily water-quality readings (pH, turbidity, dissolved oxygen, TDS, conductivity, residual chlorine, organic carbon) with backward-looking weather lag features (3-, 7-, and 14-day cumulative rainfall, 7-day rolling turbidity statistics, chlorine deficit, and pH deviation) to flag elevated risk windows early.

## Key Features
- **Leakage-Free Validation:** Strict chronological **70% Train / 15% Validation / 15% Test** split with 5-fold `TimeSeriesSplit` cross-validation on the training partition.
- **Fold-Safe Preprocessing:** `SimpleImputer` (median) and `RobustScaler` wrapped inside `scikit-learn` `Pipeline` objects to prevent future data leakage.
- **Imbalance-Aware Threshold Tuning:** Validation $F_{1.5}$ cutoff optimization prioritizing outbreak sensitivity (**Recall**) and **PR-AUC**.
- **Multi-Model Benchmarking:** Compares five supervised classifiers:
  - Logistic Regression (Baseline)
  - Support Vector Machine (RBF Kernel)
  - Multi-Layer Perceptron (MLP Neural Network)
  - Random Forest
  - Gradient Boosting + Temporal Lags

## Dataset
The repository includes a reproducible **1,800-day synthetic dataset** (`waterborne_disease_sensor_weather_dataset-v2.csv`, 2021-01-01 to 2025-12-05, `seed=42`) with:
- **10 raw inputs:** physicochemical water quality & daily weather measurements (with ~4% simulated sensor dropouts)
- **7 engineered features:** backward-looking rainfall lags (`3d`, `7d`, `14d`), 7-day rolling max/mean turbidity, chlorine deficit, and pH deviation
- **Target:** binary `outbreak_risk` (`0` = Low Risk, `1` = High Risk)

> *Note:* The synthetic dataset is used strictly for controlled, reproducible prototype benchmarking. The pipeline can be adapted to real public water-quality or epidemiological CSV datasets by mapping column names.

## Quick Start
```bash
git clone https://github.com/Akash-Chauhan-Dev/Waterbarne-Dieases-Risk-Prediction-Based-On-Machine-Learning.git
cd Waterbarne-Dieases-Risk-Prediction-Based-On-Machine-Learning
pip install numpy pandas matplotlib scikit-learn
python waterborne_disease_ml_pipeline-v2.py
