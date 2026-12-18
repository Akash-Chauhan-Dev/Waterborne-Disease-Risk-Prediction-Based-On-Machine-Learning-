
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve,
    brier_score_loss
)

np.random.seed(42)

# ------------------------------------------------------------------
# 1. DATA LOADING / SELF-CONTAINED GENERATION
# ------------------------------------------------------------------

print("\n" + "="*70)
print("SECTION 1: DATASET GENERATION")
print("="*70)

n_days = 1800
dates = pd.date_range(start="2021-01-01", periods=n_days, freq="D")
doy = dates.dayofyear.values
monsoon = np.clip(np.sin(2 * np.pi * (doy - 150) / 365.0), 0, None)

rainfall = np.round(
    np.random.gamma(1.4, 4.0, n_days) +
    28.0 * (monsoon ** 2) * np.random.exponential(1.0, n_days), 2
)

temp = np.round(
    26.0 + 7.5 * np.sin(2 * np.pi * (doy - 100) / 365.0) +
    np.random.normal(0, 1.8, n_days), 2
)

humidity = np.clip(
    np.round(52.0 + 32.0 * monsoon +
             np.random.normal(0, 6.5, n_days), 2), 20, 99
)

turbidity = np.round(
    np.clip(2.2 + 0.14 * rainfall + 2.5 * monsoon +
            np.random.lognormal(0.2, 0.45, n_days), 0.5, 45.0), 2
)

chlorine = np.round(
    np.clip(1.35 - 0.018 * turbidity - 0.008 * temp +
            np.random.normal(0, 0.18, n_days), 0.05, 2.5), 3
)

ph = np.round(
    np.clip(7.25 - 0.012 * turbidity +
            np.random.normal(0, 0.38, n_days), 5.5, 9.2), 2
)

do_val = np.round(
    np.clip(7.8 - 0.08 * temp - 0.04 * turbidity +
            np.random.normal(0, 0.55, n_days), 2.5, 11.5), 2
)

tds = np.round(
    np.clip(310 + 3.2 * turbidity +
            np.random.normal(0, 48, n_days), 110, 950), 1
)

conductivity = np.round(tds * 1.52 + np.random.normal(0, 18, n_days), 1)

org_carbon = np.round(
    np.clip(4.5 + 0.16 * turbidity +
            np.random.normal(0, 1.1, n_days), 1.0, 22.0), 2
)

df = pd.DataFrame({
    "date": dates,
    "ph": ph,
    "turbidity_ntu": turbidity,
    "dissolved_oxygen": do_val,
    "tds_mg_l": tds,
    "conductivity": conductivity,
    "residual_chlorine": chlorine,
    "organic_carbon": org_carbon,
    "rainfall_mm": rainfall,
    "ambient_temp_c": temp,
    "humidity_pct": humidity
})

# Inject 4% missing sensor dropouts
for col in ["ph", "dissolved_oxygen", "residual_chlorine", "organic_carbon"]:
    df.loc[np.random.rand(n_days) < 0.04, col] = np.nan

print("\nDataset Generated Successfully!")
print("\nFirst 5 Records:")
print(df.head().to_string(index=False))

print("\nDataset Information:")
print("Total Records:", df.shape[0])
print("Total Columns:", df.shape[1])
print("Date Range:", df["date"].min(), "to", df["date"].max())

print("\nMissing Values:")
print(df.isnull().sum())


# ------------------------------------------------------------------
# 2. BACKWARD-LOOKING TEMPORAL FEATURE ENGINEERING
# ------------------------------------------------------------------

print("\n" + "="*70)
print("SECTION 2: TEMPORAL FEATURE ENGINEERING")
print("="*70)

df["rain_lag_3d"] = df["rainfall_mm"].rolling(3, min_periods=1).sum().round(2)
df["rain_lag_7d"] = df["rainfall_mm"].rolling(7, min_periods=1).sum().round(2)
df["rain_lag_14d"] = df["rainfall_mm"].rolling(14, min_periods=1).sum().round(2)

df["turbidity_7d_max"] = df["turbidity_ntu"].rolling(7, min_periods=1).max().round(2)
df["turbidity_7d_mean"] = df["turbidity_ntu"].rolling(7, min_periods=1).mean().round(2)

df["chlorine_deficit"] = np.maximum(
    0, 0.5 - df["residual_chlorine"].fillna(0.5)
).round(3)

df["ph_deviation"] = np.abs(
    df["ph"].fillna(7.2) - 7.0
).round(2)

risk_logit = (
    -4.15 + 0.11 * df["turbidity_7d_max"]
    + 2.45 * df["chlorine_deficit"]
    + 0.016 * df["rain_lag_7d"]
    + 0.007 * df["rain_lag_14d"]
    + 0.42 * df["ph_deviation"]
    + 0.045 * (df["ambient_temp_c"] - 25.0)
    + 0.06 * df["organic_carbon"].fillna(5.0)
    + np.random.normal(0, 0.65, n_days)
)

df["outbreak_risk"] = (
    (1.0 / (1.0 + np.exp(-risk_logit))) >= 0.50
).astype(int)

raw_features = [
    "ph", "turbidity_ntu", "dissolved_oxygen", "tds_mg_l",
    "conductivity", "residual_chlorine", "organic_carbon",
    "rainfall_mm", "ambient_temp_c", "humidity_pct"
]

eng_features = [
    "rain_lag_3d", "rain_lag_7d", "rain_lag_14d",
    "turbidity_7d_max", "turbidity_7d_mean",
    "chlorine_deficit", "ph_deviation"
]

feature_cols = raw_features + eng_features

print("\nTemporal Features Created Successfully!")
print("\nEngineered Features:")
for feature in eng_features:
    print("-", feature)

print("\nTotal Raw Features:", len(raw_features))
print("Total Engineered Features:", len(eng_features))
print("Total Features:", len(feature_cols))

print("\nTarget Variable Distribution:")
print(df["outbreak_risk"].value_counts())
print("\nTarget Distribution (%):")
print((df["outbreak_risk"].value_counts(normalize=True) * 100).round(2))


# ------------------------------------------------------------------
# 3. CHRONOLOGICAL 70/15/15 SPLIT
# ------------------------------------------------------------------

print("\n" + "="*70)
print("SECTION 3: CHRONOLOGICAL DATA SPLITTING")
print("="*70)

n = len(df)

train_df = df.iloc[:int(0.70*n)]
val_df = df.iloc[int(0.70*n):int(0.85*n)]
test_df = df.iloc[int(0.85*n):]

X_train, y_train = train_df[feature_cols], train_df["outbreak_risk"]
X_val, y_val = val_df[feature_cols], val_df["outbreak_risk"]
X_test, y_test = test_df[feature_cols], test_df["outbreak_risk"]

print("\nDataset Split Completed Successfully!")

print("\nTraining Set:")
print("Samples:", len(X_train))
print("Date Range:", train_df["date"].min(), "to", train_df["date"].max())

print("\nValidation Set:")
print("Samples:", len(X_val))
print("Date Range:", val_df["date"].min(), "to", val_df["date"].max())

print("\nTesting Set:")
print("Samples:", len(X_test))
print("Date Range:", test_df["date"].min(), "to", test_df["date"].max())

print("\nFeature Matrix Shapes:")
print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)


# ------------------------------------------------------------------
# 4. FIVE FOLD-SAFE ML PIPELINES
# ------------------------------------------------------------------

print("\n" + "="*70)
print("SECTION 4: MACHINE LEARNING MODEL INITIALIZATION")
print("="*70)

models = {
    "Logistic Regression (Baseline)": Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", RobustScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ))
    ]),

    "Support Vector Machine (RBF)": Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", RobustScaler()),
        ("clf", SVC(
            kernel="rbf", C=1.5, probability=True,
            class_weight="balanced", random_state=42
        ))
    ]),

    "MLP Neural Network": Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scl", RobustScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=500,
            early_stopping=True, random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=200, max_depth=8,
            class_weight="balanced", random_state=42
        ))
    ]),

    "Gradient Boosting + Lags (Proposed)": Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", GradientBoostingClassifier(
            n_estimators=180, learning_rate=0.05,
            max_depth=4, random_state=42
        ))
    ])
}

print("\nFive ML Models Initialized Successfully!")

for i, name in enumerate(models.keys(), 1):
    print(f"{i}. {name}")


# ------------------------------------------------------------------
# 5. 5-FOLD TIME-SERIES CROSS-VALIDATION
# ------------------------------------------------------------------

print("\n" + "="*70)
print("SECTION 5: 5-FOLD TIME-SERIES CROSS-VALIDATION")
print("="*70)

tscv = TimeSeriesSplit(n_splits=5)

print("\n=== 5-FOLD TIME-SERIES CV (TRAINING SET) ===")

for name, pipe in models.items():

    print(f"\nTraining Model: {name}", flush=True)

    pr_list, roc_list = [], []

    for fold, (tr_idx, va_idx) in enumerate(tscv.split(X_train), 1):

        print(f"Processing Fold {fold}/5...", flush=True)

        pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])

        probs = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]

        pr_list.append(
            average_precision_score(y_train.iloc[va_idx], probs)
        )

        roc_list.append(
            roc_auc_score(y_train.iloc[va_idx], probs)
        )

    print(
        f"{name:36s} | "
        f"PR-AUC={np.mean(pr_list):.4f}±{np.std(pr_list):.4f} | "
        f"ROC-AUC={np.mean(roc_list):.4f}",
        flush=True
    )


# ------------------------------------------------------------------
# 6. VALIDATION THRESHOLD TUNING & HELD-OUT TEST EVALUATION
# ------------------------------------------------------------------

print("\n" + "="*70)
print("SECTION 6: HELD-OUT TEST SET EVALUATION")
print("="*70)

for name, pipe in models.items():

    print(f"\nEvaluating Model: {name}", flush=True)

    pipe.fit(X_train, y_train)

    val_probs = pipe.predict_proba(X_val)[:, 1]

    best_t, best_fb = 0.5, -1.0

    for t in np.linspace(0.25, 0.70, 46):

        val_preds = (val_probs >= t).astype(int)

        pv = precision_score(y_val, val_preds, zero_division=0)
        rv = recall_score(y_val, val_preds, zero_division=0)

        if (pv + rv) > 0:

            fb = (
                (1 + 1.5**2) * (pv * rv)
                / ((1.5**2 * pv) + rv)
            )

            if fb > best_fb:
                best_fb, best_t = fb, t

    test_probs = pipe.predict_proba(X_test)[:, 1]
    preds = (test_probs >= best_t).astype(int)

    print("\nResults:")
    print("Optimal Threshold:", round(best_t, 2))
    print("Accuracy:", round(accuracy_score(y_test, preds), 4))
    print("Precision:", round(precision_score(y_test, preds, zero_division=0), 4))
    print("Recall:", round(recall_score(y_test, preds, zero_division=0), 4))
    print("F1 Score:", round(f1_score(y_test, preds, zero_division=0), 4))
    print("PR-AUC:", round(average_precision_score(y_test, test_probs), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, test_probs), 4))
    print("Brier Score:", round(brier_score_loss(y_test, test_probs), 4))

    if "Gradient Boosting" in name:

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, preds))

        print("\nClassification Report:")
        print(classification_report(y_test, preds, digits=4))