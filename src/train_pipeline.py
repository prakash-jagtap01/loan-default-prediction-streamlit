"""
train_pipeline.py
End-to-End Loan Default Prediction Pipeline
Covers: EDA → Preprocessing → Feature Engineering → Model Training →
        Evaluation → Serialization
"""

import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics         import (accuracy_score, precision_score, recall_score,
                                     f1_score, roc_auc_score, confusion_matrix,
                                     ConfusionMatrixDisplay, roc_curve, classification_report)
from sklearn.inspection      import permutation_importance
from sklearn.preprocessing   import StandardScaler
import joblib

from utils.preprocessing import (
    load_data, basic_info, handle_missing,
    encode_categoricals, scale_numerics,
    get_feature_cols, save_artifacts,
    NUMERIC_COLS, CATEGORICAL_COLS, TARGET
)

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_PATH  = "data/Loan_Default.csv"
PLOT_DIR   = "plots"
MODEL_DIR  = "model"
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 – DATA UNDERSTANDING & EDA
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  PHASE 1 – DATA UNDERSTANDING & EDA")
print("="*65)

df_raw = load_data(DATA_PATH)
info   = basic_info(df_raw)

print(f"\nDataset shape : {info['shape']}")
print(f"Duplicate rows: {info['duplicates']}")
print(f"\nTarget distribution:\n  Default (1): {info['target_dist'].get(1,0):,}  "
      f"({info['target_pct'].get(1,0):.1f}%)\n"
      f"  No Default(0): {info['target_dist'].get(0,0):,}  "
      f"({info['target_pct'].get(0,0):.1f}%)")

# ── Missing Value Analysis ────────────────────────────────────────────────────
print("\n── Missing Value Analysis (top 15) ──")
miss = pd.Series(info["missing_pct"]).sort_values(ascending=False)
print(miss[miss > 0].head(15).to_string())

fig, ax = plt.subplots(figsize=(10, 5))
miss_plot = miss[miss > 0]
ax.barh(miss_plot.index, miss_plot.values, color="#4C72B0")
ax.set_xlabel("Missing %")
ax.set_title("Missing Value Percentage per Column")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/01_missing_values.png", dpi=150)
plt.close()

# ── Target Distribution ───────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
counts = [info["target_dist"].get(0, 0), info["target_dist"].get(1, 0)]
axes[0].bar(["No Default (0)", "Default (1)"], counts, color=["#55A868", "#C44E52"])
axes[0].set_title("Target Class Distribution (Count)")
axes[0].set_ylabel("Count")
axes[1].pie(counts, labels=["No Default", "Default"],
            autopct="%1.1f%%", colors=["#55A868", "#C44E52"], startangle=140)
axes[1].set_title("Target Class Distribution (%)")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/02_target_distribution.png", dpi=150)
plt.close()

# ── Univariate – Numeric ─────────────────────────────────────────────────────
num_cols_present = [c for c in NUMERIC_COLS if c in df_raw.columns]
fig, axes = plt.subplots(2, 5, figsize=(20, 8))
for i, col in enumerate(num_cols_present):
    ax = axes[i // 5][i % 5]
    data = df_raw[col].dropna()
    ax.hist(data, bins=40, color="#4C72B0", edgecolor="white", alpha=0.85)
    ax.set_title(col, fontsize=9)
    ax.set_xlabel("")
plt.suptitle("Univariate Distribution – Numeric Features", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/03_univariate_numeric.png", dpi=150)
plt.close()

# ── Bivariate – Numeric vs Target ────────────────────────────────────────────
key_num = ["loan_amount", "rate_of_interest", "income", "Credit_Score", "LTV"]
fig, axes = plt.subplots(1, 5, figsize=(22, 4))
for i, col in enumerate(key_num):
    ax = axes[i]
    for status, color, label in [(0, "#55A868", "No Default"), (1, "#C44E52", "Default")]:
        data = df_raw[df_raw[TARGET] == status][col].dropna()
        ax.hist(data, bins=40, alpha=0.55, color=color, label=label, density=True)
    ax.set_title(col, fontsize=9)
    ax.legend(fontsize=7)
plt.suptitle("Bivariate Analysis – Key Numerics vs Default Status", fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/04_bivariate_numeric.png", dpi=150)
plt.close()

# ── Bivariate – Categorical vs Target ────────────────────────────────────────
key_cat = ["loan_purpose", "loan_type", "Gender", "Region", "age"]
fig, axes = plt.subplots(1, 5, figsize=(22, 5))
for i, col in enumerate(key_cat):
    ax = axes[i]
    ct = df_raw.groupby(col)[TARGET].mean().sort_values(ascending=False)
    ct.plot(kind="bar", ax=ax, color="#4C72B0", edgecolor="white")
    ax.set_title(f"Default Rate by {col}", fontsize=9)
    ax.set_ylabel("Default Rate")
    ax.tick_params(axis="x", labelsize=7, rotation=45)
plt.suptitle("Bivariate – Default Rate by Categorical Features", fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/05_bivariate_categorical.png", dpi=150)
plt.close()

# ── Correlation Heatmap ───────────────────────────────────────────────────────
df_num = df_raw[num_cols_present + [TARGET]].copy()
corr   = df_num.corr()
fig, ax = plt.subplots(figsize=(12, 9))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            linewidths=0.5, ax=ax, annot_kws={"size": 8})
ax.set_title("Correlation Heatmap – Numeric Features + Target", fontsize=12)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/06_correlation_heatmap.png", dpi=150)
plt.close()

print("\n[✓] EDA plots saved to 'plots/'")

# ── Business Insights ─────────────────────────────────────────────────────────
print("\n── Key Business Insights ──")
print(f"  • Default rate overall: {df_raw[TARGET].mean()*100:.1f}%")
default_by_purpose = df_raw.groupby("loan_purpose")[TARGET].mean().sort_values(ascending=False)
print(f"  • Highest default loan purpose: {default_by_purpose.index[0]}  "
      f"({default_by_purpose.iloc[0]*100:.1f}%)")
corr_target = corr[TARGET].drop(TARGET).abs().sort_values(ascending=False)
print(f"  • Top 3 correlators with default: {corr_target.head(3).index.tolist()}")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 – PREPROCESSING & FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  PHASE 2 – PREPROCESSING & FEATURE ENGINEERING")
print("="*65)

df = df_raw.copy()

# Drop columns with >40% missing
high_miss = [c for c, p in info["missing_pct"].items() if p > 40]
if high_miss:
    df.drop(columns=high_miss, inplace=True, errors="ignore")
    print(f"Dropped high-missing cols: {high_miss}")

# Handle missing values
df = handle_missing(df)
print(f"Missing after imputation: {df.isnull().sum().sum()}")

# Encode categoricals
df, encoders = encode_categoricals(df, fit=True)
print(f"Categorical columns encoded: {len([c for c in CATEGORICAL_COLS if c in df.columns])}")

# Remove duplicates
n_before = len(df)
df.drop_duplicates(inplace=True)
print(f"Removed {n_before - len(df)} duplicate rows")

# ── Outlier treatment (IQR clipping for key numeric cols) ────────────────────
clip_cols = ["loan_amount", "income", "property_value", "Upfront_charges"]
for col in clip_cols:
    if col not in df.columns:
        continue
    Q1, Q3 = df[col].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    df[col] = df[col].clip(Q1 - 3*IQR, Q3 + 3*IQR)

# ── Feature Engineering ───────────────────────────────────────────────────────
# Loan-to-Income ratio
if "loan_amount" in df.columns and "income" in df.columns:
    df["loan_to_income"] = df["loan_amount"] / (df["income"].replace(0, np.nan))
    df["loan_to_income"].fillna(df["loan_to_income"].median(), inplace=True)
    NUMERIC_COLS.append("loan_to_income")

# High LTV flag
if "LTV" in df.columns:
    df["high_ltv_flag"] = (df["LTV"] > 80).astype(int)

# Interest burden proxy
if "rate_of_interest" in df.columns and "term" in df.columns:
    df["interest_burden"] = df["rate_of_interest"] * df["term"]
    NUMERIC_COLS.append("interest_burden")

print("Feature engineering complete → new cols: loan_to_income, high_ltv_flag, interest_burden")

# ── Final NaN cleanup (safety net after feature engineering) ─────────────────
for col in df.columns:
    if df[col].dtype in [np.float64, np.float32]:
        df[col] = df[col].fillna(df[col].median())
    elif df[col].dtype in [np.int64, np.int32]:
        df[col] = df[col].fillna(0)
print(f"NaN after cleanup: {df.isnull().sum().sum()}")

# ── Train-Test Split ──────────────────────────────────────────────────────────
feature_cols = get_feature_cols(df)
X = df[feature_cols]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain size: {len(X_train):,}  |  Test size: {len(X_test):,}")
print(f"Train default %: {y_train.mean()*100:.1f}%  |  "
      f"Test default %: {y_test.mean()*100:.1f}%")

# ── Scale numeric features ────────────────────────────────────────────────────
num_cols_in_X = [c for c in NUMERIC_COLS if c in X_train.columns]
scaler = StandardScaler()
X_train[num_cols_in_X] = scaler.fit_transform(X_train[num_cols_in_X])
X_test[num_cols_in_X]  = scaler.transform(X_test[num_cols_in_X])
print("Numeric features scaled with StandardScaler")

# ── VIF check (top collinear pairs) ──────────────────────────────────────────
corr_matrix = X_train[num_cols_in_X].corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
high_corr = [(col, row, upper.loc[row, col])
             for col in upper.columns for row in upper.index
             if upper.loc[row, col] > 0.85]
if high_corr:
    print(f"\nHigh-correlation pairs (>0.85):")
    for c1, c2, v in high_corr[:5]:
        print(f"  {c1} ↔ {c2}  :  {v:.3f}")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3 – MODEL BUILDING
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  PHASE 3 – MODEL BUILDING")
print("="*65)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=500, class_weight="balanced", random_state=42, n_jobs=-1),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=10,
        class_weight="balanced", random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=42),
}

results = {}

for name, model in models.items():
    print(f"\nTraining: {name} …", end=" ", flush=True)
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    results[name] = {
        "model":     model,
        "y_pred":    y_pred,
        "y_proba":   y_proba,
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_test, y_proba),
    }
    print(f"ROC-AUC={results[name]['roc_auc']:.4f}  F1={results[name]['f1']:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 – EVALUATION & EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  PHASE 4 – MODEL EVALUATION & EXPLAINABILITY")
print("="*65)

# ── Metrics Table ─────────────────────────────────────────────────────────────
metrics_df = pd.DataFrame({
    name: {
        "Accuracy":  r["accuracy"],
        "Precision": r["precision"],
        "Recall":    r["recall"],
        "F1-Score":  r["f1"],
        "ROC-AUC":   r["roc_auc"],
    }
    for name, r in results.items()
}).T.round(4)

print("\nModel Comparison:\n")
print(metrics_df.to_string())

# Best model = highest ROC-AUC
best_name  = metrics_df["ROC-AUC"].idxmax()
best_result = results[best_name]
print(f"\n[✓] Best model → {best_name}  (ROC-AUC: {best_result['roc_auc']:.4f})")

# ── Confusion Matrices ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, r["y_pred"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["No Default", "Default"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontsize=10)
plt.suptitle("Confusion Matrices", fontsize=13)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/07_confusion_matrices.png", dpi=150)
plt.close()

# ── ROC Curves ────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#4C72B0", "#DD8452", "#55A868"]
for (name, r), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
    ax.plot(fpr, tpr, label=f"{name} (AUC={r['roc_auc']:.3f})", color=color, lw=2)
ax.plot([0,1],[0,1], "k--", lw=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves – All Models")
ax.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/08_roc_curves.png", dpi=150)
plt.close()

# ── Threshold Tuning (best model) ────────────────────────────────────────────
best_model  = best_result["model"]
best_proba  = best_result["y_proba"]
thresholds  = np.arange(0.1, 0.9, 0.05)
threshold_results = []
for t in thresholds:
    y_pred_t = (best_proba >= t).astype(int)
    threshold_results.append({
        "threshold": t,
        "f1":        f1_score(y_test, y_pred_t, zero_division=0),
        "recall":    recall_score(y_test, y_pred_t, zero_division=0),
        "precision": precision_score(y_test, y_pred_t, zero_division=0),
    })

thresh_df     = pd.DataFrame(threshold_results)
best_thresh   = thresh_df.loc[thresh_df["f1"].idxmax(), "threshold"]
print(f"\nOptimal threshold (max F1): {best_thresh:.2f}")

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(thresh_df["threshold"], thresh_df["f1"],       label="F1",       lw=2)
ax.plot(thresh_df["threshold"], thresh_df["precision"],label="Precision", lw=2)
ax.plot(thresh_df["threshold"], thresh_df["recall"],   label="Recall",    lw=2)
ax.axvline(best_thresh, color="red", linestyle="--", label=f"Best F1 @ {best_thresh:.2f}")
ax.set_xlabel("Decision Threshold")
ax.set_title(f"Threshold Tuning – {best_name}")
ax.legend()
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/09_threshold_tuning.png", dpi=150)
plt.close()

# ── Classification Report ─────────────────────────────────────────────────────
y_pred_tuned = (best_proba >= best_thresh).astype(int)
print(f"\nClassification Report ({best_name}, threshold={best_thresh:.2f}):")
print(classification_report(y_test, y_pred_tuned, target_names=["No Default", "Default"]))

# ── Feature Importance ────────────────────────────────────────────────────────
if hasattr(best_model, "feature_importances_"):
    fi = pd.Series(best_model.feature_importances_, index=X_train.columns)
else:
    fi = pd.Series(np.abs(best_model.coef_[0]), index=X_train.columns)

fi = fi.sort_values(ascending=False).head(20)

fig, ax = plt.subplots(figsize=(9, 6))
fi.plot(kind="barh", ax=ax, color="#4C72B0")
ax.invert_yaxis()
ax.set_xlabel("Importance")
ax.set_title(f"Top-20 Feature Importance – {best_name}")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/10_feature_importance.png", dpi=150)
plt.close()

print("\n[✓] All evaluation plots saved to 'plots/'")

# ── Metrics comparison bar chart ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
metrics_df[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].plot(
    kind="bar", ax=ax, colormap="tab10", edgecolor="white", rot=0)
ax.set_title("Model Metrics Comparison")
ax.set_ylim(0, 1.1)
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/11_model_comparison.png", dpi=150)
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 5 – MODEL SERIALIZATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  PHASE 5 – MODEL SERIALIZATION")
print("="*65)

save_artifacts(best_model, scaler, encoders, model_dir=MODEL_DIR)
joblib.dump(best_thresh, os.path.join(MODEL_DIR, "threshold.pkl"))
joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_cols.pkl"))
print(f"[✓] Threshold ({best_thresh:.2f}) and feature list saved.")

# Save metrics to CSV for the app
metrics_df.reset_index().rename(columns={"index": "Model"}).to_csv(
    os.path.join(MODEL_DIR, "metrics.csv"), index=False)
print("[✓] metrics.csv saved.")

print("\n" + "="*65)
print("  PIPELINE COMPLETE ✓")
print("="*65)
print(f"\n  Best Model  : {best_name}")
print(f"  ROC-AUC     : {best_result['roc_auc']:.4f}")
print(f"  F1-Score    : {best_result['f1']:.4f}")
print(f"  Recall      : {best_result['recall']:.4f}")
print(f"  Threshold   : {best_thresh:.2f}")
print(f"  Artifacts   : {MODEL_DIR}/")
print(f"  Plots       : {PLOT_DIR}/")
