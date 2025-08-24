"""
Train an AML fraud classifier with AML-aware behavior:
- Handles class imbalance (fraud is rare) using class_weight='balanced'
- Uses one-hot for categoricals and drops IDs
- Tunes the decision threshold to maximize F1 or recall-balanced F1β
- Saves model + threshold + metrics + plots

Run:
    cd D:/abc/src
    python train_model.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, average_precision_score, precision_recall_curve
)
from sklearn.model_selection import train_test_split

# ---------- Robust paths ----------
BASE_DIR = os.path.dirname(__file__)                       # .../abc/src
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "processed", "hybrid_aml_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "..", "models")
REPORTS_DIR = os.path.join(BASE_DIR, "..", "reports")
IMAGES_DIR = os.path.join(REPORTS_DIR, "images")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

TARGET_COL = "targets"
DROP_COLS = ["transaction_id"]  # IDs, non-predictive keys

# ---------- Load data ----------
print("📂 Loading dataset from:", os.path.normpath(DATA_PATH))
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

if TARGET_COL not in df.columns:
    raise ValueError(f"Target column '{TARGET_COL}' not found. Columns: {df.columns.tolist()}")

# Basic cleaning
for c in DROP_COLS:
    if c in df.columns:
        df.drop(columns=[c], inplace=True)

# Split features/target
y = df[TARGET_COL].astype(int)
X = df.drop(columns=[TARGET_COL])

# Identify column types
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()

print("🧭 Columns detected:")
print("  Numeric:", num_cols)
print("  Categorical:", cat_cols)

# ---------- AML-aware feature tweaks ----------
# Add a log-amount feature (robust to heavy tails in amounts)
if "amount" in X.columns:
    X["amount_log"] = np.log1p(X["amount"])
    num_cols = list(sorted(set(num_cols + ["amount_log"])))

# ---------- Preprocess ----------
preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(with_mean=False), num_cols),  # with_mean False works fine with sparse
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ],
    remainder="drop",
    sparse_threshold=0.3,
)

# Two solid baselines; RandomForest typically works well for tabular fraud
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",  # AML: compensate rare fraud class
    random_state=42,
    n_jobs=-1,
)

# Optional logistic for calibrated probabilities / comparison
lr = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    n_jobs= -1 if hasattr(LogisticRegression, "n_jobs") else None
)

# Choose which model to use in the pipeline
# You can switch to 'lr' if you want a linear baseline
clf = rf

pipe = Pipeline(steps=[
    ("prep", preprocess),
    ("clf", clf),
])

# ---------- Train/Validation split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("🚀 Training model...")
pipe.fit(X_train, y_train)

# ---------- Probabilities & threshold tuning ----------
# AML behavior: you usually care a lot about catching fraud (recall) while keeping precision decent.
# We'll tune threshold on validation set to maximize F1β (β>1 weights recall more).
beta = 2.0  # increase recall importance
proba = pipe.predict_proba(X_test)[:, 1]

def fbeta_from_pr(y_true, y_scores, beta=1.0):
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    # precision_recall_curve returns an extra point; align sizes
    thresholds = np.append(thresholds, 1.0)
    beta2 = beta**2
    fbeta = (1 + beta2) * (precision * recall) / (beta2 * precision + recall + 1e-12)
    best_idx = np.nanargmax(fbeta)
    return fbeta[best_idx], thresholds[best_idx], precision[best_idx], recall[best_idx]

best_fbeta, best_thr, best_p, best_r = fbeta_from_pr(y_test, proba, beta=beta)

# You can also compute best F1 (beta=1) if you want
best_f1, thr_f1, p_f1, r_f1 = fbeta_from_pr(y_test, proba, beta=1.0)

# Choose threshold policy: prioritize recall (beta=2)
threshold = float(best_thr)

# Final predictions at tuned threshold
y_pred = (proba >= threshold).astype(int)

# ---------- Metrics ----------
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, digits=4, zero_division=0)
roc_auc = roc_auc_score(y_test, proba)
ap = average_precision_score(y_test, proba)  # PR AUC

print("\n📊 Confusion Matrix:\n", cm)
print("\n📋 Classification Report:\n", report)
print(f"ROC AUC: {roc_auc:.4f}")
print(f"Avg Precision (PR AUC): {ap:.4f}")
print(f"\n🔧 Tuned threshold (F{beta:.0f} focus): {threshold:.4f} | "
      f"Precision={best_p:.4f} Recall={best_r:.4f}")
print(f"Also Best F1 threshold: {thr_f1:.4f} | P={p_f1:.4f} R={r_f1:.4f}")

# ---------- Save metrics ----------
metrics_txt = os.path.join(REPORTS_DIR, "metrics.txt")
with open(metrics_txt, "w", encoding="utf-8") as f:
    f.write("=== AML Fraud Model Metrics ===\n")
    f.write(f"Model: {clf.__class__.__name__}\n")
    f.write(f"ROC AUC: {roc_auc:.4f}\n")
    f.write(f"Average Precision (PR AUC): {ap:.4f}\n")
    f.write(f"Tuned threshold (F{beta:.0f}): {threshold:.6f}\n")
    f.write("\nConfusion Matrix:\n")
    f.write(np.array2string(cm))
    f.write("\n\nClassification Report:\n")
    f.write(report)

# ---------- Plots (saved to reports/images) ----------
# 1) ROC
fpr, tpr, _ = roc_curve(y_test, proba)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"ROC AUC={roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.savefig(os.path.join(IMAGES_DIR, "roc_curve.png"), dpi=300, bbox_inches="tight")
plt.close()

# 2) Precision-Recall
prec, rec, _ = precision_recall_curve(y_test, proba)
plt.figure(figsize=(6, 5))
plt.plot(rec, prec, label=f"AP={ap:.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend(loc="lower left")
plt.savefig(os.path.join(IMAGES_DIR, "precision_recall_curve.png"), dpi=300, bbox_inches="tight")
plt.close()

# 3) Confusion Matrix (as image)
plt.figure(figsize=(4.8, 4.8))
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix (Tuned Threshold)")
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ["Legit (0)", "Fraud (1)"], rotation=45)
plt.yticks(tick_marks, ["Legit (0)", "Fraud (1)"])
thresh = cm.max() / 2.0
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], "d"),
                 ha="center", va="center",
                 color="white" if cm[i, j] > thresh else "black")
plt.ylabel("True label")
plt.xlabel("Predicted label")
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, "confusion_matrix_tuned.png"), dpi=300, bbox_inches="tight")
plt.close()

# ---------- Save model + threshold ----------
# Pack the pipeline + threshold together so prediction knows what to do.
bundle = {
    "pipeline": pipe,
    "threshold": threshold,
    "beta_used": beta,
    "feature_columns": X.columns.tolist(),
    "cat_columns": cat_cols,
    "num_columns": num_cols,
}
model_path = os.path.join(MODELS_DIR, "aml_fraud_model_bundle.joblib")
joblib.dump(bundle, model_path)

# Also write a small JSON manifest for human reading
manifest = {
    "model_path": os.path.relpath(model_path, start=os.path.join(BASE_DIR, "..")),
    "threshold": threshold,
    "beta_used": beta,
    "metrics_file": os.path.relpath(metrics_txt, start=os.path.join(BASE_DIR, "..")),
    "images": [
        os.path.join("reports", "images", "roc_curve.png").replace("\\", "/"),
        os.path.join("reports", "images", "precision_recall_curve.png").replace("\\", "/"),
        os.path.join("reports", "images", "confusion_matrix_tuned.png").replace("\\", "/"),
    ],
}
with open(os.path.join(MODELS_DIR, "model_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

print("\n✅ Saved model bundle to:", os.path.normpath(model_path))
print("✅ Metrics written to:", os.path.normpath(metrics_txt))
print("✅ Plots saved to:", os.path.normpath(IMAGES_DIR))
print("\n✨ Done.")
