"""
Predict fraud for new transactions using the saved AML model bundle.

Run example:
    cd D:/abc/src
    python predict.py
"""

import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(__file__)
BUNDLE_PATH = os.path.join(BASE_DIR, "..", "models", "aml_fraud_model_bundle.joblib")

if not os.path.exists(BUNDLE_PATH):
    raise FileNotFoundError(f"Model bundle not found at {BUNDLE_PATH}. Train first.")

bundle = joblib.load(BUNDLE_PATH)
pipe = bundle["pipeline"]
threshold = float(bundle["threshold"])
feature_cols = bundle.get("feature_columns", None)

# ---- Example: two new transactions (replace with your own) ----
new_tx = pd.DataFrame([
    {
        "amount": 2500.00,
        "customer_age": 33,
        "transaction_type": "transfer",
        "country": "Kenya",
    },
    {
        "amount": 120.50,
        "customer_age": 52,
        "transaction_type": "deposit",
        "country": "Ethiopia",
    },
])

# Add engineered features to match training (amount_log)
if "amount" in new_tx.columns:
    new_tx["amount_log"] = (new_tx["amount"] + 1).apply(__import__("math").log)

# Ensure column order/superset
if feature_cols is not None:
    new_tx = new_tx.reindex(columns=feature_cols, fill_value=0)

# Predict probability and apply threshold
proba = pipe.predict_proba(new_tx)[:, 1]
pred = (proba >= threshold).astype(int)

out = new_tx.copy()
out["fraud_probability"] = proba
out["prediction"] = pred
out["prediction_label"] = out["prediction"].map({0: "Legit", 1: "Fraud"})

print("\n🔮 Predictions:")
print(out[["fraud_probability", "prediction", "prediction_label"]])
