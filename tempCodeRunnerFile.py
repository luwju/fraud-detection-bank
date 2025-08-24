import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, roc_curve, f1_score

# =========================
# 1. Load Data
# =========================
file_path = r"D:\abc\fraud_detection_bank_dataset.csv.csv"
if not os.path.isfile(file_path):
    raise FileNotFoundError(f"File not found at {file_path}")
df = pd.read_csv(file_path, on_bad_lines='skip')
print("✅ Data loaded successfully")
print(df.head())
print("\nShape of data:", df.shape)

# =========================
# 2. EDA
# =========================
print("\nMissing values:\n", df.isnull().sum())
print("\nClass distribution:\n", df['targets'].value_counts())

# Plot class distribution
plt.figure(figsize=(6,4))
sns.countplot(x='targets', data=df, palette=['green','red'])
plt.title('Fraud vs Non-Fraud Distribution')
plt.show()

# Correlation heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), cmap='coolwarm', center=0, annot=False)
plt.title('Correlation Matrix Heatmap')
plt.show()

# Top 10 correlated features with target
corr_target = df.corr()['targets'].drop('targets').abs().sort_values(ascending=False)
print("\nTop 10 features correlated with 'targets':")
print(corr_target.head(10))

# =========================
# 3. Preprocessing
# =========================
df_clean = df.drop(columns=['Unnamed: 0'])
X = df_clean.drop(columns=['targets'])
y = df_clean['targets']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training set: {X_train.shape}, Testing set: {X_test.shape}")

# =========================
# 4. Model Training
# =========================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"\n✅ {name} trained successfully")

# =========================
# 5. Model Evaluation
# =========================
plt.figure(figsize=(8,6))
results = {}
for name, model in models.items():
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]

    acc = (y_pred == y_test).mean()
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    results[name] = roc_auc

    print(f"\n{name} Performance:")
    print(f"Accuracy: {acc:.3f}, F1-score: {f1:.3f}, ROC-AUC: {roc_auc:.3f}")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title(f"{name} - Confusion Matrix")
    plt.show()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.2f})")

plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()

# =========================
# 6. Feature Importance
# =========================
# Logistic Regression
coef = pd.Series(models["Logistic Regression"].coef_[0], index=X.columns)
top_coef = coef.abs().sort_values(ascending=False).head(10)
print("\nTop 10 features by Logistic Regression coefficients:")
print(top_coef)

# Random Forest
rf_importance = pd.Series(models["Random Forest"].feature_importances_, index=X.columns)
top_rf = rf_importance.sort_values(ascending=False).head(10)
print("\nTop 10 features by Random Forest importance:")
print(top_rf)

# =========================
# 7. Recommendation
# =========================
best_model = max(results, key=results.get)
print(f"\n✅ Recommendation: Best model is {best_model} with ROC-AUC = {results[best_model]:.3f}")
