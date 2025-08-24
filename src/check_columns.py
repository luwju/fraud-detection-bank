# check_columns.py
import pandas as pd

df = pd.read_csv("../data/processed/hybrid_aml_dataset.csv")
print("📝 Columns in dataset:\n", df.columns.tolist())
print("\n🔍 First few rows:\n", df.head())
