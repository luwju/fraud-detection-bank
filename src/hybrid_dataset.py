import pandas as pd
import numpy as np
import os

# ✅ Create processed folder if not exists
output_dir = os.path.join("..", "data", "processed")
os.makedirs(output_dir, exist_ok=True)

# ✅ Save path
final_file_path = os.path.join(output_dir, "hybrid_aml_dataset.csv")

print("Creating hybrid AML dataset...")

# ---- Fake sample AML dataset ----
np.random.seed(42)
n_samples = 500

data = {
    "transaction_id": np.arange(1, n_samples + 1),
    "amount": np.random.uniform(10, 5000, n_samples).round(2),
    "customer_age": np.random.randint(18, 70, n_samples),
    "transaction_type": np.random.choice(["transfer", "withdrawal", "deposit"], n_samples),
    "country": np.random.choice(["Ethiopia", "Kenya", "USA", "UK"], n_samples),
    "targets": np.random.choice([0, 1], n_samples, p=[0.9, 0.1])  # 90% legit, 10% fraud
}

df = pd.DataFrame(data)

# ✅ Save dataset
df.to_csv(final_file_path, index=False)
print(f"✅ Dataset saved at: {final_file_path}")
