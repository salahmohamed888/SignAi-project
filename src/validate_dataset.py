
from pathlib import Path
import pandas as pd
import numpy as np

DATASET_PATH = Path(
    "data/processed/landmarks_dataset.csv"
)

df = pd.read_csv(DATASET_PATH)

# Expected structure: 63 features + 1 label
feature_columns = [
    col for col in df.columns if col != "label"
]

print("========== DATASET VALIDATION ==========")

print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")
print(f"Feature columns: {len(feature_columns)}")

# Check labels
print("\nClass Distribution:")
print(df["label"].value_counts().sort_index())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Check non-numeric features
numeric_features = df[feature_columns].apply(
    pd.to_numeric, errors="coerce"
)

print("\nNon-numeric values:")
print(numeric_features.isnull().sum().sum())

# Check infinite values
print("\nInfinite Values:")
print(np.isinf(numeric_features.to_numpy()).sum())

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Final validation
valid = (
    len(feature_columns) == 63
    and df["label"].notna().all()
    and numeric_features.notna().all().all()
    and np.isfinite(numeric_features.to_numpy()).all()
)

print("\n========== FINAL STATUS ==========")

if valid:
    print("Dataset structure is valid!")
else:
    print("Dataset needs investigation.")

print("\nFirst 5 rows:")
print(df.head())
