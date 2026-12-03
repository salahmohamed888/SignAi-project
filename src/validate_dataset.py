
from pathlib import Path

import pandas as pd
import numpy as np


# =====================================
# 1. Project settings - V2
# =====================================

DATASET_PATH = Path(
    "data/processed/v2/landmarks_dataset.csv"
)

CLEANED_PATH = Path(
    "data/processed/v2/landmarks_dataset_clean.csv"
)

EXPECTED_FEATURES = 63

EXPECTED_CLASSES = [
    "A", "B", "C", "D", "E", "F", "G",
    "H", "I", "K", "L", "M", "N", "O",
    "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y",
    "del", "space"
]

EXCLUDED_CLASSES = ["nothing"]


# =====================================
# 2. Check dataset availability
# =====================================

print("========== SIGN AI V2 VALIDATION ==========")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

if "label" not in df.columns:
    raise ValueError("Missing required 'label' column.")


# =====================================
# 3. Remove excluded classes
# =====================================

print("\n========== CLASS FILTERING ==========")

before_filtering = len(df)

excluded_count = df[
    df["label"].isin(EXCLUDED_CLASSES)
].shape[0]

df = df[
    ~df["label"].isin(EXCLUDED_CLASSES)
].copy()

print(f"Rows before filtering: {before_filtering}")
print(f"Excluded rows: {excluded_count}")
print(f"Rows after filtering: {len(df)}")


# =====================================
# 4. Basic information
# =====================================

feature_columns = [
    col for col in df.columns
    if col != "label"
]

print("\n========== BASIC INFORMATION ==========")

print(f"Dataset path: {DATASET_PATH}")
print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")
print(f"Feature columns: {len(feature_columns)}")


# =====================================
# 5. Validate labels
# =====================================

print("\n========== CLASS DISTRIBUTION ==========")

class_distribution = (
    df["label"].value_counts().sort_index()
)

print(class_distribution)

actual_classes = set(df["label"].dropna().unique())
expected_classes = set(EXPECTED_CLASSES)

missing_classes = expected_classes - actual_classes
unexpected_classes = actual_classes - expected_classes

print("\nMissing classes:", sorted(missing_classes))
print("Unexpected classes:", sorted(unexpected_classes))


# =====================================
# 6. Missing values
# =====================================

missing_values = df.isnull().sum().sum()

print("\nMissing Values:")
print(missing_values)


# =====================================
# 7. Numeric validation
# =====================================

numeric_features = df[feature_columns].apply(
    pd.to_numeric,
    errors="coerce"
)

non_numeric_values = numeric_features.isnull().sum().sum()

print("\nNon-numeric values:")
print(non_numeric_values)


# =====================================
# 8. Infinite values
# =====================================

infinite_values = np.isinf(
    numeric_features.to_numpy()
).sum()

print("\nInfinite Values:")
print(infinite_values)


# =====================================
# 9. Duplicate rows
# =====================================

duplicates = df.duplicated().sum()

print("\nDuplicate Rows:")
print(duplicates)


# =====================================
# 10. Class balance
# =====================================

print("\n========== CLASS BALANCE ==========")

for label in EXPECTED_CLASSES:
    count = int(class_distribution.get(label, 0))
    print(f"{label}: {count}")

if len(class_distribution) > 0:
    print(
        f"\nMinimum class samples: "
        f"{class_distribution.min()}"
    )

    print(
        f"Maximum class samples: "
        f"{class_distribution.max()}"
    )


# =====================================
# 11. Final validation
# =====================================

valid = (
    len(feature_columns) == EXPECTED_FEATURES
    and df["label"].notna().all()
    and actual_classes == expected_classes
    and missing_values == 0
    and non_numeric_values == 0
    and infinite_values == 0
    and duplicates == 0
)

print("\n========== FINAL STATUS ==========")

if valid:

    # Replace feature columns with validated numeric values
    df[feature_columns] = numeric_features

    CLEANED_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        CLEANED_PATH,
        index=False
    )

    print("Dataset structure is valid!")
    print(f"Cleaned dataset saved to: {CLEANED_PATH}")

else:
    print("Dataset needs investigation.")
    print("Cleaned dataset was NOT saved.")

print("\nFirst 5 rows:")
print(df.head())
