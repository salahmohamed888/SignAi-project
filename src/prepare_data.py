
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split


# =====================================
# 1. Project settings - V2
# =====================================

DATASET_PATH = Path(
    "data/processed/v2/landmarks_dataset_clean.csv"
)

OUTPUT_DIR = Path(
    "data/processed/v2/splits"
)

TEST_SIZE = 0.20
RANDOM_STATE = 42

EXPECTED_FEATURES = 63
EXPECTED_CLASSES = 26


# =====================================
# 2. Load cleaned dataset
# =====================================

print("========== SIGN AI V2 DATA SPLIT ==========")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

if "label" not in df.columns:
    raise ValueError("Missing label column.")

X = df.drop(columns=["label"])
y = df["label"]


# =====================================
# 3. Validate input
# =====================================

if X.shape[1] != EXPECTED_FEATURES:
    raise ValueError(
        f"Expected {EXPECTED_FEATURES} features, "
        f"found {X.shape[1]}"
    )

if y.nunique() != EXPECTED_CLASSES:
    raise ValueError(
        f"Expected {EXPECTED_CLASSES} classes, "
        f"found {y.nunique()}"
    )

if y.isnull().any():
    raise ValueError("Labels contain missing values.")

print(f"Total samples: {len(df)}")
print(f"Total features: {X.shape[1]}")
print(f"Total classes: {y.nunique()}")


# =====================================
# 4. Split dataset
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)


# =====================================
# 5. Display split information
# =====================================

print("\n========== SPLIT RESULTS ==========")

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

print(
    f"Training percentage: "
    f"{len(X_train) / len(df) * 100:.2f}%"
)

print(
    f"Testing percentage: "
    f"{len(X_test) / len(df) * 100:.2f}%"
)


# =====================================
# 6. Class distribution
# =====================================

train_distribution = y_train.value_counts().sort_index()
test_distribution = y_test.value_counts().sort_index()

print("\n========== TRAINING CLASS DISTRIBUTION ==========")
print(train_distribution)

print("\n========== TESTING CLASS DISTRIBUTION ==========")
print(test_distribution)


# =====================================
# 7. Save split datasets
# =====================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

train_df = X_train.copy()
train_df["label"] = y_train

test_df = X_test.copy()
test_df["label"] = y_test

train_path = OUTPUT_DIR / "train.csv"
test_path = OUTPUT_DIR / "test.csv"

train_df.to_csv(
    train_path,
    index=False
)

test_df.to_csv(
    test_path,
    index=False
)


# =====================================
# 8. Final report
# =====================================

print("\n========== SAVED FILES ==========")

print(f"Training dataset: {train_path}")
print(f"Testing dataset: {test_path}")

print("\nV2 Train/Test split completed successfully!")
