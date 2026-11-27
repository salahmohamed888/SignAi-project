
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split

# Load dataset
DATASET_PATH = Path(
    "data/processed/landmarks_dataset.csv"
)

df = pd.read_csv(DATASET_PATH)

# Separate features and labels
X = df.drop(columns=["label"])
y = df["label"]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display results
print("========== DATA SPLIT ==========")

print(f"Total samples: {len(df)}")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

# Save split datasets
output_dir = Path("data/processed/splits")
output_dir.mkdir(parents=True, exist_ok=True)

X_train.assign(label=y_train).to_csv(
    output_dir / "train.csv",
    index=False
)

X_test.assign(label=y_test).to_csv(
    output_dir / "test.csv",
    index=False
)

print("\nTrain and test datasets saved successfully!")
