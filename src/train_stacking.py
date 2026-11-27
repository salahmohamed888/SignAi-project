
from pathlib import Path
import time
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import StackingClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load data
DATA_DIR = Path("data/processed/splits")

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

X_train = train_df.drop(columns=["label"])
y_train = train_df["label"]

X_test = test_df.drop(columns=["label"])
y_test = test_df["label"]

# Define base models
base_models = [
    (
        "logistic",
        Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                random_state=42
            ))
        ])
    ),
    (
        "decision_tree",
        DecisionTreeClassifier(
            random_state=42
        )
    ),
    (
        "svm",
        Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=10,
                gamma="scale"
            ))
        ])
    )
]

# Meta learner
meta_model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

# Create Stacking Classifier
model = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=5,
    n_jobs=-1
)

# Train
print("Training Stacking Classifier...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)

print("\n========== STACKING RESULTS ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Training Time: {training_time:.2f} seconds")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
output_path = Path("models/stacking.pkl")

joblib.dump(model, output_path)

print(f"\nModel saved to: {output_path}")
