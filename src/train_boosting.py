
from pathlib import Path
import time
import joblib
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier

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

# Create weak learner
base_model = DecisionTreeClassifier(
    max_depth=1,
    random_state=42
)

# Create AdaBoost model
model = AdaBoostClassifier(
    estimator=base_model,
    n_estimators=100,
    learning_rate=0.5,
    random_state=42
)

# Train
print("Training AdaBoost Classifier...")

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)

print("\n========== BOOSTING RESULTS ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Training Time: {training_time:.2f} seconds")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
output_path = Path("models/boosting_adaboost.pkl")

joblib.dump(model, output_path)

print(f"\nModel saved to: {output_path}")
