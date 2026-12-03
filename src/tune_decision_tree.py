
from pathlib import Path
import time
import joblib
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV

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

# Base model
model = DecisionTreeClassifier(
    random_state=42
)

# Parameters to test
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2, 5]
}

# Grid Search
grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1,
    verbose=2
)

print("Starting Decision Tree Grid Search...")

start_time = time.time()

grid_search.fit(X_train, y_train)

search_time = time.time() - start_time

# Results
print("\n========== GRID SEARCH RESULTS ==========")

print("Best Parameters:")
print(grid_search.best_params_)

print(
    f"\nBest CV Accuracy: "
    f"{grid_search.best_score_ * 100:.2f}%"
)

print(f"Search Time: {search_time:.2f} seconds")

# Evaluate on test set
best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n========== FINAL TEST RESULTS ==========")

print(f"Test Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
OUTPUT_PATH = Path(
    "data/processed/v2/landmarks_dataset.csv"
)

joblib.dump(best_model, OUTPUT_PATH)

# Save grid results
results_path = Path("results/decision_tree_grid_search.csv")

pd.DataFrame(grid_search.cv_results_).to_csv(
    results_path,
    index=False
)

print(f"\nModel saved to: {OUTPUT_PATH}")
print(f"Grid results saved to: {results_path}")
