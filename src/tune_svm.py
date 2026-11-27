
from pathlib import Path
import time
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Load the existing split
DATA_DIR = Path("data/processed/splits")

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

X_train = train_df.drop(columns=["label"])
y_train = train_df["label"]

X_test = test_df.drop(columns=["label"])
y_test = test_df["label"]

# Build pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(kernel="rbf"))
])

# Hyperparameter combinations
param_grid = {
    "classifier__C": [1, 10, 100],
    "classifier__gamma": ["scale", 0.01, 0.1]
}

# Grid Search with cross-validation
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1,
    verbose=2
)

print("Starting SVM Grid Search...")

start_time = time.time()

grid_search.fit(X_train, y_train)

search_time = time.time() - start_time

# Best parameters
print("\n========== GRID SEARCH RESULTS ==========")

print("Best Parameters:")
print(grid_search.best_params_)

print(f"\nBest CV Accuracy: {grid_search.best_score_ * 100:.2f}%")
print(f"Search Time: {search_time:.2f} seconds")

# Evaluate best model on untouched test set
best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

test_accuracy = accuracy_score(y_test, y_pred)

print("\n========== FINAL TEST RESULTS ==========")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save tuned model
output_path = Path("models/svm_tuned.pkl")
joblib.dump(best_model, output_path)

print(f"\nTuned model saved to: {output_path}")

# Save all grid search results
results_path = Path("results/svm_grid_search.csv")

pd.DataFrame(grid_search.cv_results_).to_csv(
    results_path,
    index=False
)

print(f"Grid search details saved to: {results_path}")
