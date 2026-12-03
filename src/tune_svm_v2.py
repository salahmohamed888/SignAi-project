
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


# =====================================
# 1. Project settings
# =====================================

DATA_DIR = Path("data/processed/v2/splits")

MODEL_DIR = Path("models/v2")
RESULTS_DIR = Path("results/v2")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# 2. Load training and testing data
# =====================================

train_path = DATA_DIR / "train.csv"
test_path = DATA_DIR / "test.csv"

if not train_path.exists() or not test_path.exists():
    raise FileNotFoundError(
        "V2 train/test files not found. "
        "Run the V2 data preparation script first."
    )

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train = train_df.drop(columns=["label"])
y_train = train_df["label"]

X_test = test_df.drop(columns=["label"])
y_test = test_df["label"]

print("========== DATASET INFORMATION ==========")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Number of classes: {y_train.nunique()}")


# =====================================
# 3. Build SVM pipeline
# =====================================

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        decision_function_shape="ovr"
    ))
])


# =====================================
# 4. Hyperparameter search
# =====================================

param_grid = {
    "classifier__C": [1, 10, 100],
    "classifier__gamma": ["scale", 0.01, 0.1]
}

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1,
    verbose=2
)

print("\nStarting SVM Grid Search for V2...")

start_time = time.time()

grid_search.fit(X_train, y_train)

search_time = time.time() - start_time


# =====================================
# 5. Best parameters
# =====================================

print("\n========== GRID SEARCH RESULTS ==========")

print("Best Parameters:")
print(grid_search.best_params_)

print(
    f"\nBest CV Accuracy: "
    f"{grid_search.best_score_ * 100:.2f}%"
)

print(f"Search Time: {search_time:.2f} seconds")


# =====================================
# 6. Evaluate on test set
# =====================================

best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

test_accuracy = accuracy_score(y_test, y_pred)

print("\n========== FINAL TEST RESULTS ==========")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)

labels = sorted(y_train.unique())

print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print(pd.DataFrame(
    cm,
    index=labels,
    columns=labels
))


# =====================================
# 7. Save model
# =====================================

output_path = MODEL_DIR / "svm_tuned_v2.pkl"

joblib.dump(best_model, output_path)

print(f"\nTuned model saved to: {output_path}")


# =====================================
# 8. Save Grid Search results
# =====================================

results_path = RESULTS_DIR / "svm_grid_search_v2.csv"

pd.DataFrame(
    grid_search.cv_results_
).to_csv(
    results_path,
    index=False
)

print(f"Grid search details saved to: {results_path}")

print("\nSVM V2 tuning completed!")
