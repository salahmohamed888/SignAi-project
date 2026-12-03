
from pathlib import Path
import time
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    BaggingClassifier,
    AdaBoostClassifier,
    StackingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# =====================================
# 1. Project settings - V2
# =====================================

DATA_DIR = Path("data/processed/v2/splits")

MODEL_DIR = Path("models/v2")
RESULT_DIR = Path("results/v2")

TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

RANDOM_STATE = 42

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# 2. Load training and testing data
# =====================================

print("========== SIGN AI V2 MODEL TRAINING ==========")

if not TRAIN_PATH.exists():
    raise FileNotFoundError(f"Training file not found: {TRAIN_PATH}")

if not TEST_PATH.exists():
    raise FileNotFoundError(f"Testing file not found: {TEST_PATH}")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

X_train = train_df.drop(columns=["label"])
y_train = train_df["label"]

X_test = test_df.drop(columns=["label"])
y_test = test_df["label"]

if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing features do not match.")

if X_train.shape[1] != 63:
    raise ValueError("Expected exactly 63 features.")

if set(y_train.unique()) != set(y_test.unique()):
    raise ValueError("Training and testing classes do not match.")

class_labels = sorted(y_train.unique())

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Features: {X_train.shape[1]}")
print(f"Classes: {len(class_labels)}")


# =====================================
# 3. Define models
# =====================================

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            cache_size=1000
        ))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Bagging": BaggingClassifier(
        estimator=DecisionTreeClassifier(
            random_state=RANDOM_STATE
        ),
        n_estimators=30,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Boosting": AdaBoostClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE
    ),

    "Stacking": StackingClassifier(
        estimators=[
            (
                "lr",
                Pipeline([
                    ("scaler", StandardScaler()),
                    ("classifier", LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE
                    ))
                ])
            ),
            (
                "tree",
                DecisionTreeClassifier(
                    random_state=RANDOM_STATE
                )
            ),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ],
        final_estimator=LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),
        cv=3,
        n_jobs=-1
    )
}


# =====================================
# 4. Train and evaluate models
# =====================================

results = []

for model_name, model in models.items():

    print("\n" + "=" * 55)
    print(f"Training: {model_name}")
    print("=" * 55)

    # Training
    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    print(f"Training completed in {training_time:.2f} seconds")

    # Prediction
    prediction_start = time.perf_counter()

    y_pred = model.predict(X_test)

    prediction_time = time.perf_counter() - prediction_start

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    avg_prediction_ms = (
        prediction_time / len(X_test)
    ) * 1000

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1-score: {f1 * 100:.2f}%")
    print(f"Prediction time: {prediction_time:.4f} seconds")
    print(f"Average prediction: {avg_prediction_ms:.4f} ms/sample")

    # Save classification report
    report = classification_report(
        y_test,
        y_pred,
        labels=class_labels,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    safe_name = model_name.lower().replace(" ", "_")

    report_path = RESULT_DIR / f"{safe_name}_report.csv"

    report_df.to_csv(report_path)

    # Save confusion matrix
    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=class_labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=class_labels,
        columns=class_labels
    )

    matrix_path = RESULT_DIR / f"{safe_name}_confusion_matrix.csv"

    matrix_df.to_csv(matrix_path)

    # Save trained model
    model_path = MODEL_DIR / f"{safe_name}_v2.pkl"

    joblib.dump(model, model_path)

    print(f"Model saved: {model_path}")

    # Store summary
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Training_Time_Seconds": training_time,
        "Prediction_Time_Seconds": prediction_time,
        "Average_Prediction_ms": avg_prediction_ms
    })


# =====================================
# 5. Compare all models
# =====================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

summary_path = RESULT_DIR / "model_comparison_v2.csv"

results_df.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 65)
print("========== FINAL MODEL COMPARISON ==========")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1_Score": "{:.4f}".format,
            "Training_Time_Seconds": "{:.2f}".format,
            "Prediction_Time_Seconds": "{:.4f}".format,
            "Average_Prediction_ms": "{:.4f}".format
        }
    )
)

print("\nBest model based on Accuracy:")

best_model_name = results_df.iloc[0]["Model"]

print(best_model_name)

print(f"\nComparison saved to: {summary_path}")
print("\nAll V2 models trained successfully!")
