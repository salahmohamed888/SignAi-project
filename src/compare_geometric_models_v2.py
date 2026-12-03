
from pathlib import Path
import time

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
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
# 1. Project settings
# =====================================

DATASETS = {
    "baseline": Path("data/processed/v2/splits"),
    "geometric": Path("data/processed/v2/geometric_splits")
}

RESULT_DIR = Path("results/v2/geometric_comparison")
MODEL_DIR = Path("models/v2/geometric_comparison")

RANDOM_STATE = 42

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# 2. Model factory
# =====================================

def create_models():

    return {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                cache_size=1000
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1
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
# 3. Load and validate datasets
# =====================================

def load_datasets(dataset_dir):

    train_path = dataset_dir / "train.csv"
    test_path = dataset_dir / "test.csv"

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not test_path.exists():
        raise FileNotFoundError(test_path)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=["label"])
    y_train = train_df["label"]

    X_test = test_df.drop(columns=["label"])
    y_test = test_df["label"]

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train/Test feature columns do not match.")

    if len(X_train) != 50860 or len(X_test) != 12715:
        raise ValueError("Unexpected dataset sample counts.")

    if set(y_train.unique()) != set(y_test.unique()):
        raise ValueError("Train/Test classes do not match.")

    return X_train, X_test, y_train, y_test


# =====================================
# 4. Evaluate one model
# =====================================

def evaluate_model(
    model_name,
    model,
    dataset_name,
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\n" + "=" * 60)
    print(f"Dataset: {dataset_name.upper()}")
    print(f"Model: {model_name}")
    print("=" * 60)

    # Training
    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    print(f"Training time: {training_time:.2f} seconds")

    # Prediction
    start = time.perf_counter()

    y_pred = model.predict(X_test)

    prediction_time = time.perf_counter() - start

    # Overall metrics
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

    # Per-class report
    labels = sorted(y_train.unique())

    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    # Confusion matrix
    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=labels,
        columns=labels
    )

    # M and N errors
    m_to_n = int(matrix_df.loc["M", "N"])
    n_to_m = int(matrix_df.loc["N", "M"])

    m_f1 = report["M"]["f1-score"]
    n_f1 = report["N"]["f1-score"]

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Weighted F1: {f1 * 100:.2f}%")
    print(f"M F1-score: {m_f1 * 100:.2f}%")
    print(f"N F1-score: {n_f1 * 100:.2f}%")
    print(f"M -> N errors: {m_to_n}")
    print(f"N -> M errors: {n_to_m}")
    print(f"Prediction time: {prediction_time:.4f} seconds")
    print(f"Average prediction: {avg_prediction_ms:.4f} ms/sample")

    # Save outputs
    safe_name = model_name.lower().replace(" ", "_")

    output_dir = RESULT_DIR / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    report_df.to_csv(
        output_dir / f"{safe_name}_report.csv"
    )

    matrix_df.to_csv(
        output_dir / f"{safe_name}_confusion_matrix.csv"
    )

    model_dir = MODEL_DIR / dataset_name
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        model_dir / f"{safe_name}.pkl"
    )

    return {
        "Dataset": dataset_name,
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "M_F1": m_f1,
        "N_F1": n_f1,
        "M_to_N_Errors": m_to_n,
        "N_to_M_Errors": n_to_m,
        "Total_MN_Errors": m_to_n + n_to_m,
        "Training_Time_Seconds": training_time,
        "Prediction_Time_Seconds": prediction_time,
        "Average_Prediction_ms": avg_prediction_ms
    }


# =====================================
# 5. Run comparison
# =====================================

print("========== GEOMETRIC FEATURE COMPARISON ==========")

all_results = []

for dataset_name, dataset_dir in DATASETS.items():

    print("\n" + "#" * 65)
    print(f"PROCESSING DATASET: {dataset_name.upper()}")
    print("#" * 65)

    X_train, X_test, y_train, y_test = load_datasets(
        dataset_dir
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Features: {X_train.shape[1]}")

    models = create_models()

    for model_name, model in models.items():

        result = evaluate_model(
            model_name,
            model,
            dataset_name,
            X_train,
            X_test,
            y_train,
            y_test
        )

        all_results.append(result)


# =====================================
# 6. Final comparison
# =====================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by=["Model", "Dataset"]
)

comparison_path = (
    RESULT_DIR / "baseline_vs_geometric_v2.csv"
)

results_df.to_csv(
    comparison_path,
    index=False
)

print("\n" + "=" * 75)
print("========== BASELINE VS GEOMETRIC RESULTS ==========")
print("=" * 75)

columns_to_show = [
    "Dataset",
    "Model",
    "Accuracy",
    "M_F1",
    "N_F1",
    "Total_MN_Errors",
    "Training_Time_Seconds"
]

print(
    results_df[columns_to_show].to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "M_F1": "{:.4f}".format,
            "N_F1": "{:.4f}".format,
            "Training_Time_Seconds": "{:.2f}".format
        }
    )
)

print(f"\nComparison saved to: {comparison_path}")
print("\nGeometric comparison completed successfully!")
