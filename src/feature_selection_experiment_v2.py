
import os
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, classification_report


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
N_REPEATS = 3

TRAIN_PATH = "data/processed/v2/geometric_splits/train.csv"
IMPORTANCE_DIR = "results/v2/feature_selection"
COMPARISON_DIR = "results/v2/feature_selection"

os.makedirs(IMPORTANCE_DIR, exist_ok=True)

LABEL_COLUMN = "label"

FEATURE_COUNTS = [10, 20, 30, 40, 50, 60]


# ============================================================
# MODEL
# ============================================================

def create_stacking_model():

    estimators = [
        (
            "logistic",
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000))
            ])
        ),
        (
            "decision_tree",
            DecisionTreeClassifier(random_state=RANDOM_STATE)
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=100,
                random_state=RANDOM_STATE
            )
        )
    ]

    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=2000),
        cv=3,
        n_jobs=-1
    )


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, predictions):

    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Weighted_F1": f1_score(
            y_true, predictions, average="weighted"
        ),
        "M_F1": f1_score(
            y_true, predictions, labels=["M"], average="macro"
        ),
        "N_F1": f1_score(
            y_true, predictions, labels=["N"], average="macro"
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("FEATURE SELECTION EXPERIMENT - V2")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load geometric training dataset
    # --------------------------------------------------------

    df = pd.read_csv(TRAIN_PATH)

    if LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Label column '{LABEL_COLUMN}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    X = df.drop(columns=[LABEL_COLUMN])
    y = df[LABEL_COLUMN]

    print(f"\nTotal training samples: {len(df)}")
    print(f"Total features: {X.shape[1]}")
    print(f"Classes: {y.nunique()}")

    # --------------------------------------------------------
    # 2. Split into fit, feature-selection and validation
    # --------------------------------------------------------

    X_fit, X_remaining, y_fit, y_remaining = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_selection, X_validation, y_selection, y_validation = (
        train_test_split(
            X_remaining,
            y_remaining,
            test_size=0.50,
            random_state=RANDOM_STATE,
            stratify=y_remaining
        )
    )

    print("\nData partition:")
    print(f"Model training: {len(X_fit)}")
    print(f"Feature selection: {len(X_selection)}")
    print(f"Independent validation: {len(X_validation)}")

    # --------------------------------------------------------
    # 3. Train model for feature importance
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("STEP 1: TRAINING IMPORTANCE MODEL")
    print("=" * 65)

    importance_model = create_stacking_model()

    start = time.time()
    importance_model.fit(X_fit, y_fit)
    importance_training_time = time.time() - start

    print(
        f"Importance model training time: "
        f"{importance_training_time:.2f} seconds"
    )

    # --------------------------------------------------------
    # 4. Calculate permutation importance
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("STEP 2: CALCULATING FEATURE IMPORTANCE")
    print("=" * 65)

    print("This may take some time...")

    importance_result = permutation_importance(
        importance_model,
        X_selection,
        y_selection,
        scoring="f1_weighted",
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": importance_result.importances_mean,
        "Std": importance_result.importances_std
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    importance_path = os.path.join(
        IMPORTANCE_DIR,
        "feature_ranking_v2.csv"
    )

    importance_df.to_csv(importance_path, index=False)

    print("\nTop 20 features:")
    print(importance_df.head(20).to_string(index=False))

    ranked_features = importance_df["Feature"].tolist()

    # --------------------------------------------------------
    # 5. Define feature groups
    # --------------------------------------------------------

    feature_groups = {}

    # Original 63 landmark coordinates
    original_features = [
        col for col in X.columns
        if (
            col.startswith("x")
            or col.startswith("y")
            or col.startswith("z")
        )
    ]

    if len(original_features) != 63:
        raise ValueError(
            f"Expected 63 original features, found "
            f"{len(original_features)}. Check feature names."
        )

    feature_groups["Original_63"] = original_features

    # Top K features based on training-only importance
    for count in FEATURE_COUNTS:
        feature_groups[f"Top_{count}"] = ranked_features[:count]

    # All 81 features
    feature_groups["Full_81"] = list(X.columns)

    # --------------------------------------------------------
    # 6. Train and evaluate each feature group
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("STEP 3: FEATURE SELECTION COMPARISON")
    print("=" * 65)

    # Combine fit + selection for model training.
    # Validation remains untouched until evaluation.
    X_final_train = pd.concat(
        [X_fit, X_selection],
        axis=0
    )

    y_final_train = pd.concat(
        [y_fit, y_selection],
        axis=0
    )

    results = []

    for group_name, selected_features in feature_groups.items():

        print("\n" + "-" * 60)
        print(f"Feature group: {group_name}")
        print(f"Number of features: {len(selected_features)}")
        print("-" * 60)

        X_train_subset = X_final_train[selected_features]
        X_val_subset = X_validation[selected_features]

        model = create_stacking_model()

        start = time.time()
        model.fit(X_train_subset, y_final_train)
        training_time = time.time() - start

        predictions = model.predict(X_val_subset)

        metrics = calculate_metrics(
            y_validation,
            predictions
        )

        result = {
            "Feature_Group": group_name,
            "Number_of_Features": len(selected_features),
            "Accuracy": metrics["Accuracy"],
            "Weighted_F1": metrics["Weighted_F1"],
            "M_F1": metrics["M_F1"],
            "N_F1": metrics["N_F1"],
            "Training_Time_Seconds": training_time
        }

        results.append(result)

        print(f"Accuracy: {metrics['Accuracy']:.4%}")
        print(f"Weighted F1: {metrics['Weighted_F1']:.4%}")
        print(f"M F1: {metrics['M_F1']:.4%}")
        print(f"N F1: {metrics['N_F1']:.4%}")
        print(f"Training time: {training_time:.2f} seconds")

        report_path = os.path.join(
            COMPARISON_DIR,
            f"{group_name}_classification_report.txt"
        )

        report = classification_report(
            y_validation,
            predictions,
            zero_division=0
        )

        with open(report_path, "w", encoding="utf-8") as file:
            file.write(report)

    # --------------------------------------------------------
    # 7. Save final comparison
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="Weighted_F1",
        ascending=False
    )

    results_path = os.path.join(
        COMPARISON_DIR,
        "feature_selection_comparison_v2.csv"
    )

    results_df.to_csv(results_path, index=False)

    print("\n" + "=" * 75)
    print("FINAL FEATURE SELECTION RESULTS")
    print("=" * 75)

    print(results_df.to_string(index=False))

    print("\nBest feature group:")

    best = results_df.iloc[0]

    print(f"Group: {best['Feature_Group']}")
    print(f"Features: {best['Number_of_Features']}")
    print(f"Accuracy: {best['Accuracy']:.4%}")
    print(f"Weighted F1: {best['Weighted_F1']:.4%}")

    print("\nSaved files:")
    print(importance_path)
    print(results_path)

    print("\nFeature selection experiment completed!")


if __name__ == "__main__":
    main()
