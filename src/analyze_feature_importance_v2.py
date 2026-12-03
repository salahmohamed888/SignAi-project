
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    f1_score,
    make_scorer
)
from sklearn.inspection import permutation_importance


# =====================================
# 1. Project settings
# =====================================

DATA_DIR = Path(
    "data/processed/v2/geometric_splits"
)

MODEL_PATH = Path(
    "models/v2/geometric_comparison/geometric/stacking.pkl"
)

OUTPUT_DIR = Path(
    "results/v2/feature_importance"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_STATE = 42
N_REPEATS = 5


# =====================================
# 2. Load model and test data
# =====================================

print("========== FEATURE IMPORTANCE ANALYSIS ==========")

if not MODEL_PATH.exists():
    raise FileNotFoundError(MODEL_PATH)

test_path = DATA_DIR / "test.csv"

if not test_path.exists():
    raise FileNotFoundError(test_path)

model = joblib.load(MODEL_PATH)

test_df = pd.read_csv(test_path)

X_test = test_df.drop(columns=["label"])
y_test = test_df["label"]

print(f"Test samples: {len(X_test)}")
print(f"Features: {X_test.shape[1]}")


# =====================================
# 3. Define scoring functions
# =====================================

def weighted_f1_score(estimator, X, y):

    predictions = estimator.predict(X)

    return f1_score(
        y,
        predictions,
        average="weighted",
        zero_division=0
    )


def m_f1_score(estimator, X, y):

    predictions = estimator.predict(X)

    return f1_score(
        y,
        predictions,
        labels=["M"],
        average="macro",
        zero_division=0
    )


def n_f1_score(estimator, X, y):

    predictions = estimator.predict(X)

    return f1_score(
        y,
        predictions,
        labels=["N"],
        average="macro",
        zero_division=0
    )


scoring = {
    "weighted_f1": weighted_f1_score,
    "m_f1": m_f1_score,
    "n_f1": n_f1_score
}


# =====================================
# 4. Calculate permutation importance
# =====================================

print("\nCalculating permutation importance...")
print("This may take some time.")

importance_results = permutation_importance(
    model,
    X_test,
    y_test,
    scoring=scoring,
    n_repeats=N_REPEATS,
    random_state=RANDOM_STATE,
    n_jobs=-1
)


# =====================================
# 5. Build importance report
# =====================================

results = pd.DataFrame({
    "Feature": X_test.columns,

    "Weighted_F1_Importance":
        importance_results["weighted_f1"].importances_mean,

    "Weighted_F1_Std":
        importance_results["weighted_f1"].importances_std,

    "M_F1_Importance":
        importance_results["m_f1"].importances_mean,

    "M_F1_Std":
        importance_results["m_f1"].importances_std,

    "N_F1_Importance":
        importance_results["n_f1"].importances_mean,

    "N_F1_Std":
        importance_results["n_f1"].importances_std
})


# =====================================
# 6. Sort and save results
# =====================================

results = results.sort_values(
    by="Weighted_F1_Importance",
    ascending=False
)

output_path = (
    OUTPUT_DIR / "geometric_feature_importance.csv"
)

results.to_csv(
    output_path,
    index=False
)

print("\n========== TOP 20 FEATURES ==========")

print(
    results.head(20).to_string(index=False)
)


# =====================================
# 7. Analyze geometric features
# =====================================

geometric_results = results[
    ~results["Feature"].str.match(r"^[xyz]\d+$")
].copy()

print("\n========== GEOMETRIC FEATURE IMPORTANCE ==========")

print(
    geometric_results.to_string(index=False)
)


# =====================================
# 8. Analyze M and N features
# =====================================

print("\n========== FEATURES IMPORTANT FOR M ==========")

print(
    results.sort_values(
        by="M_F1_Importance",
        ascending=False
    ).head(15).to_string(index=False)
)

print("\n========== FEATURES IMPORTANT FOR N ==========")

print(
    results.sort_values(
        by="N_F1_Importance",
        ascending=False
    ).head(15).to_string(index=False)
)


# =====================================
# 9. Final report
# =====================================

print("\n========== FINAL REPORT ==========")

print(f"Total features analyzed: {len(results)}")
print(f"Geometric features analyzed: {len(geometric_results)}")
print(f"Results saved to: {output_path}")

print("\nFeature importance analysis completed!")
