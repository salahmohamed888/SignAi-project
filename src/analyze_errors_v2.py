
from pathlib import Path
import pandas as pd
import numpy as np

# =====================================
# 1. Load confusion matrices
# =====================================

RESULT_DIR = Path("results/v2")

models = [
    "stacking",
    "random_forest"
]

for model_name in models:

    path = RESULT_DIR / f"{model_name}_confusion_matrix.csv"

    if not path.exists():
        print(f"Missing file: {path}")
        continue

    cm = pd.read_csv(path, index_col=0)

    cm.index = cm.index.astype(str)
    cm.columns = cm.columns.astype(str)

    # =====================================
    # 2. Most confused classes
    # =====================================

    matrix = cm.to_numpy().copy()

    np.fill_diagonal(matrix, 0)

    confusion_pairs = []

    for i, actual in enumerate(cm.index):
        for j, predicted in enumerate(cm.columns):

            count = matrix[i, j]

            if count > 0:
                confusion_pairs.append({
                    "Actual": actual,
                    "Predicted": predicted,
                    "Wrong Predictions": int(count)
                })

    confusion_df = pd.DataFrame(confusion_pairs)

    confusion_df = confusion_df.sort_values(
        by="Wrong Predictions",
        ascending=False
    )

    print("\n" + "=" * 55)
    print(f"{model_name.upper()} - TOP CONFUSION PAIRS")
    print("=" * 55)

    print(confusion_df.head(15).to_string(index=False))

    # =====================================
    # 3. Analyze M and N
    # =====================================

    for label in ["M", "N"]:

        if label not in cm.index:
            continue

        row = cm.loc[label].drop(label)

        print(f"\nActual {label} - Most common wrong predictions:")

        print(
            row.sort_values(
                ascending=False
            ).head(5).to_string()
        )

    # =====================================
    # 4. Save confusion analysis
    # =====================================

    output_path = RESULT_DIR / f"{model_name}_error_analysis.csv"

    confusion_df.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved: {output_path}")
