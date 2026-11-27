
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Model results
results = {
    "Model": [
        "Logistic Regression",
        "SVM",
        "Decision Tree",
        "Bagging",
        "AdaBoost",
        "Stacking",
        "Random Forest"
    ],
    "Accuracy": [
        98.93,
        99.29,
        98.57,
        99.05,
        95.76,
        99.31,
        99.13
    ]
}

# Create DataFrame
df = pd.DataFrame(results)

# Sort by accuracy
df = df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(df.to_string(index=False))

# Save results
Path("results").mkdir(exist_ok=True)

df.to_csv(
    "results/model_comparison.csv",
    index=False
)

# Create chart
plt.figure(figsize=(11, 6))

plt.barh(
    df["Model"],
    df["Accuracy"]
)

plt.xlabel("Accuracy (%)")
plt.title("SignAI - Model Accuracy Comparison")
plt.xlim(90, 100)
plt.gca().invert_yaxis()

for index, value in enumerate(df["Accuracy"]):
    plt.text(
        value + 0.03,
        index,
        f"{value:.2f}%",
        va="center"
    )

plt.tight_layout()

plt.savefig(
    "results/model_comparison.png",
    dpi=300
)

plt.show()

print("\nComparison saved successfully!")
