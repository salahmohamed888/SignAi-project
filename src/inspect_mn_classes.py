
from pathlib import Path
import random
import matplotlib.pyplot as plt
from PIL import Image

DATASET_PATH = Path("data/raw/asl_alphabet_train")
OUTPUT_PATH = Path("results/v2/mn_classes_comparison.png")

SAMPLES_PER_CLASS = 12
RANDOM_STATE = 42

random.seed(RANDOM_STATE)

classes = ["M", "N"]

fig, axes = plt.subplots(
    2, SAMPLES_PER_CLASS,
    figsize=(18, 5)
)

for row, label in enumerate(classes):

    folder = DATASET_PATH / label

    images = [
        path for path in folder.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    selected_images = random.sample(
        images,
        min(SAMPLES_PER_CLASS, len(images))
    )

    for col in range(SAMPLES_PER_CLASS):

        ax = axes[row, col]
        ax.axis("off")

        if col < len(selected_images):
            image = Image.open(
                selected_images[col]
            ).convert("RGB")

            ax.imshow(image)

        if col == 0:
            ax.set_ylabel(
                label,
                fontsize=18,
                rotation=0,
                labelpad=25
            )

plt.suptitle(
    "ASL Dataset: M vs N",
    fontsize=18
)

plt.tight_layout()

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    OUTPUT_PATH,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print(f"Comparison image saved to: {OUTPUT_PATH}")
