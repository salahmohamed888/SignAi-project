
from pathlib import Path
from collections import defaultdict
import csv
import random

import mediapipe as mp
import numpy as np
from PIL import Image

# Dataset settings
DATASET_PATH = Path("data/raw/asl_alphabet_train")
MODEL_PATH = Path("models/hand_landmarker.task")

CLASSES = [
    "A", "B", "C", "D", "E", "F", "G",
    "H", "I", "K", "L", "M", "N", "O",
    "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y",
    "del", "nothing", "space"
]

SAMPLES_PER_CLASS = 100
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
Options = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = Options(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.2,
    min_hand_presence_confidence=0.2
)

# Collect results
results = defaultdict(lambda: {
    "total": 0,
    "detected": 0,
    "failed": 0
})

extensions = {".jpg", ".jpeg", ".png"}

with HandLandmarker.create_from_options(options) as landmarker:

    for letter in CLASSES:

        folder = DATASET_PATH / letter

        image_paths = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        ]

        sample_size = min(SAMPLES_PER_CLASS, len(image_paths))
        selected_images = random.sample(image_paths, sample_size)

        print(f"\nTesting class {letter}...")

        for image_path in selected_images:

            results[letter]["total"] += 1

            try:
                image = Image.open(image_path).convert("RGB")
                image_array = np.array(image)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=image_array
                )

                detection = landmarker.detect(mp_image)

                if detection.hand_landmarks:
                    results[letter]["detected"] += 1
                else:
                    results[letter]["failed"] += 1

            except Exception as error:
                results[letter]["failed"] += 1
                print(f"Error with {image_path.name}: {error}")

        detected = results[letter]["detected"]
        total = results[letter]["total"]

        rate = (detected / total * 100) if total else 0

        print(f"{letter}: {detected}/{total} detected ({rate:.1f}%)")


# Final report
total_images = 0
total_detected = 0

print("\n========== FINAL REPORT ==========")

for letter in CLASSES:

    data = results[letter]

    total_images += data["total"]
    total_detected += data["detected"]

    rate = (
        data["detected"] / data["total"] * 100
        if data["total"] else 0
    )

    print(
        f"{letter}: "
        f"{data['detected']}/{data['total']} "
        f"({rate:.1f}%)"
    )

overall_rate = (
    total_detected / total_images * 100
    if total_images else 0
)

print("\nOverall Detection Rate:")
print(f"{total_detected}/{total_images} ({overall_rate:.1f}%)")

# Save report
output_path = Path("results/mediapipe_detection_report.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

with output_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "Class", "Total Images", "Detected",
        "Failed", "Detection Rate (%)"
    ])

    for letter in CLASSES:
        data = results[letter]

        rate = (
            data["detected"] / data["total"] * 100
            if data["total"] else 0
        )

        writer.writerow([
            letter,
            data["total"],
            data["detected"],
            data["failed"],
            round(rate, 2)
        ])

print(f"\nReport saved to: {output_path}")
