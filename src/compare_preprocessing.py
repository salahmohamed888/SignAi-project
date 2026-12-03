
from pathlib import Path
from collections import defaultdict
import random
import csv

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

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
random.seed(42)

BaseOptions = mp.tasks.BaseOptions
Options = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = Options(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.2,
    min_hand_presence_confidence=0.2
)

def detect_hand(landmarker, image_array):
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=np.ascontiguousarray(image_array)
    )
    result = landmarker.detect(mp_image)
    return bool(result.hand_landmarks)


def enhance_image(rgb_image):
    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l_channel)

    enhanced_lab = cv2.merge(
        (enhanced_l, a_channel, b_channel)
    )

    return cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB
    )


results = defaultdict(
    lambda: {
        "original": 0,
        "enhanced": 0,
        "total": 0
    }
)

extensions = {".jpg", ".jpeg", ".png"}

with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:

    for letter in CLASSES:

        folder = DATASET_PATH / letter

        paths = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        ]

        selected = random.sample(
            paths,
            min(SAMPLES_PER_CLASS, len(paths))
        )

        for path in selected:

            try:
                rgb = np.array(
                    Image.open(path).convert("RGB")
                )

                enhanced = enhance_image(rgb)

                original_detected = detect_hand(
                    landmarker, rgb
                )

                enhanced_detected = detect_hand(
                    landmarker, enhanced
                )

                results[letter]["total"] += 1

                if original_detected:
                    results[letter]["original"] += 1

                if enhanced_detected:
                    results[letter]["enhanced"] += 1

            except Exception as error:
                print(f"Error: {path.name} - {error}")

print("\n========== PREPROCESSING COMPARISON ==========")

total = 0
original_total = 0
enhanced_total = 0

for letter in CLASSES:

    data = results[letter]
    count = data["total"]

    original_rate = data["original"] / count * 100
    enhanced_rate = data["enhanced"] / count * 100

    total += count
    original_total += data["original"]
    enhanced_total += data["enhanced"]

    print(
        f"{letter}: "
        f"Original={original_rate:.1f}% | "
        f"Enhanced={enhanced_rate:.1f}%"
    )

print("\n========== OVERALL ==========")

print(
    f"Original: {original_total}/{total} "
    f"({original_total / total * 100:.1f}%)"
)

print(
    f"Enhanced: {enhanced_total}/{total} "
    f"({enhanced_total / total * 100:.1f}%)"
)

output = Path("results/preprocessing_comparison.csv")
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Class", "Total", "Original Detected",
        "Enhanced Detected"
    ])

    for letter in CLASSES:
        data = results[letter]
        writer.writerow([
            letter,
            data["total"],
            data["original"],
            data["enhanced"]
        ])

print(f"\nReport saved to: {output}")
