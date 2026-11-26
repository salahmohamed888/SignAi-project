
from pathlib import Path
import csv

import mediapipe as mp
import numpy as np
from PIL import Image

# =====================================
# 1. Project settings
# =====================================

DATASET_PATH = Path("data/raw/asl_alphabet_train")
MODEL_PATH = Path("models/hand_landmarker.task")

OUTPUT_PATH = Path("data/processed/landmarks_dataset.csv")
FAILED_PATH = Path("results/failed_images.csv")

CLASSES = ["A", "B", "C", "D", "E",
           "F", "G", "H", "I", "K"]

EXTENSIONS = {".jpg", ".jpeg", ".png"}

# =====================================
# 2. MediaPipe configuration
# =====================================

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

# =====================================
# 3. Feature extraction function
# =====================================

def extract_features(landmarks):

    # Convert 21 landmarks into a NumPy array
    points = np.array([
        [point.x, point.y, point.z]
        for point in landmarks
    ], dtype=np.float32)

    # Use wrist (landmark 0) as the origin
    wrist = points[0].copy()
    points = points - wrist

    # Normalize hand size using the maximum
    # XY distance from the wrist
    distances = np.linalg.norm(
        points[:, :2], axis=1
    )

    scale = np.max(distances)

    if scale < 1e-6:
        return None

    points = points / scale

    # Flatten 21 x 3 into 63 features
    return points.flatten()


# =====================================
# 4. Prepare output files
# =====================================

OUTPUT_PATH.parent.mkdir(
    parents=True, exist_ok=True
)

FAILED_PATH.parent.mkdir(
    parents=True, exist_ok=True
)

feature_columns = []

for i in range(21):
    feature_columns.extend([
        f"x{i}", f"y{i}", f"z{i}"
    ])

csv_header = feature_columns + ["label"]

total_images = 0
successful_images = 0
failed_images = 0

# =====================================
# 5. Process the dataset
# =====================================

with (
    HandLandmarker.create_from_options(options) as landmarker,
    OUTPUT_PATH.open("w", newline="", encoding="utf-8") as feature_file,
    FAILED_PATH.open("w", newline="", encoding="utf-8") as failed_file
):

    feature_writer = csv.writer(feature_file)
    failed_writer = csv.writer(failed_file)

    feature_writer.writerow(csv_header)
    failed_writer.writerow(["image_path", "label", "reason"])

    for letter in CLASSES:

        folder = DATASET_PATH / letter

        image_paths = sorted([
            path for path in folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
        ])

        class_success = 0
        class_failed = 0

        print(f"\nProcessing class: {letter}")
        print(f"Images found: {len(image_paths)}")

        for index, image_path in enumerate(image_paths, start=1):

            total_images += 1

            try:
                # Read original RGB image
                image = Image.open(
                    image_path
                ).convert("RGB")

                image_array = np.array(image)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=image_array
                )

                # Detect hand
                result = landmarker.detect(mp_image)

                if not result.hand_landmarks:
                    failed_images += 1
                    class_failed += 1

                    failed_writer.writerow([
                        str(image_path),
                        letter,
                        "No hand detected"
                    ])
                    continue

                # Extract 21 landmarks
                landmarks = result.hand_landmarks[0]

                features = extract_features(landmarks)

                if features is None:
                    failed_images += 1
                    class_failed += 1

                    failed_writer.writerow([
                        str(image_path),
                        letter,
                        "Invalid landmark scale"
                    ])
                    continue

                # Save features and label
                feature_writer.writerow(
                    features.tolist() + [letter]
                )

                successful_images += 1
                class_success += 1

            except Exception as error:

                failed_images += 1
                class_failed += 1

                failed_writer.writerow([
                    str(image_path),
                    letter,
                    str(error)
                ])

            # Progress every 500 images
            if index % 500 == 0:
                print(
                    f"Processed {index}/{len(image_paths)}"
                )

        print(
            f"{letter}: Success={class_success}, "
            f"Failed={class_failed}"
        )

# =====================================
# 6. Final report
# =====================================

print("\n========== EXTRACTION REPORT ==========")

print(f"Total images: {total_images}")
print(f"Successful: {successful_images}")
print(f"Failed: {failed_images}")

if total_images > 0:
    success_rate = successful_images / total_images * 100
    print(f"Success rate: {success_rate:.2f}%")

print(f"\nFeatures saved to: {OUTPUT_PATH}")
print(f"Failed images saved to: {FAILED_PATH}")
print("\nFeature extraction completed!")
