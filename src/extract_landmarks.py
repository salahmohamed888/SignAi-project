
from pathlib import Path
import csv

import mediapipe as mp
import numpy as np
from PIL import Image

# =====================================
# 1. Project settings - V2
# =====================================

DATASET_PATH = Path("data/raw/asl_alphabet_train")
MODEL_PATH = Path("models/hand_landmarker.task")

OUTPUT_PATH = Path(
    "data/processed/v2/landmarks_dataset.csv"
)

FAILED_PATH = Path(
    "results/v2/failed_images.csv"
)

CLASSES = [
    "A", "B", "C", "D", "E", "F", "G",
    "H", "I", "K", "L", "M", "N", "O",
    "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y",
    "del", "nothing", "space"
]

EXTENSIONS = {".jpg", ".jpeg", ".png"}

# =====================================
# 2. Validate project paths
# =====================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_PATH}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"MediaPipe model not found: {MODEL_PATH}"
    )

missing_classes = [
    label for label in CLASSES
    if not (DATASET_PATH / label).is_dir()
]

if missing_classes:
    raise FileNotFoundError(
        f"Missing class folders: {missing_classes}"
    )

OUTPUT_PATH.parent.mkdir(
    parents=True, exist_ok=True
)

FAILED_PATH.parent.mkdir(
    parents=True, exist_ok=True
)

# =====================================
# 3. MediaPipe configuration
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
# 4. Feature extraction function
# =====================================

def extract_features(landmarks):

    points = np.array([
        [point.x, point.y, point.z]
        for point in landmarks
    ], dtype=np.float32)

    # Wrist as origin
    wrist = points[0].copy()
    points = points - wrist

    # Normalize hand size
    distances = np.linalg.norm(
        points[:, :2], axis=1
    )

    scale = np.max(distances)

    if scale < 1e-6:
        return None

    points = points / scale

    # 21 landmarks x 3 coordinates = 63 features
    return points.flatten()


# =====================================
# 5. Prepare CSV files
# =====================================

feature_columns = []

for i in range(21):
    feature_columns.extend([
        f"x{i}", f"y{i}", f"z{i}"
    ])

csv_header = feature_columns + ["label"]

total_images = 0
successful_images = 0
failed_images = 0

class_results = []

# =====================================
# 6. Process dataset
# =====================================

print("========== SIGN AI V2 EXTRACTION ==========")
print(f"Classes: {len(CLASSES)}")
print(f"Output: {OUTPUT_PATH}")

with (
    HandLandmarker.create_from_options(options) as landmarker,
    OUTPUT_PATH.open("w", newline="", encoding="utf-8") as feature_file,
    FAILED_PATH.open("w", newline="", encoding="utf-8") as failed_file
):

    feature_writer = csv.writer(feature_file)
    failed_writer = csv.writer(failed_file)

    feature_writer.writerow(csv_header)
    failed_writer.writerow([
        "image_path", "label", "reason"
    ])

    for label in CLASSES:

        folder = DATASET_PATH / label

        image_paths = sorted([
            path for path in folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
        ])

        class_success = 0
        class_failed = 0

        print(f"\nProcessing class: {label}")
        print(f"Images found: {len(image_paths)}")

        for index, image_path in enumerate(
            image_paths, start=1
        ):

            total_images += 1

            try:
                image = Image.open(
                    image_path
                ).convert("RGB")

                image_array = np.array(image)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=image_array
                )

                result = landmarker.detect(mp_image)

                if not result.hand_landmarks:
                    failed_writer.writerow([
                        str(image_path),
                        label,
                        "No hand detected"
                    ])

                    failed_images += 1
                    class_failed += 1
                    continue

                landmarks = result.hand_landmarks[0]

                features = extract_features(landmarks)

                if features is None:
                    failed_writer.writerow([
                        str(image_path),
                        label,
                        "Invalid landmark scale"
                    ])

                    failed_images += 1
                    class_failed += 1
                    continue

                feature_writer.writerow(
                    features.tolist() + [label]
                )

                successful_images += 1
                class_success += 1

            except Exception as error:
                failed_writer.writerow([
                    str(image_path),
                    label,
                    str(error)
                ])

                failed_images += 1
                class_failed += 1

            if index % 500 == 0:
                print(
                    f"Processed {index}/{len(image_paths)}"
                )

        class_results.append((
            label,
            len(image_paths),
            class_success,
            class_failed
        ))

        print(
            f"{label}: Success={class_success}, "
            f"Failed={class_failed}"
        )

# =====================================
# 7. Final extraction report
# =====================================

print("\n========== EXTRACTION REPORT ==========")

print(f"Classes processed: {len(CLASSES)}")
print(f"Total images: {total_images}")
print(f"Successful: {successful_images}")
print(f"Failed: {failed_images}")

if total_images:
    success_rate = (
        successful_images / total_images
    ) * 100

    print(f"Success rate: {success_rate:.2f}%")

print("\nClass Summary:")
print("-" * 55)

for label, total, success, failed in class_results:
    print(
        f"{label:10} | Total: {total:5} | "
        f"Success: {success:5} | Failed: {failed:5}"
    )

print("\n========== OUTPUT FILES ==========")
print(f"Dataset: {OUTPUT_PATH}")
print(f"Failed images: {FAILED_PATH}")
print("\nV2 feature extraction completed!")
