
from pathlib import Path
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
detected = 0

with HandLandmarker.create_from_options(options) as landmarker:

    for letter in CLASSES:

        folder = DATASET_PATH / letter
        image_path = next(folder.glob("*.jpg"), None)

        if image_path is None:
            print(f"{letter}: No image found")
            continue

        image = Image.open(image_path).convert("RGB")
        image_array = np.array(image)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=image_array
        )

        result = landmarker.detect(mp_image)

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            print(f"{letter}: Hand detected - {len(landmarks)} landmarks")
            detected += 1
        else:
            print(f"{letter}: No hand detected")

print("\nDetection Summary")
print(f"Detected: {detected}/{len(CLASSES)}")
