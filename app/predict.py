
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

from pathlib import Path


class SignPredictor:

    def __init__(self):

        model_path = Path("models/stacking.pkl")
        landmark_path = Path("models/hand_landmarker.task")

        # Load trained Stacking model
        self.model = joblib.load(model_path)

        # Feature names must match training dataset order
        self.feature_names = [
            f"{axis}{i}"
            for i in range(21)
            for axis in ["x", "y", "z"]
        ]

        # MediaPipe configuration
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(landmark_path)
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.2,
            min_hand_presence_confidence=0.2
        )

        self.landmarker = (
            mp.tasks.vision.HandLandmarker
            .create_from_options(options)
        )

    def extract_features(self, landmarks):

        points = np.array([
            [point.x, point.y, point.z]
            for point in landmarks
        ], dtype=np.float32)

        # Normalize relative to wrist
        wrist = points[0].copy()
        points = points - wrist

        distances = np.linalg.norm(
            points[:, :2], axis=1
        )

        scale = np.max(distances)

        if scale < 1e-6:
            return None

        points = points / scale

        return points.flatten()

    def predict(self, rgb_frame):

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = self.landmarker.detect(image)

        if not result.hand_landmarks:
            return None

        landmarks = result.hand_landmarks[0]

        features = self.extract_features(landmarks)

        if features is None:
            return None

        # Convert features to DataFrame
        # to preserve the original training feature names
        input_data = pd.DataFrame(
            [features],
            columns=self.feature_names
        )

        # Predict sign
        prediction = self.model.predict(input_data)[0]

        # Prediction probabilities
        probabilities = self.model.predict_proba(input_data)[0]

        confidence = float(np.max(probabilities))

        return prediction, confidence, landmarks

    def close(self):
        self.landmarker.close()
