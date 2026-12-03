
from pathlib import Path

import numpy as np
import pandas as pd


# =====================================
# 1. Project settings
# =====================================

INPUT_DIR = Path("data/processed/v2/splits")

OUTPUT_DIR = Path(
    "data/processed/v2/geometric_splits"
)

FILES = ["train.csv", "test.csv"]

LANDMARK_COUNT = 21


# =====================================
# 2. Landmark utilities
# =====================================

def get_point(row, index):

    return np.array([
        row[f"x{index}"],
        row[f"y{index}"],
        row[f"z{index}"]
    ], dtype=np.float64)


def calculate_distance(point_a, point_b):

    return np.linalg.norm(point_a - point_b)


def calculate_angle(point_a, point_b, point_c):
    """
    Calculate angle ABC in radians.
    The angle is located at point B.
    """

    vector_1 = point_a - point_b
    vector_2 = point_c - point_b

    norm_1 = np.linalg.norm(vector_1)
    norm_2 = np.linalg.norm(vector_2)

    if norm_1 < 1e-8 or norm_2 < 1e-8:
        return 0.0

    cosine = np.dot(
        vector_1,
        vector_2
    ) / (norm_1 * norm_2)

    cosine = np.clip(cosine, -1.0, 1.0)

    return np.arccos(cosine)


# =====================================
# 3. Define geometric features
# =====================================

# MediaPipe hand landmark chains:
# Thumb: 1, 2, 3, 4
# Index: 5, 6, 7, 8
# Middle: 9, 10, 11, 12
# Ring: 13, 14, 15, 16
# Pinky: 17, 18, 19, 20

FINGER_CHAINS = {
    "thumb": [1, 2, 3, 4],
    "index": [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring": [13, 14, 15, 16],
    "pinky": [17, 18, 19, 20]
}

# Distances from thumb tip to:
# 1. Other fingertips
# 2. Other finger MCP joints

THUMB_DISTANCE_PAIRS = {
    "thumb_to_index_tip": (4, 8),
    "thumb_to_middle_tip": (4, 12),
    "thumb_to_ring_tip": (4, 16),
    "thumb_to_pinky_tip": (4, 20),

    "thumb_to_index_mcp": (4, 5),
    "thumb_to_middle_mcp": (4, 9),
    "thumb_to_ring_mcp": (4, 13),
    "thumb_to_pinky_mcp": (4, 17)
}


# =====================================
# 4. Extract geometric features
# =====================================

def extract_geometric_features(row):

    points = {
        i: get_point(row, i)
        for i in range(LANDMARK_COUNT)
    }

    features = {}

    # ---------------------------------
    # A. Thumb-related distances
    # ---------------------------------

    for name, (index_a, index_b) in THUMB_DISTANCE_PAIRS.items():

        features[f"distance_{name}"] = calculate_distance(
            points[index_a],
            points[index_b]
        )

    # ---------------------------------
    # B. Finger joint angles
    # ---------------------------------

    for finger_name, chain in FINGER_CHAINS.items():

        # Four landmarks produce two internal joint angles
        for position in range(1, len(chain) - 1):

            point_a = points[chain[position - 1]]
            point_b = points[chain[position]]
            point_c = points[chain[position + 1]]

            angle = calculate_angle(
                point_a,
                point_b,
                point_c
            )

            features[
                f"angle_{finger_name}_{position}"
            ] = angle

    return features


# =====================================
# 5. Process train and test datasets
# =====================================

def process_dataset(file_name):

    input_path = INPUT_DIR / file_name
    output_path = OUTPUT_DIR / file_name

    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    print(f"\nProcessing: {file_name}")

    df = pd.read_csv(input_path)

    if "label" not in df.columns:
        raise ValueError("Missing label column.")

    feature_columns = [
        f"{axis}{i}"
        for i in range(LANDMARK_COUNT)
        for axis in ["x", "y", "z"]
    ]

    if not all(
        column in df.columns
        for column in feature_columns
    ):
        raise ValueError(
            "Expected 63 original landmark features."
        )

    # Add geometric features
    geometric_df = pd.DataFrame(
        [
            extract_geometric_features(row)
            for _, row in df.iterrows()
        ],
        index=df.index
    )

    # Combine original and geometric features
    enhanced_df = pd.concat(
        [
            df.drop(columns=["label"]),
            geometric_df,
            df[["label"]]
        ],
        axis=1
    )

    # Validate output
    if enhanced_df.isnull().any().any():
        raise ValueError(
            "Missing values found after feature extraction."
        )

    if not np.isfinite(
        enhanced_df.drop(columns=["label"]).to_numpy()
    ).all():
        raise ValueError(
            "Infinite or invalid values found."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    enhanced_df.to_csv(
        output_path,
        index=False
    )

    print(f"Samples: {len(enhanced_df)}")
    print(f"Original features: 63")
    print(f"Geometric features: {geometric_df.shape[1]}")
    print(f"Total features: {enhanced_df.shape[1] - 1}")
    print(f"Saved: {output_path}")


# =====================================
# 6. Main execution
# =====================================

print("========== GEOMETRIC FEATURE ENGINEERING ==========")

for file_name in FILES:
    process_dataset(file_name)

print("\nGeometric feature extraction completed!")
