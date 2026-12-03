
SignAI — Real-Time Sign Language Alphabet Recognition
<p align="center"> <strong>Hand Gesture Recognition using MediaPipe and Machine Learning</strong><br> A computer-vision and machine-learning project for recognizing static ASL alphabet gestures. </p><p align="center"> <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" alt="Python"> <img src="https://img.shields.io/badge/Computer%20Vision-MediaPipe-4285F4?logo=google" alt="MediaPipe"> <img src="https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange" alt="scikit-learn"> <img src="https://img.shields.io/badge/Project-Under%20Development-yellow" alt="Project status"> </p>
1. Project Overview

SignAI is an AI-powered hand gesture recognition project. It uses a webcam to capture a hand, detects its 21 landmarks with MediaPipe Hand Landmarker, converts those landmarks into numerical features, and uses machine-learning classifiers to predict the corresponding sign.

The project is being developed in two stages:

    V1 — Initial prototype: a 10-class static alphabet classifier and a webcam prediction application.
    V2 — Expanded recognition system: a larger 26-class dataset, additional feature engineering, model benchmarking, error analysis, and feature-selection experiments.

    Current integration status: The V2 models and experiments have been developed and evaluated separately. The existing webcam application is the earlier application pipeline; integrating and validating the selected V2 model in the live application remains planned work. Do not interpret the V2 offline accuracy as the current webcam application's real-world accuracy.

2. Project Goals

    Detect a hand and extract its landmark coordinates from images or webcam frames.
    Represent hand posture as normalized numerical features.
    Train and compare multiple machine-learning algorithms.
    Analyze classification errors and difficult classes.
    Evaluate whether geometric hand measurements improve recognition.
    Build a responsive webcam application for live predictions.
    Document the system so that its methodology and limitations are reproducible.

3. How SignAI Works
Landmark representation

MediaPipe detects 21 landmarks for one hand. Each landmark contains three coordinates: x, y, and z.

The original representation therefore contains:
21×3=63 features
21×3=63 features

The V1/V2 preprocessing pipeline uses wrist-relative normalization: the wrist landmark is used as the origin, and the hand coordinates are scaled using the maximum XY distance from the wrist. This reduces sensitivity to the hand's position and scale in the image.
Geometric feature engineering (V2)

V2 also explores 18 additional geometric features:

    8 distances from the thumb tip to selected fingertips and MCP joints.
    10 joint angles across the five fingers.

This creates an 81-feature representation:
63 landmark features+18 geometric features=81
63 landmark features+18 geometric features=81

The 81-feature experiment is compared against the original 63-feature representation rather than being assumed to be better.
4. Dataset
V1

The first version used 10 static classes:

A, B, C, D, E, F, G, H, I, K

The dynamic letters J and Z were not included in the static classifier.
V2

The expanded dataset was prepared from the Kaggle ASL Alphabet image dataset.
Item	V2 details
Source image folders processed	27 classes
Static classifier classes	26
Clean landmark samples	63,575
Features per sample (baseline)	63
Features per sample (geometric experiment)	81
Training samples in the main split	50,860
Test samples in the main split	12,715

The 26 classifier classes are:

A–I, K–Y, del, and space.

The letters J and Z require motion over time, so they are not part of this static-pose classifier. The nothing category is also not trained as a normal hand-pose class: when no hand is detected, the application can return Nothing directly.
Dataset preparation

    Read images from the class folders.
    Detect the hand with MediaPipe.
    Extract and normalize the 21 landmarks.
    Convert each detected hand into 63 numeric features.
    Validate the generated dataset.
    Remove invalid or unusable records and exclude nothing from the static classifier.
    Create stratified training and test splits.

The cleaned V2 dataset contains 63,575 valid samples across 26 classes. The validation checks reported no missing values, non-numeric values, infinite values, or duplicate rows.

Dataset note: The original images and generated CSV datasets are not included in this repository because of their size. Follow the dataset source and preprocessing scripts to reproduce them. Check the dataset provider's terms before redistributing the images.
5. Machine-Learning Experiments

Seven model families were benchmarked on the V2 baseline 63-feature dataset:

    Logistic Regression
    Support Vector Machine (RBF kernel)
    Decision Tree
    Random Forest
    Bagging
    AdaBoost
    Stacking

V2 baseline results
Model	Accuracy
Logistic Regression	96.90%
SVM (RBF)	97.70%
Decision Tree	95.62%
Random Forest	98.07%
Bagging	97.52%
AdaBoost	51.88%
Stacking	98.25%

The Stacking model combined Logistic Regression, Decision Tree, and Random Forest base estimators with a Logistic Regression final estimator.
Geometric feature comparison

Three models were compared using the same train/test split and corresponding model configurations, with 63 baseline features versus 81 geometric features.
Model	Baseline accuracy (63)	Geometric accuracy (81)
SVM	97.70%	97.96%
Random Forest	98.07%	98.16%
Stacking	98.25%	98.34%

For Geometric Stacking, the M and N F1-scores were 94.46% and 92.85%, respectively. The number of mutual M↔N confusions decreased from 36 in baseline Stacking to 29 in geometric Stacking.
Feature importance and selection

Permutation Feature Importance was used to estimate how much model performance changes when individual features are shuffled.

The analysis highlighted both landmark coordinates and geometric measurements. In particular, several thumb-to-finger distances contributed to distinguishing visually similar classes such as M and N.

A separate feature-selection experiment used a training/selection/validation partition and compared different feature counts:
Feature group	Number of features	Validation accuracy
Original 63	63	98.23%
Full 81	81	98.13%
Top 40	40	98.05%
Top 60	60	98.05%
Top 50	50	98.03%
Top 30	30	97.90%
Top 20	20	97.58%
Top 10	10	96.62%

The Original 63-feature group achieved the highest score in this separate validation experiment. This does not directly contradict the earlier 98.34% geometric Stacking test result: the experiments used different data partitions and training/evaluation procedures. A final model choice must be made using a clearly defined final evaluation protocol.
6. Evaluation and Important Limitations

The project uses:

    Accuracy
    Weighted F1-score
    Per-class precision, recall, and F1-score
    Confusion matrices
    Training and prediction time
    Error analysis for frequently confused classes

Important evaluation caveat

The main V2 train/test split is a stratified random image-level split. Images that are very similar or come from the same source conditions may appear in both partitions. Consequently, high offline test accuracy does not automatically demonstrate generalization to new signers, cameras, lighting, backgrounds, or hand orientations.

A stronger evaluation should use independent signers or independently collected webcam samples. The existing real-world evaluation records should be treated cautiously because some earlier label entries were not consistently verified.

Reported results are experimental results on the described dataset split, not a claim of production-level sign-language translation accuracy. The current system recognizes selected static hand poses; it does not yet interpret continuous signing, grammar, facial expressions, or full sentences.
7. Webcam Application

The project includes a webcam application developed around the MediaPipe hand-detection and model-prediction pipeline.

The earlier application includes:

    Live webcam capture.
    Hand landmark detection.
    Feature normalization.
    Model prediction.
    Prediction smoothing using a rolling voting window.

The existing webcam application was developed with the V1 pipeline. Connecting the selected V2 model and verifying its feature order, preprocessing, class mapping, latency, and real-world behavior is part of the remaining work.

    Add genuine screenshots or a short demonstration GIF to docs/images/ when available. Suggested filenames are webcam-demo.png, prediction-example.png, and pipeline-overview.png. Do not use placeholder screenshots as evidence of a working feature.

8. Repository Structure

The main folders are organized as follows (some generated data and model artifacts are intentionally excluded from Git):
SignAI/
├── app/
│   ├── main.py
│   ├── predict.py
│   └── evaluate.py
├── data/
│   ├── raw/                    # Downloaded source images (not committed)
│   └── processed/
│       └── v2/                 # Generated CSV datasets (not committed)
├── models/
│   ├── hand_landmarker.task
│   └── v2/                     # Trained model artifacts (not committed by default)
├── notebooks/
├── results/
│   └── v2/                     # Evaluation reports and experiment outputs
├── src/
│   ├── extract_landmarks.py
│   ├── validate_dataset.py
│   ├── prepare_data.py
│   ├── train_models_v2.py
│   ├── build_geometric_features_v2.py
│   ├── compare_geometric_models_v2.py
│   ├── analyze_errors_v2.py
│   ├── analyze_feature_importance_v2.py
│   ├── feature_selection_experiment_v2.py
│   └── ...
├── .gitignore
├── requirements.txt
└── README.md
9. Setup
Requirements

    Windows, Linux, or macOS
    Python 3.11 recommended for the current development environment
    Webcam for live application testing
    Git

Create and activate a virtual environment

Windows PowerShell:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

The requirements.txt file should contain the project's verified package dependencies. If it is not yet populated in the repository, install the packages used by the scripts and generate a reproducible dependency list from the working environment before publishing setup instructions:
pip freeze > requirements.txt

Review the generated file before committing it; avoid including unrelated environment packages.
Dataset and MediaPipe model

    Download the ASL Alphabet dataset from its original provider and place it in the expected data/raw/ directory.
    Obtain the MediaPipe Hand Landmarker task model and place it at models/hand_landmarker.task.
    Confirm that the paths in the scripts match the local folder structure.

10. Reproducing the V2 Experiments

Run commands from the repository root with the virtual environment activated.

The following is the intended V2 workflow. It assumes that the source dataset and MediaPipe task model have been placed in the expected paths.
# Extract hand landmarks
python src/extract_landmarks.py

# Validate and clean the generated dataset
python src/validate_dataset.py

# Create stratified train/test splits
python src/prepare_data.py

# Train and compare the baseline models
python src/train_models_v2.py

# Build the geometric feature dataset
python src/build_geometric_features_v2.py

# Compare baseline and geometric representations
python src/compare_geometric_models_v2.py

# Analyze model errors
python src/analyze_errors_v2.py

# Analyze feature importance
python src/analyze_feature_importance_v2.py

# Run feature-selection experiments
python src/feature_selection_experiment_v2.py

Run only the scripts whose prerequisites have been completed. Generated datasets and model files are intentionally not tracked by default.
11. Development Roadmap

The following items are planned or pending; they should not be considered completed until implemented and tested.

    Build the initial V1 static alphabet classifier.
    Build a webcam prediction prototype.
    Expand the dataset and prepare the V2 26-class static classifier dataset.
    Extract and validate normalized hand landmarks.
    Train and benchmark seven baseline model families.
    Explore 18 additional geometric features.
    Compare baseline and geometric model representations.
    Perform feature-importance and feature-selection experiments.
    Finalize the model using a consistent, held-out evaluation protocol.
    Integrate the selected V2 model into the webcam application.
    Verify preprocessing and feature-column order between training and inference.
    Conduct a carefully labeled real-world webcam evaluation.
    Improve robustness across different users, lighting, backgrounds, and hand orientations.
    Add genuine application screenshots and a demonstration video/GIF.
    Complete project documentation and presentation.
    Explore temporal recognition for dynamic signs such as J and Z.

12. Technologies

    Python — primary programming language
    MediaPipe — hand detection and landmark extraction
    OpenCV — webcam and image processing
    NumPy / Pandas — numerical processing and dataset handling
    scikit-learn — machine-learning models and evaluation
    Matplotlib / Seaborn — visual analysis and plots (where used)

13. Team

Developed as an academic Intro to Artificial Intelligence project.

Add the final team member names, course details, and supervisor information here before submission.
14. Acknowledgements

    The ASL Alphabet image dataset provider and contributors.
    The MediaPipe team for the hand-landmark detection framework.
    The open-source Python machine-learning ecosystem.

<p align="center"> <strong>SignAI — From Hand Landmarks to Machine Learning Predictions</strong> </p>
95%