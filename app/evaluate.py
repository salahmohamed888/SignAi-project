
import cv2
import csv

from pathlib import Path
from predict import SignPredictor


SUPPORTED_LETTERS = list("ABCDEFGHIK")

OUTPUT_FILE = Path("results") / "real_world_evaluation.csv"


def load_records():
    """Load previous evaluation records."""
    if not OUTPUT_FILE.exists() or OUTPUT_FILE.stat().st_size == 0:
        return []

    with open(OUTPUT_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader)


def save_records(records):
    """Rewrite CSV while preserving all existing records."""
    OUTPUT_FILE.parent.mkdir(exist_ok=True)

    with open(OUTPUT_FILE, "w", newline="") as file:
        fieldnames = [
            "Actual Letter",
            "Predicted Letter",
            "Confidence",
            "Correct"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def calculate_stats(records):
    """Calculate cumulative evaluation statistics."""
    class_stats = {
        letter: {"correct": 0, "total": 0}
        for letter in SUPPORTED_LETTERS
    }

    total_attempts = 0
    correct_attempts = 0

    for row in records:
        actual = row["Actual Letter"]
        predicted = row["Predicted Letter"]

        if actual not in class_stats:
            continue

        total_attempts += 1
        class_stats[actual]["total"] += 1

        if actual == predicted:
            correct_attempts += 1
            class_stats[actual]["correct"] += 1

    return class_stats, total_attempts, correct_attempts


def main():

    predictor = SignPredictor()
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not open webcam")
        predictor.close()
        return

    records = load_records()

    print(f"\nLoaded {len(records)} previous records.")

    print("\n========== SignAI Real-World Evaluation ==========")
    print("Supported Letters:", ", ".join(SUPPORTED_LETTERS))
    print("\nControls:")
    print("A, B, C, D, E, F, G, H, I, K : Select actual letter")
    print("SPACE : Prepare a prediction for confirmation")
    print("Y : Confirm and save")
    print("N : Cancel recording")
    print("U : Undo last saved attempt")
    print("Q : Quit")
    print("==================================================")

    actual_letter = "A"
    pending_record = None

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Failed to read frame")
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            result = predictor.predict(rgb_frame)

            predicted_letter = None
            confidence = 0.0

            if result is not None:

                predicted_letter, confidence, landmarks = result

                height, width, _ = frame.shape

                for point in landmarks:
                    x = int(point.x * width)
                    y = int(point.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0, 255, 0),
                        -1
                    )

                cv2.putText(
                    frame,
                    f"Predicted: {predicted_letter}",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Confidence: {confidence * 100:.1f}%",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "No Hand Detected",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            class_stats, total_attempts, correct_attempts = (
                calculate_stats(records)
            )

            accuracy = (
                correct_attempts / total_attempts * 100
                if total_attempts > 0 else 0
            )

            # Current selected actual letter
            cv2.putText(
                frame,
                f"ACTUAL LETTER: {actual_letter}",
                (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Attempts: {total_attempts}",
                (20, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Correct: {correct_attempts}",
                (20, 225),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Accuracy: {accuracy:.1f}%",
                (20, 260),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            if pending_record is not None:

                # Confirmation screen
                cv2.rectangle(
                    frame,
                    (10, 320),
                    (630, 455),
                    (30, 30, 30),
                    -1
                )

                cv2.putText(
                    frame,
                    "CONFIRM THIS ATTEMPT",
                    (25, 350),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    f"Actual: {pending_record['Actual Letter']}",
                    (25, 390),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Predicted: {pending_record['Predicted Letter']}",
                    (300, 390),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Y: Save | N: Cancel",
                    (25, 430),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "SPACE: Record | U: Undo | Q: Quit",
                    (20, 310),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "Select letter before recording!",
                    (20, 345),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

            cv2.imshow(
                "SignAI - Real World Evaluation",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            # Quit
            if key == ord("q"):
                break

            # Confirmation mode
            if pending_record is not None:

                if key == ord("y"):

                    records.append(pending_record)
                    save_records(records)

                    print(
                        f"\nSaved | "
                        f"Actual: {pending_record['Actual Letter']} | "
                        f"Predicted: {pending_record['Predicted Letter']} | "
                        f"Confidence: "
                        f"{float(pending_record['Confidence']) * 100:.1f}% | "
                        f"Correct: {pending_record['Correct']}"
                    )

                    pending_record = None

                elif key == ord("n"):

                    print("\nAttempt cancelled.")
                    pending_record = None

                # Ignore other keys while confirmation is pending
                continue

            # Select actual letter
            if key != 255 and chr(key).upper() in SUPPORTED_LETTERS:

                actual_letter = chr(key).upper()

                print(
                    f"\nSelected actual letter: {actual_letter}"
                )

            # Prepare a prediction for confirmation
            elif key == 32:

                if predicted_letter is not None:

                    pending_record = {
                        "Actual Letter": actual_letter,
                        "Predicted Letter": predicted_letter,
                        "Confidence": round(confidence, 4),
                        "Correct": (
                            predicted_letter == actual_letter
                        )
                    }

                    print("\nPlease confirm this attempt:")
                    print(
                        f"Actual: {actual_letter} | "
                        f"Predicted: {predicted_letter}"
                    )
                    print("Press Y to save or N to cancel.")

                else:

                    print(
                        "No hand detected. Prediction not recorded."
                    )

            # Undo last saved attempt
            elif key == ord("u"):

                if records:

                    removed = records.pop()
                    save_records(records)

                    print(
                        f"\nLast attempt removed | "
                        f"Actual: {removed['Actual Letter']} | "
                        f"Predicted: {removed['Predicted Letter']}"
                    )

                else:
                    print("\nNo attempts to undo.")

    except KeyboardInterrupt:

        print("\nEvaluation interrupted by user.")

    finally:

        camera.release()
        cv2.destroyAllWindows()
        predictor.close()

        class_stats, total_attempts, correct_attempts = (
            calculate_stats(records)
        )

        accuracy = (
            correct_attempts / total_attempts * 100
            if total_attempts > 0 else 0
        )

        print("\n========== Evaluation Report ==========")
        print(f"Total Attempts: {total_attempts}")
        print(f"Correct: {correct_attempts}")
        print(f"Incorrect: {total_attempts - correct_attempts}")
        print(f"Real-World Accuracy: {accuracy:.2f}%")

        print("\nPer-Class Results:")

        for letter, stats in class_stats.items():

            if stats["total"] > 0:

                class_accuracy = (
                    stats["correct"] / stats["total"] * 100
                )

                print(
                    f"{letter}: "
                    f"{stats['correct']}/{stats['total']} "
                    f"({class_accuracy:.1f}%)"
                )

            else:
                print(f"{letter}: No attempts")

        print(f"\nResults saved to: {OUTPUT_FILE}")
        print("========================================")


if __name__ == "__main__":
    main()
