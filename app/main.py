
import cv2
import time

from predict import SignPredictor
from collections import deque, Counter


def main():

    predictor = SignPredictor()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not open webcam")
        predictor.close()
        return

    print("SignAI is running!")
    print("Press Q to quit.")

    # Store the last 10 predictions
    prediction_history = deque(maxlen=10)

    # Performance metrics
    latency_history = deque(maxlen=100)
    frame_count = 0
    start_time = time.perf_counter()

    try:
        while True:

            success, frame = camera.read()

            if not success:
                print("Failed to read frame")
                break

            frame_count += 1

            # Mirror webcam
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Measure prediction latency
            inference_start = time.perf_counter()

            result = predictor.predict(rgb_frame)

            inference_end = time.perf_counter()

            inference_time = (
                inference_end - inference_start
            ) * 1000

            latency_history.append(inference_time)

            # Calculate average latency
            average_latency = (
                sum(latency_history) / len(latency_history)
            )

            # Calculate FPS
            elapsed_time = time.perf_counter() - start_time
            fps = frame_count / elapsed_time if elapsed_time > 0 else 0

            if result is not None:

                letter, confidence, landmarks = result

                # Add prediction to history
                prediction_history.append(letter)

                # Majority voting
                counts = Counter(prediction_history)

                stable_letter, votes = counts.most_common(1)[0]

                # Calculate stability percentage
                stability = (
                    votes / len(prediction_history)
                ) * 100

                height, width, _ = frame.shape

                # Draw hand landmarks
                for point in landmarks:

                    x = int(point.x * width)
                    y = int(point.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1
                    )

                # Display stable prediction
                cv2.putText(
                    frame,
                    f"Letter: {stable_letter}",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 255, 0),
                    3
                )

                # Display model confidence
                cv2.putText(
                    frame,
                    f"Confidence: {confidence * 100:.1f}%",
                    (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

                # Display prediction stability
                cv2.putText(
                    frame,
                    f"Stability: {stability:.1f}%",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

            else:

                # Clear old predictions
                prediction_history.clear()

                cv2.putText(
                    frame,
                    "No Hand Detected",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            # Display performance metrics
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (20, 165),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Latency: {inference_time:.1f} ms",
                (20, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Avg Latency: {average_latency:.1f} ms",
                (20, 235),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "SignAI - ASL Recognition",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        # Final performance summary
        total_time = time.perf_counter() - start_time

        overall_fps = (
            frame_count / total_time
            if total_time > 0 else 0
        )

        overall_latency = (
            sum(latency_history) / len(latency_history)
            if latency_history else 0
        )

        print("\n========== SignAI Performance Report ==========")
        print(f"Total Frames: {frame_count}")
        print(f"Total Runtime: {total_time:.2f} seconds")
        print(f"Overall FPS: {overall_fps:.2f}")
        print(f"Average Inference Latency: {overall_latency:.2f} ms")
        print("================================================")

        camera.release()
        cv2.destroyAllWindows()
        predictor.close()

        print("SignAI closed.")


if __name__ == "__main__":
    main()
