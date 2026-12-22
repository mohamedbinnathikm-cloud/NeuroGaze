
import cv2
import time
import joblib
import numpy as np
import pandas as pd
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent.parent

FACE_MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"
CALIBRATION_PATH = BASE_DIR / "models" / "gaze_calibration.pkl"

OUTPUT_PATH = (
    BASE_DIR / "dataset" / "processed" / "calibration_validation.csv"
)

TARGET_WIDTH = 900
TARGET_HEIGHT = 600

TARGET_DURATION = 3.0
SETTLE_DURATION = 0.5

TARGETS = [
    ("TOP_LEFT", 0.10, 0.10),
    ("TOP_CENTER", 0.50, 0.10),
    ("TOP_RIGHT", 0.90, 0.10),

    ("MIDDLE_LEFT", 0.10, 0.50),
    ("CENTER", 0.50, 0.50),
    ("MIDDLE_RIGHT", 0.90, 0.50),

    ("BOTTOM_LEFT", 0.10, 0.90),
    ("BOTTOM_CENTER", 0.50, 0.90),
    ("BOTTOM_RIGHT", 0.90, 0.90)
]


# ---------------- IRIS FEATURE EXTRACTION ----------------

def get_iris_features(landmarks):

    # Left eye iris
    left_iris_x = np.mean([
        landmarks[i].x for i in range(468, 473)
    ])

    left_iris_y = np.mean([
        landmarks[i].y for i in range(468, 473)
    ])

    left_corner_1 = landmarks[33]
    left_corner_2 = landmarks[133]

    left_upper = landmarks[159]
    left_lower = landmarks[145]

    left_width = abs(left_corner_2.x - left_corner_1.x)
    left_height = abs(left_lower.y - left_upper.y)

    if left_width < 1e-6 or left_height < 1e-6:
        return None

    left_x = (
        left_iris_x - min(left_corner_1.x, left_corner_2.x)
    ) / left_width

    left_y = (
        left_iris_y - min(left_upper.y, left_lower.y)
    ) / left_height

    # Right eye iris
    right_iris_x = np.mean([
        landmarks[i].x for i in range(473, 478)
    ])

    right_iris_y = np.mean([
        landmarks[i].y for i in range(473, 478)
    ])

    right_corner_1 = landmarks[362]
    right_corner_2 = landmarks[263]

    right_upper = landmarks[386]
    right_lower = landmarks[374]

    right_width = abs(right_corner_2.x - right_corner_1.x)
    right_height = abs(right_lower.y - right_upper.y)

    if right_width < 1e-6 or right_height < 1e-6:
        return None

    right_x = (
        right_iris_x - min(right_corner_1.x, right_corner_2.x)
    ) / right_width

    right_y = (
        right_iris_y - min(right_upper.y, right_lower.y)
    ) / right_height

    iris_x = (left_x + right_x) / 2
    iris_y = (left_y + right_y) / 2

    return iris_x, iris_y


# ---------------- TARGET DISPLAY ----------------

def draw_target(name, target_x, target_y):

    screen = np.zeros(
        (TARGET_HEIGHT, TARGET_WIDTH, 3),
        dtype=np.uint8
    )

    x = int(target_x * TARGET_WIDTH)
    y = int(target_y * TARGET_HEIGHT)

    cv2.circle(screen, (x, y), 18, (0, 255, 0), -1)

    cv2.putText(
        screen,
        name,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        screen,
        "Look at the green target",
        (20, TARGET_HEIGHT - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1
    )

    return screen


# ---------------- MAIN ----------------

def main():

    if not FACE_MODEL_PATH.exists():
        print("Face Landmarker model not found!")
        return

    if not CALIBRATION_PATH.exists():
        print("Calibration model not found!")
        return

    # Load existing calibration model
    bundle = joblib.load(CALIBRATION_PATH)

    calibration_model = bundle["model"]

    print("Calibration model loaded successfully!")
    print("Input features:", bundle["input_features"])
    print("Output features:", bundle["output_features"])

    if bundle["input_features"] != ["iris_x", "iris_y"]:
        print("Unexpected calibration input features!")
        return

    # Initialize MediaPipe
    base_options = python.BaseOptions(
        model_asset_path=str(FACE_MODEL_PATH)
    )

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1
    )

    landmarker = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Unable to open webcam!")
        landmarker.close()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    cv2.namedWindow("Target", cv2.WINDOW_NORMAL)
    cv2.resizeWindow(
        "Target",
        TARGET_WIDTH,
        TARGET_HEIGHT
    )

    cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Camera", 640, 480)

    cv2.moveWindow("Target", 0, 50)
    cv2.moveWindow("Camera", TARGET_WIDTH + 10, 50)

    raw_results = []

    start_time = time.perf_counter()
    last_timestamp = -1
    aborted = False

    try:

        for point_number, (name, target_x, target_y) in enumerate(
            TARGETS, start=1
        ):

            print(f"\nLook at target {point_number}: {name}")

            target_start = time.perf_counter()
            iris_samples = []

            while time.perf_counter() - target_start < TARGET_DURATION:

                ret, frame = cap.read()

                if not ret:
                    continue

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                timestamp_ms = int(
                    (time.perf_counter() - start_time) * 1000
                )

                timestamp_ms = max(
                    timestamp_ms,
                    last_timestamp + 1
                )

                last_timestamp = timestamp_ms

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb
                )

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                elapsed = time.perf_counter() - target_start

                # Ignore initial settling period
                if elapsed >= SETTLE_DURATION:

                    if result.face_landmarks:

                        landmarks = result.face_landmarks[0]

                        features = get_iris_features(landmarks)

                        if features is not None:

                            iris_x, iris_y = features

                            iris_samples.append(
                                (iris_x, iris_y)
                            )

                # Display target and camera
                target_screen = draw_target(
                    name,
                    target_x,
                    target_y
                )

                cv2.imshow("Target", target_screen)

                cv2.putText(
                    frame,
                    f"Target: {name}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Samples: {len(iris_samples)}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                cv2.imshow("Camera", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    aborted = True
                    break

            if aborted:
                break

            if len(iris_samples) < 5:
                print("Not enough iris detections for", name)
                continue

            # Use median to reduce frame-to-frame noise
            median_iris = np.median(
                np.array(iris_samples),
                axis=0
            )

            iris_x = float(median_iris[0])
            iris_y = float(median_iris[1])

            # Predict using saved calibration model
            prediction = calibration_model.predict(
                np.array([[iris_x, iris_y]])
            )[0]

            predicted_x = float(prediction[0])
            predicted_y = float(prediction[1])
            predicted_x = float(np.clip(predicted_x, 0.0, 1.0))
            predicted_y = float(np.clip(predicted_y, 0.0, 1.0))

            # Calculate independent validation error
            error_x = predicted_x - target_x
            error_y = predicted_y - target_y

            euclidean_error = np.sqrt(
                error_x ** 2 + error_y ** 2
            )

            raw_results.append({
                "point_number": point_number,
                "target_name": name,
                "target_x": target_x,
                "target_y": target_y,
                "iris_x": iris_x,
                "iris_y": iris_y,
                "predicted_x": predicted_x,
                "predicted_y": predicted_y,
                "error_x": error_x,
                "error_y": error_y,
                "euclidean_error": euclidean_error,
                "sample_count": len(iris_samples)
            })

            print("Actual position:", target_x, target_y)
            print(
                "Predicted position:",
                round(predicted_x, 4),
                round(predicted_y, 4)
            )
            print(
                "Error:",
                round(euclidean_error, 4)
            )

    finally:

        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()

    if not raw_results:
        print("No validation results collected.")
        return

    # Save validation results
    df = pd.DataFrame(raw_results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print("\nValidation results saved to:")
    print(OUTPUT_PATH)

    print("\nIndividual target errors:")
    print(
        df[
            ["target_name", "euclidean_error"]
        ].to_string(index=False)
    )

    print("\nOVERALL VALIDATION RESULTS")

    print(
        "Mean Euclidean error:",
        round(df["euclidean_error"].mean(), 4)
    )

    print(
        "Mean X error:",
        round(df["error_x"].abs().mean(), 4)
    )

    print(
        "Mean Y error:",
        round(df["error_y"].abs().mean(), 4)
    )


if __name__ == "__main__":
    main()
