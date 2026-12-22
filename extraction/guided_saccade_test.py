
import cv2
import mediapipe as mp
import numpy as np
import csv
import time
from pathlib import Path

# ---------------- PATHS ----------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "face_landmarker.task"

OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "guided_saccade_data.csv"

# ---------------- SETTINGS ----------------

TARGETS = [
    ("CENTER", 0.50),
    ("LEFT", 0.20),
    ("CENTER", 0.50),
    ("RIGHT", 0.80),
    ("CENTER", 0.50),
    ("LEFT", 0.20),
    ("RIGHT", 0.80),
    ("CENTER", 0.50)
]

TARGET_DURATION = 2.0

# MediaPipe iris landmark indices
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

# Eye corner landmarks
LEFT_EYE = (33, 133)
RIGHT_EYE = (362, 263)


# ---------------- IRIS POSITION ----------------

def get_iris_position(landmarks, iris_indices, eye_corners):

    iris_x = np.mean([
        landmarks[i].x for i in iris_indices
    ])

    eye_left = landmarks[eye_corners[0]].x
    eye_right = landmarks[eye_corners[1]].x

    eye_width = abs(eye_right - eye_left)

    if eye_width == 0:
        return None

    normalized_x = (
        (iris_x - min(eye_left, eye_right)) / eye_width
    )

    return normalized_x


def get_normalized_iris_x(landmarks):

    left_x = get_iris_position(
        landmarks, LEFT_IRIS, LEFT_EYE
    )

    right_x = get_iris_position(
        landmarks, RIGHT_IRIS, RIGHT_EYE
    )

    if left_x is None or right_x is None:
        return None

    return (left_x + right_x) / 2


# ---------------- MEDIAPIPE SETUP ----------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"MediaPipe model not found: {MODEL_PATH}"
    )

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)

# ---------------- CAMERA SETUP ----------------

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ---------------- CSV SETUP ----------------

csv_rows = []

last_timestamp_ms = -1

print("Guided Saccade Test Started")
print("Look at the target displayed on the target window.")
print("Press Q to stop the test.")


# ---------------- MAIN TEST ----------------

with FaceLandmarker.create_from_options(options) as landmarker:

    target_window = np.zeros((600, 900, 3), dtype=np.uint8)

    cv2.namedWindow("Target", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Target", 900, 600)

    cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)

    start_time = time.perf_counter()

    stop_test = False

    # Process every target separately.
    # This prevents trials from being skipped.

    for trial_index, (target_name, target_x) in enumerate(TARGETS):

        print(f"Trial {trial_index + 1}: {target_name}")

        trial_start = time.perf_counter()

        while time.perf_counter() - trial_start < TARGET_DURATION:

            ret, frame = camera.read()

            if not ret:
                print("Could not read webcam frame.")
                stop_test = True
                break

            # Draw target
            target_window[:] = 0

            target_pixel_x = int(target_x * 900)
            target_pixel_y = 300

            cv2.circle(
                target_window,
                (target_pixel_x, target_pixel_y),
                25,
                (0, 255, 0),
                -1
            )

            cv2.putText(
                target_window,
                target_name,
                (target_pixel_x - 60, 370),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )

            cv2.imshow("Target", target_window)

            # Process webcam frame
            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            elapsed = time.perf_counter() - start_time

            timestamp_ms = int(elapsed * 1000)

            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1

            last_timestamp_ms = timestamp_ms

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            iris_x = None
            face_detected = 0

            if result.face_landmarks:

                landmarks = result.face_landmarks[0]

                iris_x = get_normalized_iris_x(landmarks)

                if iris_x is not None:
                    face_detected = 1

                    cv2.putText(
                        frame,
                        f"Iris X: {iris_x:.3f}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

            # Save measurements
            csv_rows.append([
                timestamp_ms,
                trial_index + 1,
                target_name,
                target_x,
                iris_x,
                face_detected
            ])

            cv2.imshow("Camera", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop_test = True
                break

        if stop_test:
            break

# ---------------- CLEANUP ----------------

camera.release()
cv2.destroyAllWindows()

# ---------------- SAVE CSV ----------------

with open(CSV_PATH, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "timestamp_ms",
        "trial",
        "target_name",
        "target_x",
        "iris_x",
        "face_detected"
    ])

    writer.writerows(csv_rows)

print("\nGuided Saccade Test Completed.")
print(f"Collected samples: {len(csv_rows)}")
print(f"Data saved to: {CSV_PATH}")
