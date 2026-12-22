import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "face_landmarker.task"

OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS_DIR = PROJECT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "calibration_data.csv"
CALIBRATION_PATH = MODELS_DIR / "gaze_calibration.pkl"

# =====================================================
# 2. SETTINGS
# =====================================================

TARGET_WIDTH = 900
TARGET_HEIGHT = 600

TARGET_DURATION = 3.0
SETTLE_DURATION = 0.5

# Target positions as fractions of the target window.
# x: 0 = left, 1 = right
# y: 0 = top, 1 = bottom

TARGETS = [
    ("TOP_LEFT",     0.10, 0.10),
    ("TOP_CENTER",   0.50, 0.10),
    ("TOP_RIGHT",    0.90, 0.10),
    ("MIDDLE_LEFT",  0.10, 0.50),
    ("CENTER",       0.50, 0.50),
    ("MIDDLE_RIGHT", 0.90, 0.50),
    ("BOTTOM_LEFT",  0.10, 0.90),
    ("BOTTOM_CENTER",0.50, 0.90),
    ("BOTTOM_RIGHT", 0.90, 0.90)
]

# Iris landmark indices
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

# Eye corners
LEFT_EYE = (33, 133)
RIGHT_EYE = (362, 263)

# Approximate upper/lower eyelid landmarks
LEFT_EYE_VERTICAL = (159, 145)
RIGHT_EYE_VERTICAL = (386, 374)


# =====================================================
# 3. GET NORMALIZED IRIS X AND Y
# =====================================================

def get_eye_iris_position(
    landmarks,
    iris_indices,
    horizontal_corners,
    vertical_points
):

    iris_x = np.mean([
        landmarks[i].x for i in iris_indices
    ])

    iris_y = np.mean([
        landmarks[i].y for i in iris_indices
    ])

    x1 = landmarks[horizontal_corners[0]].x
    x2 = landmarks[horizontal_corners[1]].x

    y1 = landmarks[vertical_points[0]].y
    y2 = landmarks[vertical_points[1]].y

    eye_width = abs(x2 - x1)
    eye_height = abs(y2 - y1)

    if eye_width < 1e-6 or eye_height < 1e-6:
        return None

    normalized_x = (
        iris_x - min(x1, x2)
    ) / eye_width

    normalized_y = (
        iris_y - min(y1, y2)
    ) / eye_height

    return normalized_x, normalized_y


def get_iris_features(landmarks):

    left = get_eye_iris_position(
        landmarks,
        LEFT_IRIS,
        LEFT_EYE,
        LEFT_EYE_VERTICAL
    )

    right = get_eye_iris_position(
        landmarks,
        RIGHT_IRIS,
        RIGHT_EYE,
        RIGHT_EYE_VERTICAL
    )

    if left is None or right is None:
        return None

    iris_x = (left[0] + right[0]) / 2
    iris_y = (left[1] + right[1]) / 2

    return iris_x, iris_y


# =====================================================
# 4. CHECK MODEL FILE
# =====================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"MediaPipe model not found: {MODEL_PATH}"
    )


# =====================================================
# 5. MEDIAPIPE SETUP
# =====================================================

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


# =====================================================
# 6. CAMERA SETUP
# =====================================================

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# =====================================================
# 7. CREATE WINDOWS
# =====================================================

target_window = np.zeros(
    (TARGET_HEIGHT, TARGET_WIDTH, 3),
    dtype=np.uint8
)

cv2.namedWindow("Calibration Target", cv2.WINDOW_NORMAL)
cv2.resizeWindow(
    "Calibration Target",
    TARGET_WIDTH,
    TARGET_HEIGHT
)

cv2.namedWindow("Camera Preview", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Camera Preview", 640, 480)

# Place windows next to each other.
cv2.moveWindow("Calibration Target", 0, 50)
cv2.moveWindow("Camera Preview", TARGET_WIDTH + 10, 50)


# =====================================================
# 8. DRAW TARGET
# =====================================================

def draw_target(name, target_x, target_y, message):

    target_window[:] = 0

    pixel_x = int(target_x * TARGET_WIDTH)
    pixel_y = int(target_y * TARGET_HEIGHT)

    cv2.circle(
        target_window,
        (pixel_x, pixel_y),
        20,
        (0, 255, 0),
        -1
    )

    cv2.putText(
        target_window,
        name,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        target_window,
        message,
        (20, TARGET_HEIGHT - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    cv2.imshow("Calibration Target", target_window)


# =====================================================
# 9. COLLECT CALIBRATION DATA
# =====================================================

calibration_rows = []

last_timestamp_ms = -1
start_time = time.perf_counter()

print("\n================================")
print(" NEUROGAZE NINE-POINT CALIBRATION")
print("================================")
print("Look at each green dot.")
print("Keep your head as still as possible.")
print("Press Q to cancel.\n")

try:

    with FaceLandmarker.create_from_options(options) as landmarker:

        for point_number, (name, target_x, target_y) in enumerate(TARGETS, start=1):

            print(f"Point {point_number}/9: {name}")

            # Show the target while the user settles their gaze.
            settle_start = time.perf_counter()

            while time.perf_counter() - settle_start < SETTLE_DURATION:

                ret, frame = camera.read()

                if not ret:
                    raise RuntimeError("Could not read webcam frame.")

                draw_target(
                    name,
                    target_x,
                    target_y,
                    "Look at the green dot..."
                )

                cv2.imshow("Camera Preview", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt

            # Collect measurements for this target.
            collection_start = time.perf_counter()

            while time.perf_counter() - collection_start < TARGET_DURATION:

                ret, frame = camera.read()

                if not ret:
                    raise RuntimeError("Could not read webcam frame.")

                draw_target(
                    name,
                    target_x,
                    target_y,
                    "Keep looking at the green dot..."
                )

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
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
                iris_y = None
                face_detected = 0

                if result.face_landmarks:

                    landmarks = result.face_landmarks[0]

                    iris_features = get_iris_features(landmarks)

                    if iris_features is not None:

                        iris_x, iris_y = iris_features
                        face_detected = 1

                        cv2.putText(
                            frame,
                            f"Iris X: {iris_x:.3f}",
                            (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"Iris Y: {iris_y:.3f}",
                            (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2
                        )

                calibration_rows.append([
                    timestamp_ms,
                    point_number,
                    name,
                    target_x,
                    target_y,
                    iris_x,
                    iris_y,
                    face_detected
                ])

                cv2.imshow("Camera Preview", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt

            print(f"Completed: {name}")

except KeyboardInterrupt:
    print("\nCalibration cancelled.")

finally:

    camera.release()
    cv2.destroyAllWindows()


# =====================================================
# 10. SAVE RAW CALIBRATION DATA
# =====================================================

columns = [
    "timestamp_ms",
    "point_number",
    "target_name",
    "target_x",
    "target_y",
    "iris_x",
    "iris_y",
    "face_detected"
]

df = pd.DataFrame(calibration_rows, columns=columns)

df.to_csv(CSV_PATH, index=False)

print("\nCalibration data saved:", CSV_PATH)


# =====================================================
# 11. CHECK CALIBRATION COMPLETENESS
# =====================================================

if df.empty:
    raise RuntimeError("No calibration data was collected.")

df = df.dropna(subset=["iris_x", "iris_y"])

df = df[df["face_detected"] == 1]

point_counts = df.groupby("point_number").size()

print("\nSamples collected per point:")
print(point_counts)

if df["point_number"].nunique() != 9:
    raise RuntimeError(
        "Calibration incomplete. Please repeat all nine points."
    )

if (point_counts < 10).any():
    raise RuntimeError(
        "Some calibration points have too few valid samples. "
        "Please repeat calibration."
    )


# =====================================================
# 12. CALCULATE AVERAGE FOR EACH TARGET
# =====================================================

calibration_summary = (
    df.groupby(
        ["point_number", "target_name", "target_x", "target_y"],
        as_index=False
    )
    .agg(
        iris_x=("iris_x", "median"),
        iris_y=("iris_y", "median"),
        sample_count=("iris_x", "count")
    )
)

print("\nCalibration summary:")
print(calibration_summary.to_string(index=False))


# =====================================================
# 13. TRAIN CALIBRATION MAPPING
# =====================================================

X = calibration_summary[["iris_x", "iris_y"]].values

Y = calibration_summary[["target_x", "target_y"]].values

calibration_model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=1.0)
)

calibration_model.fit(X, Y)


# =====================================================
# 14. EVALUATE CALIBRATION FIT
# =====================================================

predictions = calibration_model.predict(X)

errors = np.sqrt(
    np.sum((predictions - Y) ** 2, axis=1)
)

print("\nCalibration fit errors:")
for i, error in enumerate(errors):
    print(
        f"{calibration_summary.iloc[i]['target_name']}: "
        f"{error:.4f} screen units"
    )

print(
    "\nMean calibration fit error:",
    round(float(np.mean(errors)), 4)
)


# =====================================================
# 15. SAVE CALIBRATION MODEL
# =====================================================
bundle = {
    "model": calibration_model,
    "input_features": ["iris_x", "iris_y"],
    "output_features": ["target_x", "target_y"],
    "target_positions": TARGETS,
    "model_type": "Affine Ridge Regression",
    "degree": 1
}

joblib.dump(bundle, CALIBRATION_PATH)

print("\n================================")
print(" CALIBRATION COMPLETED")
print("================================")
print("Calibration model:", CALIBRATION_PATH)
print("Calibration data:", CSV_PATH)