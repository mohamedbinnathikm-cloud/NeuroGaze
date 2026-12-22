
import cv2
import mediapipe as mp
import csv
import time

from pathlib import Path

# ------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "face_landmarker.task"

OUTPUT_DIR = PROJECT_DIR / "dataset" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "webcam_iris_tracking.csv"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Face Landmarker model not found: {MODEL_PATH}"
    )


# ------------------------------------------------
# 2. MEDIAPIPE CONFIGURATION
# ------------------------------------------------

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


# ------------------------------------------------
# 3. IRIS AND EYE LANDMARKS
# ------------------------------------------------

# Iris center landmarks
IRIS_A = 468
IRIS_B = 473

# Approximate eye contour landmark indices
EYE_A = [33, 160, 158, 133, 153, 144]
EYE_B = [362, 385, 387, 263, 373, 380]


# ------------------------------------------------
# 4. HELPER FUNCTION
# ------------------------------------------------

def get_pixel_coordinates(landmark, width, height):

    x = int(landmark.x * width)
    y = int(landmark.y * height)

    return x, y


# ------------------------------------------------
# 5. OPEN CAMERA
# ------------------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Camera not available")

print("NeuroGaze eye tracking started.")
print("Press Q to exit.")

start_time = time.perf_counter()
previous_timestamp = -1


# ------------------------------------------------
# 6. START FACE LANDMARKER
# ------------------------------------------------

with FaceLandmarker.create_from_options(options) as landmarker:

    with open(CSV_PATH, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "timestamp_ms",
            "face_detected",
            "iris_a_x",
            "iris_a_y",
            "iris_b_x",
            "iris_b_y"
        ])

        while True:

            ret, frame = cap.read()

            if not ret:
                print("Unable to read camera frame")
                break

            # Mirror the camera view
            frame = cv2.flip(frame, 1)

            height, width, _ = frame.shape

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Generate monotonically increasing timestamps
            timestamp_ms = max(
                previous_timestamp + 1,
                int((time.perf_counter() - start_time) * 1000)
            )

            previous_timestamp = timestamp_ms

            # Create MediaPipe image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Detect facial landmarks
            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            cv2.putText(
                frame,
                "NeuroGaze Eye Tracking",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            if result.face_landmarks:

                landmarks = result.face_landmarks[0]

                # Draw eye contours
                for eye_indices in [EYE_A, EYE_B]:

                    points = [
                        get_pixel_coordinates(
                            landmarks[index], width, height
                        )
                        for index in eye_indices
                    ]

                    for i in range(len(points)):

                        cv2.line(
                            frame,
                            points[i],
                            points[(i + 1) % len(points)],
                            (255, 255, 0),
                            2
                        )

                # Get iris centers
                iris_a = landmarks[IRIS_A]
                iris_b = landmarks[IRIS_B]

                ax, ay = get_pixel_coordinates(
                    iris_a, width, height
                )

                bx, by = get_pixel_coordinates(
                    iris_b, width, height
                )

                # Draw iris centers
                cv2.circle(
                    frame,
                    (ax, ay),
                    5,
                    (0, 0, 255),
                    -1
                )

                cv2.circle(
                    frame,
                    (bx, by),
                    5,
                    (0, 0, 255),
                    -1
                )

                # Save normalized iris positions
                writer.writerow([
                    timestamp_ms,
                    1,
                    iris_a.x,
                    iris_a.y,
                    iris_b.x,
                    iris_b.y
                ])

                cv2.putText(
                    frame,
                    f"Iris A: ({iris_a.x:.3f}, {iris_a.y:.3f})",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Iris B: ({iris_b.x:.3f}, {iris_b.y:.3f})",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

            else:

                writer.writerow([
                    timestamp_ms,
                    0,
                    "",
                    "",
                    "",
                    ""
                ])

                cv2.putText(
                    frame,
                    "Face not detected",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("NeuroGaze", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break


# ------------------------------------------------
# 7. RELEASE RESOURCES
# ------------------------------------------------

cap.release()
cv2.destroyAllWindows()

print("Tracking completed.")
print(f"Tracking data saved to: {CSV_PATH}")
