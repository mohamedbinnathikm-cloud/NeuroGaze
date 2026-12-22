
import cv2
import numpy as np
import pandas as pd

from pathlib import Path
import os

# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_DIR / "dataset" / "raw"

PROCESSED_DIR = PROJECT_DIR / "dataset" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = PROCESSED_DIR / "features.csv"

TEMP_CSV = PROCESSED_DIR / "features_temp.csv"

# Save after every 25 newly processed recordings
SAVE_INTERVAL = 25

# Initial configurable movement threshold (pixels/second)
MOVEMENT_THRESHOLD = 5.0

CLASSES = {
    "Normal_EyePose": 0,
    "Hypo_EyePose": 1,
    "Hyper_EyePose": 2
}

# =========================================================
# 2. GET PUPIL CENTER FROM MASK
# =========================================================

def get_pupil_center(frame):

    # Convert to grayscale
    if len(frame.shape) == 3:

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

    else:
        gray = frame

    # White pixels = pupil foreground
    _, binary = cv2.threshold(
        gray,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # Detect connected components
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    # No pupil detected
    if count <= 1:
        return None

    # Ignore background component
    largest_index = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    area = stats[
        largest_index,
        cv2.CC_STAT_AREA
    ]

    # Reject extremely small regions
    if area < 5:
        return None

    cx, cy = centroids[largest_index]

    return float(cx), float(cy), float(area)


# =========================================================
# 3. EXTRACT FEATURES FROM ONE PUPIL VIDEO
# =========================================================

def extract_video_features(mask_path):

    cap = cv2.VideoCapture(str(mask_path))

    if not cap.isOpened():

        print("Cannot open:", mask_path)
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:

        print("Invalid FPS:", mask_path)
        cap.release()
        return None

    positions = []
    areas = []
    frame_numbers = []

    frame_index = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        result = get_pupil_center(frame)

        if result is not None:

            cx, cy, area = result

            positions.append((cx, cy))

            areas.append(area)

            frame_numbers.append(frame_index)

        frame_index += 1

    cap.release()

    # Require at least two valid observations
    if len(positions) < 2:

        print("Insufficient valid frames:", mask_path)
        return None

    positions = np.asarray(positions, dtype=float)

    areas = np.asarray(areas, dtype=float)

    frame_numbers = np.asarray(
        frame_numbers,
        dtype=float
    )

    x = positions[:, 0]

    y = positions[:, 1]

    # Actual timestamps
    times = frame_numbers / fps

    # =====================================================
    # 4. VELOCITY
    # =====================================================

    dx = np.diff(x)

    dy = np.diff(y)

    dt = np.diff(times)

    frame_gaps = np.diff(frame_numbers)

    distances = np.sqrt(dx**2 + dy**2)

    # Only use consecutive valid frames.
    # This avoids misleading speeds across missing frames.
    valid_intervals = (
        (frame_gaps == 1) &
        (dt > 0)
    )

    if not np.any(valid_intervals):

        print("No consecutive valid frames:", mask_path)
        return None

    velocity = (
        distances[valid_intervals] /
        dt[valid_intervals]
    )

    valid_dt = dt[valid_intervals]

    mean_velocity = float(np.mean(velocity))

    peak_velocity = float(np.max(velocity))

    # =====================================================
    # 5. ACCELERATION
    # =====================================================

    if len(velocity) >= 2:

        velocity_time = (
            times[:-1][valid_intervals] +
            times[1:][valid_intervals]
        ) / 2

        acceleration_dt = np.diff(velocity_time)

        valid_acceleration = acceleration_dt > 0

        if np.any(valid_acceleration):

            acceleration = (
                np.diff(velocity)[valid_acceleration] /
                acceleration_dt[valid_acceleration]
            )

            mean_acceleration = float(
                np.mean(np.abs(acceleration))
            )

            peak_acceleration = float(
                np.max(np.abs(acceleration))
            )

        else:

            mean_acceleration = 0.0
            peak_acceleration = 0.0

    else:

        mean_acceleration = 0.0
        peak_acceleration = 0.0

    # =====================================================
    # 6. AMPLITUDE
    # =====================================================

    amplitude_x = float(np.max(x) - np.min(x))

    amplitude_y = float(np.max(y) - np.min(y))

    total_amplitude = float(
        np.sum(distances[valid_intervals])
    )

    # =====================================================
    # 7. DISPERSION
    # =====================================================

    dispersion_x = float(np.std(x))

    dispersion_y = float(np.std(y))

    dispersion = float(
        np.sqrt(dispersion_x**2 + dispersion_y**2)
    )

    # =====================================================
    # 8. PUPIL AREA
    # =====================================================

    mean_pupil_area = float(np.mean(areas))

    max_pupil_area = float(np.max(areas))

    min_pupil_area = float(np.min(areas))

    # =====================================================
    # 9. MOVEMENT DURATION
    # =====================================================

    active_intervals = (
        velocity > MOVEMENT_THRESHOLD
    )

    movement_duration = float(
        np.sum(valid_dt[active_intervals])
    )

    total_duration = float(frame_index / fps)

    # =====================================================
    # 10. RETURN FEATURES
    # =====================================================

    features = {

        "pupil_x": float(np.mean(x)),

        "pupil_y": float(np.mean(y)),

        "mean_velocity": mean_velocity,

        "peak_velocity": peak_velocity,

        "mean_acceleration": mean_acceleration,

        "peak_acceleration": peak_acceleration,

        "amplitude_x": amplitude_x,

        "amplitude_y": amplitude_y,

        "total_amplitude": total_amplitude,

        "dispersion_x": dispersion_x,

        "dispersion_y": dispersion_y,

        "dispersion": dispersion,

        "mean_pupil_area": mean_pupil_area,

        "max_pupil_area": max_pupil_area,

        "min_pupil_area": min_pupil_area,

        "movement_duration": movement_duration,

        "total_duration": total_duration,

        "fps": float(fps),

        "valid_frames": int(len(positions)),

        "total_frames": int(frame_index),

        "missing_frames": int(
            frame_index - len(positions)
        )
    }

    return features


# =========================================================
# 11. FIND FILES WITHOUT DEPENDING ON CAPITALIZATION
# =========================================================

def find_file(folder, filename):

    if not folder.exists():
        return None

    for file in folder.iterdir():

        if (
            file.is_file()
            and file.name.lower() == filename.lower()
        ):
            return file

    return None


# =========================================================
# 12. SAVE CHECKPOINT
# =========================================================

def save_checkpoint(rows):

    if not rows:
        return

    df = pd.DataFrame(rows)

    # Write temporary file first
    df.to_csv(
        TEMP_CSV,
        index=False
    )

    # Replace previous checkpoint safely
    os.replace(
        TEMP_CSV,
        OUTPUT_CSV
    )

    print(
        "\n[CHECKPOINT SAVED]",
        len(df),
        "recordings saved."
    )


# =========================================================
# 13. LOAD PREVIOUS PROGRESS
# =========================================================

def load_previous_progress():

    if not OUTPUT_CSV.exists():

        print("No previous checkpoint found.")
        return [], set()

    try:

        df = pd.read_csv(OUTPUT_CSV)

        required_columns = {
            "recording_id",
            "class_name",
            "label"
        }

        if not required_columns.issubset(df.columns):

            print(
                "Existing CSV has an incompatible format."
            )

            print(
                "Starting a fresh extraction."
            )

            return [], set()

        rows = df.to_dict("records")

        completed = set()

        for row in rows:

            completed.add(
                (
                    str(row["class_name"]),
                    str(row["recording_id"])
                )
            )

        print("\nPrevious progress loaded.")

        print("Already processed:", len(completed))

        return rows, completed

    except Exception as error:

        print("Could not load previous progress:", error)

        print("Starting a fresh extraction.")

        return [], set()


# =========================================================
# 14. CREATE FEATURE DATASET
# =========================================================

def create_dataset():

    rows, completed = load_previous_progress()

    new_count = 0

    skipped = 0

    try:

        for class_folder, label in CLASSES.items():

            class_dir = RAW_DIR / class_folder

            print("\n" + "=" * 60)

            print("PROCESSING:", class_folder)

            print("=" * 60)

            if not class_dir.exists():

                print("Dataset folder missing:", class_dir)
                continue

            # Find pupil.mp4 in every nested recording folder
            pupil_files = sorted(
                path for path in class_dir.rglob("*")
                if path.is_file()
                and path.name.lower() == "pupil.mp4"
            )

            print("Pupil videos found:", len(pupil_files))

            for index, mask_path in enumerate(
                pupil_files,
                start=1
            ):

                recording_dir = mask_path.parent

                recording_id = recording_dir.name

                key = (
                    class_folder,
                    recording_id
                )

                # Skip previously completed recordings
                if key in completed:

                    continue

                print(
                    f"\n[{index}/{len(pupil_files)}] "
                    f"Processing: {recording_id}"
                )

                # Find corresponding original video
                video_path = find_file(
                    recording_dir,
                    "eye.mp4"
                )

                if video_path is None:

                    print("Original eye.mp4 not found.")

                    skipped += 1
                    continue

                # Extract numerical features
                features = extract_video_features(
                    mask_path
                )

                if features is None:

                    skipped += 1
                    continue

                # Add metadata
                features["recording_id"] = recording_id

                features["video_id"] = video_path.name

                features["mask_id"] = mask_path.name

                features["class_name"] = class_folder

                features["label"] = label

                rows.append(features)

                completed.add(key)

                new_count += 1

                print("Successfully processed:", recording_id)

                # Save every 25 new recordings
                if new_count % SAVE_INTERVAL == 0:

                    save_checkpoint(rows)

        # Save all remaining records
        save_checkpoint(rows)

        print("\n" + "=" * 60)

        print("FEATURE EXTRACTION COMPLETED")

        print("=" * 60)

        print("Total processed recordings:", len(rows))

        print("New recordings processed:", new_count)

        print("Skipped recordings this run:", skipped)

        if rows:

            df = pd.DataFrame(rows)

            print("\nClass distribution:")

            print(df["class_name"].value_counts())

            print("\nFirst five records:")

            print(df.head())

            print("\nFinal CSV location:")

            print(OUTPUT_CSV)

    except KeyboardInterrupt:

        print("\n\nPROCESS INTERRUPTED BY USER.")

        print("Saving current progress...")

        save_checkpoint(rows)

        print("Progress saved successfully.")

        print("Run the same command again to resume.")

    except Exception as error:

        print("\nUNEXPECTED ERROR:", error)

        print("Saving completed recordings...")

        save_checkpoint(rows)

        raise


# =========================================================
# 15. MAIN
# =========================================================

if __name__ == "__main__":

    print("=" * 60)

    print("NEUROGAZE - FEATURE EXTRACTION")

    print("=" * 60)

    print("Project directory:", PROJECT_DIR)

    print("Dataset directory:", RAW_DIR)

    print("Output file:", OUTPUT_CSV)

    create_dataset()
