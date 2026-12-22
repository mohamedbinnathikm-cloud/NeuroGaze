
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Avoid Tkinter GUI/thread errors

import matplotlib.pyplot as plt
import pandas as pd


# =====================================================
# 1. PATH CONFIGURATION
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_DIR / "dataset" / "processed" / "features.csv"

IMPORTANCE_PATH = PROJECT_DIR / "models" / "feature_importance.csv"

OUTPUT_DIR = PROJECT_DIR / "visualization" / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. LOAD DATASET
# =====================================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Total recordings:", len(df))


# =====================================================
# 3. HORIZONTAL PUPIL MOVEMENT
# =====================================================

plt.figure(figsize=(10, 5))

plt.plot(df["amplitude_x"], label="Horizontal movement")

plt.title("Horizontal Pupil Movement")
plt.xlabel("Recording Number")
plt.ylabel("Horizontal Amplitude (pixels)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "horizontal_movement.png")
plt.close()


# =====================================================
# 4. VERTICAL PUPIL MOVEMENT
# =====================================================

plt.figure(figsize=(10, 5))

plt.plot(df["amplitude_y"], label="Vertical movement")

plt.title("Vertical Pupil Movement")
plt.xlabel("Recording Number")
plt.ylabel("Vertical Amplitude (pixels)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "vertical_movement.png")
plt.close()


# =====================================================
# 5. EYE VELOCITY
# =====================================================

plt.figure(figsize=(10, 5))

plt.plot(df["mean_velocity"], label="Mean velocity")

plt.title("Eye Velocity Analysis")
plt.xlabel("Recording Number")
plt.ylabel("Mean Velocity (pixels/second)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eye_velocity.png")
plt.close()


# =====================================================
# 6. EYE ACCELERATION
# =====================================================

plt.figure(figsize=(10, 5))

plt.plot(df["mean_acceleration"], label="Mean acceleration")

plt.title("Eye Acceleration Analysis")
plt.xlabel("Recording Number")
plt.ylabel("Mean Acceleration (pixels/second²)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "eye_acceleration.png")
plt.close()


# =====================================================
# 7. FEATURE IMPORTANCE
# =====================================================

if IMPORTANCE_PATH.exists():

    importance_df = pd.read_csv(IMPORTANCE_PATH)

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=True
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        importance_df["feature"],
        importance_df["importance"]
    )

    plt.title("NeuroGaze - Random Forest Feature Importance")
    plt.xlabel("Importance Score")
    plt.ylabel("Features")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importance.png")
    plt.close()

    print("Feature importance graph generated!")

else:
    print("Feature importance file not found.")
    print("Run the model training script first.")


# =====================================================
# 8. COMPLETION
# =====================================================

print("\nAll available visualizations generated!")

print("Output folder:", OUTPUT_DIR)
