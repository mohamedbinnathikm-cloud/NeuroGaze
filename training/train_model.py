
import pandas as pd
import numpy as np
import joblib

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GroupShuffleSplit

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_DIR / "dataset" / "processed" / "features.csv"
)

MODEL_DIR = PROJECT_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "neurogaze_model.pkl"

IMPORTANCE_PATH = MODEL_DIR / "feature_importance.csv"

CONFUSION_PATH = MODEL_DIR / "confusion_matrix.png"

# ==========================================================
# 2. CONFIGURATION
# ==========================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

MOVEMENT_THRESHOLD = 5.0

GROUP_COLUMN = None

# ==========================================================
# 3. CLASS LABELS
# ==========================================================

CLASS_NAMES = {
    0: "Normal",
    1: "Hypometria",
    2: "Hypermetria"
}

# ==========================================================
# 4. SELECT FEATURES
# ==========================================================

FEATURE_COLUMNS = [

    "pupil_x",

    "pupil_y",

    "mean_velocity",

    "peak_velocity",

    "mean_acceleration",

    "peak_acceleration",

    "amplitude_x",

    "amplitude_y",

    "total_amplitude",

    "dispersion_x",

    "dispersion_y",

    "dispersion",

    "mean_pupil_area",

    "max_pupil_area",

    "min_pupil_area",

    "movement_duration",

    "total_duration",

    "fps",

    "valid_frames",

    "total_frames",

    "missing_frames"
]

TARGET_COLUMN = "label"


# ==========================================================
# 5. LOAD DATASET
# ==========================================================

def load_dataset():

    print("\nLoading NeuroGaze dataset...")

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    print("Dataset loaded successfully.")

    print("Total recordings:", len(df))

    print("Total columns:", len(df.columns))

    # Check required columns
    required_columns = (
        FEATURE_COLUMNS + [TARGET_COLUMN]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns in CSV: {missing_columns}"
        )

    return df


# ==========================================================
# 6. DATA PREPROCESSING
# ==========================================================

def preprocess_dataset(df):

    print("\nPreprocessing dataset...")

    # Keep only rows with valid labels
    df = df.dropna(
        subset=[TARGET_COLUMN]
    ).copy()

    # Convert labels to integers
    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce"
    )

    df = df.dropna(
        subset=[TARGET_COLUMN]
    ).copy()

    df[TARGET_COLUMN] = (
        df[TARGET_COLUMN].astype(int)
    )

    # Validate labels
    valid_labels = set(CLASS_NAMES.keys())

    actual_labels = set(df[TARGET_COLUMN].unique())

    if not actual_labels.issubset(valid_labels):

        raise ValueError(
            f"Unexpected class labels: {actual_labels}"
        )

    # Convert features to numerical values
    X = df[FEATURE_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Replace infinite values with missing values
    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    y = df[TARGET_COLUMN]

    # Remove columns that contain no usable values
    empty_columns = X.columns[
        X.notna().sum() == 0
    ].tolist()

    if empty_columns:

        raise ValueError(
            f"Features contain no valid values: {empty_columns}"
        )

    # Remove recordings with no valid feature measurements
    valid_rows = X.notna().any(axis=1)

    X = X.loc[valid_rows]

    y = y.loc[valid_rows]

    df = df.loc[valid_rows].copy()

    print("Usable recordings:", len(X))

    print("\nClass distribution:")

    print(
        y.map(CLASS_NAMES).value_counts()
    )

    if set(y.unique()) != set(CLASS_NAMES.keys()):

        raise ValueError(
            "All three classes must be present "
            "before training."
        )

    return X, y, df


# ==========================================================
# 7. SPLIT DATASET
# ==========================================================

def split_dataset(X, y, df):

    print("\nSplitting dataset...")

    # Research-quality option:
    # Split by participant/group if verified IDs exist.
    if GROUP_COLUMN is not None:

        if GROUP_COLUMN not in df.columns:

            raise ValueError(
                f"Group column not found: {GROUP_COLUMN}"
            )

        groups = df[GROUP_COLUMN]

        if groups.isna().any():

            raise ValueError(
                "Group IDs contain missing values."
            )

        if groups.nunique() < 2:

            raise ValueError(
                "At least two independent groups are required."
            )

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE
        )

        train_idx, test_idx = next(
            splitter.split(X, y, groups)
        )

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Make sure all classes occur in both sets
        if (
            set(y_train.unique()) != set(CLASS_NAMES.keys())
            or set(y_test.unique()) != set(CLASS_NAMES.keys())
        ):

            raise ValueError(
                "Group split does not contain all three "
                "classes in both sets. Review the group IDs "
                "and choose an appropriate split."
            )

        print("Using group-independent split.")

    else:

        # Initial exploratory split.
        # This is not participant-independent evaluation.
        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE,
                stratify=y
            )
        )

        print(
            "Using stratified random split."
        )

        print(
            "WARNING: This is an exploratory split, "
            "not a participant-independent test."
        )

    print("Training recordings:", len(X_train))

    print("Testing recordings:", len(X_test))

    return X_train, X_test, y_train, y_test


# ==========================================================
# 8. BUILD RANDOM FOREST MODEL
# ==========================================================

def build_model():

    print("\nBuilding Random Forest model...")

    model = Pipeline([

        # Fill missing feature values using training medians
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        # Random Forest classifier
        (
            "classifier",
            RandomForestClassifier(

                n_estimators=300,

                max_depth=None,

                min_samples_split=2,

                min_samples_leaf=1,

                class_weight="balanced",

                random_state=RANDOM_STATE,

                n_jobs=-1
            )
        )
    ])

    return model


# ==========================================================
# 9. TRAIN MODEL
# ==========================================================

def train_model(model, X_train, y_train):

    print("\nTraining Random Forest...")

    model.fit(
        X_train,
        y_train
    )

    print("Training completed successfully.")

    return model


# ==========================================================
# 10. EVALUATE MODEL
# ==========================================================

def evaluate_model(model, X_test, y_test):

    print("\nEvaluating model...")

    predictions = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\nAccuracy:", round(accuracy, 4))

    # Classification report
    print("\nClassification Report:\n")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=[
                CLASS_NAMES[0],
                CLASS_NAMES[1],
                CLASS_NAMES[2]
            ],
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1, 2]
    )

    print("\nConfusion Matrix:\n")

    print(cm)

    # Plot confusion matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            CLASS_NAMES[0],
            CLASS_NAMES[1],
            CLASS_NAMES[2]
        ]
    )

    display.plot(
        cmap="Blues",
        values_format="d"
    )

    plt.title(
        "NeuroGaze - Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        CONFUSION_PATH,
        dpi=300
    )

    plt.close()

    print(
        "\nConfusion matrix saved:",
        CONFUSION_PATH
    )

    return predictions


# ==========================================================
# 11. FEATURE IMPORTANCE
# ==========================================================

def calculate_feature_importance(model):

    print("\nCalculating feature importance...")

    classifier = model.named_steps["classifier"]

    importance = classifier.feature_importances_

    importance_df = pd.DataFrame({

        "feature": FEATURE_COLUMNS,

        "importance": importance

    })

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False
    )

    importance_df.to_csv(
        IMPORTANCE_PATH,
        index=False
    )

    print("\nTop 10 important features:\n")

    print(
        importance_df.head(10).to_string(index=False)
    )

    print(
        "\nFeature importance saved:",
        IMPORTANCE_PATH
    )


# ==========================================================
# 12. SAVE TRAINED MODEL
# ==========================================================

def save_model(model):

    print("\nSaving trained model...")

    model_bundle = {

        "model": model,

        "feature_columns": FEATURE_COLUMNS,

        "class_names": CLASS_NAMES,

        "movement_threshold": MOVEMENT_THRESHOLD,

        "model_name": "Random Forest",

        "random_state": RANDOM_STATE

    }

    joblib.dump(
        model_bundle,
        MODEL_PATH
    )

    print(
        "Model saved successfully:",
        MODEL_PATH
    )


# ==========================================================
# 13. MAIN FUNCTION
# ==========================================================

def main():

    print("=" * 60)

    print("NEUROGAZE - MACHINE LEARNING TRAINING")

    print("=" * 60)

    # Load
    df = load_dataset()

    # Preprocess
    X, y, df = preprocess_dataset(df)

    # Split
    X_train, X_test, y_train, y_test = (
        split_dataset(X, y, df)
    )

    # Build
    model = build_model()

    # Train
    model = train_model(
        model,
        X_train,
        y_train
    )

    # Evaluate
    evaluate_model(
        model,
        X_test,
        y_test
    )

    # Feature importance
    calculate_feature_importance(model)

    # Save
    save_model(model)

    print("\n" + "=" * 60)

    print("NEUROGAZE MODEL TRAINING COMPLETED")

    print("=" * 60)


if __name__ == "__main__":

    main()
