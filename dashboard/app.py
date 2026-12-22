
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "neurogaze_model.pkl"

DATA_PATH = PROJECT_DIR / "dataset" / "processed" / "features.csv"

IMPORTANCE_PATH = PROJECT_DIR / "models" / "feature_importance.csv"

CONFUSION_PATH = PROJECT_DIR / "models" / "confusion_matrix.png"

WEBCAM_PATH = PROJECT_DIR / "dataset" / "processed" / "webcam_iris_tracking.csv"


# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="NeuroGaze Dashboard",
    page_icon="👁️",
    layout="wide"
)

st.title("👁️ NeuroGaze")
st.subheader("AI-Powered Eye Movement Analysis")

st.markdown(
    "Analyze eye movement patterns and explore "
    "machine-learning predictions."
)


# =====================================================
# 3. LOAD MODEL AND DATASET
# =====================================================

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():

    return pd.read_csv(DATA_PATH)


if not MODEL_PATH.exists():

    st.error("Trained model not found. Train your model first.")
    st.stop()


if not DATA_PATH.exists():

    st.error("Feature dataset not found. Run feature extraction first.")
    st.stop()


try:

    saved = load_model()

    model = saved["model"]

    feature_columns = saved["feature_columns"]

    class_names = saved.get(
        "class_names",
        {
            0: "Normal",
            1: "Hypometria",
            2: "Hypermetria"
        }
    )

    df = load_dataset()

except Exception as e:

    st.error(f"Unable to load project data: {e}")
    st.stop()


# =====================================================
# 4. DATA PREPARATION
# =====================================================

if "label" not in df.columns:

    st.error("The dataset does not contain a label column.")
    st.stop()


df["label"] = pd.to_numeric(
    df["label"],
    errors="coerce"
)

df = df.dropna(subset=["label"])

df["label"] = df["label"].astype(int)

class_counts = df["label"].value_counts()

normal_count = int(class_counts.get(0, 0))
hypo_count = int(class_counts.get(1, 0))
hyper_count = int(class_counts.get(2, 0))

total_videos = len(df)


# =====================================================
# 5. DASHBOARD METRICS
# =====================================================

st.divider()

st.header("Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Videos",
    total_videos
)

c2.metric(
    "Normal",
    normal_count
)

c3.metric(
    "Hypometria",
    hypo_count
)

c4.metric(
    "Hypermetria",
    hyper_count
)


# =====================================================
# 6. CLASS DISTRIBUTION
# =====================================================

st.divider()

st.header("Eye Movement Class Distribution")

distribution = pd.DataFrame({
    "Class": [
        "Normal",
        "Hypometria",
        "Hypermetria"
    ],
    "Videos": [
        normal_count,
        hypo_count,
        hyper_count
    ]
})

col1, col2 = st.columns(2)

with col1:

    st.bar_chart(
        distribution.set_index("Class")
    )

with col2:

    st.dataframe(
        distribution,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 7. EYE MOVEMENT FEATURE ANALYSIS
# =====================================================

st.divider()

st.header("Eye Movement Feature Analysis")

available_features = [
    column
    for column in feature_columns
    if column in df.columns
]

if available_features:

    selected_feature = st.selectbox(
        "Select a feature",
        available_features
    )

    st.subheader(f"{selected_feature} by Class")

    chart_data = df.groupby("label")[selected_feature].mean()

    chart_data.index = [
        class_names.get(int(label), str(label))
        for label in chart_data.index
    ]

    st.bar_chart(chart_data)

else:

    st.warning("No matching feature columns found.")


# =====================================================
# 8. FEATURE IMPORTANCE
# =====================================================

st.divider()

st.header("Random Forest Feature Importance")

if IMPORTANCE_PATH.exists():

    importance_df = pd.read_csv(IMPORTANCE_PATH)

    if {"feature", "importance"}.issubset(importance_df.columns):

        importance_df = importance_df.sort_values(
            "importance",
            ascending=False
        )

        st.bar_chart(
            importance_df.set_index("feature")["importance"].head(15)
        )

        st.dataframe(
            importance_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "Expected columns 'feature' and 'importance' "
            "in feature_importance.csv."
        )

else:

    st.info("Feature importance file is not available yet.")


# =====================================================
# 9. CONFUSION MATRIX
# =====================================================

st.divider()

st.header("Model Evaluation")

if CONFUSION_PATH.exists():

    st.image(
        str(CONFUSION_PATH),
        caption="Random Forest Confusion Matrix",
        use_container_width=True
    )

else:

    st.info("Confusion matrix image is not available.")


# =====================================================
# 10. MANUAL MODEL PREDICTION
# =====================================================

st.divider()

st.header("Test Model Prediction")

st.write(
    "Enter eye movement features to test the trained model. "
    "These values are for experimentation, not clinical diagnosis."
)

# Use dataset medians as initial input values
defaults = {}

for feature in feature_columns:

    if feature in df.columns:

        values = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

        median = values.median()

        defaults[feature] = (
            float(median)
            if pd.notna(median)
            else 0.0
        )

    else:

        defaults[feature] = 0.0


with st.form("prediction_form"):

    input_values = {}

    columns = st.columns(3)

    for i, feature in enumerate(feature_columns):

        with columns[i % 3]:

            input_values[feature] = st.number_input(
                feature,
                value=defaults[feature],
                format="%.5f",
                key=f"input_{feature}"
            )

    submitted = st.form_submit_button(
        "Predict Eye Movement Class"
    )


if submitted:

    input_df = pd.DataFrame(
        [input_values],
        columns=feature_columns
    )

    try:

        prediction = int(model.predict(input_df)[0])

        prediction_name = class_names.get(
            prediction,
            str(prediction)
        )

        st.subheader("Prediction Result")

        st.success(
            f"Predicted Class: {prediction_name}"
        )

        # Display probabilities if supported
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            probability_df = pd.DataFrame({
                "Class": [
                    class_names.get(int(label), str(label))
                    for label in model.classes_
                ],
                "Probability": probabilities
            })

            st.write("Prediction Probabilities")

            st.bar_chart(
                probability_df.set_index("Class")
            )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# =====================================================
# 11. WEBCAM TRACKING VISUALIZATION
# =====================================================

st.divider()

st.header("Live Webcam Tracking Data")

if WEBCAM_PATH.exists():

    webcam_df = pd.read_csv(WEBCAM_PATH)

    if not webcam_df.empty:

        st.metric(
            "Recorded Frames",
            len(webcam_df)
        )

        detected_df = webcam_df[
            webcam_df["face_detected"] == 1
        ].copy()

        if not detected_df.empty:

            for column in [
                "timestamp_ms",
                "iris_a_x",
                "iris_a_y",
                "iris_b_x",
                "iris_b_y"
            ]:

                detected_df[column] = pd.to_numeric(
                    detected_df[column],
                    errors="coerce"
                )

            detected_df = detected_df.dropna(
                subset=[
                    "timestamp_ms",
                    "iris_a_x",
                    "iris_a_y",
                    "iris_b_x",
                    "iris_b_y"
                ]
            )

            st.subheader("Iris Horizontal Movement")

            horizontal = detected_df.set_index("timestamp_ms")[
                ["iris_a_x", "iris_b_x"]
            ]

            st.line_chart(horizontal)

            st.subheader("Iris Vertical Movement")

            vertical = detected_df.set_index("timestamp_ms")[
                ["iris_a_y", "iris_b_y"]
            ]

            st.line_chart(vertical)

        else:

            st.warning("No valid face-tracking frames found.")

    else:

        st.warning("Webcam tracking CSV is empty.")

else:

    st.info(
        "Run webcam_tracking.py to generate webcam tracking data."
    )


# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.caption(
    "NeuroGaze | AI-Powered Eye Movement Analysis | "
    "Research and educational prototype. Not a medical diagnostic tool."
)
