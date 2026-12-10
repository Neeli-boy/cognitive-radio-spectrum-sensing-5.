
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import sklearn


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Cognitive Radio | Spectrum Sensing",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "tuned_random_forest.pkl"
DATASET_PATH = BASE_DIR / "dataset.csv"

FEATURES = [
    "Power",
    "Autocorr skew",
    "Autocorr kurt"
]

TARGET = "Signal presence (any)"


# ============================================================
# DASHBOARD DESIGN
# ============================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #071426, #0b1d35);
}

header {
    visibility: hidden;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #eaf2ff !important;
}

p, label {
    color: #c5d4e8;
}

div[data-testid="stMetric"] {
    background: #112943;
    border: 1px solid #23466b;
    padding: 16px;
    border-radius: 13px;
}

div[data-testid="stMetricValue"] {
    color: #35c9ff;
}

.stButton > button {
    background: linear-gradient(90deg, #087bce, #13b8c9);
    color: white;
    border: 0;
    border-radius: 10px;
    min-height: 2.8em;
    font-weight: 700;
}

div[data-testid="stSidebar"] {
    background: #09182a;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<h1 style="text-align:center;color:#35c9ff;">
📡 COGNITIVE RADIO
</h1>

<h3 style="text-align:center;font-weight:400;">
AI-Based Spectrum Sensing Dashboard
</h3>

<p style="text-align:center;color:#91a9c4;">
Random Forest Classification | Dataset-Based Testing
</p>
""", unsafe_allow_html=True)


# ============================================================
# QUICK CONCEPTS POPUP
# ============================================================

with st.popover("ⓘ QUICK CONCEPTS"):

    st.markdown("### Project Concepts")

    st.markdown("""
    **Cognitive Radio**  
    An intelligent radio system that adapts to its wireless environment.

    ---

    **Spectrum Sensing**  
    Detecting whether a wireless channel is occupied or vacant.

    ---

    **Random Forest**  
    A machine learning algorithm that combines multiple decision trees to make a prediction.

    ---

    **Power**  
    Represents the power level of the observed signal.

    ---

    **Autocorrelation**  
    Measures the similarity between a signal and a time-shifted version of itself.

    ---

    **Skewness**  
    Measures the asymmetry of a data distribution.

    ---

    **Kurtosis**  
    Describes the tail heaviness of a data distribution relative to a normal distribution.

    ---

    **Classification**  
    Assigning input data to a category, such as Signal Present or Signal Absent.
    """)

st.divider()


# ============================================================
# FILE VALIDATION
# ============================================================

def check_file(path, description):

    if not path.is_file():

        st.error(f"{description} not found: {path.name}")

        st.write("Expected directory:")
        st.code(str(BASE_DIR))

        st.write("Files currently visible:")

        try:
            st.code("\n".join(
                sorted(file.name for file in BASE_DIR.iterdir())
            ))

        except Exception as error:
            st.error(str(error))

        st.stop()


check_file(MODEL_PATH, "Trained model")
check_file(DATASET_PATH, "Dataset")


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model(model_path, modified_time):

    return joblib.load(model_path)


try:

    model = load_model(
        str(MODEL_PATH),
        MODEL_PATH.stat().st_mtime
    )

except Exception as error:

    st.error("Unable to load the trained Random Forest model.")

    st.write(
        "Current scikit-learn version:",
        sklearn.__version__
    )

    st.exception(error)

    st.warning(
        "Ensure the deployment environment uses the same "
        "scikit-learn version used to train and save the model."
    )

    st.stop()


# ============================================================
# LOAD DATASET
# ============================================================

@st.cache_data
def load_dataset(dataset_path, modified_time):

    data = pd.read_csv(dataset_path)

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing dataset columns: "
            + ", ".join(missing_columns)
        )

    data = data[required_columns].copy()

    for column in required_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    data = data.dropna(
        subset=required_columns
    ).reset_index(drop=True)

    if data.empty:

        raise ValueError(
            "The dataset contains no valid rows."
        )

    invalid_labels = sorted(
        set(data[TARGET].unique()) - {0, 1}
    )

    if invalid_labels:

        raise ValueError(
            f"Unexpected target labels: {invalid_labels}. "
            "Expected labels 0 and 1."
        )

    data[TARGET] = data[TARGET].astype(int)

    return data


try:

    dataset = load_dataset(
        str(DATASET_PATH),
        DATASET_PATH.stat().st_mtime
    )

except Exception as error:

    st.error("Unable to load or validate the dataset.")
    st.exception(error)
    st.stop()


# ============================================================
# MODEL INPUT VALIDATION
# ============================================================

if (
    hasattr(model, "n_features_in_")
    and model.n_features_in_ != len(FEATURES)
):

    st.error(
        f"The model expects {model.n_features_in_} features, "
        f"but the dashboard supplies {len(FEATURES)}."
    )

    st.stop()


# ============================================================
# RANDOM DATASET SAMPLE FUNCTIONS
# ============================================================

def select_random_samples(number=20):

    return dataset.sample(
        n=min(number, len(dataset)),
        replace=False
    ).reset_index(drop=True)


if "sample_batch" not in st.session_state:

    st.session_state.sample_batch = select_random_samples(20)


if "sample_index" not in st.session_state:

    st.session_state.sample_index = 0


if "batch_number" not in st.session_state:

    st.session_state.batch_number = 1


if "prediction_result" not in st.session_state:

    st.session_state.prediction_result = None


def previous_sample():

    if st.session_state.sample_index > 0:

        st.session_state.sample_index -= 1

        st.session_state.prediction_result = None


def next_sample():

    if (
        st.session_state.sample_index
        < len(st.session_state.sample_batch) - 1
    ):

        st.session_state.sample_index += 1

        st.session_state.prediction_result = None


def new_random_batch():

    st.session_state.sample_batch = select_random_samples(20)

    st.session_state.sample_index = 0

    st.session_state.batch_number += 1

    st.session_state.prediction_result = None


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 📡 SYSTEM PANEL")

    st.success("Random Forest Model Loaded")

    st.write("**Algorithm:** Tuned Random Forest")

    st.write("**Input Features:** 3")

    st.write("**Output Classes:** 2")

    st.divider()

    st.markdown("### DETECTION CLASSES")

    st.markdown("🟢 **Class 1 — Signal Present**")

    st.caption("Channel classified as occupied")

    st.markdown("🔵 **Class 0 — Signal Absent**")

    st.caption("Channel classified as vacant")

    st.divider()

    st.markdown("### DATASET INFORMATION")

    st.metric(
        "Usable Dataset Rows",
        f"{len(dataset):,}"
    )


# ============================================================
# DATASET OVERVIEW
# ============================================================

st.markdown("## 📊 DATASET OVERVIEW")

class_counts = dataset[TARGET].value_counts()

absent_count = int(class_counts.get(0, 0))

present_count = int(class_counts.get(1, 0))

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Samples",
    f"{len(dataset):,}"
)

col2.metric(
    "Signal Absent",
    f"{absent_count:,}"
)

col3.metric(
    "Signal Present",
    f"{present_count:,}"
)


# ============================================================
# TESTING MODE
# ============================================================

st.divider()

st.markdown("## ⚙️ SPECTRUM TESTING")

mode = st.radio(
    "Select Testing Mode",
    [
        "Random Dataset Testing",
        "Manual Input"
    ],
    horizontal=True
)

actual_label = None


# ============================================================
# RANDOM DATASET TESTING
# ============================================================

if mode == "Random Dataset Testing":

    st.info(
        "Testing uses randomly selected actual rows from "
        "your original dataset. The target label is kept "
        "separate and is not passed to the model."
    )

    batch = st.session_state.sample_batch

    index = st.session_state.sample_index

    left, middle, right = st.columns([1, 2, 1])

    with left:

        st.button(
            "⬅ PREVIOUS",
            on_click=previous_sample,
            disabled=(index == 0),
            use_container_width=True
        )

    with middle:

        st.markdown(
            f"<h3 style='text-align:center;'>"
            f"SAMPLE {index + 1} / {len(batch)}"
            f"</h3>",
            unsafe_allow_html=True
        )

    with right:

        st.button(
            "NEXT ➡",
            on_click=next_sample,
            disabled=(index == len(batch) - 1),
            use_container_width=True
        )

    st.progress(
        (index + 1) / len(batch)
    )

    st.button(
        "🔄 SELECT 20 NEW RANDOM ROWS",
        on_click=new_random_batch,
        use_container_width=True
    )

    st.caption(
        f"Random Batch #{st.session_state.batch_number}"
    )

    current = batch.iloc[index]

    power = float(current["Power"])

    skew = float(current["Autocorr skew"])

    kurt = float(current["Autocorr kurt"])

    actual_label = int(current[TARGET])

    col1, col2, col3 = st.columns(3)

    col1.metric("Power", f"{power:.6f}")

    col2.metric("Autocorr Skew", f"{skew:.6f}")

    col3.metric("Autocorr Kurt", f"{kurt:.6f}")


# ============================================================
# MANUAL INPUT
# ============================================================

else:

    st.caption(
        "Enter feature values manually. "
        "No actual dataset label is available for comparison."
    )

    col1, col2, col3 = st.columns(3)

    power = col1.number_input(
        "Power",
        value=-92.0,
        format="%.6f"
    )

    skew = col2.number_input(
        "Autocorr Skew",
        value=9.0,
        format="%.6f"
    )

    kurt = col3.number_input(
        "Autocorr Kurt",
        value=120.0,
        format="%.6f"
    )


# ============================================================
# PREDICTION
# ============================================================

st.divider()

if st.button(
    "🚀 ANALYSE SPECTRUM",
    use_container_width=True
):

    input_data = pd.DataFrame(
        [[power, skew, kurt]],
        columns=FEATURES
    )

    try:

        prediction = int(
            model.predict(input_data)[0]
        )

        probabilities = {}

        if hasattr(model, "predict_proba"):

            probability_values = model.predict_proba(
                input_data
            )[0]

            for class_value, probability in zip(
                model.classes_,
                probability_values
            ):

                probabilities[int(class_value)] = (
                    float(probability) * 100
                )

        absent_probability = probabilities.get(
            0, np.nan
        )

        present_probability = probabilities.get(
            1, np.nan
        )

        confidence = (
            max(probabilities.values())
            if probabilities
            else np.nan
        )

        st.session_state.prediction_result = {

            "prediction": prediction,

            "actual": actual_label,

            "confidence": confidence,

            "absent_probability": absent_probability,

            "present_probability": present_probability,

            "features": {
                "Power": power,
                "Autocorr skew": skew,
                "Autocorr kurt": kurt
            }
        }

    except Exception as error:

        st.error("Prediction failed.")

        st.exception(error)


# ============================================================
# DISPLAY PREDICTION RESULT
# ============================================================

result = st.session_state.prediction_result

if result is not None:

    st.divider()

    st.markdown("## 🔍 SPECTRUM SENSING RESULT")

    prediction = result["prediction"]

    if prediction == 1:

        st.success(
            "🟢 SIGNAL PRESENT — CHANNEL OCCUPIED"
        )

    else:

        st.info(
            "🔵 SIGNAL ABSENT — CHANNEL VACANT"
        )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Model Prediction",
        "PRESENT" if prediction == 1 else "ABSENT"
    )

    col2.metric(
        "Model Confidence",
        (
            f"{result['confidence']:.2f}%"
            if np.isfinite(result["confidence"])
            else "N/A"
        )
    )

    col3.metric(
        "Signal Present Probability",
        (
            f"{result['present_probability']:.2f}%"
            if np.isfinite(result["present_probability"])
            else "N/A"
        )
    )

    # Actual label comparison

    if result["actual"] is not None:

        actual = int(result["actual"])

        correct = prediction == actual

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Actual Dataset Label",
            "PRESENT" if actual == 1 else "ABSENT"
        )

        col2.metric(
            "AI Prediction",
            "PRESENT" if prediction == 1 else "ABSENT"
        )

        col3.metric(
            "Comparison",
            "CORRECT" if correct else "INCORRECT"
        )

        if correct:

            st.success(
                "The model prediction matches the actual dataset label."
            )

        else:

            st.error(
                "The model prediction does not match the actual dataset label."
            )

        st.caption(
            "The actual label is used only for comparison. "
            "It is never passed into the prediction model."
        )

    else:

        st.caption(
            "Manual testing does not have an actual dataset label."
        )


    # ========================================================
    # PROBABILITY VISUALIZATION
    # ========================================================

    if (
        np.isfinite(result["absent_probability"])
        and np.isfinite(result["present_probability"])
    ):

        col1, col2 = st.columns(2)

        with col1:

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",

                    value=result["confidence"],

                    number={
                        "suffix": "%",
                        "font": {
                            "color": "white",
                            "size": 32
                        }
                    },

                    gauge={
                        "axis": {
                            "range": [0, 100]
                        },

                        "bar": {
                            "color": "#16c7d9"
                        },

                        "bgcolor": "#102640"
                    }
                )
            )

            gauge.update_layout(
                height=280,
                paper_bgcolor="#102640",
                font_color="white"
            )

            st.plotly_chart(
                gauge,
                use_container_width=True
            )

        with col2:

            probability_data = pd.DataFrame({

                "Class": [
                    "Signal Absent",
                    "Signal Present"
                ],

                "Probability": [
                    result["absent_probability"],
                    result["present_probability"]
                ]

            })

            figure = px.bar(
                probability_data,
                x="Class",
                y="Probability",
                color="Class",
                text="Probability",
                color_discrete_map={
                    "Signal Absent": "#35a7ff",
                    "Signal Present": "#16c784"
                }
            )

            figure.update_layout(
                height=280,
                paper_bgcolor="#102640",
                plot_bgcolor="#102640",
                font_color="white",
                yaxis_range=[0, 110],
                showlegend=False
            )

            st.plotly_chart(
                figure,
                use_container_width=True
            )


    # ========================================================
    # INPUT FEATURE TABLE
    # ========================================================

    st.markdown("### ANALYSED INPUT VALUES")

    feature_table = pd.DataFrame({

        "Feature": FEATURES,

        "Input Value": [
            result["features"][feature]
            for feature in FEATURES
        ]

    })

    st.dataframe(
        feature_table,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

st.divider()

st.markdown("## 🧠 MODEL FEATURE IMPORTANCE")

importance_model = (
    model.best_estimator_
    if hasattr(model, "best_estimator_")
    else model
)

if hasattr(importance_model, "feature_importances_"):

    importance_values = np.asarray(
        importance_model.feature_importances_,
        dtype=float
    )

    if len(importance_values) == len(FEATURES):

        importance_data = pd.DataFrame({

            "Feature": FEATURES,

            "Importance (%)": importance_values * 100

        }).sort_values("Importance (%)")

        importance_figure = px.bar(
            importance_data,
            x="Importance (%)",
            y="Feature",
            orientation="h",
            text="Importance (%)"
        )

        importance_figure.update_traces(
            marker_color="#13b8c9"
        )

        importance_figure.update_layout(
            paper_bgcolor="#102640",
            plot_bgcolor="#102640",
            font_color="white",
            height=300
        )

        st.plotly_chart(
            importance_figure,
            use_container_width=True
        )

    else:

        st.warning(
            "Feature importance does not match the three input features."
        )

else:

    st.info(
        "Feature importance is not available in this saved model."
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown("""
<p style="text-align:center;color:#91a9c4;">
AI-Based Cognitive Radio Spectrum Sensing
</p>

<p style="text-align:center;color:#637f9d;font-size:12px;">
Tuned Random Forest | Dataset-Based Classification
<br>
This dashboard does not use live RF hardware or SDR measurements.
</p>
""", unsafe_allow_html=True)
