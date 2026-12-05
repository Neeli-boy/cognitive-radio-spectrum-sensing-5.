
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Cognitive Radio | Spectrum Sensing",
    page_icon="📡",
    layout="wide"
)

FEATURES = ["Power", "Autocorr skew", "Autocorr kurt"]
TARGET = "Signal presence (any)"

FEATURE_RANGES = {
    "Power": (-93.964806, -79.491580),
    "Autocorr skew": (-0.438609, 10.767625),
    "Autocorr kurt": (1.503427, 144.319729)
}

# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load("tuned_random_forest.pkl")

model = load_model()

# =====================================================
# CUSTOM DESIGN
# =====================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071426, #0b1d35);
    color: #eaf2ff;
}

header {
    visibility: hidden;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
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
    padding: 18px;
    border-radius: 14px;
}

div[data-testid="stMetricValue"] {
    color: #35c9ff;
}

.stButton > button {
    background: linear-gradient(90deg, #087bce, #13b8c9);
    color: white;
    border: none;
    border-radius: 10px;
    height: 3em;
    font-weight: bold;
}

div[data-testid="stSidebar"] {
    background: #09182a;
}

div[data-testid="stFileUploader"] {
    background: #102640;
    border: 1px dashed #35a7ff;
    padding: 15px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<h1 style="text-align:center; color:#35c9ff !important;">
    📡 COGNITIVE RADIO
</h1>

<h3 style="text-align:center; font-weight:400;">
    AI-Based Spectrum Sensing Dashboard
</h3>

<p style="text-align:center; color:#91a9c4;">
    Automated Dataset Classification | Random Forest
</p>
""", unsafe_allow_html=True)

st.divider()

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 📡 SYSTEM PANEL")
    st.divider()

    st.success("Random Forest Model Loaded")

    st.write("**Algorithm:** Tuned Random Forest")
    st.write("**Features:** 3")
    st.write("**Classes:** 2")

    st.divider()

    st.markdown("### Detection Classes")
    st.markdown("🟢 Signal Present")
    st.caption("Class 1 — Channel Occupied")

    st.markdown("🔵 Signal Absent")
    st.caption("Class 0 — Channel Vacant")

    st.divider()

    st.markdown("### Input Features")
    for feature in FEATURES:
        st.caption(feature)

    st.divider()

    st.caption("Dataset-driven spectrum sensing prototype")

# =====================================================
# DATASET UPLOAD
# =====================================================

st.markdown("## 📂 Upload Spectrum Sensing Dataset")

st.write(
    "Upload your CSV dataset. The dashboard will automatically "
    "read the signal features and classify each sample."
)

uploaded_file = st.file_uploader(
    "Upload dataset.csv",
    type=["csv"],
    help="CSV must contain Power, Autocorr skew and Autocorr kurt."
)

if uploaded_file is None:

    st.info(
        "Upload your dataset CSV to begin automatic spectrum classification."
    )

    st.markdown("""
    **Required feature columns:**
    - Power
    - Autocorr skew
    - Autocorr kurt

    **Optional target column:**
    - Signal presence (any)
    """)

    st.stop()

# =====================================================
# READ DATASET
# =====================================================

try:
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file)

except Exception as e:
    st.error(f"Unable to read CSV file: {e}")
    st.stop()

# Check required features

missing_features = [
    feature for feature in FEATURES
    if feature not in df.columns
]

if missing_features:

    st.error(
        "Dataset is missing required columns: "
        + ", ".join(missing_features)
    )

    st.stop()

if df.empty:
    st.error("The uploaded dataset contains no samples.")
    st.stop()

# Check numeric values

for feature in FEATURES:
    df[feature] = pd.to_numeric(
        df[feature],
        errors="coerce"
    )

if df[FEATURES].isnull().any().any():

    st.error(
        "Some feature values are missing or non-numeric. "
        "Please upload a clean dataset."
    )

    st.stop()

# Check target if available

has_target = TARGET in df.columns

if has_target:

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    if df[TARGET].isnull().any():

        st.error("The target column contains missing or invalid values.")
        st.stop()

    if not df[TARGET].isin([0, 1]).all():

        st.error("Target values must be either 0 or 1.")
        st.stop()

# =====================================================
# RESET INDEX WHEN NEW FILE IS UPLOADED
# =====================================================

if "loaded_filename" not in st.session_state:
    st.session_state.loaded_filename = None

if "sample_index" not in st.session_state:
    st.session_state.sample_index = 0

if st.session_state.loaded_filename != uploaded_file.name:

    st.session_state.loaded_filename = uploaded_file.name
    st.session_state.sample_index = 0

# =====================================================
# DATASET INFORMATION
# =====================================================

st.divider()

st.markdown("## 📊 Dataset Overview")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric("Total Samples", f"{len(df):,}")

with c2:
    st.metric("Input Features", "3")

with c3:
    st.metric(
        "Target Labels",
        "Available" if has_target else "Not Available"
    )

if has_target:

    absent_count = int((df[TARGET] == 0).sum())
    present_count = int((df[TARGET] == 1).sum())

    st.markdown("### Dataset Class Distribution")

    class_df = pd.DataFrame({
        "Class": ["Signal Absent", "Signal Present"],
        "Samples": [absent_count, present_count]
    })

    class_fig = px.bar(
        class_df,
        x="Class",
        y="Samples",
        color="Class",
        color_discrete_map={
            "Signal Absent": "#35a7ff",
            "Signal Present": "#16c784"
        },
        text="Samples"
    )

    class_fig.update_layout(
        paper_bgcolor="#102640",
        plot_bgcolor="#102640",
        font_color="white",
        showlegend=False,
        height=300
    )

    st.plotly_chart(
        class_fig,
        use_container_width=True
    )

# =====================================================
# SAMPLE NAVIGATION
# =====================================================

st.divider()

st.markdown("## 🎛️ AUTOMATED SPECTRUM CLASSIFICATION")

total_samples = len(df)

current_index = st.session_state.sample_index

# Navigation buttons

previous_col, position_col, next_col = st.columns([1, 2, 1])

with previous_col:

    if st.button(
        "⬅ PREVIOUS (−)",
        use_container_width=True,
        disabled=(current_index == 0)
    ):

        st.session_state.sample_index -= 1
        st.rerun()

with position_col:

    st.markdown(
        f"<h3 style='text-align:center;'>"
        f"SAMPLE {current_index + 1} / {total_samples}"
        f"</h3>",
        unsafe_allow_html=True
    )

with next_col:

    if st.button(
        "NEXT (+) ➡",
        use_container_width=True,
        disabled=(current_index == total_samples - 1)
    ):

        st.session_state.sample_index += 1
        st.rerun()

# Progress bar

progress = (current_index + 1) / total_samples

st.progress(progress)

# =====================================================
# GET CURRENT SAMPLE
# =====================================================

sample = df.iloc[current_index]

input_data = pd.DataFrame(
    [[
        sample["Power"],
        sample["Autocorr skew"],
        sample["Autocorr kurt"]
    ]],
    columns=FEATURES
)

# =====================================================
# MODEL PREDICTION
# =====================================================

prediction = int(model.predict(input_data)[0])

probabilities = model.predict_proba(input_data)[0]

classes = list(model.classes_)

absent_probability = (
    float(probabilities[classes.index(0)]) * 100
)

present_probability = (
    float(probabilities[classes.index(1)]) * 100
)

confidence = max(
    absent_probability,
    present_probability
)

# =====================================================
# FEATURE DISPLAY
# =====================================================

st.markdown("### 📡 Current Sample Features")

f1, f2, f3 = st.columns(3)

with f1:
    st.metric(
        "Power",
        f"{sample['Power']:.4f}"
    )

with f2:
    st.metric(
        "Autocorr Skew",
        f"{sample['Autocorr skew']:.4f}"
    )

with f3:
    st.metric(
        "Autocorr Kurtosis",
        f"{sample['Autocorr kurt']:.4f}"
    )

# =====================================================
# FEATURE RANGE VALIDATION
# =====================================================

out_of_range = []

for feature in FEATURES:

    low, high = FEATURE_RANGES[feature]

    value = float(sample[feature])

    if value < low or value > high:

        out_of_range.append(feature)

if out_of_range:

    st.warning(
        "This sample contains feature values outside the "
        "observed training ranges: "
        + ", ".join(out_of_range)
        + ". Treat the prediction cautiously."
    )

# =====================================================
# PREDICTION RESULT
# =====================================================

st.divider()

st.markdown("## 🔍 AI CLASSIFICATION RESULT")

if prediction == 1:

    st.markdown("""
    <div style="
        background:#123b35;
        border:1px solid #16c784;
        border-radius:15px;
        padding:25px;
        text-align:center;
    ">
        <h1 style="color:#16e69a !important;">
            🟢 SIGNAL PRESENT
        </h1>
        <h2>CHANNEL OCCUPIED</h2>
        <p>Random Forest classified this sample as signal present.</p>
    </div>
    """, unsafe_allow_html=True)

else:

    st.markdown("""
    <div style="
        background:#132d48;
        border:1px solid #35a7ff;
        border-radius:15px;
        padding:25px;
        text-align:center;
    ">
        <h1 style="color:#35a7ff !important;">
            🔵 SIGNAL ABSENT
        </h1>
        <h2>CHANNEL VACANT</h2>
        <p>Random Forest classified this sample as signal absent.</p>
    </div>
    """, unsafe_allow_html=True)

# =====================================================
# ACTUAL LABEL COMPARISON
# =====================================================

if has_target:

    actual = int(sample[TARGET])

    actual_text = (
        "SIGNAL PRESENT" if actual == 1
        else "SIGNAL ABSENT"
    )

    predicted_text = (
        "SIGNAL PRESENT" if prediction == 1
        else "SIGNAL ABSENT"
    )

    st.markdown("### 🎯 Prediction vs Actual Dataset Label")

    a1, a2, a3 = st.columns(3)

    with a1:
        st.metric("Actual Dataset Label", actual_text)

    with a2:
        st.metric("AI Prediction", predicted_text)

    with a3:

        if prediction == actual:
            st.success("CORRECT PREDICTION")
        else:
            st.error("INCORRECT PREDICTION")

# =====================================================
# METRICS
# =====================================================

st.markdown("")

m1, m2, m3 = st.columns(3)

with m1:
    st.metric(
        "Prediction",
        "PRESENT" if prediction == 1 else "ABSENT"
    )

with m2:
    st.metric(
        "Model Confidence",
        f"{confidence:.2f}%"
    )

with m3:
    st.metric(
        "Signal Present Probability",
        f"{present_probability:.2f}%"
    )

# =====================================================
# PROBABILITY CHARTS
# =====================================================

st.divider()

chart1, chart2 = st.columns(2)

with chart1:

    st.markdown("### 🎯 Prediction Confidence")

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence,
            number={
                "suffix": "%",
                "font": {
                    "color": "white",
                    "size": 35
                }
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": "white"
                },
                "bar": {
                    "color": "#16c7d9"
                },
                "bgcolor": "#102640",
                "borderwidth": 1,
                "bordercolor": "#244666"
            }
        )
    )

    gauge.update_layout(
        height=300,
        paper_bgcolor="#102640",
        font={"color": "white"}
    )

    st.plotly_chart(
        gauge,
        use_container_width=True
    )

with chart2:

    st.markdown("### 📈 Class Probability")

    probability_df = pd.DataFrame({
        "Class": [
            "Signal Absent",
            "Signal Present"
        ],
        "Probability": [
            absent_probability,
            present_probability
        ]
    })

    fig = px.bar(
        probability_df,
        x="Class",
        y="Probability",
        text=probability_df["Probability"].map(
            lambda x: f"{x:.2f}%"
        ),
        color="Class",
        color_discrete_map={
            "Signal Absent": "#35a7ff",
            "Signal Present": "#16c784"
        }
    )

    fig.update_layout(
        height=300,
        paper_bgcolor="#102640",
        plot_bgcolor="#102640",
        font_color="white",
        yaxis={
            "range": [0, 110],
            "title": "Probability (%)",
            "gridcolor": "#29445f"
        },
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

st.divider()

st.markdown("## 🧠 RANDOM FOREST FEATURE IMPORTANCE")

if hasattr(model, "feature_importances_"):

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    })

    importance_df["Importance (%)"] = (
        importance_df["Importance"] * 100
    )

    importance_fig = px.bar(
        importance_df.sort_values("Importance (%)"),
        x="Importance (%)",
        y="Feature",
        orientation="h",
        text=importance_df["Importance (%)"].map(
            lambda x: f"{x:.2f}%"
        )
    )

    importance_fig.update_traces(
        marker_color="#13b8c9",
        textposition="outside"
    )

    importance_fig.update_layout(
        paper_bgcolor="#102640",
        plot_bgcolor="#102640",
        font_color="white",
        height=300
    )

    st.plotly_chart(
        importance_fig,
        use_container_width=True
    )

# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<p style="text-align:center; color:#91a9c4;">
AI-Based Cognitive Radio Spectrum Sensing<br>
Automated Dataset Classification | Random Forest
</p>

<p style="text-align:center; color:#637f9d; font-size:12px;">
Predictions are generated from uploaded dataset features.
This prototype does not currently receive live SDR measurements.
</p>
""", unsafe_allow_html=True)
