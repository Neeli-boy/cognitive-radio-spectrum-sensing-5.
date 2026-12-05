
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Cognitive Radio | Spectrum Sensing",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load("tuned_random_forest.pkl")

model = load_model()

FEATURES = ["Power", "Autocorr skew", "Autocorr kurt"]

# Observed feature ranges from your training dataset
FEATURE_RANGES = {
    "Power": (-93.964806, -79.491580),
    "Autocorr skew": (-0.438609, 10.767625),
    "Autocorr kurt": (1.503427, 144.319729)
}

# =====================================================
# CUSTOM CSS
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
    width: 100%;
}

div[data-testid="stSidebar"] {
    background: #09182a;
}

.panel {
    background: #102640;
    border: 1px solid #244666;
    padding: 20px;
    border-radius: 15px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<h1 style='text-align:center; color:#35c9ff !important;'>
📡 COGNITIVE RADIO
</h1>

<h3 style='text-align:center; font-weight:400;'>
AI-Based Spectrum Sensing Dashboard
</h3>

<p style='text-align:center; color:#91a9c4;'>
Intelligent Signal Detection | Random Forest Classification
</p>
""", unsafe_allow_html=True)

st.divider()

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 📡 SYSTEM PANEL")

    st.divider()

    st.markdown("### Model Information")

    st.success("Random Forest Model Loaded")

    st.write("**Algorithm:** Tuned Random Forest")
    st.write("**Input Features:** 3")
    st.write("**Output Classes:** 2")

    st.divider()

    st.markdown("### Detection Classes")

    st.markdown("🟢 Signal Present")
    st.caption("Channel Occupied")

    st.markdown("🔵 Signal Absent")
    st.caption("Channel Vacant")

    st.divider()

    st.markdown("### Input Features")

    for feature in FEATURES:
        low, high = FEATURE_RANGES[feature]
        st.caption(f"{feature}: {low:.2f} to {high:.2f}")

    st.divider()

    st.caption("AI Cognitive Radio Spectrum Sensing Project")

# =====================================================
# INPUT SECTION
# =====================================================

st.markdown("## ⚙️ Signal Feature Input")

st.write(
    "Enter the statistical features to analyse "
    "the spectrum using the trained Random Forest classifier."
)

col1, col2, col3 = st.columns(3)

with col1:

    power = st.number_input(
        "Power",
        min_value=-100.0,
        max_value=-70.0,
        value=-90.0,
        step=0.1,
        format="%.6f"
    )

with col2:

    skew = st.number_input(
        "Autocorr skew",
        min_value=-1.0,
        max_value=12.0,
        value=8.5,
        step=0.1,
        format="%.6f"
    )

with col3:

    kurt = st.number_input(
        "Autocorr kurt",
        min_value=0.0,
        max_value=150.0,
        value=110.0,
        step=0.1,
        format="%.6f"
    )

st.caption(
    "Default values are illustrative inputs within the observed "
    "training feature ranges. Use measured or dataset-derived values "
    "for meaningful predictions."
)

st.markdown("")

analyse = st.button(
    "🚀 ANALYSE SPECTRUM",
    use_container_width=False
)

# =====================================================
# PREDICTION SECTION
# =====================================================

if analyse:

    input_data = pd.DataFrame(
        [[power, skew, kurt]],
        columns=FEATURES
    )

    # Check if input lies within training ranges
    out_of_range = []

    for feature in FEATURES:

        low, high = FEATURE_RANGES[feature]
        value = input_data.iloc[0][feature]

        if value < low or value > high:

            out_of_range.append(
                f"{feature}: {value:.4f} "
                f"(training range: {low:.4f} to {high:.4f})"
            )

    st.divider()

    st.markdown("## 📊 SPECTRUM SENSING RESULTS")

    if out_of_range:

        st.error(
            "Input outside the observed training data range. "
            "The prediction may be unreliable."
        )

        for item in out_of_range:
            st.write("• " + item)

    # Make prediction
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

    # -------------------------------------------------
    # RESULT STATUS
    # -------------------------------------------------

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
            <p>Signal activity classified by the AI model.</p>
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
            <p>No signal activity classified by the AI model.</p>
        </div>
        """, unsafe_allow_html=True)

    # -------------------------------------------------
    # METRICS
    # -------------------------------------------------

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

    st.divider()

    # -------------------------------------------------
    # CONFIDENCE GAUGE
    # -------------------------------------------------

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
            font={"color": "white"},
            margin=dict(t=30, b=20, l=25, r=25)
        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

    # -------------------------------------------------
    # CLASS PROBABILITY CHART
    # -------------------------------------------------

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
            )
        )

        fig.update_traces(
            marker_color=["#35a7ff", "#16c784"],
            textposition="outside"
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
            xaxis_title="",
            margin=dict(t=30, b=20)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # -------------------------------------------------
    # INPUT SUMMARY
    # -------------------------------------------------

    st.divider()

    st.markdown("### 🧮 Input Feature Summary")

    summary = pd.DataFrame({
        "Feature": FEATURES,
        "Input Value": [
            power,
            skew,
            kurt
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

st.divider()

st.markdown("## 🧠 AI MODEL FEATURE IMPORTANCE")

st.write(
    "Relative importance of the three input features "
    "in the deployed Random Forest model."
)

if hasattr(model, "feature_importances_"):

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    })

    importance_df["Importance (%)"] = (
        importance_df["Importance"] * 100
    )

    importance_df = importance_df.sort_values(
        "Importance (%)",
        ascending=True
    )

    importance_fig = px.bar(
        importance_df,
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
        height=300,
        xaxis={
            "title": "Feature Importance (%)",
            "gridcolor": "#29445f"
        },
        yaxis_title="",
        margin=dict(t=20, b=30)
    )

    st.plotly_chart(
        importance_fig,
        use_container_width=True
    )

else:

    st.warning(
        "Feature importance is not available for this model artifact."
    )

# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<p style="
    text-align:center;
    color:#91a9c4;
">
    AI-Based Cognitive Radio Spectrum Sensing<br>
    Tuned Random Forest Classification
</p>

<p style="
    text-align:center;
    color:#637f9d;
    font-size:12px;
">
    Academic prototype using prepared statistical features.
    Does not currently process live SDR or antenna measurements.
</p>
""", unsafe_allow_html=True)
