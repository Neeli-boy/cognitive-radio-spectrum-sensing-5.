
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Cognitive Radio | AI Spectrum Sensing",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    return joblib.load("tuned_random_forest.pkl")

model = load_model()

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071426, #0b1d35);
    color: #eaf2ff;
}

header {visibility: hidden;}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

h1, h2, h3 {
    color: #eaf2ff !important;
}

p, label, span {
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

.stButton > button:hover {
    background: linear-gradient(90deg, #13b8c9, #087bce);
    color: white;
    border: none;
}

div[data-testid="stSidebar"] {
    background: #09182a;
}

.panel {
    background: #102640;
    border: 1px solid #244666;
    padding: 22px;
    border-radius: 16px;
    margin-bottom: 15px;
}

.status-present {
    background: #123b35;
    border: 1px solid #16c784;
    border-radius: 15px;
    padding: 24px;
    text-align: center;
}

.status-absent {
    background: #132d48;
    border: 1px solid #35a7ff;
    border-radius: 15px;
    padding: 24px;
    text-align: center;
}

.small-text {
    color: #91a9c4;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------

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


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 📡 SYSTEM PANEL")
    st.markdown("---")

    st.markdown("### Model Information")
    st.success("Random Forest Model Loaded")

    st.markdown("**Model:** Tuned Random Forest")
    st.markdown("**Input Features:** 3")
    st.markdown("**Output Classes:** 2")

    st.markdown("---")
    st.markdown("### Detection Classes")
    st.markdown("🟢 Signal Present — Channel Occupied")
    st.markdown("🔵 Signal Absent — Channel Vacant")

    st.markdown("---")
    st.caption("AI Cognitive Radio Spectrum Sensing Project")


# ---------------- INPUT SECTION ----------------

st.markdown("## ⚙️ Signal Feature Input")
st.write("Enter the three statistical features to perform spectrum sensing.")

col1, col2, col3 = st.columns(3)

with col1:
    power = st.number_input(
        "Power",
        value=0.0,
        format="%.6f",
        help="Enter the signal power feature."
    )

with col2:
    skew = st.number_input(
        "Autocorr skew",
        value=0.0,
        format="%.6f",
        help="Enter the autocorrelation skew feature."
    )

with col3:
    kurt = st.number_input(
        "Autocorr kurt",
        value=0.0,
        format="%.6f",
        help="Enter the autocorrelation kurtosis feature."
    )

st.markdown("")

predict_button = st.button("🚀 ANALYSE SPECTRUM")


# ---------------- PREDICTION ----------------

if predict_button:

    input_data = pd.DataFrame(
        [[power, skew, kurt]],
        columns=["Power", "Autocorr skew", "Autocorr kurt"]
    )

    prediction = int(model.predict(input_data)[0])

    probabilities = model.predict_proba(input_data)[0]

    classes = list(model.classes_)

    absent_probability = float(probabilities[classes.index(0)]) * 100
    present_probability = float(probabilities[classes.index(1)]) * 100

    confidence = max(absent_probability, present_probability)

    st.divider()
    st.markdown("## 📊 Spectrum Sensing Results")

    # -------- STATUS PANEL --------

    if prediction == 1:

        st.markdown("""
        <div class="status-present">
            <h2 style="color:#16e69a !important;">🟢 SIGNAL PRESENT</h2>
            <h3>CHANNEL OCCUPIED</h3>
            <p>Signal activity detected by the AI classifier.</p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="status-absent">
            <h2 style="color:#35a7ff !important;">🔵 SIGNAL ABSENT</h2>
            <h3>CHANNEL VACANT</h3>
            <p>No signal activity detected by the AI classifier.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # -------- METRICS --------

    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric("Prediction", "PRESENT" if prediction == 1 else "ABSENT")

    with m2:
        st.metric("Model Confidence", f"{confidence:.2f}%")

    with m3:
        st.metric("Signal Probability", f"{present_probability:.2f}%")

    st.divider()

    # -------- CHARTS --------

    chart1, chart2 = st.columns(2)

    with chart1:

        st.markdown("### 🎯 Prediction Confidence")

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            number={"suffix": "%", "font": {"color": "white", "size": 35}},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": "white"
                },
                "bar": {"color": "#16c7d9"},
                "bgcolor": "#102640",
                "borderwidth": 1,
                "bordercolor": "#244666",
                "steps": [
                    {"range": [0, 50], "color": "#263c55"},
                    {"range": [50, 80], "color": "#1b4960"},
                    {"range": [80, 100], "color": "#17634f"}
                ]
            }
        ))

        gauge.update_layout(
            height=300,
            paper_bgcolor="#102640",
            font={"color": "white"},
            margin=dict(t=30, b=20, l=25, r=25)
        )

        st.plotly_chart(gauge, use_container_width=True)

    with chart2:

        st.markdown("### 📈 Class Probability")

        probability_df = pd.DataFrame({
            "Class": ["Signal Absent", "Signal Present"],
            "Probability": [
                absent_probability,
                present_probability
            ]
        })

        fig = px.bar(
            probability_df,
            x="Class",
            y="Probability",
            text=probability_df["Probability"].map(lambda x: f"{x:.2f}%")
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
            yaxis=dict(
                range=[0, 110],
                title="Probability (%)",
                gridcolor="#29445f"
            ),
            xaxis_title="",
            margin=dict(t=30, b=20)
        )

        st.plotly_chart(fig, use_container_width=True)

    # -------- INPUT SUMMARY --------

    st.divider()
    st.markdown("### 🧮 Input Feature Summary")

    summary = pd.DataFrame({
        "Feature": ["Power", "Autocorr skew", "Autocorr kurt"],
        "Input Value": [power, skew, kurt]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )


# ---------------- FEATURE IMPORTANCE ----------------

st.divider()
st.markdown("## 🧠 AI Model Feature Importance")

st.write(
    "Relative contribution of each input feature in the trained "
    "Random Forest model."
)

if hasattr(model, "feature_importances_"):

    importance_df = pd.DataFrame({
        "Feature": ["Power", "Autocorr skew", "Autocorr kurt"],
        "Importance": model.feature_importances_
    })

    importance_df["Importance (%)"] = importance_df["Importance"] * 100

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
        xaxis=dict(
            title="Feature Importance (%)",
            gridcolor="#29445f"
        ),
        yaxis_title="",
        margin=dict(t=20, b=30)
    )

    st.plotly_chart(importance_fig, use_container_width=True)


# ---------------- FOOTER ----------------

st.divider()

st.markdown("""
<p style='text-align:center; color:#91a9c4;'>
    AI-Based Cognitive Radio Spectrum Sensing<br>
    Powered by Machine Learning | Tuned Random Forest Classifier
</p>
<p style='text-align:center; color:#637f9d; font-size:12px;'>
    Prototype uses prepared statistical features.
    It does not currently receive live SDR or antenna measurements.
</p>
""", unsafe_allow_html=True)
