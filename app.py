
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Spectrum Observatory | Cognitive Radio",
    page_icon="📡",
    layout="wide"
)

FEATURES = ["Power", "Autocorr skew", "Autocorr kurt"]

FEATURE_RANGES = {
    "Power": (-93.964806, -79.491580),
    "Autocorr skew": (-0.438609, 10.767625),
    "Autocorr kurt": (1.503427, 144.319729)
}

# =====================================================
# LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load("tuned_random_forest.pkl")

model = load_model()

# =====================================================
# GENERATE TEST INPUTS
# =====================================================

def generate_test_inputs(count=20):
    """Generate simulated feature combinations within observed ranges."""

    rng = np.random.default_rng()
    samples = []

    for _ in range(count):
        samples.append({
            "Power": round(
                rng.uniform(*FEATURE_RANGES["Power"]), 6
            ),
            "Autocorr skew": round(
                rng.uniform(*FEATURE_RANGES["Autocorr skew"]), 6
            ),
            "Autocorr kurt": round(
                rng.uniform(*FEATURE_RANGES["Autocorr kurt"]), 6
            )
        })

    return samples


# =====================================================
# SESSION STATE
# =====================================================

if "test_samples" not in st.session_state:
    st.session_state.test_samples = generate_test_inputs()

if "sample_index" not in st.session_state:
    st.session_state.sample_index = 0

if "batch_number" not in st.session_state:
    st.session_state.batch_number = 1

if "manual_mode" not in st.session_state:
    st.session_state.manual_mode = False


def next_sample():
    if st.session_state.sample_index < len(st.session_state.test_samples) - 1:
        st.session_state.sample_index += 1


def previous_sample():
    if st.session_state.sample_index > 0:
        st.session_state.sample_index -= 1


def generate_new_batch():
    st.session_state.test_samples = generate_test_inputs()
    st.session_state.sample_index = 0
    st.session_state.batch_number += 1
    st.session_state.manual_mode = False


# =====================================================
# DESIGN SYSTEM — THE SPECTRUM OBSERVATORY
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --ivory: #F3EBDD;
    --paper: #E9DECA;
    --forest: #193B32;
    --forest-light: #285548;
    --orange: #C65D3A;
    --brass: #D5AC61;
    --charcoal: #252923;
    --muted: #77796D;
    --line: #D4C8B4;
    --green: #3D805B;
    --red: #B84B38;
}

/* Main canvas */

.stApp {
    background-color: var(--ivory);
    color: var(--charcoal);
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 10% 5%, rgba(213,172,97,.12), transparent 25%),
        radial-gradient(circle at 95% 80%, rgba(198,93,58,.07), transparent 25%),
        var(--ivory);
}

.block-container {
    max-width: 1450px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
}

/* Typography */

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--forest) !important;
    letter-spacing: -0.04em;
}

h1 {
    font-size: clamp(2.5rem, 5vw, 4.8rem) !important;
    font-weight: 700 !important;
    line-height: 1.05 !important;
}

h2 {
    font-size: clamp(1.6rem, 3vw, 2.2rem) !important;
    font-weight: 700 !important;
}

h3 {
    font-size: 1.3rem !important;
    font-weight: 600 !important;
}

p, label, .stMarkdown {
    font-family: 'DM Sans', sans-serif;
}

p {
    color: var(--charcoal);
}

/* Fine paper grain */

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: .12;
    background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 180 180' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='.22'/%3E%3C/svg%3E");
}

/* Entrance animation */

@keyframes riseIn {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

.block-container {
    animation: riseIn .45s ease-out both;
}

/* Horizontal rules */

hr {
    border: none !important;
    border-top: 1px solid var(--line) !important;
    margin: 2rem 0 !important;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: var(--forest) !important;
    border-right: 4px solid var(--brass);
}

[data-testid="stSidebar"] * {
    color: var(--ivory) !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--brass) !important;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #C7D3C7 !important;
}

/* Metrics */

[data-testid="stMetric"] {
    background: var(--forest) !important;
    padding: 1.3rem 1.4rem !important;
    border: 1px solid var(--forest-light) !important;
    border-bottom: 4px solid var(--brass) !important;
    border-radius: 4px !important;
    box-shadow: 5px 6px 0 rgba(25,59,50,.10);
    transition: transform .2s ease, box-shadow .2s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: 7px 10px 0 rgba(25,59,50,.13);
}

[data-testid="stMetricLabel"] {
    color: #D6DDCE !important;
    font-size: .85rem !important;
}

[data-testid="stMetricValue"] {
    color: var(--brass) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 600 !important;
}

/* Inputs */

div[data-baseweb="input"] {
    background: var(--paper) !important;
    border: 1px solid var(--line) !important;
    border-radius: 4px !important;
}

div[data-baseweb="input"]:focus-within {
    border: 2px solid var(--orange) !important;
    box-shadow: 0 0 0 3px rgba(198,93,58,.12);
}

input {
    font-family: 'IBM Plex Mono', monospace !important;
    color: var(--charcoal) !important;
}

/* Selectors and radio controls */

div[role="radiogroup"] {
    background: var(--paper);
    border: 1px solid var(--line);
    padding: 12px 16px;
    border-radius: 4px;
}

/* Buttons */

.stButton > button {
    background: var(--forest) !important;
    color: var(--ivory) !important;
    border: 1px solid var(--forest) !important;
    border-radius: 3px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: .02em;
    min-height: 3rem;
    transition: transform .18s ease, background .18s ease, box-shadow .18s ease;
}

.stButton > button:hover {
    background: var(--orange) !important;
    border-color: var(--orange) !important;
    color: white !important;
    transform: translateY(-2px);
    box-shadow: 0 5px 0 rgba(25,59,50,.18);
}

.stButton > button:active {
    transform: translateY(1px);
    box-shadow: none;
}

.stButton > button:focus-visible {
    outline: 3px solid var(--brass) !important;
    outline-offset: 3px;
}

/* Progress bar */

[data-testid="stProgressBar"] > div {
    background: var(--paper) !important;
    border-radius: 0 !important;
}

[data-testid="stProgressBar"] > div > div {
    background: var(--orange) !important;
    border-radius: 0 !important;
}

/* Alerts */

[data-testid="stAlert"] {
    border-radius: 3px !important;
    border-left: 5px solid var(--brass) !important;
}

/* Dataframe */

[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 4px;
    overflow: hidden;
}

/* Chart containers */

[data-testid="stPlotlyChart"] {
    background: var(--forest);
    border: 1px solid var(--forest-light);
    padding: 12px;
    border-radius: 4px;
    box-shadow: 5px 6px 0 rgba(25,59,50,.10);
}

/* Captions */

[data-testid="stCaptionContainer"] {
    color: var(--muted);
}

/* Responsive layout */

@media (max-width: 768px) {
    .block-container {
        padding: 1rem 1rem 2rem;
    }

    h1 {
        font-size: 2.5rem !important;
    }

    [data-testid="stMetric"] {
        padding: .9rem !important;
    }
}

/* Reduced motion accessibility */

@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important;
        scroll-behavior: auto !important;
        transition-duration: .01ms !important;
    }
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div style="
    display:flex;
    justify-content:space-between;
    align-items:center;
    border-bottom:2px solid #193B32;
    padding-bottom:12px;
    margin-bottom:35px;
">
    <div style="
        font-family:'IBM Plex Mono';
        font-size:12px;
        letter-spacing:3px;
        color:#77796D;
    ">
        RESEARCH LAB / ECE
    </div>
    <div style="
        font-family:'IBM Plex Mono';
        font-size:12px;
        color:#C65D3A;
        letter-spacing:2px;
    ">
        SYSTEM 01 — ACTIVE
    </div>
</div>

<div style="margin-bottom:10px;">
    <div style="
        font-family:'IBM Plex Mono';
        color:#C65D3A;
        letter-spacing:4px;
        font-size:12px;
        font-weight:600;
    ">
        INTELLIGENT RADIO FREQUENCY ANALYSIS
    </div>
</div>

<h1 style="
    font-family:'Space Grotesk';
    font-size:clamp(42px,6vw,76px);
    line-height:1;
    color:#193B32;
    margin:0;
">
    SPECTRUM<br>OBSERVATORY.
</h1>

<p style="
    font-size:17px;
    color:#77796D;
    max-width:650px;
    margin-top:18px;
">
    AI-based cognitive radio spectrum sensing.
    Detect signal activity. Identify channel occupancy.
    Make intelligent spectrum decisions.
</p>

<div style="
    display:flex;
    flex-wrap:wrap;
    gap:10px;
    margin-top:25px;
">
    <span style="
        background:#193B32;
        color:#F3EBDD;
        padding:8px 13px;
        font-family:'IBM Plex Mono';
        font-size:11px;
        letter-spacing:1px;
    ">RANDOM FOREST</span>

    <span style="
        background:#D5AC61;
        color:#252923;
        padding:8px 13px;
        font-family:'IBM Plex Mono';
        font-size:11px;
        letter-spacing:1px;
    ">3 INPUT FEATURES</span>

    <span style="
        background:#C65D3A;
        color:white;
        padding:8px 13px;
        font-family:'IBM Plex Mono';
        font-size:11px;
        letter-spacing:1px;
    ">BINARY CLASSIFICATION</span>
</div>
""", unsafe_allow_html=True)

st.divider()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 📡 OBSERVATORY")

    st.success("Random Forest Model Loaded")

    st.markdown("---")

    st.markdown("### MODEL CONFIGURATION")
    st.write("**Algorithm:** Tuned Random Forest")
    st.write("**Input Features:** 3")
    st.write("**Output Classes:** 2")

    st.markdown("---")

    st.markdown("### CLASSIFICATION KEY")

    st.markdown("🟢 **SIGNAL PRESENT**")
    st.caption("Class 1 — Channel Occupied")

    st.markdown("🔴 **SIGNAL ABSENT**")
    st.caption("Class 0 — Channel Vacant")

    st.markdown("---")

    st.markdown("### FEATURE BOUNDARIES")

    for feature, limits in FEATURE_RANGES.items():
        st.caption(
            f"{feature}: {limits[0]:.2f} to {limits[1]:.2f}"
        )

    st.markdown("---")

    st.caption("COGNITIVE RADIO / CLASSIFICATION SYSTEM")


# =====================================================
# INPUT MODE
# =====================================================

st.markdown("""
<div style="
    font-family:'IBM Plex Mono';
    color:#C65D3A;
    letter-spacing:3px;
    font-size:12px;
    margin-bottom:5px;
">
    01 / INPUT CONFIGURATION
</div>
""", unsafe_allow_html=True)

st.markdown("## Configure your spectrum test")

st.write(
    "Select an automated simulated test or manually enter "
    "your own signal feature values."
)

mode = st.radio(
    "Select testing mode",
    ["Automatic Test Samples", "Manual Input"],
    horizontal=True
)

st.session_state.manual_mode = (mode == "Manual Input")


# =====================================================
# AUTOMATIC TEST MODE
# =====================================================

if not st.session_state.manual_mode:

    st.markdown("---")

    st.markdown("### Automated test sequence")

    st.info(
        "Simulated feature combinations are generated within "
        "the observed training feature ranges. They are not "
        "rows copied from the training dataset."
    )

    total = len(st.session_state.test_samples)
    index = st.session_state.sample_index

    nav1, nav2, nav3 = st.columns([1, 2, 1])

    with nav1:
        st.button(
            "← PREVIOUS",
            on_click=previous_sample,
            disabled=(index == 0),
            use_container_width=True
        )

    with nav2:
        st.markdown(
            f"""
            <div style="
                text-align:center;
                background:#193B32;
                padding:10px;
                color:#F3EBDD;
                border-bottom:3px solid #D5AC61;
                font-family:'IBM Plex Mono';
                letter-spacing:2px;
            ">
                SAMPLE {index + 1:02d} / {total:02d}
            </div>
            """,
            unsafe_allow_html=True
        )

    with nav3:
        st.button(
            "NEXT →",
            on_click=next_sample,
            disabled=(index == total - 1),
            use_container_width=True
        )

    st.progress((index + 1) / total)

    st.button(
        "↻ GENERATE 20 NEW TEST SAMPLES",
        on_click=generate_new_batch,
        use_container_width=True
    )

    st.caption(
        f"GENERATED TEST BATCH: {st.session_state.batch_number}"
    )

    current_sample = st.session_state.test_samples[index]

    st.markdown("### Signal feature parameters")

    c1, c2, c3 = st.columns(3)

    with c1:
        power = st.number_input(
            "Power",
            value=float(current_sample["Power"]),
            format="%.6f",
            key=f"auto_power_{st.session_state.batch_number}_{index}"
        )

    with c2:
        skew = st.number_input(
            "Autocorr skew",
            value=float(current_sample["Autocorr skew"]),
            format="%.6f",
            key=f"auto_skew_{st.session_state.batch_number}_{index}"
        )

    with c3:
        kurt = st.number_input(
            "Autocorr kurt",
            value=float(current_sample["Autocorr kurt"]),
            format="%.6f",
            key=f"auto_kurt_{st.session_state.batch_number}_{index}"
        )


# =====================================================
# MANUAL INPUT MODE
# =====================================================

else:

    st.markdown("---")

    st.markdown("### Manual signal configuration")

    st.caption(
        "Enter feature values from an external measurement "
        "or a test case you want to investigate."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        power = st.number_input(
            "Power",
            min_value=-150.0,
            max_value=50.0,
            value=-90.0,
            format="%.6f",
            key="manual_power"
        )

    with c2:
        skew = st.number_input(
            "Autocorr skew",
            min_value=-100.0,
            max_value=100.0,
            value=8.5,
            format="%.6f",
            key="manual_skew"
        )

    with c3:
        kurt = st.number_input(
            "Autocorr kurt",
            min_value=-100.0,
            max_value=1000.0,
            value=110.0,
            format="%.6f",
            key="manual_kurt"
        )


# =====================================================
# ANALYSE BUTTON
# =====================================================

st.divider()

st.markdown("""
<div style="
    font-family:'IBM Plex Mono';
    font-size:12px;
    letter-spacing:3px;
    color:#C65D3A;
    margin-bottom:10px;
">
    02 / CLASSIFICATION ENGINE
</div>
""", unsafe_allow_html=True)

analyse = st.button(
    "▶  ANALYSE SPECTRUM",
    use_container_width=True
)

if analyse:

    input_data = pd.DataFrame(
        [[power, skew, kurt]],
        columns=FEATURES
    )

    out_of_range = []

    for feature in FEATURES:

        low, high = FEATURE_RANGES[feature]
        value = float(input_data.iloc[0][feature])

        if value < low or value > high:
            out_of_range.append(
                f"{feature}: {value:.6f} "
                f"(observed range: {low:.6f} to {high:.6f})"
            )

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

    st.session_state.last_result = {
        "prediction": prediction,
        "confidence": confidence,
        "absent": absent_probability,
        "present": present_probability,
        "input": input_data.iloc[0].to_dict(),
        "out_of_range": out_of_range
    }


# =====================================================
# DISPLAY STORED RESULT
# =====================================================

if "last_result" in st.session_state:

    result = st.session_state.last_result

    prediction = result["prediction"]
    confidence = result["confidence"]
    absent_probability = result["absent"]
    present_probability = result["present"]

    st.divider()

    st.markdown("""
    <div style="
        font-family:'IBM Plex Mono';
        font-size:12px;
        letter-spacing:3px;
        color:#C65D3A;
        margin-bottom:5px;
    ">
        03 / DETECTION OUTPUT
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## Spectrum sensing result")

    if result["out_of_range"]:

        st.warning(
            "Some inputs are outside the observed training feature "
            "ranges. The model can still produce a prediction, "
            "but its reliability is uncertain."
        )

        for warning in result["out_of_range"]:
            st.write("• " + warning)

    # Prediction card
    if prediction == 1:

        st.markdown("""
        <div style="
            background:#193B32;
            border:1px solid #3D805B;
            border-left:8px solid #D5AC61;
            padding:35px 25px;
            margin:15px 0;
            box-shadow:7px 8px 0 rgba(25,59,50,.13);
        ">
            <div style="
                color:#D5AC61;
                font-family:'IBM Plex Mono';
                font-size:12px;
                letter-spacing:3px;
            ">CLASSIFICATION RESULT / 01</div>

            <h1 style="
                color:#F3EBDD !important;
                font-size:clamp(32px,5vw,55px);
                margin:15px 0 5px;
            ">● SIGNAL PRESENT</h1>

            <h3 style="color:#D5AC61 !important;">
                CHANNEL OCCUPIED
            </h3>

            <p style="color:#D8E0D4;">
                Signal activity classified by the AI model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div style="
            background:#252923;
            border:1px solid #77796D;
            border-left:8px solid #C65D3A;
            padding:35px 25px;
            margin:15px 0;
            box-shadow:7px 8px 0 rgba(25,59,50,.13);
        ">
            <div style="
                color:#D5AC61;
                font-family:'IBM Plex Mono';
                font-size:12px;
                letter-spacing:3px;
            ">CLASSIFICATION RESULT / 00</div>

            <h1 style="
                color:#F3EBDD !important;
                font-size:clamp(32px,5vw,55px);
                margin:15px 0 5px;
            ">● SIGNAL ABSENT</h1>

            <h3 style="color:#D5AC61 !important;">
                CHANNEL VACANT
            </h3>

            <p style="color:#D8E0D4;">
                No signal activity classified by the AI model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Metrics
    m1, m2, m3 = st.columns(3)

    with m1:
        st.metric(
            "PREDICTION",
            "PRESENT" if prediction == 1 else "ABSENT"
        )

    with m2:
        st.metric(
            "MODEL CONFIDENCE",
            f"{confidence:.2f}%"
        )

    with m3:
        st.metric(
            "SIGNAL PRESENT PROBABILITY",
            f"{present_probability:.2f}%"
        )

    # Probability charts
    st.divider()

    st.markdown("## Classification analytics")

    chart1, chart2 = st.columns(2)

    with chart1:

        st.markdown("### Prediction confidence")

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=confidence,
                number={
                    "suffix": "%",
                    "font": {
                        "color": "#F3EBDD",
                        "size": 35,
                        "family": "IBM Plex Mono"
                    }
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickcolor": "#F3EBDD"
                    },
                    "bar": {"color": "#D5AC61"},
                    "bgcolor": "#193B32",
                    "borderwidth": 1,
                    "bordercolor": "#527064",
                    "steps": [
                        {"range": [0, 50], "color": "#28483D"},
                        {"range": [50, 80], "color": "#355B47"},
                        {"range": [80, 100], "color": "#456A4E"}
                    ]
                }
            )
        )

        gauge.update_layout(
            height=300,
            paper_bgcolor="#193B32",
            font={
                "color": "#F3EBDD",
                "family": "DM Sans"
            },
            margin=dict(l=20, r=20, t=35, b=20)
        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

    with chart2:

        st.markdown("### Class probability")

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
            text=probability_df["Probability"].map(
                lambda x: f"{x:.2f}%"
            ),
            color="Class",
            color_discrete_map={
                "Signal Absent": "#C65D3A",
                "Signal Present": "#D5AC61"
            }
        )

        fig.update_traces(
            textposition="outside",
            marker_line_width=0,
            hovertemplate="%{x}<br>Probability: %{y:.2f}%<extra></extra>"
        )

        fig.update_layout(
            height=300,
            paper_bgcolor="#193B32",
            plot_bgcolor="#193B32",
            font={
                "color": "#F3EBDD",
                "family": "DM Sans"
            },
            yaxis={
                "range": [0, 110],
                "title": "Probability (%)",
                "gridcolor": "#456052",
                "zerolinecolor": "#456052"
            },
            xaxis={
                "title": "",
                "gridcolor": "#456052"
            },
            showlegend=False,
            margin=dict(l=25, r=20, t=35, b=35)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # Input summary
    st.divider()

    st.markdown("## Analysed feature values")

    summary = pd.DataFrame({
        "Feature": FEATURES,
        "Input Value": [
            result["input"][feature]
            for feature in FEATURES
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

st.markdown("""
<div style="
    font-family:'IBM Plex Mono';
    font-size:12px;
    letter-spacing:3px;
    color:#C65D3A;
    margin-bottom:5px;
">
    04 / MODEL INTERPRETATION
</div>
""", unsafe_allow_html=True)

st.markdown("## What drives the prediction?")

importance_model = model

if hasattr(model, "best_estimator_"):
    importance_model = model.best_estimator_

if hasattr(importance_model, "feature_importances_"):

    importance_values = importance_model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Importance (%)": importance_values * 100
    })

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
        marker_color="#D5AC61",
        marker_line_color="#C65D3A",
        marker_line_width=1,
        textposition="outside",
        hovertemplate="%{y}<br>Importance: %{x:.2f}%<extra></extra>"
    )

    importance_fig.update_layout(
        paper_bgcolor="#193B32",
        plot_bgcolor="#193B32",
        font={
            "color": "#F3EBDD",
            "family": "DM Sans"
        },
        xaxis={
            "title": "Importance (%)",
            "gridcolor": "#456052"
        },
        yaxis={
            "title": "",
            "gridcolor": "#456052"
        },
        height=300,
        margin=dict(l=20, r=50, t=30, b=35)
    )

    st.plotly_chart(
        importance_fig,
        use_container_width=True
    )

else:

    st.info(
        "Feature importance is not exposed by the loaded model."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<div style="
    background:#193B32;
    padding:30px 20px;
    text-align:center;
    border-top:4px solid #D5AC61;
">
    <div style="
        color:#D5AC61;
        font-family:'IBM Plex Mono';
        font-size:12px;
        letter-spacing:4px;
    ">
        SPECTRUM OBSERVATORY
    </div>

    <h3 style="
        color:#F3EBDD !important;
        margin-top:12px;
    ">
        AI-Based Cognitive Radio Spectrum Sensing
    </h3>

    <p style="
        color:#C7D3C7;
        font-size:13px;
    ">
        Tuned Random Forest Classification
    </p>

    <p style="
        color:#9EAE9F;
        font-family:'IBM Plex Mono';
        font-size:10px;
        letter-spacing:1px;
    ">
        SIMULATED INPUTS / NOT LIVE RF MEASUREMENTS
    </p>
</div>
""", unsafe_allow_html=True)

