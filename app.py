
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
    page_title="AI Cognitive Radio | Spectrum Sensing",
    page_icon="📡",
    layout="wide"
)

FEATURES = ["Power", "Autocorr skew", "Autocorr kurt"]

# Observed training data ranges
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
    """Generate representative synthetic inputs from the observed
    class-specific feature ranges. The Random Forest still makes every
    prediction; this function does not assign or force output labels.

    These are demonstration inputs, not measured RF samples and not a
    substitute for evaluation on an independent test dataset.
    """

    rng = np.random.default_rng()

    # Per-class min/max values calculated from the original training data.
    # Class 0 = signal absent / channel vacant.
    # Class 1 = signal present / channel occupied.
    class_ranges = {
        0: {
            "Power": (-93.964806, -91.605364),
            "Autocorr skew": (7.861226, 10.767625),
            "Autocorr kurt": (94.878536, 144.319729),
        },
        1: {
            "Power": (-92.643768, -79.491580),
            "Autocorr skew": (-0.438609, 8.438294),
            "Autocorr kurt": (1.503427, 107.078177),
        },
    }

    # Alternate between the two observed feature regions so the test batch
    # explores both kinds of inputs. These are NOT expected labels: the model
    # independently classifies each generated feature combination.
    samples = []
    for i in range(count):
        region = 0 if i % 2 == 0 else 1
        limits = class_ranges[region]

        sample = {
            feature: round(float(rng.uniform(low, high)), 6)
            for feature, (low, high) in limits.items()
        }
        samples.append(sample)

    # Shuffle so vacant-like and occupied-like input regions are interleaved.
    rng.shuffle(samples)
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
    min-height: 3em;
    font-weight: bold;
}

div[data-testid="stSidebar"] {
    background: #09182a;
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
Intelligent Signal Detection | Random Forest Classification
</p>
""", unsafe_allow_html=True)

st.divider()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 📡 SYSTEM PANEL")

    st.success("Random Forest Model Loaded")

    st.write("**Algorithm:** Tuned Random Forest")
    st.write("**Input Features:** 3")
    st.write("**Output Classes:** 2")

    st.divider()

    st.markdown("### Detection Classes")
    st.markdown("🟢 Signal Present")
    st.caption("Class 1 — Channel Occupied")

    st.markdown("🔵 Signal Absent")
    st.caption("Class 0 — Channel Vacant")

    st.divider()

    st.markdown("### Training Feature Ranges")

    for feature, limits in FEATURE_RANGES.items():
        st.caption(
            f"{feature}: {limits[0]:.2f} to {limits[1]:.2f}"
        )

    st.divider()

    st.caption("Dataset-trained AI classification prototype")


# =====================================================
# INPUT MODE
# =====================================================

st.markdown("## ⚙️ SPECTRUM TESTING")

st.write(
    "Test the trained Random Forest using generated feature "
    "combinations or manually enter your own values."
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

    st.markdown("### 🎛️ Automated Test Navigation")

    st.info(
        "These are newly generated synthetic inputs sampled from the "
        "class-specific feature ranges observed during training. They are "
        "not copied dataset rows or live RF measurements. The Random Forest "
        "makes each prediction independently."
    )

    total = len(st.session_state.test_samples)
    index = st.session_state.sample_index

    nav1, nav2, nav3 = st.columns([1, 2, 1])

    with nav1:
        st.button(
            "⬅ PREVIOUS (−)",
            on_click=previous_sample,
            disabled=(index == 0),
            use_container_width=True
        )

    with nav2:
        st.markdown(
            f"<h3 style='text-align:center;'>"
            f"TEST SAMPLE {index + 1} / {total}"
            f"</h3>",
            unsafe_allow_html=True
        )

    with nav3:
        st.button(
            "NEXT (+) ➡",
            on_click=next_sample,
            disabled=(index == total - 1),
            use_container_width=True
        )

    st.progress((index + 1) / total)

    st.button(
        "🔄 GENERATE 20 NEW TEST SAMPLES",
        on_click=generate_new_batch,
        use_container_width=True
    )

    st.caption(
        f"Generated test batch: {st.session_state.batch_number}"
    )

    current_sample = st.session_state.test_samples[index]

    # Editable values for the selected generated sample
    st.markdown("### 📊 Current Input Features")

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

    st.markdown("### ✍️ Enter Your Own Feature Values")

    st.caption(
        "Enter feature values from an external measurement or "
        "a test case you want to investigate."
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

analyse = st.button(
    "🚀 ANALYSE SPECTRUM",
    use_container_width=True
)

if analyse:

    # Build input DataFrame with exact training feature names
    input_data = pd.DataFrame(
        [[power, skew, kurt]],
        columns=FEATURES
    )

    # Check training ranges
    out_of_range = []

    for feature in FEATURES:

        low, high = FEATURE_RANGES[feature]
        value = float(input_data.iloc[0][feature])

        if value < low or value > high:
            out_of_range.append(
                f"{feature}: {value:.6f} "
                f"(observed range: {low:.6f} to {high:.6f})"
            )

    # Run model prediction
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

    # Store result for display after Streamlit reruns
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

    st.markdown("## 🔍 SPECTRUM SENSING RESULT")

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

    # Metrics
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

    # Probability charts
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
                    "font": {"color": "white", "size": 35}
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickcolor": "white"
                    },
                    "bar": {"color": "#16c7d9"},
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

    # Input summary
    st.divider()

    st.markdown("### 🧮 Analysed Input Values")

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

st.markdown("## 🧠 MODEL FEATURE IMPORTANCE")

# Support both a direct RandomForest and GridSearchCV wrapper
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

else:

    st.info(
        "Feature importance is not exposed by the loaded model."
    )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<p style="text-align:center; color:#91a9c4;">
AI-Based Cognitive Radio Spectrum Sensing<br>
Tuned Random Forest Classification
</p>

<p style="text-align:center; color:#637f9d; font-size:12px;">
Generated inputs are simulated feature combinations, not live RF data.
Live spectrum sensing requires integration with RF measurement hardware.
</p>
""", unsafe_allow_html=True)
