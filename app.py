
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# PAGE CONFIGURATION AND FILE PATHS
# ============================================================
st.set_page_config(
    page_title="AI Cognitive Radio | Spectrum Sensing",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "tuned_random_forest.pkl"
DATASET_PATH = BASE_DIR / "dataset.csv"

FEATURES = ["Power", "Autocorr skew", "Autocorr kurt"]
TARGET = "Signal presence (any)"

# ============================================================
# VISUAL STYLE
# ============================================================
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #071426 0%, #0b1d35 100%);
    }

    header {
        visibility: hidden;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 1.8rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3 {
        color: #eaf2ff !important;
    }

    p, label, .stMarkdown {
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
    """,
    unsafe_allow_html=True,
)

# ============================================================
# DASHBOARD TABS
# ============================================================
dashboard_tab, concepts_tab = st.tabs(
    ["📊 Dashboard", "📘 Quick Concepts"]
)

# ============================================================
# QUICK CONCEPTS TAB
# ============================================================
with concepts_tab:

    st.markdown("## 📘 QUICK CONCEPTS")

    st.caption(
        "Short explanations of the concepts used in this project."
    )

    with st.expander("1. What is Cognitive Radio?", expanded=True):
        st.write(
            "Cognitive Radio is an intelligent wireless communication "
            "approach that observes its radio environment and adapts "
            "its operation to use available spectrum more efficiently."
        )

    with st.expander("2. What is Spectrum Sensing?"):
        st.write(
            "Spectrum sensing is the process of identifying whether "
            "a radio channel is occupied by a signal or is available "
            "for use. In this project, the model classifies each input "
            "as signal present or absent."
        )

    with st.expander("3. What are the input features?"):
        st.markdown(
            "- **Power:** Signal power measurement represented in the dataset.\n"
            "- **Autocorr skew:** Skewness-related feature derived from "
            "the signal autocorrelation characteristics.\n"
            "- **Autocorr kurt:** Kurtosis-related feature derived from "
            "the signal autocorrelation characteristics."
        )

    with st.expander("4. What do the output classes mean?"):
        st.markdown(
            "- **Class 0 — Signal Absent:** The model predicts that no "
            "signal is present.\n"
            "- **Class 1 — Signal Present:** The model predicts that "
            "a signal is present."
        )

    with st.expander("5. How does Random Forest work?"):
        st.write(
            "Random Forest combines predictions from multiple decision "
            "trees. For classification, the trees vote and the class "
            "receiving the majority vote becomes the final prediction."
        )

    with st.expander("6. What does model confidence mean?"):
        st.write(
            "The confidence shown here is the highest class probability "
            "returned by the trained model for an input. It represents "
            "the model's estimated probability, not a guarantee of "
            "real-world accuracy."
        )

    with st.expander("7. What is Random Feature Simulation?"):
        st.write(
            "The simulation generates new synthetic combinations of "
            "Power, Autocorr skew and Autocorr kurt. Each value is "
            "sampled between the corresponding minimum and maximum "
            "observed in the dataset. These combinations are not "
            "selected dataset rows and are not live measurements "
            "from RF hardware."
        )

    with st.expander("8. What does the probability graph show?"):
        st.write(
            "The graph compares the model's predicted probabilities "
            "for Signal Absent and Signal Present. The confidence "
            "graph shows the highest of these two probabilities "
            "for each simulation."
        )


# ============================================================
# MAIN DASHBOARD TAB
# ============================================================
with dashboard_tab:

    # ========================================================
    # FILE CHECKS AND LOADERS
    # ========================================================
    def show_missing_file_error(path: Path, label: str) -> None:

        st.error(f"{label} was not found: `{path.name}`")

        st.markdown("**Streamlit is looking in this directory:**")
        st.code(str(BASE_DIR))

        st.markdown("**Files visible to the deployed app:**")

        try:
            visible = sorted(p.name for p in BASE_DIR.iterdir())
            st.code(
                "\n".join(visible)
                if visible
                else "(directory is empty)"
            )
        except Exception as exc:
            st.code(str(exc))

        st.info(
            f"Place `{path.name}` in the same GitHub folder as `app.py`, "
            "commit it to the deployed branch, and reboot the app."
        )


    @st.cache_resource
    def load_model(model_file: str, modified_time: float):
        return joblib.load(model_file)


    @st.cache_data
    def load_dataset(
        dataset_file: str,
        modified_time: float
    ) -> pd.DataFrame:

        data = pd.read_csv(dataset_file)

        required = FEATURES + [TARGET]

        missing = [
            column
            for column in required
            if column not in data.columns
        ]

        if missing:
            raise ValueError(
                "The dataset is missing required columns: "
                + ", ".join(missing)
            )

        data = data[required].copy()

        for column in required:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

        data = data.dropna(
            subset=required
        ).reset_index(drop=True)

        if data.empty:
            raise ValueError(
                "The dataset contains no complete usable rows."
            )

        if not np.isfinite(
            data[FEATURES].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                "The feature columns contain infinite or invalid values."
            )

        labels = data[TARGET].to_numpy(dtype=float)

        if not np.isin(labels, [0, 1]).all():
            raise ValueError(
                "Unexpected target labels. Expected only 0 and 1."
            )

        data[TARGET] = data[TARGET].astype(int)

        return data


    # ========================================================
    # PAGE HEADER
    # ========================================================
    st.markdown(
        "<h1 style='text-align:center;color:#35c9ff !important;'>"
        "📡 COGNITIVE RADIO</h1>"
        "<h3 style='text-align:center;font-weight:400;'>"
        "AI-Based Spectrum Sensing Dashboard</h3>"
        "<p style='text-align:center;color:#91a9c4;'>"
        "Random Forest Classification | Manual Input and "
        "Synthetic Feature Simulation</p>",
        unsafe_allow_html=True,
    )

    st.divider()

    # ========================================================
    # LOAD MODEL AND DATASET
    # ========================================================
    if not MODEL_PATH.is_file():
        show_missing_file_error(
            MODEL_PATH,
            "Trained model file"
        )
        st.stop()

    if not DATASET_PATH.is_file():
        show_missing_file_error(
            DATASET_PATH,
            "Dataset file"
        )
        st.stop()

    try:
        model = load_model(
            str(MODEL_PATH),
            MODEL_PATH.stat().st_mtime
        )

    except Exception as exc:
        st.error("The trained model could not be loaded.")
        st.exception(exc)

        st.info(
            "Check that the deployed scikit-learn version matches "
            "the version used to save the model."
        )

        st.stop()

    try:
        dataset = load_dataset(
            str(DATASET_PATH),
            DATASET_PATH.stat().st_mtime
        )

    except Exception as exc:
        st.error("The dataset could not be loaded or validated.")
        st.exception(exc)
        st.stop()

    # ========================================================
    # MODEL VALIDATION
    # ========================================================
    if (
        hasattr(model, "n_features_in_")
        and int(model.n_features_in_) != len(FEATURES)
    ):
        st.error(
            f"The loaded model expects {model.n_features_in_} features, "
            f"but this app provides {len(FEATURES)}: "
            f"{', '.join(FEATURES)}."
        )
        st.stop()

    if not hasattr(model, "predict_proba"):
        st.error(
            "The loaded model does not support predict_proba(), "
            "which is required for confidence charts."
        )
        st.stop()

    try:
        model_classes = [
            int(value) for value in model.classes_
        ]

    except Exception:
        st.error(
            "The loaded model does not expose valid class labels."
        )
        st.stop()

    if 0 not in model_classes or 1 not in model_classes:
        st.error(
            "The loaded model must contain both class 0 "
            "(absent) and class 1 (present)."
        )
        st.stop()

    # ========================================================
    # FEATURE RANGES FROM DATASET
    # ========================================================
    FEATURE_RANGES = {
        feature: (
            float(dataset[feature].min()),
            float(dataset[feature].max()),
        )
        for feature in FEATURES
    }

    # ========================================================
    # SIDEBAR
    # ========================================================
    with st.sidebar:

        st.markdown("## 📡 SYSTEM PANEL")

        st.success("Random Forest Model Loaded")

        st.write("**Algorithm:** Tuned Random Forest")
        st.write("**Input features:** 3")
        st.write("**Output classes:** 2")

        st.divider()

        st.markdown("### Detection Classes")

        st.markdown("🟢 **Class 1 — Signal Present**")
        st.caption("Channel classified as occupied")

        st.markdown("🔵 **Class 0 — Signal Absent**")
        st.caption("Channel classified as vacant")

        st.divider()

        st.markdown("### Dataset Feature Ranges")

        for feature in FEATURES:

            low, high = FEATURE_RANGES[feature]

            st.caption(
                f"{feature}: {low:.4f} to {high:.4f}"
            )

    # ========================================================
    # DATASET OVERVIEW
    # ========================================================
    st.markdown("## 📊 DATASET OVERVIEW")

    class_counts = (
        dataset[TARGET]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    a, b, c = st.columns(3)

    a.metric(
        "Total Samples",
        f"{len(dataset):,}"
    )

    b.metric(
        "Signal Absent (0)",
        f"{int(class_counts.loc[0]):,}"
    )

    c.metric(
        "Signal Present (1)",
        f"{int(class_counts.loc[1]):,}"
    )

    st.caption(
        "The dataset is used to establish feature ranges and display "
        "the dataset summary. Random Feature Simulation generates "
        "new synthetic combinations; it does not select existing "
        "dataset rows."
    )

    # ========================================================
    # TESTING MODE
    # ========================================================
    st.divider()

    st.markdown("## ⚙️ SPECTRUM TESTING")

    mode = st.radio(
        "Select testing mode",
        [
            "Manual Input",
            "Random Feature Simulation"
        ],
        horizontal=True,
        key="testing_mode",
    )

    if "manual_result" not in st.session_state:
        st.session_state.manual_result = None

    if "simulation_results" not in st.session_state:
        st.session_state.simulation_results = None

    # ========================================================
    # MANUAL INPUT MODE
    # ========================================================
    if mode == "Manual Input":

        st.caption(
            "Enter feature values within the minimum and maximum "
            "observed in your dataset."
        )

        f1, f2, f3 = st.columns(3)

        power = f1.number_input(
            "Power",
            min_value=FEATURE_RANGES["Power"][0],
            max_value=FEATURE_RANGES["Power"][1],
            value=float(
                np.clip(
                    -92.0,
                    *FEATURE_RANGES["Power"]
                )
            ),
            format="%.6f",
            key="manual_power",
        )

        skew = f2.number_input(
            "Autocorr skew",
            min_value=FEATURE_RANGES["Autocorr skew"][0],
            max_value=FEATURE_RANGES["Autocorr skew"][1],
            value=float(
                np.clip(
                    9.0,
                    *FEATURE_RANGES["Autocorr skew"]
                )
            ),
            format="%.6f",
            key="manual_skew",
        )

        kurt = f3.number_input(
            "Autocorr kurt",
            min_value=FEATURE_RANGES["Autocorr kurt"][0],
            max_value=FEATURE_RANGES["Autocorr kurt"][1],
            value=float(
                np.clip(
                    120.0,
                    *FEATURE_RANGES["Autocorr kurt"]
                )
            ),
            format="%.6f",
            key="manual_kurt",
        )

        if st.button(
            "🚀 ANALYSE SPECTRUM",
            use_container_width=True,
            key="analyse_manual"
        ):

            try:

                input_df = pd.DataFrame(
                    [[power, skew, kurt]],
                    columns=FEATURES
                )

                predicted = int(
                    model.predict(input_df)[0]
                )

                probabilities = model.predict_proba(
                    input_df
                )[0]

                probability_map = {
                    int(class_label): float(probability) * 100.0
                    for class_label, probability
                    in zip(model.classes_, probabilities)
                }

                p_absent = probability_map[0]
                p_present = probability_map[1]

                confidence = max(
                    p_absent,
                    p_present
                )

                st.session_state.manual_result = {
                    "prediction": predicted,
                    "p_absent": p_absent,
                    "p_present": p_present,
                    "confidence": confidence,
                    "input": {
                        "Power": power,
                        "Autocorr skew": skew,
                        "Autocorr kurt": kurt
                    },
                }

            except Exception as exc:

                st.session_state.manual_result = None

                st.error(
                    "Prediction failed. Check the saved model "
                    "and its feature format."
                )

                st.exception(exc)

        result = st.session_state.manual_result

        if result is not None:

            st.divider()

            st.markdown("## 🔍 SPECTRUM SENSING RESULT")

            if result["prediction"] == 1:
                st.success(
                    "🟢 SIGNAL PRESENT — CHANNEL OCCUPIED"
                )
            else:
                st.info(
                    "🔵 SIGNAL ABSENT — CHANNEL VACANT"
                )

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Model Prediction",
                "PRESENT" if result["prediction"] == 1 else "ABSENT"
            )

            m2.metric(
                "Model Confidence",
                f"{result['confidence']:.2f}%"
            )

            m3.metric(
                "Signal Present Probability",
                f"{result['p_present']:.2f}%"
            )

            chart_left, chart_right = st.columns(2)

            with chart_left:

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=result["confidence"],
                        number={
                            "suffix": "%",
                            "font": {
                                "color": "white",
                                "size": 34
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
                            "bordercolor": "#244666",
                        },
                    )
                )

                gauge.update_layout(
                    height=280,
                    paper_bgcolor="#102640",
                    font={"color": "white"},
                    margin=dict(
                        l=20,
                        r=20,
                        t=35,
                        b=20
                    ),
                )

                st.plotly_chart(
                    gauge,
                    use_container_width=True
                )

            with chart_right:

                probability_df = pd.DataFrame(
                    {
                        "Class": [
                            "Signal Absent",
                            "Signal Present"
                        ],
                        "Probability": [
                            result["p_absent"],
                            result["p_present"]
                        ],
                    }
                )

                probability_fig = px.bar(
                    probability_df,
                    x="Class",
                    y="Probability",
                    text=probability_df["Probability"].map(
                        lambda value: f"{value:.2f}%"
                    ),
                    color="Class",
                    color_discrete_map={
                        "Signal Absent": "#35a7ff",
                        "Signal Present": "#16c784",
                    },
                )

                probability_fig.update_layout(
                    height=280,
                    paper_bgcolor="#102640",
                    plot_bgcolor="#102640",
                    font_color="white",
                    yaxis={
                        "range": [0, 110],
                        "title": "Probability (%)",
                        "gridcolor": "#29445f"
                    },
                    showlegend=False,
                )

                st.plotly_chart(
                    probability_fig,
                    use_container_width=True
                )

            st.markdown("### Analysed Input Values")

            st.dataframe(
                pd.DataFrame(
                    {
                        "Feature": FEATURES,
                        "Input Value": [
                            result["input"][feature]
                            for feature in FEATURES
                        ],
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    # ========================================================
    # RANDOM FEATURE SIMULATION MODE
    # ========================================================
    else:

        st.info(
            "This mode creates new synthetic feature combinations "
            "using random values between the minimum and maximum "
            "observed for each feature in your dataset. "
            "It does not use existing dataset rows or labels."
        )

        simulation_count = st.slider(
            "Number of random simulations",
            min_value=10,
            max_value=100,
            value=30,
            step=10,
            key="simulation_count",
        )

        if st.button(
            "🎲 GENERATE RANDOM SIMULATIONS",
            use_container_width=True,
            key="generate_simulations"
        ):

            try:

                rng = np.random.default_rng()

                generated_features = {}

                for feature in FEATURES:

                    low, high = FEATURE_RANGES[feature]

                    if low == high:

                        generated_features[feature] = np.full(
                            simulation_count,
                            low,
                            dtype=float
                        )

                    else:

                        generated_features[feature] = rng.uniform(
                            low,
                            high,
                            simulation_count
                        )

                simulated_inputs = pd.DataFrame(
                    generated_features,
                    columns=FEATURES
                )

                predicted_classes = model.predict(
                    simulated_inputs
                )

                predicted_probabilities = model.predict_proba(
                    simulated_inputs
                )

                model_class_order = [
                    int(value) for value in model.classes_
                ]

                absent_index = model_class_order.index(0)
                present_index = model_class_order.index(1)

                absent_probabilities = (
                    predicted_probabilities[:, absent_index] * 100.0
                )

                present_probabilities = (
                    predicted_probabilities[:, present_index] * 100.0
                )

                confidence_values = np.maximum(
                    absent_probabilities,
                    present_probabilities
                )

                results = simulated_inputs.copy()

                results.insert(
                    len(results.columns),
                    "Prediction",
                    [
                        "Signal Present" if int(value) == 1
                        else "Signal Absent"
                        for value in predicted_classes
                    ],
                )

                results["Absent Probability (%)"] = absent_probabilities

                results["Present Probability (%)"] = present_probabilities

                results["Confidence (%)"] = confidence_values

                results.insert(
                    0,
                    "Simulation",
                    np.arange(1, simulation_count + 1)
                )

                st.session_state.simulation_results = results

            except Exception as exc:

                st.session_state.simulation_results = None

                st.error(
                    "Random feature simulation failed."
                )

                st.exception(exc)

        simulation_results = st.session_state.simulation_results

        if simulation_results is not None:

            st.divider()

            st.markdown("## 📈 RANDOM SIMULATION RESULTS")

            present_count = int(
                (
                    simulation_results["Prediction"]
                    == "Signal Present"
                ).sum()
            )

            absent_count = int(
                (
                    simulation_results["Prediction"]
                    == "Signal Absent"
                ).sum()
            )

            average_confidence = float(
                simulation_results["Confidence (%)"].mean()
            )

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Signal Present",
                present_count
            )

            metric2.metric(
                "Signal Absent",
                absent_count
            )

            metric3.metric(
                "Average Confidence",
                f"{average_confidence:.2f}%"
            )

            # ------------------------------------------------
            # CONFIDENCE VARIATION GRAPH
            # ------------------------------------------------
            st.markdown(
                "### Confidence Variation Across Simulations"
            )

            confidence_fig = px.line(
                simulation_results,
                x="Simulation",
                y="Confidence (%)",
                markers=True,
                labels={
                    "Simulation": "Simulation Number",
                    "Confidence (%)": "Model Confidence (%)",
                },
            )

            confidence_fig.update_layout(
                paper_bgcolor="#102640",
                plot_bgcolor="#102640",
                font_color="white",
                yaxis={
                    "range": [0, 105],
                    "title": "Confidence (%)",
                    "gridcolor": "#29445f"
                },
                xaxis={
                    "title": "Simulation Number",
                    "gridcolor": "#29445f"
                },
                height=350,
            )

            st.plotly_chart(
                confidence_fig,
                use_container_width=True
            )

            # ------------------------------------------------
            # SIGNAL PROBABILITY GRAPH
            # ------------------------------------------------
            st.markdown(
                "### Signal Probability Variation"
            )

            probability_long = simulation_results.melt(
                id_vars="Simulation",
                value_vars=[
                    "Absent Probability (%)",
                    "Present Probability (%)"
                ],
                var_name="Signal Class",
                value_name="Probability (%)",
            )

            probability_fig = px.line(
                probability_long,
                x="Simulation",
                y="Probability (%)",
                color="Signal Class",
                markers=True,
                labels={
                    "Simulation": "Simulation Number"
                },
                color_discrete_map={
                    "Absent Probability (%)": "#35a7ff",
                    "Present Probability (%)": "#16c784",
                },
            )

            probability_fig.update_layout(
                paper_bgcolor="#102640",
                plot_bgcolor="#102640",
                font_color="white",
                yaxis={
                    "range": [0, 105],
                    "title": "Probability (%)",
                    "gridcolor": "#29445f"
                },
                xaxis={
                    "title": "Simulation Number",
                    "gridcolor": "#29445f"
                },
                height=350,
            )

            st.plotly_chart(
                probability_fig,
                use_container_width=True
            )

            # ------------------------------------------------
            # RESULTS TABLE
            # ------------------------------------------------
            st.markdown(
                "### Generated Feature Values and Predictions"
            )

            st.dataframe(
                simulation_results.round(4),
                use_container_width=True,
                hide_index=True,
            )

            # ------------------------------------------------
            # DOWNLOAD CSV
            # ------------------------------------------------
            csv_data = simulation_results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ DOWNLOAD SIMULATION RESULTS",
                data=csv_data,
                file_name="random_feature_simulation.csv",
                mime="text/csv",
            )

            st.caption(
                "These are synthetic inputs, not live RF measurements. "
                "Randomly combining individual feature values within "
                "their observed ranges does not guarantee that every "
                "combination is physically realistic. Model confidence "
                "is not the same as verified real-world accuracy."
            )

    # ========================================================
    # MODEL FEATURE IMPORTANCE
    # ========================================================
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

            importance_df = pd.DataFrame(
                {
                    "Feature": FEATURES,
                    "Importance (%)": importance_values * 100.0,
                }
            ).sort_values("Importance (%)")

            importance_fig = px.bar(
                importance_df,
                x="Importance (%)",
                y="Feature",
                orientation="h",
                text=importance_df["Importance (%)"].map(
                    lambda value: f"{value:.2f}%"
                ),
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
            )

            st.plotly_chart(
                importance_fig,
                use_container_width=True
            )

        else:

            st.warning(
                "The loaded model's feature-importance length "
                "does not match the three dashboard features."
            )

    else:

        st.info(
            "Feature importance is not exposed by this saved model."
        )

    # ========================================================
    # FOOTER
    # ========================================================
    st.divider()

    st.markdown(
        "<p style='text-align:center;color:#91a9c4;'>"
        "AI-Based Cognitive Radio Spectrum Sensing | "
        "Tuned Random Forest Classification</p>"
        "<p style='text-align:center;color:#637f9d;font-size:12px;'>"
        "This dashboard uses manual inputs or synthetic feature "
        "simulations. It is not connected to live RF hardware or an SDR."
        "</p>",
        unsafe_allow_html=True,
    )
