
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
# LOAD ORIGINAL DATASET AND SELECT RANDOM REAL ROWS
# =====================================================

@st.cache_data
def load_dataset():
    data = pd.read_csv("dataset.csv")
    required_columns = FEATURES + ["Signal presence (any)"]
    missing = [col for col in required_columns if col not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data = data[required_columns].dropna().copy()
    data["Signal presence (any)"] = data["Signal presence (any)"].astype(int)
    return data

dataset = load_dataset()


def generate_test_inputs(count=20):
    """Randomly select actual rows from the original dataset.
    The target label is stored only for comparison, never passed to the model.
    """
    selected = dataset.sample(n=min(count, len(dataset)), replace=False)

    samples = []
    for row_index, row in selected.iterrows():
        sample = {feature: float(row[feature]) for feature in FEATURES}
        sample["actual_label"] = int(row["Signal presence (any)"])
        sample["dataset_row"] = int(row_index)
        samples.append(sample)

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
