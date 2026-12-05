from pathlib import Path
import traceback

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# PAGE CONFIG + FILE LOCATIONS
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

# These ranges describe the supplied dataset, not universal RF limits.
FEATURE_RANGES = {
    "Power": (-93.964806, -79.491580),
    "Autocorr skew": (-0.438609, 10.767625),
    "Autocorr kurt": (1.503427, 144.319729),
}

# ============================================================
# VISUAL STYLE
# ============================================================
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #071426 0%, #0b1d35 100%); }
    header { visibility: hidden; }
    .block-container { max-width: 1450px; padding-top: 1.8rem; padding-bottom: 2rem; }
    h1, h2, h3 { color: #eaf2ff !important; }
    p, label, .stMarkdown { color: #c5d4e8; }
    div[data-testid="stMetric"] { background: #112943; border: 1px solid #23466b; padding: 16px; border-radius: 13px; }
    div[data-testid="stMetricValue"] { color: #35c9ff; }
    .stButton > button { background: linear-gradient(90deg, #087bce, #13b8c9); color: white; border: 0; border-radius: 10px; min-height: 2.8em; font-weight: 700; }
    div[data-testid="stSidebar"] { background: #09182a; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# FILE CHECKS + LOADERS
# ============================================================
def show_missing_file_error(path: Path, label: str) -> None:
    st.error(f"{label} was not found: `{path.name}`")
    st.markdown("**Streamlit is looking in this directory:**")
    st.code(str(BASE_DIR))
    st.markdown("**Files visible to the deployed app:**")
    try:
        visible = sorted(p.name for p in BASE_DIR.iterdir())
        st.code("\n".join(visible) if visible else "(directory is empty)")
    except Exception as exc:
        st.code(str(exc))
    st.info(
        f"Upload `{path.name}` to the same GitHub folder as `app.py`, "
        "commit it to the branch used by Streamlit, and reboot the app."
    )


@st.cache_resource
def load_model(model_file: str, modified_time: float):
    # modified_time is part of the cache key so a replaced model is reloaded.
    return joblib.load(model_file)


@st.cache_data
def load_dataset(dataset_file: str, modified_time: float) -> pd.DataFrame:
    data = pd.read_csv(dataset_file)
    required = FEATURES + [TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            "The dataset is missing required columns: " + ", ".join(missing)
        )

    data = data[required].copy()
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=required).reset_index(drop=True)
    data[TARGET] = data[TARGET].astype(int)

    invalid_labels = sorted(set(data[TARGET].unique()) - {0, 1})
    if invalid_labels:
