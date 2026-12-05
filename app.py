
import streamlit as st
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("tuned_random_forest.pkl")

# Page configuration
st.set_page_config(
    page_title="Cognitive Radio Spectrum Sensing",
    page_icon="📡",
    layout="centered"
)

# Dashboard styling
st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
.result {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.title("📡 Cognitive Radio Spectrum Sensing")
st.markdown("### AI-Based Signal Detection Dashboard")
st.write("Enter the three signal features to identify the channel status.")

st.divider()

# Input features
st.subheader("Signal Feature Inputs")

power = st.number_input("Power", value=0.0, format="%.6f")
skew = st.number_input("Autocorr skew", value=0.0, format="%.6f")
kurt = st.number_input("Autocorr kurt", value=0.0, format="%.6f")

# Prediction
if st.button("🔍 Detect Signal", use_container_width=True):

    input_data = pd.DataFrame([{
        "Power": power,
        "Autocorr skew": skew,
        "Autocorr kurt": kurt
    }])

    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("Detection Result")

    if int(prediction) == 1:
        st.markdown("""
        <div class="result" style="background-color:#14532d;">
            <h2>🟢 SIGNAL PRESENT</h2>
            <h3>CHANNEL OCCUPIED</h3>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result" style="background-color:#7f1d1d;">
            <h2>🔴 SIGNAL ABSENT</h2>
            <h3>CHANNEL VACANT</h3>
        </div>
        """, unsafe_allow_html=True)

    st.caption("Prediction generated using the trained Random Forest model.")

st.divider()
st.caption("AI-Based Cognitive Radio Spectrum Sensing | ECE Project")
