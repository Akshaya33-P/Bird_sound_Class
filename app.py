import os
import sys
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import librosa.display
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    AUDIO_DIR, IMAGES_DIR, PLOTS_DIR, MODELS_DIR,
    CLASS_NAMES, CLASS_DISPLAY_NAMES, NUM_CLASSES,
    SAMPLE_RATE, DURATION, MODEL_CONFIGS, ensure_dirs
)

st.set_page_config(page_title="Bird Sound Classifier", layout="wide")

# =========================
# HELPER FUNCTION
# =========================
def display_prediction_results(result):
    from src.predict import get_bird_image_path

    top_species, top_display, top_conf = result['predictions'][0]

    col1, col2 = st.columns([1, 2])

    with col1:
        img = get_bird_image_path(top_species)
        if img:
            st.image(Image.open(img))

    with col2:
        st.write(f"### {top_display}")
        st.write(f"Confidence: {top_conf*100:.2f}%")

    st.subheader("Top Predictions")
    for species, name, conf in result['predictions']:
        st.write(f"{name}: {conf*100:.2f}%")
        st.progress(conf)

    fig, ax = plt.subplots()
    librosa.display.waveshow(result['waveform'], sr=result['sample_rate'], ax=ax)
    st.pyplot(fig)
    plt.close()


# =========================
# SIDEBAR
# =========================
page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Detect", "Performance"]
)

# =========================
# DASHBOARD
# =========================
if page == "Dashboard":
    st.title("Bird Sound Classification")

    total = 0
    for cls in CLASS_NAMES:
        path = os.path.join(AUDIO_DIR, cls)
        if os.path.exists(path):
            total += len(os.listdir(path))

    st.write("Total samples:", total)
    st.write("Classes:", NUM_CLASSES)

# =========================
# DETECT
# =========================
elif page == "Detect":
    from src.predict import predict_from_file, get_available_models

    models = get_available_models()

    if not models:
        st.error("No models found")
        st.stop()

    model = st.selectbox("Select Model", models)

    file = st.file_uploader("Upload Audio")

    if file:
        path = os.path.join(MODELS_DIR, "temp.wav")
        with open(path, "wb") as f:
            f.write(file.getbuffer())

        st.audio(file)

        if st.button("Predict"):
            result = predict_from_file(path, model)
            display_prediction_results(result)

        os.remove(path)

# =========================
# PERFORMANCE
# =========================
elif page == "Performance":
    st.title("Model Performance")

    for config in MODEL_CONFIGS:
        name = config['name']

        cm = os.path.join(PLOTS_DIR, f'confusion_matrix_{name}.png')
        if os.path.exists(cm):
            st.image(Image.open(cm), caption="Confusion Matrix")

        curve = os.path.join(PLOTS_DIR, f'training_curves_{name}.png')
        if os.path.exists(curve):
            st.image(Image.open(curve), caption="Training Curves")

    per_class = os.path.join(PLOTS_DIR, 'per_class_accuracy.png')
    if os.path.exists(per_class):
        st.image(Image.open(per_class), caption="Per-Class Accuracy")
