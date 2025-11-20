import os
import json
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# =======================================================
# PATH SETUP
# =======================================================
CURRENT_SCRIPT = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(CURRENT_SCRIPT)

MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "waste_classification.h5")
CLASS_INDICES_FILE = os.path.join(MODEL_DIR, "class_indices.json")
CONFIG_FILE = os.path.join(MODEL_DIR, "config.json")

# =======================================================
# UI CONFIG
# =======================================================
st.set_page_config(page_title="Waste Classification", page_icon="♻️", layout="centered")

st.title("♻️ Waste Classification App")
st.markdown("""
Upload an image to classify it as **Degradable** or **Non-Degradable**  
using a deep learning model trained on your waste dataset.
""")

# =======================================================
# SIDEBAR CONTENT
# =======================================================
st.sidebar.title("⚙️ Environment")

st.sidebar.header("About the Project")
st.sidebar.markdown("""
This AI model classifies waste into **Degradable** and **Non-Degradable**  
to promote responsible waste handling.
""")

st.markdown("---")


st.sidebar.header("Model Information")
st.sidebar.markdown("""
- **Model:** MobileNetV2 (Transfer Learning)  
- **Input Size:** 150 × 150  
- **Output:** 2 Classes  
""")



# =======================================================
# LOAD MODEL
# =======================================================
@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(path)

model = load_model(MODEL_PATH)

# =======================================================
# LOAD LABEL MAPPING
# =======================================================
def load_labels():
    try:
        with open(CLASS_INDICES_FILE, "r") as f:
            ci = json.load(f)
        idx_to_name = {int(v): k for k, v in ci.items()}
        return [idx_to_name[i] for i in sorted(idx_to_name)]
    except:
        return ["Degradable", "Non-Degradable"]

class_labels = load_labels()

# =======================================================
# LOAD OPTIMAL THRESHOLD
# =======================================================
def load_optimal_threshold():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                return float(json.load(f).get("optimal_threshold", 0.5))
        except:
            return 0.5
    return 0.5

recommended_threshold = load_optimal_threshold()

# =======================================================
# THRESHOLD SLIDER
# =======================================================
threshold = st.sidebar.slider(
    "Decision Threshold",
    0.0, 1.0,
    value=recommended_threshold,
    step=0.01
)

st.sidebar.write(f"🔎 Recommended Threshold: **{recommended_threshold:.2f}**")

# =======================================================
# PREPROCESS FUNCTION
# =======================================================
def preprocess(file):
    img = image.load_img(file, target_size=(150, 150))
    arr = image.img_to_array(img) / 255.0
    return img, np.expand_dims(arr, 0)

# =======================================================
# UPLOAD
# =======================================================
uploaded = st.file_uploader("📤 Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded:
    img_display, arr = preprocess(uploaded)
    st.image(img_display, caption="Uploaded Image", use_container_width=True)

    preds = model.predict(arr)

    # softmax or sigmoid logic
    if preds.shape[-1] == 1:  # sigmoid
        prob = float(preds[0][0])
        pred_idx = int(prob >= threshold)
    else:  # softmax
        prob = float(np.max(preds))
        pred_idx = int(np.argmax(preds))

    label = class_labels[pred_idx]

    # =======================================================
    # OUTPUT
    # =======================================================
    st.success(f"### 🧩 Prediction: **{label}**")
    st.markdown(f"**Probability:** `{prob:.4f}`")

    st.progress(prob)

    # CORRECT explanation logic
    if label.lower() == "degradable":
        st.info("♻️ This item is biodegradable and decomposes naturally.")
    elif label.lower() == "non degradable" or label.lower() == "non-degradable":
        st.warning("🚫 This item is non-biodegradable — recycle responsibly.")
    else:
        st.info("ℹ️ Classification info not available.")

# =======================================================
# EXTRA INFO
# =======================================================
st.markdown("---")
st.subheader("🧠 How It Works")
st.markdown("""
- Image is resized to **150×150** and normalized.  
- Features extracted using **MobileNetV2**.  
- Probability computed using **softmax**.  
- Decision threshold applied to choose final label.  
""")


