import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Crop Disease Detection",
    page_icon="🌱",
    layout="centered"
)

# ---------------- BASE DIR ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- LOAD MODEL ----------------
MODEL_PATH = os.path.join(BASE_DIR, "plant_disease_model_inference.keras")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False   # IMPORTANT to avoid old training issues
)

# ---------------- CLASS NAMES (EXACT TRAINING ORDER) ----------------
class_names = [
    'Pepper__bell___Bacterial_spot',
    'Pepper__bell___healthy',
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato___Bacterial_spot',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites_Two_spotted_spider_mite',
    'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus',
    'Tomato___healthy'
]

# ---------------- UI ----------------
st.title("🌱 AI Crop Disease Detection")
st.write("Upload a **leaf image** to detect crop disease and confidence score.")

uploaded_file = st.file_uploader(
    "📷 Upload leaf image",
    type=["jpg", "jpeg", "png"]
)

# ---------------- PREDICTION ----------------
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image", use_column_width=True)

    # Preprocess
    img = image.resize((224, 224))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)
    predicted_index = int(np.argmax(prediction))
    confidence = float(np.max(prediction) * 100)
    predicted_class = class_names[predicted_index]

    # Health status
    if "healthy" in predicted_class.lower():
        status = "Healthy 🌿"
    else:
        status = "Diseased ⚠️"

    # Results
    st.success(f"🦠 **Prediction:** {predicted_class}")
    st.info(f"🌱 **Plant Status:** {status}")
    st.warning(f"📊 **Confidence:** {confidence:.2f}%")

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption(
    "AI-Based Crop Disease Detection using Deep Learning | Capstone Project"
)
