import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

MODEL_PATH = "model/garbage_classifier.h5"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

st.set_page_config(page_title="Garbage Classification", page_icon="♻️")
st.title("Garbage Classification")
st.write("Take a photo or upload one to find out the type of waste.")


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


model = get_model()

img_file = st.camera_input("Take a photo")
if img_file is None:
    img_file = st.file_uploader("Or upload a photo", type=["jpg", "jpeg", "png"])

if img_file is not None:
    img = Image.open(img_file).convert("RGB").resize((224, 224))
    x = np.expand_dims(np.array(img, dtype="float32"), axis=0)
    x = preprocess_input(x)
    pred = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(pred))

    st.image(img_file)
    st.subheader(f"Prediction: {CLASSES[idx]} ({pred[idx] * 100:.2f}%)")
    st.bar_chart(dict(zip(CLASSES, [float(p) for p in pred])))
