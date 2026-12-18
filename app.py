import streamlit as st
import cv2
import joblib
import numpy as np
from PIL import Image
from pathlib import Path
from skimage.feature import hog

st.set_page_config(
    page_title="Cats vs Dogs Classifier",
    page_icon="🐱",
    layout="centered"
)

MODEL_PATH = Path(__file__).resolve().parent / "models" / "cats_dogs_svm_12orient.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

def predict_image(image):
    image = np.array(image.convert("RGB"))
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    image = cv2.resize(image, (96, 96))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = hog(
        gray,
        orientations=12,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    features = features.reshape(1, -1)

    prediction = model.predict(features)[0]
    score = model.decision_function(features)[0]

    return prediction, score


st.title("🐱 Cats vs Dogs Classifier")
st.write("Upload an image and let Machine Learning identify whether it is a cat or a dog.")

st.divider()

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("🔍 Predict Image", use_container_width=True):
        with st.spinner("Analyzing image..."):
            prediction, score = predict_image(image)

        if prediction == 0:
            st.success("🐱 Prediction: CAT")
        else:
            st.success("🐶 Prediction: DOG")

        st.metric("Decision Score", f"{score:.4f}")

        st.caption("A negative decision score indicates CAT; a positive score indicates DOG.")

st.divider()

st.subheader("Model Information")
col1, col2 = st.columns(2)

with col1:
    st.metric("Validation Accuracy", "71.75%")

with col2:
    st.metric("Algorithm", "Linear SVM")

st.write("**Feature Extraction:** Histogram of Oriented Gradients (HOG)")
st.write("**Image Size:** 96 × 96 pixels")
st.write("**HOG Orientations:** 12")
st.write("**Training Dataset:** 10,000 images")

st.caption("Developed as part of Prodigy InfoTech Machine Learning Internship – Task 03.")
