import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# Load model
model = tf.keras.models.load_model("mobilenetv2_leaf.h5")

# Title
st.title("🌿 Medicinal Leaves Identification")

# Upload image
uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)
    class_names = ["Neem", "Tulsi", "Aloe Vera"]  # update yours

    result = class_names[np.argmax(prediction)]

    st.success(f"Predicted: {result}")
