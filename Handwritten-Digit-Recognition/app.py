
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="centered"
)

st.title("✍️ Handwritten Digit Recognition")
st.write("Upload a handwritten digit image from 0 to 9.")

# -----------------------------
# Prediction History
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------
# Load Trained Model
# -----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "models/handwritten_digit_model.keras"
    )

try:
    model = load_model()
    st.success("Model loaded successfully!")
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# -----------------------------
# Image Preprocessing
# -----------------------------
def preprocess_image(image):
    # Convert image to grayscale
    image = image.convert("L")

    # Convert dark handwriting to white strokes
    image = ImageOps.invert(image)

    # Detect the digit area
    threshold_image = image.point(
        lambda pixel: 255 if pixel > 30 else 0
    )

    bbox = threshold_image.getbbox()

    if bbox is None:
        return None

    # Crop around the digit
    image = image.crop(bbox)

    # Resize while preserving proportions
    image.thumbnail((20, 20))

    # Create a black 28x28 background
    canvas = Image.new("L", (28, 28), 0)

    # Center the digit
    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    return canvas

# -----------------------------
# Upload Image
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload your handwritten digit",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    original_image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(original_image, width=200)

    if st.button("Recognize Digit", type="primary"):

        # Prepare image
        processed_image = preprocess_image(original_image)

        if processed_image is None:
            st.error("No clear digit detected. Please upload another image.")

        else:
            # Show processed image
            st.subheader("Processed Image (28 × 28)")
            st.image(
                processed_image.resize((140, 140)),
                caption="Image sent to the model",
                width=140
            )

            # Convert image into NumPy array
            image_array = np.array(
                processed_image
            ).astype("float32") / 255.0

            image_array = image_array.reshape(1, 28, 28, 1)

            # Model prediction
            prediction = model.predict(
                image_array,
                verbose=0
            )

            digit = int(np.argmax(prediction))
            confidence = float(np.max(prediction)) * 100

            # Save prediction
            st.session_state.history.append({
                "Digit": digit,
                "Confidence": f"{confidence:.2f}%"
            })

            # Display prediction
            st.success(f"Predicted Digit: {digit}")
            st.write(f"Confidence: {confidence:.2f}%")

            # Display prediction probabilities
            st.subheader("Prediction Probabilities")

            probabilities = prediction[0] * 100

            for i, probability in enumerate(probabilities):
                st.write(f"Digit {i}: {probability:.2f}%")
                st.progress(float(probability / 100))

# -----------------------------
# Prediction History
# -----------------------------
st.divider()

st.subheader("📜 Prediction History")

if st.session_state.history:
    st.table(st.session_state.history)
else:
    st.info("No predictions yet. Upload an image and recognize a digit.")

# -----------------------------
# Clear History
# -----------------------------
if st.button("Clear History"):
    st.session_state.history = []
    st.rerun()
