import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.models import Sequential

IMAGE_SIZE = (200, 200)
WEIGHTS_FILE = "helmnet_head.npz"

st.set_page_config(page_title="HelmNet: Helmet Detection", page_icon="⛑️")


@st.cache_resource
def load_model():
    # Same architecture as model3 in the notebook: frozen VGG16 + FFNN
    base = VGG16(weights="imagenet", include_top=False, input_shape=(200, 200, 3))
    base.trainable = False
    model = Sequential([
        base,
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.4),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid"),
    ])
    model.build((None, 200, 200, 3))
    saved = np.load(WEIGHTS_FILE)
    dense_layers = [layer for layer in model.layers if isinstance(layer, Dense)]
    for i, layer in enumerate(dense_layers):
        layer.set_weights([saved[f"dense{i}_w"], saved[f"dense{i}_b"]])
    return model


def prepare_image(image):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype="float32") / 255.0
    return array.reshape(1, 200, 200, 3)


st.title("⛑️ HelmNet: Safety Helmet Detection")
st.write(
    "Upload a photo of a worker. The model (VGG16 + dense layers) "
    "checks whether the worker is wearing a safety helmet."
)

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded image", use_container_width=True)

    with st.spinner("Loading the model and checking the image..."):
        model = load_model()
        probability = float(model.predict(prepare_image(image), verbose=0)[0][0])

    if probability >= 0.5:
        st.success(f"✅ With helmet (confidence {probability:.0%})")
    else:
        st.error(f"⚠️ Without helmet (confidence {1 - probability:.0%})")

st.caption("Built by Noha Nway. Trained on 631 images of workers with and without helmets.")
