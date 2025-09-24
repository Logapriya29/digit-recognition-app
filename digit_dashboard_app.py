import os
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, ImageChops
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas
import pandas as pd

st.set_page_config(page_title="Digit Recognition Dashboard", layout="wide")

st.title("🖌 Handwritten Digit Recognition Dashboard")
st.write("Draw a digit (0–9). The app will return **Positive** only when it's confidently a digit. "
         "Letters/scribbles will return **Negative**.")

# ---------------------------
# Preprocessing function
# ---------------------------
def preprocess_pil_image(pil_img):
    img = pil_img.convert("L")
    arr = np.array(img)
    if arr.max() == 0:
        return np.zeros((28, 28), dtype=np.float32)

    mask = arr > 10
    if not mask.any():
        return np.zeros((28, 28), dtype=np.float32)

    ys, xs = np.where(mask)
    ymin, ymax = ys.min(), ys.max()
    xmin, xmax = xs.min(), xs.max()
    cropped = img.crop((xmin, ymin, xmax + 1, ymax + 1))

    w, h = cropped.size
    target_max = 20
    scale = target_max / max(w, h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    new_img = Image.new("L", (28, 28), color=0)
    left, top = (28 - new_w) // 2, (28 - new_h) // 2
    new_img.paste(resized, (left, top))

    arr2 = np.array(new_img).astype(np.float32)
    total = arr2.sum()
    if total > 0:
        ys, xs = np.indices(arr2.shape)
        cx = (arr2 * xs).sum() / total
        cy = (arr2 * ys).sum() / total
        shift_x, shift_y = int(round(14 - cx)), int(round(14 - cy))
        new_img = ImageChops.offset(new_img, shift_x, shift_y)

    return np.array(new_img).astype(np.float32) / 255.0

# ---------------------------
# Load model (classifier only for dashboard demo)
# ---------------------------
@st.cache_resource
def load_model_and_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    x_train, x_test = np.expand_dims(x_train, -1), np.expand_dims(x_test, -1)

    # Simple CNN
    inp = tf.keras.layers.Input(shape=(28, 28, 1))
    x = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same")(inp)
    x = tf.keras.layers.MaxPool2D(2)(x)
    x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPool2D(2)(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    out = tf.keras.layers.Dense(10, activation="softmax")(x)
    model = tf.keras.Model(inp, out)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    model.fit(x_train, y_train, validation_data=(x_test, y_test), epochs=3, batch_size=64, verbose=0)
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    return model, test_acc

model, test_acc = load_model_and_data()
st.sidebar.success(f"✅ Model Test Accuracy: {test_acc:.2%}")

# ---------------------------
# Canvas UI
# ---------------------------
col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("Draw Here")
    canvas_result = st_canvas(
        fill_color="#000000",
        stroke_width=20,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
    )
    predict_btn = st.button("Predict")
    clear_btn = st.button("Clear Canvas")

if clear_btn:
    st.experimental_rerun()

# ---------------------------
# Prediction
# ---------------------------
if predict_btn and canvas_result.image_data is not None:
    pil = Image.fromarray(canvas_result.image_data.astype("uint8"), "RGBA").convert("L")
    processed = preprocess_pil_image(pil)

    inp = np.expand_dims(processed, axis=(0, -1)).astype("float32")
    probs = model.predict(inp, verbose=0)[0]
    top1 = float(probs.max())
    pred_digit = int(probs.argmax())

    # Decision: Positive only if confidence >= 0.8
    result = "✅ Positive" if top1 >= 0.8 else "❌ Negative"

    with col2:
        st.subheader("Result")
        st.image((processed * 255).astype("uint8"), caption="Processed 28x28", width=120)
        st.write(f"**Prediction:** {pred_digit}")
        st.write(f"**Confidence:** {top1*100:.2f}%")
        st.write(f"**Final Result:** {result}")

        st.subheader("Probability Distribution")
        df = pd.DataFrame({"Digit": list(range(10)), "Probability": probs})
        st.bar_chart(df.set_index("Digit"))

        # Export option
        if st.button("Download Prediction as CSV"):
            df_out = pd.DataFrame({"Digit": list(range(10)), "Probability": probs})
            df_out.to_csv("prediction.csv", index=False)
            st.success("Prediction exported as prediction.csv ✅")
