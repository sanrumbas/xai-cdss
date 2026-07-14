import cv2
import numpy as np
import tensorflow as tf

MODEL_PATH = "models/cnn_model.h5"
IMG_SIZE = 150

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

LABELS = {
    0: "NORMAL",
    1: "PNEUMONIA"
}


def preprocess_image(img_path):
    img = cv2.imread(img_path)

    if img is None:
        raise ValueError("Invalid image")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    img = img.astype(np.float32) / 255.0

    return np.expand_dims(img, axis=0)


def predict(img_path):
    img = preprocess_image(img_path)

    prediction = float(model.predict(img, verbose=0)[0][0])

    label = 1 if prediction > 0.5 else 0

    confidence = prediction if label == 1 else 1 - prediction

    return LABELS[label], confidence, prediction