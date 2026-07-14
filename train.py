import os

# -------------------------------------------------
# FIX TENSORFLOW WARNINGS
# -------------------------------------------------
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.utils import class_weight
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# -------------------------------------------------
# CONFIG
# -------------------------------------------------
IMG_SIZE = 150
BATCH_SIZE = 32
EPOCHS = 15

CATEGORIES = [
    "NORMAL",
    "PNEUMONIA"
]

# -------------------------------------------------
# DATA LOADER
# -------------------------------------------------
def load_data(path):

    data = []
    labels = []

    for category in CATEGORIES:

        folder = os.path.join(path, category)

        label = CATEGORIES.index(category)

        for img_name in os.listdir(folder):

            img_path = os.path.join(folder, img_name)

            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )

            img = cv2.resize(
                img,
                (IMG_SIZE, IMG_SIZE)
            )

            data.append(img)
            labels.append(label)

    data = np.array(
        data,
        dtype=np.float32
    ) / 255.0

    labels = np.array(labels)

    return data, labels


# -------------------------------------------------
# LOAD DATA
# -------------------------------------------------
print("\nLoading Dataset...\n")

train_data, train_labels = load_data(
    "dataset/train"
)

test_data, test_labels = load_data(
    "dataset/test"
)

print("Train shape:", train_data.shape)
print("Test shape :", test_data.shape)

# -------------------------------------------------
# CLASS WEIGHTS
# -------------------------------------------------
class_weights = class_weight.compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_labels),
    y=train_labels
)

class_weights = dict(
    enumerate(class_weights)
)

print("\nClass Weights:")
print(class_weights)

# -------------------------------------------------
# DATA AUGMENTATION
# -------------------------------------------------
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.10,
    width_shift_range=0.10,
    height_shift_range=0.10,
    horizontal_flip=True
)

datagen.fit(train_data)

# -------------------------------------------------
# BUILD MODEL
# -------------------------------------------------
print("\nBuilding CNN Model...\n")

inputs = tf.keras.Input(
    shape=(150, 150, 3)
)

# BLOCK 1
x = layers.Conv2D(
    32,
    (3, 3),
    padding="same",
    activation="relu"
)(inputs)

x = layers.BatchNormalization()(x)

x = layers.MaxPooling2D()(x)

# BLOCK 2
x = layers.Conv2D(
    64,
    (3, 3),
    padding="same",
    activation="relu"
)(x)

x = layers.BatchNormalization()(x)

x = layers.MaxPooling2D()(x)

# BLOCK 3
x = layers.Conv2D(
    128,
    (3, 3),
    padding="same",
    activation="relu"
)(x)

x = layers.BatchNormalization()(x)

x = layers.MaxPooling2D()(x)

# BLOCK 4 (IMPORTANT FOR GRADCAM)
x = layers.Conv2D(
    256,
    (3, 3),
    padding="same",
    activation="relu",
    name="last_conv"
)(x)

x = layers.BatchNormalization()(x)

x = layers.MaxPooling2D()(x)

# CLASSIFIER
x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(
    256,
    activation="relu"
)(x)

x = layers.Dropout(0.4)(x)

outputs = layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = tf.keras.Model(
    inputs,
    outputs
)

# -------------------------------------------------
# IMPORTANT FIX
# -------------------------------------------------
print("\nCompiling Model...\n")

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(),
        tf.keras.metrics.Recall()
    ]
)

# -------------------------------------------------
# MODEL SUMMARY
# -------------------------------------------------
model.summary()

# -------------------------------------------------
# CALLBACKS
# -------------------------------------------------
callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2
    )
]

# -------------------------------------------------
# TRAIN MODEL
# -------------------------------------------------
print("\nStarting Training...\n")

history = model.fit(

    datagen.flow(
        train_data,
        train_labels,
        batch_size=BATCH_SIZE
    ),

    epochs=EPOCHS,

    validation_data=(
        test_data,
        test_labels
    ),

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1
)

# -------------------------------------------------
# EVALUATION
# -------------------------------------------------
print("\nEvaluating Model...\n")

predictions = model.predict(
    test_data,
    verbose=0
)

predictions = (
    predictions > 0.5
).astype("int32")

cm = confusion_matrix(
    test_labels,
    predictions
)

report = classification_report(
    test_labels,
    predictions,
    target_names=CATEGORIES
)

print("\nConfusion Matrix:\n")
print(cm)

print("\nClassification Report:\n")
print(report)

# -------------------------------------------------
# SAVE MODEL
# -------------------------------------------------
os.makedirs(
    "models",
    exist_ok=True
)

model.save(
    "models/cnn_model.h5"
)

print("\nModel saved successfully")