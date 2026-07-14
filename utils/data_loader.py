import os
import cv2
import numpy as np

IMG_SIZE = 150
CATEGORIES = ["NORMAL", "PNEUMONIA"]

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

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            data.append(img)
            labels.append(label)

    data = np.array(data, dtype=np.float32) / 255.0
    labels = np.array(labels)

    return data, labels