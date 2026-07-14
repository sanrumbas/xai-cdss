import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from utils.data_loader import load_data
from explainability.gradcam import get_gradcam
from trust.trust_analysis import trust_before, trust_after

model = tf.keras.models.load_model("models/cnn_model.h5")


def evaluate_trust(test_path="dataset/test", sample_size=200):

    X_test, y_test = load_data(test_path)

    # Shuffle for randomness
    idx = np.random.permutation(len(X_test))
    X_test = X_test[idx]
    y_test = y_test[idx]

    X_test = X_test[:sample_size]
    y_test = y_test[:sample_size]

    before_scores = []
    after_scores = []

    correct_after = []
    wrong_after = []

    for i in range(len(X_test)):

        img = np.expand_dims(X_test[i], axis=0)

        pred = model.predict(img, verbose=0)[0][0]

        label = int(pred > 0.5)

        heatmap = get_gradcam(model, img)

        t_before = trust_before(pred)
        t_after = trust_after(pred, heatmap)

        before_scores.append(t_before)
        after_scores.append(t_after)

        if label == y_test[i]:
            correct_after.append(t_after)
        else:
            wrong_after.append(t_after)

    print("Avg Trust Before:", np.mean(before_scores))
    print("Avg Trust After :", np.mean(after_scores))

    return before_scores, after_scores, correct_after, wrong_after


# -------------------------
# TRUST GRAPH (DYNAMIC)
# -------------------------
def plot_trust_graph(before, after):

    plt.figure(figsize=(6,4))

    plt.plot(before, label="Before Explanation")
    plt.plot(after, label="After Explanation")

    plt.legend()
    plt.title("Trust Calibration (Real Model Data)")
    plt.xlabel("Sample Index")
    plt.ylabel("Trust Score")

    plt.savefig("trust_graph.png")
    print("Saved trust_graph.png")


# -------------------------
# TRUST DISTRIBUTION
# -------------------------
def plot_distribution(correct, wrong):

    plt.figure(figsize=(6,4))

    plt.hist(correct, alpha=0.7, label="Correct Predictions")
    plt.hist(wrong, alpha=0.7, label="Wrong Predictions")

    plt.legend()
    plt.title("Trust Score Distribution")
    plt.xlabel("Trust Score")
    plt.ylabel("Frequency")

    plt.savefig("trust_distribution.png")
    print("Saved trust_distribution.png")


# -------------------------
# MAIN
# -------------------------
if __name__ == "__main__":

    before, after, correct, wrong = evaluate_trust()

    plot_trust_graph(before, after)
    plot_distribution(correct, wrong)