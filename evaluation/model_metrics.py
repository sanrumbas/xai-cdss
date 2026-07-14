import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from utils.data_loader import load_data

def run_full_evaluation(model_path="models/cnn_model.h5", test_path="dataset/test"):
    model = tf.keras.models.load_model(model_path)
    X_test, y_test = load_data(test_path)
    
    # Generate Predictions
    preds_raw = model.predict(X_test)
    preds_bool = (preds_raw > 0.5).astype(int).flatten()
    
    # Calculate IEEE Standard Metrics
    report = classification_report(y_test, preds_bool, target_names=["NORMAL", "PNEUMONIA"])
    matrix = confusion_matrix(y_test, preds_bool)
    
    tn, fp, fn, tp = matrix.ravel()
    
    recall = tp / (tp + fn)
    precision = tp / (tp + fp)
    f1 = 2 * (precision * recall) / (precision + recall)
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    print("=== IEEE PUBLICATION METRICS ===")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print("\nConfusion Matrix:")
    print(matrix)
    print("\nDetailed Classification Report:")
    print(report)

if __name__ == "__main__":
    run_full_evaluation()