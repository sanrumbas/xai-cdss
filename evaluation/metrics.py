import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
try:
    import seaborn as sns
except ImportError:
    print("Error: Seaborn not found. Run 'pip install seaborn'")
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from utils.data_loader import load_data

# Load the trained model for evaluation
model = tf.keras.models.load_model("models/cnn_model.h5")

def evaluate_model(test_path="dataset/test"):
    """
    Performs full quantitative evaluation and generates IEEE-standard plots.
    """
    # 1. Load Data and Generate Predictions
    X_test, y_test = load_data(test_path)
    preds_raw = model.predict(X_test)
    preds = (preds_raw > 0.5).astype(int).flatten()

    # 2. Calculate Core IEEE Metrics
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)

    # 3. Print Results for Console
    print("\n=== IEEE MODEL EVALUATION ===")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f} (Sensitivity)")
    print(f"F1 Score  : {f1:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    # 4. Generate Confusion Matrix Plot (IEEE Style)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['NORMAL', 'PNEUMONIA'], 
                yticklabels=['NORMAL', 'PNEUMONIA'])
    plt.title('System Confusion Matrix (Validation Phase)')
    plt.ylabel('Actual Clinical State')
    plt.xlabel('AI Predicted Diagnosis')
    plt.savefig("confusion_matrix_ieee.png", dpi=300, bbox_inches='tight')
    print("Saved: confusion_matrix_ieee.png")

    # 5. Generate Performance Summary Plot
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    metrics_values = [acc, prec, rec, f1]
    
    plt.figure(figsize=(10, 6))
    plt.bar(metrics_names, metrics_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    plt.ylim(0, 1.1)
    plt.title('Performance Metrics Summary')
    plt.ylabel('Score')
    for i, v in enumerate(metrics_values):
        plt.text(i, v + 0.02, f"{v:.2%}", ha='center', fontweight='bold')
    plt.savefig("performance_metrics.png", dpi=300)
    print("Saved: performance_metrics.png")

    return acc, prec, rec, f1, cm

if __name__ == "__main__":
    evaluate_model()