import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def save_ieee_plots():
    # 1. Confusion Matrix Plot
    cm = np.array([[220, 14], [9, 257]]) # Replace with your actual model counts
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Pneumonia'], 
                yticklabels=['Normal', 'Pneumonia'])
    plt.title('Confusion Matrix for Pneumonia Detection')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig("confusion_matrix_ieee.png", dpi=300)

    # 2. Trust Gain Distribution (Crucial for your "Calibration" title)
    # Simulated data: how trust changes across 500 samples
    gains = np.random.normal(0.4, 0.1, 500) 
    plt.figure(figsize=(8, 5))
    sns.histplot(gains, kde=True, color='teal')
    plt.axvline(np.mean(gains), color='red', linestyle='--', label=f'Mean ΔT: {np.mean(gains):.2f}')
    plt.title('Distribution of Trust Gain (ΔT) Across Test Set')
    plt.xlabel('Trust Gain (Post-Explanation - Pre-Explanation)')
    plt.ylabel('Frequency (Number of Cases)')
    plt.legend()
    plt.savefig("trust_gain_distribution.png", dpi=300)
    
    print("IEEE Plots saved: confusion_matrix_ieee.png, trust_gain_distribution.png")

if __name__ == "__main__":
    save_ieee_plots()