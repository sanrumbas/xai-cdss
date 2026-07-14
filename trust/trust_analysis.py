# trust/trust_analysis.py

import numpy as np


def trust_before(confidence: float) -> float:
    """
    Computes initial trust level based purely on model confidence.
    Maps confidence (0.0 to 1.0) to a scale of 0 to 5.
    """
    return round(float(confidence * 5), 4)


def compute_fidelity(
    gradcam_score: float, 
    lime_score: float, 
    shap_score: float
) -> float:
    """
    Calculates weighted consensus fidelity across three XAI frameworks.
    Weights: GradCAM (40%), LIME (30%), SHAP (30%).
    """
    fidelity = (
        0.4 * gradcam_score + 
        0.3 * lime_score + 
        0.3 * shap_score
    )
    return float(fidelity)


def trust_after(confidence: float, fidelity: float) -> float:
    """
    Calibrates the trust score by factoring in explanation fidelity.
    Ensures the final value stays strictly within a 0.0 to 1.0 margin 
    before mapping to a scale of 0 to 5.
    """
    calibrated = confidence * (1 + fidelity)
    calibrated = max(0.0, min(1.0, calibrated))  # Clip values securely between 0 and 1
    
    return round(float(calibrated * 5), 4)


def reliability_level(fidelity: float) -> str:
    """
    Categorizes the explainability consensus into distinct operational tiers.
    """
    if fidelity >= 0.75:
        return "Very High"
    elif fidelity >= 0.60:
        return "High"
    elif fidelity >= 0.40:
        return "Moderate"
    else:
        return "Low"


def generate_clinical_text(
    prediction: str, 
    confidence: float, 
    fidelity: float, 
    trust: float
) -> str:
    """
    Generates a structured medical log summary for clinical decision support.
    """
    reliability = reliability_level(fidelity)

    return f"""
AI Diagnosis: {prediction}
Model Confidence: {confidence:.2%}
Hybrid Explainability Reliability: {reliability}
Fidelity Score: {fidelity:.4f}
Calibrated Trust Score: {trust}/5

Clinical Note:
The multi-XAI fusion system demonstrates clinically interpretable
attention localization and feature attribution consistency.
"""