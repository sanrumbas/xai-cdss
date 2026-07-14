# Trustworthy AI for Chest X-ray Diagnosis

## Features
- CNN-based pneumonia detection
- Explainable AI (Grad-CAM)
- Trust calibration simulation

## Run Project

### Train model
python train.py

### Predict
python predict.py

### Explainability
python -c "from explainability.gradcam import show_gradcam; import tensorflow as tf; model=tf.keras.models.load_model('models/cnn_model.h5'); show_gradcam(model,'test.jpg')"

### Trust simulation
python trust_simulation.py