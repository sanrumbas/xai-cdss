import cv2
import numpy as np
import tensorflow as tf

from explainability.roi_utils import get_lung_roi_mask

IMG_SIZE = 150


def preprocess_image(img_path):
    """Loads image and scales pixels to [0.0, 1.0]."""
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    return tf.keras.preprocessing.image.img_to_array(img) / 255.0


def find_last_conv_layer(model):
    """Traces backwards through model layers to find the target conv layer."""
    for layer in reversed(model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)) or "conv" in layer.name.lower():
            return layer.name
    raise ValueError("No valid Convolutional Layer found in model architecture.")


def generate_gradcam(model, img_path, layer_name=None, border_frac=0.08):
    """
    Computes GradCAM heatmap and blended overlay.

    Returns:
        blended_overlay: uint8 RGB image with heatmap overlaid
        roi_mean_score: mean heatmap activation INSIDE the lung ROI only
                         (use this for trust/fidelity metrics -- it is not
                         inflated by border/corner activations)
        heatmap: raw normalized heatmap (H, W), full image, for inspection
    """
    raw_img = preprocess_image(img_path)
    img_array = np.expand_dims(raw_img, axis=0)

    if layer_name is None:
        layer_name = find_last_conv_layer(model)

    grad_model = tf.keras.models.Model(
        inputs=[model.inputs],
        outputs=[model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        target_class_idx = tf.argmax(predictions[0])
        loss = predictions[:, target_class_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # ReLU thresholding
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    heatmap = (heatmap / max_val).numpy() if max_val > 0 else heatmap.numpy()

    heatmap_resized = cv2.resize(np.nan_to_num(heatmap), (IMG_SIZE, IMG_SIZE))

    # --- ROI masking: zero out border regions before scoring ---
    roi_mask = get_lung_roi_mask((IMG_SIZE, IMG_SIZE), border_frac=border_frac)
    roi_heatmap = heatmap_resized * roi_mask  # for scoring only, not display

    # --- Blending for display (full heatmap, unmasked, so user sees everything) ---
    base_canvas = np.uint8(255 * raw_img)
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0, 1))
    color_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    color_heatmap = cv2.cvtColor(color_heatmap, cv2.COLOR_BGR2RGB)

    # Optional: dim the border region in the overlay so viewers aren't
    # visually drawn to excluded artifact zones
    border_dim = np.dstack([roi_mask.astype(np.float32)] * 3)
    color_heatmap = (color_heatmap * (0.35 + 0.65 * border_dim)).astype(np.uint8)

    blended_overlay = cv2.addWeighted(base_canvas, 0.65, color_heatmap, 0.35, 0)

    # Score used downstream (trust/fidelity) is ROI-restricted, not global
    roi_pixel_count = roi_mask.sum()
    roi_mean_score = float(roi_heatmap.sum() / roi_pixel_count) if roi_pixel_count > 0 else 0.0

    return blended_overlay, roi_mean_score, heatmap_resized