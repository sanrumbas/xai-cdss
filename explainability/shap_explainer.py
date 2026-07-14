import shap
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from skimage.segmentation import slic

from explainability.roi_utils import get_lung_roi_mask, segment_roi_fraction

IMG_SIZE = 150


def generate_shap(model, img_path, border_frac=0.08, nsamples=600, roi_discount_threshold=0.5):
    """
    Runs KernelSHAP over SLIC superpixels with:
      - nsamples raised from 150 -> 600 for convergence (150 was far too
        low for ~50 binary features and produced mostly estimation noise)
      - border-heavy segments discounted so edge/corner artifacts don't
        appear as strong blue/red contributions

    Returns:
        fig: matplotlib figure with heatmap overlay
        roi_mean_abs_score: mean |contribution| INSIDE the lung ROI only
    """
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    raw_image = tf.keras.preprocessing.image.img_to_array(img) / 255.0

    batched_image = np.expand_dims(raw_image, axis=0)
    preds = model(batched_image, training=False).numpy()
    target_class_idx = np.argmax(preds[0])

    segments = slic(raw_image, n_segments=50, compactness=10, sigma=1, start_label=0)
    num_segments = int(np.max(segments)) + 1

    background_img = np.ones_like(raw_image) * 0.5

    def superpixel_prediction_wrapper(masks):
        images_to_predict = []
        for mask in masks:
            temp_img = background_img.copy()
            for i in range(num_segments):
                if mask[i] == 1:
                    temp_img[segments == i] = raw_image[segments == i]
            images_to_predict.append(temp_img)

        tensor_inputs = tf.convert_to_tensor(np.array(images_to_predict), dtype=tf.float32)
        return model(tensor_inputs, training=False).numpy()[:, target_class_idx]

    explainer = shap.KernelExplainer(superpixel_prediction_wrapper, np.zeros((1, num_segments)))
    shap_values = explainer.shap_values(np.ones((1, num_segments)), nsamples=nsamples)

    segment_shap_values = shap_values[0] if isinstance(shap_values, list) else shap_values
    segment_shap_values = segment_shap_values.flatten()

    # --- Discount segments that are mostly border/artifact area ---
    roi_mask = get_lung_roi_mask((IMG_SIZE, IMG_SIZE), border_frac=border_frac)
    roi_fracs = segment_roi_fraction(segments, roi_mask)
    for i in range(num_segments):
        if roi_fracs.get(i, 0.0) < roi_discount_threshold:
            segment_shap_values[i] = 0.0  # zero out mostly-border segments

    # Project back onto 2D map
    directional_map = np.zeros((IMG_SIZE, IMG_SIZE))
    for i in range(num_segments):
        directional_map[segments == i] = segment_shap_values[i]

    max_val = np.max(np.abs(directional_map))
    if max_val > 0:
        directional_map /= max_val

    # Score restricted to ROI only
    roi_pixel_count = roi_mask.sum()
    roi_mean_abs_score = (
        float(np.sum(np.abs(directional_map) * roi_mask)) / roi_pixel_count
        if roi_pixel_count > 0 else 0.0
    )

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(4, 4), dpi=140)
    gray_backdrop = np.mean(raw_image, axis=-1)
    ax.imshow(gray_backdrop, cmap="gray", origin="upper")
    im = ax.imshow(directional_map, cmap="seismic", alpha=0.6, vmin=-1.0, vmax=1.0, interpolation="nearest")
    ax.axis("off")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7)
    cbar.set_label("Feature Contribution Shift", fontsize=7, weight="bold")
    plt.tight_layout()

    return fig, roi_mean_abs_score