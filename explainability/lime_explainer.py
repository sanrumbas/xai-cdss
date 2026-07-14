from lime import lime_image
from lime.wrappers.scikit_image import SegmentationAlgorithm
from skimage.segmentation import mark_boundaries
import numpy as np
import tensorflow as tf
import cv2

from explainability.roi_utils import get_lung_roi_mask

IMG_SIZE = 150


def generate_lime(model, img_path, border_frac=0.08, num_features=8, min_weight=0.01):
    """
    Runs LIME on the image with:
      - SLIC segmentation (finer, more consistent than default quickshift)
      - hide_color=None (per-segment mean color instead of solid black,
        so 'turning off' background doesn't look identical to the
        X-ray's own dark background)
      - increased num_samples for stability
      - border segments discounted so edge artifacts don't dominate

    Returns:
        final_lime_img: uint8 RGB visualization
        roi_coverage_score: fraction of ROI (lung field) area highlighted
                             as important -- use this for trust/fidelity,
                             not raw mask coverage
    """
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    image_matrix = tf.keras.preprocessing.image.img_to_array(img) / 255.0

    segmenter = SegmentationAlgorithm(
        'slic', n_segments=80, compactness=10, sigma=1, start_label=0
    )

    explainer = lime_image.LimeImageExplainer(random_state=42)
    explanation = explainer.explain_instance(
        image_matrix.astype("double"),
        model.predict,
        top_labels=1,
        hide_color=None,       # per-segment mean, not solid black
        num_samples=600,      # was 800; more stable for 80 segments
        segmentation_fn=segmenter
    )

    top_label = explanation.top_labels[0]

    temp, mask = explanation.get_image_and_mask(
        top_label,
        positive_only=True,
        num_features=num_features,
        hide_rest=False,
        min_weight=min_weight
    )

    # --- Suppress border-region mask pixels so corners can't dominate ---
    roi_mask = get_lung_roi_mask((IMG_SIZE, IMG_SIZE), border_frac=border_frac)
    mask = mask * roi_mask.astype(mask.dtype)

    # --- Visualization ---
    base_frame = np.uint8(image_matrix * 255)

    boundary_img = mark_boundaries(image_matrix, mask, color=(0, 1, 0), mode='thick')
    boundary_img = np.uint8(boundary_img * 255)

    overlay = boundary_img.copy()
    overlay[mask == 1] = cv2.addWeighted(
        overlay, 0.7, np.full_like(overlay, [0, 255, 0]), 0.3, 0
    )[mask == 1]

    final_lime_img = cv2.resize(overlay, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC)

    # Score = fraction of ROI area (not full image) flagged important
    roi_pixel_count = roi_mask.sum()
    roi_coverage_score = float(mask.sum()) / float(roi_pixel_count) if roi_pixel_count > 0 else 0.0

    return final_lime_img, roi_coverage_score