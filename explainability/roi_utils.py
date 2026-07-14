"""
Shared ROI utilities for XAI explainability modules.

Purpose: chest X-ray images often carry border artifacts (black padding,
laterality markers, scanner collars) that sit right at the image edges.
CNNs can latch onto these instead of actual lung pathology, and
explainability methods (GradCAM/LIME/SHAP) will faithfully report that
the model IS using those regions -- which then shows up as "importance"
concentrated in corners rather than lung fields.

get_lung_roi_mask() gives a cheap, deterministic way to exclude a
border margin from being treated as an explainable region. It is a
heuristic guard rail, not real lung segmentation -- if you want a
publication-grade fix, swap this for a trained lung-segmentation
model (e.g. U-Net on Montgomery/Shenzhen CXR masks).
"""

import numpy as np


def get_lung_roi_mask(img_shape, border_frac=0.08):
    """
    Returns a boolean mask (H, W) that is True over the "usable" interior
    region and False over a thin border margin on all four sides.

    Args:
        img_shape: (H, W) or (H, W, C) tuple
        border_frac: fraction of height/width to exclude on each edge
    """
    h, w = img_shape[0], img_shape[1]
    mask = np.ones((h, w), dtype=bool)
    bh, bw = int(h * border_frac), int(w * border_frac)
    if bh > 0:
        mask[:bh, :] = False
        mask[-bh:, :] = False
    if bw > 0:
        mask[:, :bw] = False
        mask[:, -bw:] = False
    return mask


def segment_roi_fraction(segments, roi_mask):
    """
    For each superpixel segment id, returns the fraction of that segment's
    pixels which fall inside the ROI mask. Used to discount/zero-out
    segments that are mostly border.

    Args:
        segments: (H, W) int array of superpixel labels (e.g. from SLIC)
        roi_mask: (H, W) boolean array, True = inside ROI

    Returns:
        dict {segment_id: fraction_inside_roi}
    """
    num_segments = int(np.max(segments)) + 1
    fractions = {}
    for i in range(num_segments):
        seg_pixels = (segments == i)
        total = seg_pixels.sum()
        if total == 0:
            fractions[i] = 0.0
            continue
        inside = np.logical_and(seg_pixels, roi_mask).sum()
        fractions[i] = float(inside) / float(total)
    return fractions