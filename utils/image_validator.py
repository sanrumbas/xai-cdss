# utils/image_validator.py

import cv2
import numpy as np


def is_valid_xray(image_path):
    img = cv2.imread(image_path)

    if img is None:
        return False, "Unable to read image"

    try:
        # ---------------------------------------------------
        # 1. Standardize Image Shape
        # ---------------------------------------------------
        h, w, c = img.shape
        # Reject extreme aspect ratios (e.g., banners or panoramic shots)
        aspect_ratio = w / h
        if aspect_ratio < 0.6 or aspect_ratio > 1.4:
            return False, "Invalid image geometry for a chest X-ray"

        # Resize for stable analysis
        img_resized = cv2.resize(img, (512, 512))
        gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

        # ---------------------------------------------------
        # 2. Advanced Global Intensity & Histogram Check
        # ---------------------------------------------------
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)

        # X-rays have a well-distributed mix of tissues (bones vs air)
        # Standard photos or text documents will fail these tight bounds
        if mean_intensity < 40 or mean_intensity > 200:
            return False, "Invalid lighting/contrast for X-ray"
        if std_intensity < 30 or std_intensity > 85:
            return False, "Image contrast profile does not match an X-ray"

        # ---------------------------------------------------
        # 3. Structural Anatomy Profiling (The "Chest" Test)
        # ---------------------------------------------------
        # Divide the 512x512 image into 3 vertical zones: Left Lung, Center (Spine/Heart), Right Lung
        # Center column is roughly from x=170 to x=342
        left_zone = gray[:, :170]
        center_zone = gray[:, 170:342]
        right_zone = gray[:, 342:]

        mean_left = np.mean(left_zone)
        mean_center = np.mean(center_zone)
        mean_right = np.mean(right_zone)

        # In a chest X-ray, the center (mediastinum/spine/heart) is consistently 
        # brighter (denser) than the flanking lung fields.
        if mean_center <= mean_left or mean_center <= mean_right:
            return False, "Image structural density does not match a chest X-ray"

        # ---------------------------------------------------
        # 4. Edge & Texture Density Analysis
        # ---------------------------------------------------
        # Use Canny to find structural outlines (ribs, clavicles)
        edges = cv2.Canny(gray, 30, 120)
        edge_ratio = np.sum(edges > 0) / (512 * 512)

        # Too plain (documents/walls) or too busy (natural landscapes/text) will fail
        if edge_ratio < 0.03 or edge_ratio > 0.18:
            return False, "Texture distribution does not match medical imaging"

        # ---------------------------------------------------
        # 5. Strict Symmetry Check
        # ---------------------------------------------------
        # Flanked lung regions should look reasonably symmetrical
        right_flipped = cv2.flip(right_zone, 1)
        right_flipped_resized = cv2.resize(right_flipped, (left_zone.shape[1], left_zone.shape[0]))
        
        symmetry_score = np.mean(cv2.absdiff(left_zone, right_flipped_resized))

        # Tightened from 120 down to 65 for much stricter validation
        if symmetry_score > 65:
            return False, "Asymmetry too high for standard chest X-ray"

        # ---------------------------------------------------
        # Passed all strict structural and heuristic filters
        # ---------------------------------------------------
        return True, "Valid X-ray"

    except Exception as e:
        return False, f"Validation error: {str(e)}"