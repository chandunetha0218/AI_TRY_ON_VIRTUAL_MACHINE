"""
Step B: Garment-Agnostic Mask Generator
The mathematical core of the pre-processing pipeline.

This module takes the semantic parse map (from SCHP) and the pose keypoints
(from DensePose/OpenPose) to produce the "Garment-Agnostic" image and mask.

Mathematical Pipeline:
───────────────────────────────────────────────────────────────────────────
1. Parse Map → Binary Masks per class:
   M_class(x,y) = 1  if S(x,y) == class_label  else 0

2. Body mask (everything except background):
   M_body = ⋃(c≠0) M_c

3. Clothing + arm removal (the "hole"):
   M_clothing = M_upper_clothes ∪ M_dress ∪ M_left_arm ∪ M_right_arm
   M_core = M_body ∖ M_clothing  (set difference)

4. Morphological dilation to "eat" edge artifacts:
   M_agnostic = M_core ⊕ K  where K is a 25×25 elliptical structuring element
   (Dilation on the hole region → effectively erodes the surrounding mask,
    expanding the "blank" area by ~12 pixels to cover seam artifacts)

5. Agnostic image composition:
   I_agnostic(x,y) = I(x,y) × M_agnostic(x,y) + 128 × (1 - M_agnostic(x,y))
   (Gray fill of 128/255 ≈ midpoint, chosen to provide a neutral prior
    for the diffusion model's denoising starting point)
───────────────────────────────────────────────────────────────────────────
"""
import numpy as np
from PIL import Image
import cv2

from .human_parser import ATR_CLASSES, UPPER_BODY_CLASSES


def generate_agnostic_mask(
    parse_map: np.ndarray,
    image: Image.Image,
    dilation_kernel_size: int = 25,
) -> tuple[Image.Image, np.ndarray]:
    """
    Generates a garment-agnostic image and its corresponding binary mask.

    Args:
        parse_map (np.ndarray): Semantic labels of shape (H, W) from SCHP.
        image (PIL.Image): Original person image at native resolution.
        dilation_kernel_size (int): Morphological dilation kernel size in pixels.
            Increase for garments with complex edges (e.g., fur coats).
            Decrease for tight-fitting garments to preserve arm silhouette.

    Returns:
        agnostic_image (PIL.Image): Person image with clothing region replaced by gray.
        agnostic_mask (np.ndarray): Binary mask (1=visible body, 0=clothing hole) of shape (H, W).
    """
    H_orig, W_orig = np.array(image).shape[:2]
    parse_resized = cv2.resize(parse_map, (W_orig, H_orig), interpolation=cv2.INTER_NEAREST)

    # ── Step 1: M_body — All non-background pixels ─────────────────────────────
    M_body = (parse_resized != ATR_CLASSES["background"]).astype(np.uint8)

    # ── Step 2: M_clothing — Pixels to remove (upper clothes + arms) ────────────
    M_clothing = np.zeros((H_orig, W_orig), dtype=np.uint8)
    for class_idx in UPPER_BODY_CLASSES:
        M_clothing = np.logical_or(M_clothing, parse_resized == class_idx).astype(np.uint8)

    # ── Step 3: M_core = M_body - M_clothing (logical set difference) ───────────
    M_core = np.logical_and(M_body, np.logical_not(M_clothing)).astype(np.uint8)

    # ── Step 4: Morphological Dilation to expand the "hole" ─────────────────────
    # We are dilating the CLOTHING mask (the hole) to eat into surrounding areas.
    # This is equivalent to eroding M_core.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (dilation_kernel_size, dilation_kernel_size)
    )
    M_clothing_dilated = cv2.dilate(M_clothing, kernel, iterations=1)

    # The final agnostic mask: 1 = keep original, 0 = fill with gray
    M_agnostic = np.logical_and(M_body, np.logical_not(M_clothing_dilated)).astype(np.uint8)

    # ── Step 5: Compose the Agnostic Image ─────────────────────────────────────
    img_array = np.array(image, dtype=np.float32)            # Shape: (H, W, 3)
    mask_3ch = M_agnostic[:, :, np.newaxis]                   # Shape: (H, W, 1)

    # Gray fill value at 128 (midpoint of [0, 255]) for the "blank" region
    I_gray = np.full_like(img_array, fill_value=128.0)

    I_agnostic = img_array * mask_3ch + I_gray * (1.0 - mask_3ch)
    agnostic_image = Image.fromarray(I_agnostic.astype(np.uint8))

    return agnostic_image, M_agnostic * 255  # Return mask as 0-255 for visualization


def get_preserve_mask(parse_map: np.ndarray, image: Image.Image) -> Image.Image:
    """
    Generates the preserve region mask: face, hands, and lower body.
    This mask tells the VTON model WHAT NOT to modify — ensuring the
    person's face and identity are never altered by the garment diffusion.
    
    Preserve Classes = {Face, Hair, Lower-body, Shoes, Hat, Accessories}
    """
    H_orig, W_orig = np.array(image).shape[:2]
    parse_resized = cv2.resize(parse_map, (W_orig, H_orig), interpolation=cv2.INTER_NEAREST)

    PRESERVE_CLASSES = [
        ATR_CLASSES["hat"],
        ATR_CLASSES["hair"],
        ATR_CLASSES["head"],
        ATR_CLASSES["left_leg"],
        ATR_CLASSES["right_leg"],
        ATR_CLASSES["left_shoe"],
        ATR_CLASSES["right_shoe"],
    ]

    M_preserve = np.zeros((H_orig, W_orig), dtype=np.uint8)
    for cls in PRESERVE_CLASSES:
        M_preserve = np.logical_or(M_preserve, parse_resized == cls).astype(np.uint8)

    return Image.fromarray(M_preserve * 255)
