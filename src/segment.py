"""Step 1 and 2: preprocessing and colour segmentation (traditional image processing).

The photo is resized, denoised, converted to HSV, the leaf is separated from the
background with the Excess-Green index + Otsu threshold, and every pixel of the
leaf that is not healthy green is marked as damaged tissue. Each damaged blob
(lesion) is then counted and measured.

This path describes damage. It does not name a disease; the classifiers do that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

SEVERITY_NAMES = ["Mostly healthy tissue", "Mild discoloration", "Moderate damage", "Severe damage"]


@dataclass
class SegmentResult:
    infected_area_pct: float
    leaf_found: bool
    overlay_bgr: np.ndarray
    leaf_mask: np.ndarray
    infected_mask: np.ndarray
    classical_label: str
    classical_detail: str
    # Extra outputs used by features, the app and the PDF report.
    resized_bgr: np.ndarray = None
    denoised_bgr: np.ndarray = None
    green_mask: np.ndarray = None
    leaf_cutout_bgr: np.ndarray = None
    severity_grade: int = 0
    yellow_pct: float = 0.0
    brown_pct: float = 0.0
    lesion_count: int = 0
    lesions: list = field(default_factory=list)  # dicts: area_pct, circularity, cx, cy


def _largest_component(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 1:
        return mask
    kept = np.zeros_like(mask)
    cv2.drawContours(kept, [largest], -1, 255, thickness=cv2.FILLED)
    return kept


def _measure_lesions(damaged: np.ndarray, leaf_pixels: int) -> list[dict]:
    """Count and describe each damaged blob inside the leaf."""
    if leaf_pixels <= 0:
        return []
    contours, _ = cv2.findContours(damaged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(12.0, 0.0004 * leaf_pixels)
    lesions: list[dict] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * math.pi * area / (perimeter * perimeter) if perimeter > 0 else 0.0
        moments = cv2.moments(contour)
        if moments["m00"] > 0:
            cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        else:
            cx = cy = 0.0
        lesions.append(
            {
                "area_pct": 100.0 * area / leaf_pixels,
                "circularity": float(min(circularity, 1.0)),
                "cx": float(cx),
                "cy": float(cy),
            }
        )
    lesions.sort(key=lambda item: item["area_pct"], reverse=True)
    return lesions


def segment_leaf(bgr: np.ndarray, max_side: int = 720) -> SegmentResult:
    """Resize, denoise, segment the leaf, and estimate the damaged share."""
    if bgr is None or bgr.size == 0:
        raise ValueError("Empty image.")
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    if bgr.shape[2] == 4:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)

    height, width = bgr.shape[:2]
    scale = max_side / max(height, width)
    if scale < 1:
        bgr = cv2.resize(bgr, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    resized = bgr.copy()

    denoised = cv2.GaussianBlur(bgr, (5, 5), 0)
    hsv = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    blue, green, red = cv2.split(denoised)

    # Excess green highlights living leaf tissue better than a fixed HSV range.
    excess = 2 * green.astype(np.int16) - red.astype(np.int16) - blue.astype(np.int16)
    excess_u8 = cv2.normalize(excess, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, green_mask = cv2.threshold(excess_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Studio photos (PlantVillage) use a grey or near-white backdrop.
    backdrop = ((sat < 45) & (val > 145)) | (val < 28)
    not_backdrop = np.where(backdrop, 0, 255).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    near_green = cv2.dilate(green_mask, kernel, iterations=2)
    leaf = cv2.bitwise_and(not_backdrop, near_green)
    leaf = cv2.bitwise_or(leaf, green_mask)
    leaf = cv2.morphologyEx(leaf, cv2.MORPH_CLOSE, kernel, iterations=2)
    leaf = cv2.morphologyEx(leaf, cv2.MORPH_OPEN, small, iterations=1)
    leaf = _largest_component(leaf)

    leaf_pixels = int(np.count_nonzero(leaf))
    image_pixels = leaf.shape[0] * leaf.shape[1]
    leaf_found = leaf_pixels > 0.03 * image_pixels

    # Green hue in OpenCV is roughly 35-95. Yellow, brown and pale spots fall outside it.
    healthy = (
        (hue >= 32)
        & (hue <= 98)
        & (green.astype(np.int16) >= red.astype(np.int16) - 8)
        & (green.astype(np.int16) >= blue.astype(np.int16))
        & (sat >= 28)
        & (val >= 35)
    )
    healthy_u8 = np.where(healthy, 255, 0).astype(np.uint8)
    healthy_u8 = cv2.bitwise_and(healthy_u8, leaf)

    damaged = cv2.bitwise_and(leaf, cv2.bitwise_not(healthy_u8))
    damaged = cv2.morphologyEx(damaged, cv2.MORPH_OPEN, small, iterations=1)
    damaged = cv2.morphologyEx(damaged, cv2.MORPH_CLOSE, small, iterations=1)

    damaged_pixels = int(np.count_nonzero(damaged))
    pct = (100.0 * damaged_pixels / leaf_pixels) if leaf_pixels else 0.0

    yellow = (hue >= 12) & (hue < 32) & (sat >= 40) & (val >= 50)
    brown = ((hue < 18) | (hue > 165)) & (sat >= 35) & (val >= 25) & (val <= 200)
    yellow_n = int(np.count_nonzero(yellow & (damaged > 0)))
    brown_n = int(np.count_nonzero(brown & (damaged > 0)))
    yellow_pct = 100.0 * yellow_n / leaf_pixels if leaf_pixels else 0.0
    brown_pct = 100.0 * brown_n / leaf_pixels if leaf_pixels else 0.0

    if not leaf_found:
        grade = 0
        classical_label = "Leaf not clearly visible"
        classical_detail = (
            "The photo needs one leaf filling most of the frame, on a plain background, in daylight."
        )
    elif pct < 6:
        grade = 0
        classical_label = SEVERITY_NAMES[0]
        classical_detail = "Almost all of the detected leaf is green. Color segmentation sees little damage."
    elif pct < 22:
        grade = 1
        classical_label = SEVERITY_NAMES[1]
        classical_detail = _color_detail(yellow_n, brown_n, "A small part of the leaf is no longer green.")
    elif pct < 48:
        grade = 2
        classical_label = SEVERITY_NAMES[2]
        classical_detail = _color_detail(yellow_n, brown_n, "A substantial part of the leaf is discolored.")
    else:
        grade = 3
        classical_label = SEVERITY_NAMES[3]
        classical_detail = _color_detail(yellow_n, brown_n, "Most of the detected leaf is discolored.")

    lesions = _measure_lesions(damaged, leaf_pixels)

    overlay = resized.copy()
    red_layer = np.zeros_like(overlay)
    red_layer[:, :] = (40, 40, 220)
    spots = damaged > 0
    blended = cv2.addWeighted(overlay, 0.45, red_layer, 0.55, 0)
    overlay[spots] = blended[spots]
    contours, _ = cv2.findContours(leaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (40, 170, 60), 2)

    cutout = cv2.bitwise_and(resized, resized, mask=leaf)

    return SegmentResult(
        infected_area_pct=round(pct, 1),
        leaf_found=leaf_found,
        overlay_bgr=overlay,
        leaf_mask=leaf,
        infected_mask=damaged,
        classical_label=classical_label,
        classical_detail=classical_detail,
        resized_bgr=resized,
        denoised_bgr=denoised,
        green_mask=green_mask,
        leaf_cutout_bgr=cutout,
        severity_grade=grade,
        yellow_pct=round(yellow_pct, 1),
        brown_pct=round(brown_pct, 1),
        lesion_count=len(lesions),
        lesions=lesions,
    )


def _color_detail(yellow_n: int, brown_n: int, lead: str) -> str:
    if yellow_n > brown_n * 1.4:
        kind = "Yellowing is the main color change, which can come from nutrient stress, virus, or early fungal infection."
    elif brown_n > yellow_n * 1.4:
        kind = "Brown or dark spots are the main color change, which often fits blight, leaf spot, or rust."
    else:
        kind = "Both yellowing and brown spotting are visible."
    return f"{lead} {kind}"
