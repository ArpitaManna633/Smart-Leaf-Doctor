"""Step 3: feature extraction (colour, texture and shape) for the classical classifier.

Every photo becomes one numeric vector:
  * colour    - HSV histograms and mean/std in BGR, HSV and Lab inside the leaf
  * lesions   - colour of the damaged tissue, lesion count, size and roundness
  * texture   - GLCM statistics and Local Binary Pattern histogram
  * shape     - leaf solidity, aspect ratio and fill
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src.segment import SegmentResult, segment_leaf

_HUE_BINS, _SAT_BINS, _VAL_BINS = 12, 4, 4
_GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
_LBP_POINTS = 8


def feature_names() -> list[str]:
    names: list[str] = []
    names += [f"hue_hist_{i}" for i in range(_HUE_BINS)]
    names += [f"sat_hist_{i}" for i in range(_SAT_BINS)]
    names += [f"val_hist_{i}" for i in range(_VAL_BINS)]
    for space, channels in (("bgr", "BGR"), ("hsv", "HSV"), ("lab", "LAB")):
        for channel in channels:
            names += [f"{space}_{channel}_mean", f"{space}_{channel}_std"]
    names += ["lesion_hue_mean", "lesion_sat_mean", "lesion_val_mean", "excess_green_mean"]
    names += [f"glcm_{prop}" for prop in _GLCM_PROPS]
    names += [f"lbp_{i}" for i in range(_LBP_POINTS + 2)]
    names += [
        "damaged_pct",
        "yellow_pct",
        "brown_pct",
        "lesion_count_log",
        "largest_lesion_pct",
        "mean_lesion_pct",
        "mean_lesion_circularity",
        "leaf_solidity",
        "leaf_aspect_ratio",
        "leaf_fill_ratio",
    ]
    return names


def _hist(values: np.ndarray, bins: int, upper: float) -> np.ndarray:
    counts, _ = np.histogram(values, bins=bins, range=(0, upper))
    total = counts.sum()
    return counts / total if total else counts.astype(float)


def _texture(resized: np.ndarray, leaf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(leaf)
    if len(ys) < 50:
        return np.zeros(len(_GLCM_PROPS)), np.zeros(_LBP_POINTS + 2)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)[y0:y1, x0:x1]
    mask = leaf[y0:y1, x0:x1] > 0
    scale = 128 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask.astype(np.uint8), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    quantised = (gray // 8).astype(np.uint8)  # 32 grey levels
    quantised[~mask] = 0
    glcm = graycomatrix(
        quantised, distances=[1, 3], angles=[0, np.pi / 2], levels=32, symmetric=True, normed=True
    )
    glcm_values = np.array([graycoprops(glcm, prop).mean() for prop in _GLCM_PROPS])
    lbp = local_binary_pattern(gray, _LBP_POINTS, 1, method="uniform")
    lbp_values = lbp[mask]
    counts, _ = np.histogram(lbp_values, bins=_LBP_POINTS + 2, range=(0, _LBP_POINTS + 2))
    lbp_hist = counts / counts.sum() if counts.sum() else counts.astype(float)
    return glcm_values, lbp_hist


def extract_features(bgr: np.ndarray, seg: SegmentResult | None = None) -> np.ndarray:
    """Return the feature vector for one photo (same length as feature_names())."""
    seg = seg or segment_leaf(bgr)
    resized = seg.resized_bgr
    leaf = seg.leaf_mask
    if np.count_nonzero(leaf) < 50:
        leaf = np.full(leaf.shape, 255, dtype=np.uint8)
    inside = leaf > 0

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)

    parts: list[np.ndarray] = [
        _hist(hsv[:, :, 0][inside], _HUE_BINS, 180),
        _hist(hsv[:, :, 1][inside], _SAT_BINS, 256),
        _hist(hsv[:, :, 2][inside], _VAL_BINS, 256),
    ]
    stats: list[float] = []
    for image in (resized, hsv, lab):
        for channel in range(3):
            values = image[:, :, channel][inside].astype(np.float32)
            stats += [float(values.mean()), float(values.std())]
    parts.append(np.array(stats))

    damaged = seg.infected_mask > 0
    if damaged.any():
        lesion_colour = [float(hsv[:, :, c][damaged].mean()) for c in range(3)]
    else:
        lesion_colour = [0.0, 0.0, 0.0]
    b, g, r = (resized[:, :, i][inside].astype(np.float32) for i in range(3))
    excess_green = float((2 * g - r - b).mean())
    parts.append(np.array(lesion_colour + [excess_green]))

    glcm_values, lbp_hist = _texture(resized, leaf)
    parts += [glcm_values, lbp_hist]

    lesions = seg.lesions
    areas = [item["area_pct"] for item in lesions]
    circles = [item["circularity"] for item in lesions]

    contours, _ = cv2.findContours(leaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solidity = aspect = fill = 0.0
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(biggest)
        hull_area = cv2.contourArea(cv2.convexHull(biggest))
        solidity = area / hull_area if hull_area > 0 else 0.0
        (_, _), (w, h), _ = cv2.minAreaRect(biggest)
        aspect = max(w, h) / max(min(w, h), 1.0)
        fill = area / float(leaf.shape[0] * leaf.shape[1])

    parts.append(
        np.array(
            [
                seg.infected_area_pct,
                seg.yellow_pct,
                seg.brown_pct,
                float(np.log1p(len(lesions))),
                max(areas) if areas else 0.0,
                float(np.mean(areas)) if areas else 0.0,
                float(np.mean(circles)) if circles else 0.0,
                solidity,
                min(aspect, 20.0),
                fill,
            ]
        )
    )
    vector = np.concatenate(parts).astype(np.float32)
    return np.nan_to_num(vector)
