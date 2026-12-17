"""Run segmentation, the CNN and the feature-based classifier, then combine them.

Any model that has not been trained yet is skipped, so the app still works
(colour segmentation always runs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.advice import Advice, lookup_advice, split_label
from src.segment import SegmentResult, segment_leaf

LOW_CONFIDENCE = 0.55
CNN_WEIGHT = 0.6
CLASSICAL_WEIGHT = 0.4

_CACHE: dict = {}


@dataclass
class Diagnosis:
    segment: SegmentResult
    label: str | None
    crop: str
    disease: str
    confidence: float | None
    top3: list[tuple[str, float]]
    advice: Advice
    note: str | None
    model_ready: bool
    risk: str = "Unknown"
    risk_text: str = ""
    cnn_top: tuple[str, float] | None = None
    classical_top: tuple[str, float] | None = None
    models_used: list[str] = field(default_factory=list)
    agree: bool | None = None
    heatmap_bgr: np.ndarray | None = None


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _load_cnn(model_path: Path):
    if not model_path.exists():
        return None
    key = ("cnn", str(model_path), model_path.stat().st_mtime)
    if key not in _CACHE:
        try:
            from src.model_io import load_checkpoint

            _CACHE[key] = load_checkpoint(model_path)
        except Exception:
            _CACHE[key] = None
    return _CACHE[key]


def _load_classical(path: Path | None):
    if path is None or not path.exists():
        return None
    key = ("rf", str(path), path.stat().st_mtime)
    if key not in _CACHE:
        from src.classical import load_classical

        _CACHE[key] = load_classical(path)
    return _CACHE[key]


def _cnn_probs(model, checkpoint, bgr, classes):
    import torch

    from src.model_io import eval_transform

    size = int(checkpoint.get("image_size", 160))
    tensor = eval_transform(size)(_bgr_to_pil(bgr)).unsqueeze(0)
    with torch.inference_mode():
        probs = torch.softmax(model(tensor)[0], dim=0).numpy().astype(np.float64)
    return probs, tensor


def _apply_crop_filter(probs: np.ndarray, classes: list[str], crop_filter: str | None) -> np.ndarray:
    if not crop_filter or crop_filter == "Auto":
        return probs
    allowed = np.array([name.startswith(crop_filter + "___") for name in classes])
    if not allowed.any():
        return probs
    masked = np.where(allowed, probs, 0.0)
    total = masked.sum()
    if total <= 0:
        masked = allowed.astype(np.float64)
        total = masked.sum()
    return masked / total


def _risk(label: str | None, area: float, leaf_found: bool) -> tuple[str, str]:
    if label is None or not leaf_found:
        return "Unknown", "Retake the photo so the leaf is clearly visible."
    if label.endswith("___Healthy"):
        return "Low", "No treatment needed. Keep monitoring."
    fast = any(key in label for key in ("Late_blight", "Blast", "Bacterial_blight"))
    if area >= 40 or (fast and area >= 15):
        return "High", "Act within 1 to 2 days: isolate or remove affected plants and contact an agriculture officer."
    if area >= 15 or fast:
        return "Medium", "Act this week: remove affected leaves and check neighbouring plants."
    return "Low", "Early stage. Remove affected leaves and re-scan in 3 to 5 days."


def diagnose(
    bgr: np.ndarray,
    *,
    model_path: Path,
    classical_path: Path | None = None,
    crop_filter: str | None = None,
    with_heatmap: bool = True,
) -> Diagnosis:
    segment = segment_leaf(bgr)
    cnn_pack = _load_cnn(model_path)
    classical_pack = _load_classical(classical_path)

    if cnn_pack is None and classical_pack is None:
        advice = lookup_advice("Unknown___Unclassified")
        risk, risk_text = _risk(None, segment.infected_area_pct, segment.leaf_found)
        return Diagnosis(
            segment=segment,
            label=None,
            crop=crop_filter if crop_filter and crop_filter != "Auto" else "Unknown",
            disease="Classifier not trained yet",
            confidence=None,
            top3=[],
            advice=advice,
            note="Color segmentation still ran. Run the training step in the README to name the disease.",
            model_ready=False,
            risk=risk,
            risk_text=risk_text,
        )

    classes: list[str] = list(cnn_pack[1]["classes"]) if cnn_pack else list(classical_pack["classes"])
    if cnn_pack and classical_pack and list(classical_pack["classes"]) != classes:
        classical_pack = None  # trained on different classes; ignore it

    parts: list[tuple[float, np.ndarray]] = []
    models_used: list[str] = []
    cnn_probs = classical_probs = None
    tensor = None
    if cnn_pack:
        cnn_probs, tensor = _cnn_probs(cnn_pack[0], cnn_pack[1], bgr, classes)
        cnn_probs = _apply_crop_filter(cnn_probs, classes, crop_filter)
        parts.append((CNN_WEIGHT, cnn_probs))
        models_used.append("MobileNetV2 CNN")
    if classical_pack:
        from src.classical import predict_proba

        classical_probs = _apply_crop_filter(predict_proba(classical_pack, bgr, segment), classes, crop_filter)
        parts.append((CLASSICAL_WEIGHT, classical_probs))
        models_used.append(f"{classical_pack['name']} on color/texture/shape features")

    weight_sum = sum(weight for weight, _ in parts)
    combined = sum(weight * probs for weight, probs in parts) / weight_sum

    order = np.argsort(combined)[::-1][:3]
    top = [(classes[int(i)], float(combined[int(i)])) for i in order]
    label, confidence = top[0]
    crop, disease = split_label(label)

    cnn_top = (classes[int(np.argmax(cnn_probs))], float(np.max(cnn_probs))) if cnn_probs is not None else None
    classical_top = (
        (classes[int(np.argmax(classical_probs))], float(np.max(classical_probs)))
        if classical_probs is not None
        else None
    )
    agree = (cnn_top[0] == classical_top[0]) if cnn_top and classical_top else None

    heatmap = None
    if with_heatmap and cnn_pack and tensor is not None:
        try:
            from src.gradcam import grad_cam, overlay_heatmap

            cam = grad_cam(cnn_pack[0], tensor, classes.index(label))
            heatmap = overlay_heatmap(segment.resized_bgr, cam)
        except Exception:
            heatmap = None

    advice = lookup_advice(label)
    risk, risk_text = _risk(label, segment.infected_area_pct, segment.leaf_found)
    note = _note(segment, label, confidence, top, agree, cnn_top, classical_top)
    return Diagnosis(
        segment=segment,
        label=label,
        crop=crop,
        disease=disease,
        confidence=confidence,
        top3=top,
        advice=advice,
        note=note,
        model_ready=True,
        risk=risk,
        risk_text=risk_text,
        cnn_top=cnn_top,
        classical_top=classical_top,
        models_used=models_used,
        agree=agree,
        heatmap_bgr=heatmap,
    )


def _note(segment, label, confidence, top, agree, cnn_top, classical_top) -> str | None:
    messages: list[str] = []
    healthy = label.endswith("___Healthy")
    if not segment.leaf_found:
        messages.append(segment.classical_detail)
    if confidence < LOW_CONFIDENCE:
        messages.append(
            f"Confidence is {confidence * 100:.0f}%. Retake the photo in daylight with one leaf on a plain background before you treat the crop."
        )
    if len(top) > 1 and (top[0][1] - top[1][1]) < 0.12:
        other_crop, other_disease = split_label(top[1][0])
        messages.append(
            f"The next guess is {other_disease} on {other_crop.lower()} ({top[1][1] * 100:.0f}%). The two look similar in this photo."
        )
    if agree is False:
        c_crop, c_dis = split_label(cnn_top[0])
        f_crop, f_dis = split_label(classical_top[0])
        messages.append(
            f"The two methods disagree: the CNN says {c_crop} {c_dis}, the feature classifier says {f_crop} {f_dis}. Treat this result with care."
        )
    if healthy and segment.infected_area_pct > 25:
        messages.append(
            "The classifier reads the leaf as healthy, but a large share of it is not green. Shadows, soil, or early spots can cause that. Compare with a closer photo."
        )
    if not healthy and segment.leaf_found and segment.infected_area_pct < 3:
        messages.append(
            "The classifier sees a disease pattern, but very little of the leaf is discolored. The symptom may be faint, or the photo may differ from the training set."
        )
    if label.startswith("Rice___") and confidence < 0.7 and segment.infected_area_pct < 8:
        messages.append(
            "The rice classes were trained on diseased leaves only, with no healthy rice class. A low score on a mostly green leaf may mean the leaf is healthy."
        )
    return " ".join(messages) if messages else None
