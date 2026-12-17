"""Evaluation helpers: accuracy, per-class report, confusion matrix, healthy-vs-diseased."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data_utils import read_bgr, samples
from src.features import extract_features
from src.predictor import CLASSICAL_WEIGHT, CNN_WEIGHT
from src.segment import segment_leaf


def feature_matrix(root: Path, classes: list[str], verbose: bool = True):
    """Return X (features), y (class index), area (colour-method damaged %)."""
    items = samples(root, classes)
    X, y, area = [], [], []
    for number, (path, label) in enumerate(items, 1):
        bgr = read_bgr(path)
        seg = segment_leaf(bgr)
        X.append(extract_features(bgr, seg))
        y.append(label)
        area.append(seg.infected_area_pct)
        if verbose and number % 100 == 0:
            print(f"  features {number}/{len(items)}")
    return np.array(X), np.array(y), np.array(area)


def cnn_prob_matrix(model, image_size: int, root: Path, classes: list[str]) -> np.ndarray:
    import torch
    from PIL import Image

    from src.model_io import eval_transform

    transform = eval_transform(image_size)
    items = samples(root, classes)
    model.eval()
    out = []
    with torch.inference_mode():
        for start in range(0, len(items), 32):
            batch = items[start : start + 32]
            tensors = torch.stack([transform(Image.open(p).convert("RGB")) for p, _ in batch])
            out.append(torch.softmax(model(tensors), dim=1).numpy())
    return np.concatenate(out) if out else np.zeros((0, len(classes)))


def summarize(y_true: np.ndarray, probs: np.ndarray, classes: list[str]) -> dict:
    y_pred = probs.argmax(1)
    labels = list(range(len(classes)))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=classes, output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": {
            name: {k: float(report[name][k]) for k in ("precision", "recall", "f1-score", "support")}
            for name in classes
        },
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def binary_scores(y_true, probs_by_method: dict, area: np.ndarray, classes: list[str]) -> dict:
    """Healthy vs diseased, only for crops that have a Healthy class."""
    crops_with_healthy = {name.split("___")[0] for name in classes if name.endswith("___Healthy")}
    eligible = np.array([classes[i].split("___")[0] in crops_with_healthy for i in y_true])
    if not eligible.any():
        return {}
    truth = np.array([classes[i].endswith("___Healthy") for i in y_true])[eligible]
    result = {"binary_images": int(eligible.sum())}
    for method, probs in probs_by_method.items():
        pred = np.array([classes[i].endswith("___Healthy") for i in probs.argmax(1)])[eligible]
        result[f"{method}_binary_accuracy"] = float((pred == truth).mean())
    color_pred = area[eligible] < 8.0
    result["color_method_binary_accuracy"] = float((color_pred == truth).mean())
    return result


def plot_confusion(matrix: list[list[int]], classes: list[str], path: Path, title: str) -> None:
    cm = np.array(matrix)
    short = [name.replace("___", "\n").replace("_", " ") for name in classes]
    size = max(6, 0.55 * len(classes) + 3)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    image = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(classes)), labels=short, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), labels=short, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    threshold = cm.max() / 2 if cm.max() else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > threshold else "black")
    fig.colorbar(image, fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_comparison(scores: dict[str, float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.4))
    names = list(scores)
    values = [scores[n] * 100 for n in names]
    bars = ax.bar(names, values, color="#3f8f4f")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy on held-out photos (%)")
    ax.set_title("Method comparison")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}", ha="center", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def ensemble(cnn: np.ndarray | None, classical: np.ndarray | None) -> np.ndarray | None:
    parts = []
    if cnn is not None:
        parts.append((CNN_WEIGHT, cnn))
    if classical is not None:
        parts.append((CLASSICAL_WEIGHT, classical))
    if not parts:
        return None
    return sum(w * p for w, p in parts) / sum(w for w, _ in parts)
