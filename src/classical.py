"""Classical machine-learning classifier on hand-made features (no deep learning).

Pipeline: segment -> extract_features -> StandardScaler -> RandomForest / SVM.
This is the "feature extraction + classification" path from the project brief.
The CNN (MobileNetV2) is the second path; the predictor combines both.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import extract_features, feature_names

warnings.filterwarnings("ignore", message=".*probability.*parameter was deprecated.*")


def build_models(seed: int = 42) -> dict:
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        "SVM": make_pipeline(
            StandardScaler(), SVC(C=10, gamma="scale", probability=True, class_weight="balanced", random_state=seed)
        ),
    }


def save_classical(path: Path, model, classes: list[str], name: str, accuracy: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "classes": classes, "name": name, "accuracy": accuracy, "features": feature_names()},
        path,
    )


def load_classical(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        pack = joblib.load(path)
    except Exception:
        return None
    if pack.get("features") != feature_names():
        return None  # feature set changed; retrain
    return pack


def predict_proba(pack: dict, bgr: np.ndarray, seg=None) -> np.ndarray:
    vector = extract_features(bgr, seg).reshape(1, -1)
    probs = pack["model"].predict_proba(vector)[0]
    full = np.zeros(len(pack["classes"]), dtype=np.float64)
    model_classes = list(pack["model"].classes_)  # integer indices
    for column, class_index in enumerate(model_classes):
        full[int(class_index)] = probs[column]
    return full


def feature_importance(pack: dict, top: int = 10) -> list[tuple[str, float]]:
    model = pack["model"]
    if not hasattr(model, "feature_importances_"):
        return []
    order = np.argsort(model.feature_importances_)[::-1][:top]
    names = pack["features"]
    return [(names[i], float(model.feature_importances_[i])) for i in order]
