"""Small helpers for reading the data/train and data/val class folders."""

from __future__ import annotations

import json
from pathlib import Path

import cv2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_classes(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and any_image(p))


def any_image(folder: Path) -> bool:
    return any(p.suffix.lower() in IMAGE_EXTENSIONS for p in folder.iterdir())


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def samples(root: Path, classes: list[str], limit_per_class: int | None = None) -> list[tuple[Path, int]]:
    items: list[tuple[Path, int]] = []
    for index, name in enumerate(classes):
        paths = list_images(root / name) if (root / name).exists() else []
        if limit_per_class:
            paths = paths[:limit_per_class]
        items += [(path, index) for path in paths]
    return items


def read_bgr(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def write_dataset_info(root: Path, **info) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def read_dataset_info(root: Path) -> dict:
    path = root / "dataset_info.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}
