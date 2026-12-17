"""Create a SYNTHETIC leaf dataset so the whole project can be tested with no internet.

These are drawn pictures (green leaf, brown/yellow/rust spots), NOT real plant photos.
Accuracy numbers from this data mean nothing. Use scripts/prepare_data.py for real data.

Usage:  python scripts/make_demo_data.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_utils import write_dataset_info

# name -> (spot colour BGR, spot count range, radius range, ring?, background halo yellow?)
CLASSES = {
    "Tomato___Healthy": None,
    "Tomato___Early_blight": ((30, 60, 110), (6, 14), (6, 16), True, False),
    "Tomato___Late_blight": ((25, 45, 70), (2, 5), (22, 45), False, False),
    "Tomato___Yellow_leaf_curl_virus": ((40, 200, 215), (25, 45), (8, 18), False, True),
    "Potato___Healthy": None,
    "Potato___Early_blight": ((35, 70, 120), (5, 12), (7, 18), True, False),
    "Maize___Common_rust": ((30, 90, 170), (30, 60), (2, 5), False, False),
    "Rice___Blast": ((120, 130, 140), (4, 9), (8, 14), True, False),
}


def _leaf(rng: np.random.Generator, size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    background = int(rng.integers(215, 245))
    image = np.full((size, size, 3), background, dtype=np.uint8)
    green = (int(rng.integers(30, 60)), int(rng.integers(130, 170)), int(rng.integers(30, 70)))
    centre = (size // 2 + int(rng.integers(-10, 10)), size // 2 + int(rng.integers(-10, 10)))
    axes = (int(rng.integers(90, 110)), int(rng.integers(55, 80)))
    angle = float(rng.integers(0, 180))
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(mask, centre, axes, angle, 0, 360, 255, -1)
    cv2.ellipse(image, centre, axes, angle, 0, 360, green, -1)
    # midrib
    cv2.ellipse(image, centre, axes, angle, 0, 360, tuple(int(c * 0.8) for c in green), 2)
    return image, mask


def _draw(spec, image, mask, rng):
    colour, count, radius, ring, halo = spec
    ys, xs = np.nonzero(mask)
    for _ in range(int(rng.integers(*count))):
        i = int(rng.integers(0, len(ys)))
        centre = (int(xs[i]), int(ys[i]))
        r = int(rng.integers(*radius))
        jitter = tuple(int(np.clip(c + rng.integers(-15, 15), 0, 255)) for c in colour)
        overlay = image.copy()
        cv2.circle(overlay, centre, r, jitter, -1)
        if ring:
            cv2.circle(overlay, centre, max(r // 2, 2), tuple(int(c * 0.6) for c in jitter), 1)
        if halo:
            cv2.circle(overlay, centre, r + 4, (60, 215, 200), -1)
            cv2.circle(overlay, centre, r, jitter, -1)
        image[:] = np.where(mask[:, :, None] > 0, overlay, image)


def make_image(name: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image, mask = _leaf(rng)
    spec = CLASSES[name]
    if spec is not None:
        _draw(spec, image, mask, rng)
    noise = rng.normal(0, 4, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=40)
    parser.add_argument("--val", type=int, default=12)
    args = parser.parse_args()

    for split in ("train", "val"):
        shutil.rmtree(ROOT / "data" / split, ignore_errors=True)
    seed = 0
    for name in CLASSES:
        for split, count in (("train", args.train), ("val", args.val)):
            folder = ROOT / "data" / split / name
            folder.mkdir(parents=True, exist_ok=True)
            for number in range(count):
                seed += 1
                cv2.imwrite(str(folder / f"{split}-{number:04d}.jpg"), make_image(name, seed))
    write_dataset_info(
        ROOT / "data",
        source="Synthetic drawn leaves (demo only)",
        synthetic=True,
        per_class=args.train,
        val_per_class=args.val,
    )
    print(f"Synthetic demo data written to data/train and data/val ({len(CLASSES)} classes).")
    print("These are drawings, not real leaves. Use scripts/prepare_data.py for real data.")


if __name__ == "__main__":
    main()
