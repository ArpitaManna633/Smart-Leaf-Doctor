"""Download PlantVillage (tomato, potato, maize) and rice leaf photos into data/train and data/val.

Usage:
    python scripts/prepare_data.py                 # 80 train / 20 val images per class
    python scripts/prepare_data.py --per-class 150 --val-per-class 40

You can also fill data/train/<Crop___Disease>/ and data/val/<Crop___Disease>/ yourself
with images from Kaggle (PlantVillage, PlantDoc, Rice Leaf Disease). The folder name
must look like Tomato___Early_blight (three underscores between crop and disease).
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_utils import write_dataset_info

PLANTVILLAGE = {
    "Tomato___Bacterial_spot": "Tomato___Bacterial_spot",
    "Tomato___Early_blight": "Tomato___Early_blight",
    "Tomato___Late_blight": "Tomato___Late_blight",
    "Tomato___Leaf_Mold": "Tomato___Leaf_mold",
    "Tomato___Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Tomato___Spider_mites",
    "Tomato___Target_Spot": "Tomato___Target_spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato___Yellow_leaf_curl_virus",
    "Tomato___Tomato_mosaic_virus": "Tomato___Mosaic_virus",
    "Tomato___healthy": "Tomato___Healthy",
    "Potato___Early_blight": "Potato___Early_blight",
    "Potato___Late_blight": "Potato___Late_blight",
    "Potato___healthy": "Potato___Healthy",
    "Corn___Cercospora_leaf_spot Gray_leaf_spot": "Maize___Gray_leaf_spot",
    "Corn___Common_rust": "Maize___Common_rust",
    "Corn___Northern_Leaf_Blight": "Maize___Northern_leaf_blight",
    "Corn___healthy": "Maize___Healthy",
}

RICE = {
    "Bacterialblight": "Rice___Bacterial_blight",
    "Blast": "Rice___Blast",
    "Brownspot": "Rice___Brown_spot",
    "Tungro": "Rice___Tungro",
}


def _image_key(dataset) -> str:
    for key in ("image", "img"):
        if key in dataset.column_names:
            return key
    raise KeyError(f"No image column in {dataset.column_names}")


def _buckets(dataset, mapping: dict[str, str]) -> dict[str, list[int]]:
    names = dataset.features["label"].names
    buckets: dict[str, list[int]] = defaultdict(list)
    for index, raw in enumerate(dataset["label"]):
        source = names[raw] if isinstance(raw, int) else str(raw)
        mapped = mapping.get(source)
        if mapped:
            buckets[mapped].append(index)
    return buckets


def _save(dataset, indices: list[int], folder: Path, prefix: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    key = _image_key(dataset)
    for number, row in enumerate(indices):
        image = dataset[int(row)][key]
        image.convert("RGB").save(folder / f"{prefix}-{number:04d}.jpg", quality=90)


def _export_split(dataset, mapping, train_dir, val_dir, per_class, val_per_class, seed) -> None:
    """Split one labelled dataset into train and val without overlap."""
    rng = random.Random(seed)
    for label, indices in sorted(_buckets(dataset, mapping).items()):
        rng.shuffle(indices)
        val_idx = indices[:val_per_class]
        train_idx = indices[val_per_class : val_per_class + per_class]
        print(f"  {label}: train {len(train_idx)}  val {len(val_idx)}  (of {len(indices)})")
        _save(dataset, train_idx, train_dir / label, "train")
        _save(dataset, val_idx, val_dir / label, "val")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-class", type=int, default=80)
    parser.add_argument("--val-per-class", type=int, default=20)
    parser.add_argument("--skip-rice", action="store_true")
    args = parser.parse_args()

    from datasets import concatenate_datasets, load_dataset

    train_dir = ROOT / "data" / "train"
    val_dir = ROOT / "data" / "val"
    cache = ROOT / "data" / "hf-cache"
    if train_dir.exists() and any(train_dir.iterdir()):
        raise SystemExit("data/train is not empty. Delete the data/train and data/val folders to download again.")

    print("Downloading PlantVillage10 (tomato, potato, maize)...")
    plant = load_dataset("nozzolillo01/PlantVillage10", cache_dir=str(cache))
    print("Exporting PlantVillage images (official train / test split, so no photo is in both)...")
    if "test" in plant:
        rng = random.Random(42)
        for split, folder, count, prefix in (
            ("train", train_dir, args.per_class, "train"),
            ("test", val_dir, args.val_per_class, "val"),
        ):
            for label, indices in sorted(_buckets(plant[split], PLANTVILLAGE).items()):
                rng.shuffle(indices)
                chosen = indices[:count]
                print(f"  {label} [{prefix}]: {len(chosen)} of {len(indices)}")
                _save(plant[split], chosen, folder / label, prefix)
    else:
        merged = concatenate_datasets([plant[name] for name in plant.keys()])
        _export_split(merged, PLANTVILLAGE, train_dir, val_dir, args.per_class, args.val_per_class, seed=42)

    if not args.skip_rice:
        print("Downloading rice leaf images...")
        rice = load_dataset(
            "Project-AgML/rice_leaf_disease_classification_india", cache_dir=str(cache), split="train"
        )
        print("Exporting rice images...")
        _export_split(rice, RICE, train_dir, val_dir, args.per_class, args.val_per_class, seed=44)

    write_dataset_info(
        ROOT / "data",
        source="PlantVillage10 (Hugging Face mirror) + Rice Leaf Disease (Sethy, Project-AgML)",
        synthetic=False,
        per_class=args.per_class,
        val_per_class=args.val_per_class,
    )
    print("Done. Next: python scripts/train.py")


if __name__ == "__main__":
    main()
