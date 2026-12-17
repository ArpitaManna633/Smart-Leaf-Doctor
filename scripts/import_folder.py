"""Import a dataset you downloaded from Kaggle (PlantVillage, PlantDoc, Rice Leaf Disease...).

The downloaded dataset must be a folder with one sub-folder per class, e.g.
    PlantVillage/Tomato___Early_blight/*.jpg
    PlantVillage/Corn_(maize)___Common_rust_/*.jpg
    RiceLeaf/Brown spot/*.jpg          (no crop in the name -> use --crop Rice)

Usage:
    python scripts/import_folder.py "C:/Downloads/PlantVillage" --max-per-class 150
    python scripts/import_folder.py "C:/Downloads/RiceLeaf" --crop Rice
Run it once per dataset; the images are added to data/train and data/val.
Class names are cleaned into the Crop___Disease format that the app expects.
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_utils import IMAGE_EXTENSIONS, write_dataset_info

CROP_RENAMES = {
    "corn": "Maize",
    "corn_(maize)": "Maize",
    "pepper,_bell": "Pepper",
    "pepper_bell": "Pepper",
    "cherry_(including_sour)": "Cherry",
}


# Kaggle spellings -> names that have a treatment card in src/advice.py (compared in lower case)
DISEASE_ALIASES = {
    "spider_mites_two_spotted_spider_mite": "Spider_mites",
    "tomato_mosaic_virus": "Mosaic_virus",
    "tomato_yellow_leaf_curl_virus": "Yellow_leaf_curl_virus",
    "leaf_mold": "Leaf_mold",
    "target_spot": "Target_spot",
    "northern_leaf_blight": "Northern_leaf_blight",
    "cercospora_leaf_spot_gray_leaf_spot": "Gray_leaf_spot",
    "bacterial_leaf_blight": "Bacterial_blight",
    "bacterialblight": "Bacterial_blight",
    "leaf_blast": "Blast",
    "brownspot": "Brown_spot",
}


def clean_label(folder_name: str, default_crop: str | None) -> str:
    name = folder_name.strip()
    if "___" in name:
        crop, _, disease = name.partition("___")
    elif default_crop:
        crop, disease = default_crop, name
    else:
        raise ValueError(f"'{folder_name}' has no crop part. Use --crop NAME.")
    crop = CROP_RENAMES.get(crop.strip().lower(), crop.strip())
    crop = re.sub(r"[^A-Za-z0-9]+", "_", crop).strip("_").capitalize()
    disease = re.sub(r"[^A-Za-z0-9]+", "_", disease).strip("_")
    if not disease:
        raise ValueError(f"'{folder_name}' has no disease part.")
    disease = DISEASE_ALIASES.get(disease.lower(), disease[0].upper() + disease[1:])
    if disease.lower() == "healthy":
        disease = "Healthy"
    return f"{crop}___{disease}"


def find_class_folders(source: Path) -> list[Path]:
    """Find folders that directly contain images (handles one extra nesting level)."""
    found = [p for p in sorted(source.rglob("*")) if p.is_dir() and any(
        f.suffix.lower() in IMAGE_EXTENSIONS for f in p.iterdir() if f.is_file())]
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="folder with one sub-folder per class")
    parser.add_argument("--crop", help="crop name when folder names have no crop (e.g. Rice)")
    parser.add_argument("--max-per-class", type=int, default=150, help="images used per class (train + val)")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.source.is_dir():
        raise SystemExit(f"Folder not found: {args.source}")
    folders = find_class_folders(args.source)
    if not folders:
        raise SystemExit("No folders with images found inside that folder.")

    rng = random.Random(args.seed)
    total = 0
    for folder in folders:
        try:
            label = clean_label(folder.name, args.crop)
        except ValueError as error:
            print(f"  skipped: {error}")
            continue
        images = sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
        rng.shuffle(images)
        images = images[: args.max_per_class]
        n_val = max(1, int(round(len(images) * args.val_fraction))) if len(images) > 1 else 0
        splits = {"val": images[:n_val], "train": images[n_val:]}
        for split, files in splits.items():
            target = ROOT / "data" / split / label
            target.mkdir(parents=True, exist_ok=True)
            existing = len(list(target.iterdir()))
            for number, file in enumerate(files):
                shutil.copy(file, target / f"{split}-k{existing + number:05d}{file.suffix.lower()}")
        print(f"  {label}: train {len(splits['train'])}  val {len(splits['val'])}")
        total += len(images)

    write_dataset_info(
        ROOT / "data",
        source=f"Imported from {args.source.name}",
        synthetic=False,
        per_class=args.max_per_class,
    )
    print(f"Imported {total} images. Next: python scripts/train.py")


if __name__ == "__main__":
    main()
