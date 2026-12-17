"""Train both classifiers and write models/ + metrics.

  1. Classical path: colour/texture/shape features -> RandomForest or SVM (best one is kept)
  2. Deep path:      MobileNetV2 fine-tuned (transfer learning), unless --skip-cnn

Usage:
    python scripts/train.py                 # both models
    python scripts/train.py --skip-cnn      # fast, no PyTorch needed
    python scripts/train.py --head-epochs 4 --tune-epochs 6
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classical import build_models, feature_importance, save_classical
from src.data_utils import list_classes, read_dataset_info, samples
from src.evaluation import (
    binary_scores,
    cnn_prob_matrix,
    ensemble,
    feature_matrix,
    plot_comparison,
    plot_confusion,
    summarize,
)
from src.features import feature_names

TRAIN_DIR = ROOT / "data" / "train"
VAL_DIR = ROOT / "data" / "val"
MODEL_DIR = ROOT / "models"


def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def train_classical(classes):
    print("\n[1/2] Feature-based classifier")
    print("Extracting features from training photos...")
    X_train, y_train, _ = feature_matrix(TRAIN_DIR, classes)
    print("Extracting features from validation photos...")
    X_val, y_val, area_val = feature_matrix(VAL_DIR, classes)
    best = None
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        probs_raw = model.predict_proba(X_val)
        probs = np.zeros((len(X_val), len(classes)))
        for column, class_index in enumerate(model.classes_):
            probs[:, int(class_index)] = probs_raw[:, column]
        accuracy = float((probs.argmax(1) == y_val).mean())
        print(f"  {name}: validation accuracy {accuracy * 100:.1f}%")
        if best is None or accuracy > best[0]:
            best = (accuracy, name, model, probs)
    accuracy, name, model, probs = best
    save_classical(MODEL_DIR / "classical.joblib", model, classes, name, accuracy)
    importance = feature_importance({"model": model, "features": feature_names()})
    return {"name": name, "accuracy": accuracy, "probs": probs, "y_val": y_val, "area_val": area_val,
            "importance": importance}


def train_cnn(classes, head_epochs, tune_epochs, batch_size):
    import torch
    import torch.nn as nn
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    from src.model_io import IMAGE_SIZE, build_model, eval_transform, train_transform

    print("\n[2/2] MobileNetV2 (transfer learning)")

    class FolderSet(Dataset):
        def __init__(self, root, transform):
            self.items = samples(root, classes)
            self.transform = transform

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            path, label = self.items[i]
            return self.transform(Image.open(path).convert("RGB")), label

    train_loader = DataLoader(FolderSet(TRAIN_DIR, train_transform()), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(FolderSet(VAL_DIR, eval_transform()), batch_size=batch_size)
    device = torch.device("cpu")
    try:
        model = build_model(len(classes), pretrained=True).to(device)
    except Exception as error:  # no internet for the ImageNet weights
        print(f"  Could not download ImageNet weights ({type(error).__name__}). Training from scratch; accuracy will be lower.")
        model = build_model(len(classes), pretrained=False).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    def run(loader, optimizer=None):
        training = optimizer is not None
        model.train(training)
        loss_sum = correct = seen = 0
        for images, labels in loader:
            if training:
                optimizer.zero_grad()
            with torch.set_grad_enabled(training):
                logits = model(images)
                loss = criterion(logits, labels)
                if training:
                    loss.backward()
                    optimizer.step()
            loss_sum += loss.item() * len(labels)
            correct += int((logits.argmax(1) == labels).sum())
            seen += len(labels)
        return loss_sum / max(seen, 1), correct / max(seen, 1)

    def set_phase(phase):
        for p in model.parameters():
            p.requires_grad = False
        for p in model.classifier.parameters():
            p.requires_grad = True
        if phase == "tune":
            for p in model.features[-4:].parameters():
                p.requires_grad = True

    best_acc, best_state, history = -1.0, None, []
    for phase, epochs, lr in (("head", head_epochs, 1e-3), ("tune", tune_epochs, 1e-4)):
        if epochs <= 0:
            continue
        set_phase(phase)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        for epoch in range(1, epochs + 1):
            tl, ta = run(train_loader, optimizer)
            vl, va = run(val_loader)
            history.append({"phase": phase, "epoch": epoch, "train_acc": ta, "val_acc": va,
                            "train_loss": tl, "val_loss": vl})
            print(f"  {phase} epoch {epoch}/{epochs}  train {ta * 100:.1f}%  val {va * 100:.1f}%  loss {tl:.3f}/{vl:.3f}")
            if va > best_acc:
                best_acc = va
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(
        {"state_dict": best_state, "classes": classes, "image_size": IMAGE_SIZE,
         "arch": "mobilenet_v2", "val_accuracy": best_acc},
        MODEL_DIR / "leaf_doctor.pt",
    )
    probs = cnn_prob_matrix(model, IMAGE_SIZE, VAL_DIR, classes)
    return {"accuracy": best_acc, "probs": probs, "history": history}


def copy_examples(classes) -> None:
    dest = ROOT / "examples"
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True, exist_ok=True)
    picked = 0
    for name in classes:
        images = [p for p, _ in samples(VAL_DIR, [name])]
        if images:
            shutil.copy(images[0], dest / f"{name}.jpg")
            picked += 1
    print(f"Copied {picked} sample photos to examples/")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-cnn", action="store_true")
    parser.add_argument("--head-epochs", type=int, default=3)
    parser.add_argument("--tune-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    set_seeds()
    classes = list_classes(TRAIN_DIR)
    if len(classes) < 2:
        raise SystemExit(
            "No training images found in data/train.\n"
            "Run  python scripts/prepare_data.py  (real data) or  python scripts/make_demo_data.py  (quick test)."
        )
    missing = [c for c in classes if not samples(VAL_DIR, [c])]
    if missing:
        raise SystemExit(f"No validation images for: {', '.join(missing)}")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{len(classes)} classes: {', '.join(classes)}")

    classical = train_classical(classes)
    cnn = None
    if not args.skip_cnn:
        try:
            cnn = train_cnn(classes, args.head_epochs, args.tune_epochs, args.batch_size)
        except ImportError:
            print("PyTorch is not installed. Skipping the CNN (install torch and torchvision).")
    else:
        (MODEL_DIR / "leaf_doctor.pt").unlink(missing_ok=True)

    if cnn and cnn["accuracy"] < classical["accuracy"] - 0.10:
        print(
            f"\nWARNING: the CNN ({cnn['accuracy'] * 100:.1f}%) is much weaker than the feature classifier "
            f"({classical['accuracy'] * 100:.1f}%), so it will NOT be used.\n"
            "  Common causes: no internet for the ImageNet weights, or too few epochs/images.\n"
            "  Try:  python scripts/train.py --head-epochs 5 --tune-epochs 8"
        )
        (MODEL_DIR / "leaf_doctor.pt").unlink(missing_ok=True)
        cnn = None

    y_val = classical["y_val"]
    area = classical["area_val"]
    methods = {"features": classical["probs"]}
    if cnn:
        methods["cnn"] = cnn["probs"]
        methods["combined"] = ensemble(cnn["probs"], classical["probs"])

    results = {key: summarize(y_val, probs, classes) for key, probs in methods.items()}
    binary = binary_scores(y_val, methods, area, classes)
    best_key = "combined" if "combined" in results else "features"

    plot_confusion(results[best_key]["confusion"], classes, MODEL_DIR / "confusion_matrix.png",
                   f"Confusion matrix ({best_key})")
    labels = {"features": classical["name"] + " (features)", "cnn": "MobileNetV2 CNN", "combined": "Combined"}
    comparison = {labels[k]: results[k]["accuracy"] for k in results}
    comparison_binary_color = binary.get("color_method_binary_accuracy")
    plot_comparison(comparison, MODEL_DIR / "comparison.png")

    info = read_dataset_info(ROOT / "data")
    notes = (
        "Accuracy is measured on held-out validation photos that were never used for training. "
        "Healthy-vs-diseased scores use only crops that have a healthy class. "
        "The color method calls a leaf healthy when less than 8% of it is discolored. "
        "PlantVillage photos use a plain background, so field photos can score lower."
    )
    if info.get("synthetic"):
        notes = "WARNING: these numbers come from SYNTHETIC drawn leaves and do not describe real plants. " + notes
    metrics = {
        "classes": classes,
        "dataset": info,
        "train_images": len(samples(TRAIN_DIR, classes)),
        "val_images": len(y_val),
        "best_method": best_key,
        "classical_model": classical["name"],
        "results": {k: {kk: vv for kk, vv in v.items() if kk != "confusion"} for k, v in results.items()},
        "binary": binary,
        "top_features": classical["importance"],
        "cnn_history": cnn["history"] if cnn else [],
        "notes": notes,
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    copy_examples(classes)

    print("\n=== Results on held-out photos ===")
    for key, value in results.items():
        print(f"  {labels[key]:<32} accuracy {value['accuracy'] * 100:5.1f}%   macro-F1 {value['macro_f1'] * 100:5.1f}%")
    for key, value in binary.items():
        if key != "binary_images":
            print(f"  healthy vs diseased  {key:<32} {value * 100:5.1f}%")
    print(f"\nSaved models and metrics to {MODEL_DIR}")
    print("Next: streamlit run app.py")


if __name__ == "__main__":
    main()
