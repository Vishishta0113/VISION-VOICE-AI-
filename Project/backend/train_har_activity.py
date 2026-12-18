"""
Prepare and train a deep-learning Human Activity & Safety classifier (YOLOv8n-cls)
on the Kaggle Human Action Recognition (HAR) dataset (15 classes, 12,600 labeled images)
using the RTX 2050 CUDA GPU when available, and export weights/riya_har_cls.pt.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
HAR_ROOT = (
    BASE_DIR
    / "custom_training"
    / "kaggle_har"
    / "extracted"
    / "Human Action Recognition"
)
CLS_DATASET_DIR = BASE_DIR / "custom_training" / "kaggle_har" / "cls_dataset"
RUNS_DIR = BASE_DIR / "custom_training" / "runs"
WEIGHTS_DIR = BASE_DIR / "weights"


def prepare_cls_dataset(val_ratio: float = 0.15, seed: int = 42) -> tuple[Path, dict]:
    """Build a stratified train/val ImageFolder dataset from Kaggle HAR Training_set.csv."""
    csv_path = HAR_ROOT / "Training_set.csv"
    train_img_dir = HAR_ROOT / "train"
    if not csv_path.exists() or not train_img_dir.exists():
        raise FileNotFoundError(f"Kaggle HAR dataset not found under {HAR_ROOT}")

    by_label: dict[str, list[Path]] = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fname = (row.get("filename") or "").strip()
            label = (row.get("label") or "").strip()
            if not fname or not label:
                continue
            src = train_img_dir / fname
            if src.exists() and src.stat().st_size > 0:
                by_label[label].append(src)

    if CLS_DATASET_DIR.exists():
        shutil.rmtree(CLS_DATASET_DIR)

    rng = random.Random(seed)
    counts = {"train": 0, "val": 0, "classes": sorted(by_label.keys())}

    for label, paths in sorted(by_label.items()):
        shuffled = list(paths)
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * val_ratio)))
        splits = {
            "val": shuffled[:n_val],
            "train": shuffled[n_val:],
        }
        for split, split_paths in splits.items():
            dst_dir = CLS_DATASET_DIR / split / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in split_paths:
                dst = dst_dir / src.name
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
                counts[split] += 1

    return CLS_DATASET_DIR, counts


def train_har_classifier(
    dataset_dir: Path,
    epochs: int = 18,
    imgsz: int = 224,
    batch: int = 32,
) -> dict:
    import torch
    from ultralytics import YOLO

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    device_name = torch.cuda.get_device_name(0) if use_cuda else "cpu"

    base_weights = BASE_DIR / "yolov8n-cls.pt"
    model = YOLO(str(base_weights) if base_weights.exists() else "yolov8n-cls.pt")

    t0 = time.time()
    model.train(
        data=str(dataset_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        amp=use_cuda,
        project=str(RUNS_DIR),
        name="riya_har_cls",
        exist_ok=True,
        patience=6,
        lr0=0.005,
        dropout=0.2,
        verbose=True,
    )
    elapsed = round(time.time() - t0, 1)

    best_pt = RUNS_DIR / "riya_har_cls" / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = RUNS_DIR / "riya_har_cls" / "weights" / "last.pt"

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    dst_pt = WEIGHTS_DIR / "riya_har_cls.pt"
    shutil.copy2(best_pt, dst_pt)

    trained = YOLO(str(dst_pt))
    val_res = trained.val(data=str(dataset_dir), imgsz=imgsz, device=device, verbose=False)
    names = [trained.names[i] for i in sorted(trained.names.keys())]

    meta = {
        "weights_path": str(dst_pt),
        "base_model": "yolov8n-cls.pt",
        "dataset": "meetnagadia/human-action-recognition-har-dataset",
        "classes": names,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device_name,
        "train_seconds": elapsed,
        "trained_at": time.time(),
        "metrics": {
            "top1_accuracy": round(float(val_res.top1), 4),
            "top5_accuracy": round(float(val_res.top5), 4),
        },
    }
    (WEIGHTS_DIR / "riya_har_cls_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    dataset_dir, counts = prepare_cls_dataset()
    print(f"Prepared Kaggle HAR cls_dataset at {dataset_dir}: {json.dumps(counts)}")
    if not args.prepare_only:
        meta = train_har_classifier(
            dataset_dir=dataset_dir,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
        )
        print("HAR training complete:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

