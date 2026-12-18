"""
Dataset preparation and GPU training script for RIYA's Kaggle HAR 15-class
Human Activity & Safety Classifier (weights/riya_har_15_cls.pt).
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
HAR_EXTRACTED_DIR = (
    BASE_DIR / "custom_training" / "kaggle_har" / "extracted" / "Human Action Recognition"
)
CLS_DATASET_DIR = BASE_DIR / "custom_training" / "kaggle_har" / "cls_dataset"
RUNS_DIR = BASE_DIR / "custom_training" / "runs"
WEIGHTS_DIR = BASE_DIR / "weights"


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def prepare_har_classification_dataset(
    val_ratio: float = 0.15,
    seed: int = 42,
    rebuild: bool = False,
) -> dict[str, int]:
    """Build stratified train/val ImageFolder tree from Kaggle HAR Training_set.csv."""
    csv_path = HAR_EXTRACTED_DIR / "Training_set.csv"
    train_img_dir = HAR_EXTRACTED_DIR / "train"
    if not csv_path.exists() or not train_img_dir.exists():
        raise FileNotFoundError(
            f"Expected Kaggle HAR extracted dataset under {HAR_EXTRACTED_DIR}"
        )

    if rebuild and CLS_DATASET_DIR.exists():
        shutil.rmtree(CLS_DATASET_DIR)

    if (
        not rebuild
        and (CLS_DATASET_DIR / "train").exists()
        and (CLS_DATASET_DIR / "val").exists()
    ):
        train_n = sum(1 for _ in (CLS_DATASET_DIR / "train").rglob("*") if _.is_file())
        val_n = sum(1 for _ in (CLS_DATASET_DIR / "val").rglob("*") if _.is_file())
        if train_n >= 10000 and val_n >= 1500:
            classes = sorted(p.name for p in (CLS_DATASET_DIR / "train").iterdir() if p.is_dir())
            return {"train": train_n, "val": val_n, "classes": len(classes)}

    by_class: dict[str, list[Path]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            fname = (row.get("filename") or "").strip()
            label = (row.get("label") or "").strip()
            if not fname or not label:
                continue
            src = train_img_dir / fname
            if src.exists():
                by_class[label].append(src)

    rng = random.Random(seed)
    train_count = 0
    val_count = 0

    for label, paths in sorted(by_class.items()):
        paths_shuffled = list(paths)
        rng.shuffle(paths_shuffled)
        n_val = max(1, int(round(len(paths_shuffled) * val_ratio)))
        val_paths = paths_shuffled[:n_val]
        train_paths = paths_shuffled[n_val:]

        train_cls_dir = CLS_DATASET_DIR / "train" / label
        val_cls_dir = CLS_DATASET_DIR / "val" / label
        train_cls_dir.mkdir(parents=True, exist_ok=True)
        val_cls_dir.mkdir(parents=True, exist_ok=True)

        for p in train_paths:
            _link_or_copy(p, train_cls_dir / p.name)
            train_count += 1
        for p in val_paths:
            _link_or_copy(p, val_cls_dir / p.name)
            val_count += 1

    return {"train": train_count, "val": val_count, "classes": len(by_class)}


def train_har_classifier(
    epochs: int = 12,
    imgsz: int = 224,
    batch: int = 64,
    base_model: str = "yolov8s-cls.pt",
) -> dict:
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics"))

    base_path = BASE_DIR / base_model
    model = YOLO(str(base_path) if base_path.exists() else base_model)

    t0 = time.time()
    model.train(
        data=str(CLS_DATASET_DIR),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        cache="disk",
        amp=bool(torch.cuda.is_available()),
        project=str(RUNS_DIR),
        name="riya_har_15",
        exist_ok=True,
        patience=5,
        lr0=0.0012,
        dropout=0.2,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.3,
        erasing=0.2,
        verbose=True,
    )
    elapsed = round(time.time() - t0, 1)

    best_pt = RUNS_DIR / "riya_har_15" / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = RUNS_DIR / "riya_har_15" / "weights" / "last.pt"

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    dst_pt = WEIGHTS_DIR / "riya_har_15_cls.pt"
    shutil.copy2(best_pt, dst_pt)

    val_res = YOLO(str(dst_pt)).val(
        data=str(CLS_DATASET_DIR),
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        verbose=False,
    )
    classes = sorted(p.name for p in (CLS_DATASET_DIR / "train").iterdir() if p.is_dir())
    train_n = sum(1 for p in (CLS_DATASET_DIR / "train").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    val_n = sum(1 for p in (CLS_DATASET_DIR / "val").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    meta = {
        "weights_path": str(dst_pt),
        "base_model": base_model,
        "dataset": "kaggle:meetnagadia/human-action-recognition-har-dataset",
        "classes": classes,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_seconds": elapsed,
        "trained_at": time.time(),
        "metrics": {
            "top1_accuracy": round(float(val_res.top1), 4),
            "top5_accuracy": round(float(val_res.top5), 4),
            "train_images": train_n,
            "val_images": val_n,
        },
    }
    (WEIGHTS_DIR / "riya_har_15_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    for p in CLS_DATASET_DIR.rglob("*.npy"):
        p.unlink(missing_ok=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--base-model", type=str, default="yolov8s-cls.pt")
    args = parser.parse_args()

    stats = prepare_har_classification_dataset(rebuild=args.rebuild)
    print(f"Prepared HAR dataset: {stats}")

    if not args.prepare_only:
        meta = train_har_classifier(
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            base_model=args.base_model,
        )
        print("HAR training complete:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
