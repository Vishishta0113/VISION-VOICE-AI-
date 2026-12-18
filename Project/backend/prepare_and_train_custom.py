"""
Dataset preparation and multi-scale YOLO training script for RIYA's 16 personal objects.
- Cleans text-badge overlays from seed tiles so the model never relies on label text.
- Builds multi-scale, multi-background, lighting/rotation-varied training & validation data
  plus hard-negative background scenes to suppress false positives on common/COCO scenes.
- Trains YOLOv8n/s custom weights (weights/custom_riya_16.pt) and exports CLIP visual prototypes.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

CLASSES = [
    "wrist_watch",
    "hair_clip",
    "medicine_strip",
    "phone_charger",
    "id_card",
    "laptop_charger",
    "wireless_earbuds",
    "eraser",
    "pen",
    "ruler",
    "ring",
    "water_bottle",
    "laptop",
    "spoon",
    "notebook",
    "lip_treatment",
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}

BASE_DIR = Path(__file__).resolve().parent
SEED_TILES_DIR = BASE_DIR / "custom_training" / "seed_tiles"
CLEAN_SEEDS_DIR = BASE_DIR / "custom_training" / "clean_seeds"
DATASET_DIR = BASE_DIR / "custom_training" / "yolo_dataset_v2"
RUNS_DIR = BASE_DIR / "custom_training" / "runs"
WEIGHTS_DIR = BASE_DIR / "weights"


def _clamp_box(cx: float, cy: float, bw: float, bh: float) -> tuple[float, float, float, float]:
    x1 = max(0.0, cx - bw / 2.0)
    y1 = max(0.0, cy - bh / 2.0)
    x2 = min(1.0, cx + bw / 2.0)
    y2 = min(1.0, cy + bh / 2.0)
    ncx = (x1 + x2) / 2.0
    ncy = (y1 + y2) / 2.0
    nbw = max(0.02, x2 - x1)
    nbh = max(0.02, y2 - y1)
    return ncx, ncy, nbw, nbh


def _crop_bottom_and_adjust_box(
    img: np.ndarray,
    box: tuple[float, float, float, float],
    keep_bottom_ratio: float,
    new_top_ratio: float = 0.0,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    h, w = img.shape[:2]
    y_start = int(round(h * new_top_ratio))
    y_end = int(round(h * keep_bottom_ratio))
    cropped = img[y_start:y_end, :].copy()

    cx, cy, bw, bh = box
    x1 = cx - bw / 2.0
    x2 = cx + bw / 2.0
    y1 = (cy - bh / 2.0 - new_top_ratio) / (keep_bottom_ratio - new_top_ratio)
    y2 = (cy + bh / 2.0 - new_top_ratio) / (keep_bottom_ratio - new_top_ratio)
    x1, x2 = max(0.0, x1), min(1.0, x2)
    y1, y2 = max(0.0, y1), min(1.0, y2)
    return cropped, _clamp_box((x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1)


def _inpaint_badge_rect(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    out = img.copy()
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return cv2.inpaint(out, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def prepare_clean_seeds() -> list[tuple[str, Path, tuple[int, float, float, float, float]]]:
    """Produce badge-free seed images with verified tight bounding boxes."""
    if CLEAN_SEEDS_DIR.exists():
        shutil.rmtree(CLEAN_SEEDS_DIR)
    CLEAN_SEEDS_DIR.mkdir(parents=True, exist_ok=True)

    records: list[tuple[str, Path, tuple[int, float, float, float, float]]] = []

    for img_path in sorted(SEED_TILES_DIR.glob("*.jpg")):
        txt_path = img_path.with_suffix(".txt")
        if not txt_path.exists():
            continue
        parts = txt_path.read_text(encoding="utf-8").strip().split()
        cls_id = int(parts[0])
        box = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        stem = img_path.stem
        if stem == "laptop_charger_seed_01":
            img, box = _crop_bottom_and_adjust_box(img, box, keep_bottom_ratio=0.885)
        elif stem == "phone_charger_seed_01":
            img, box = _crop_bottom_and_adjust_box(img, box, keep_bottom_ratio=0.86)
        elif stem == "lip_treatment_seed_01":
            img, box = _crop_bottom_and_adjust_box(img, box, keep_bottom_ratio=0.855)
        elif stem == "ruler_seed_01":
            img, box = _crop_bottom_and_adjust_box(img, box, keep_bottom_ratio=0.86)
        elif stem == "spoon_seed_01":
            img, box = _crop_bottom_and_adjust_box(img, box, keep_bottom_ratio=0.865)
        elif stem == "water_bottle_seed_01":
            # Inpaint the bottom "WATER BOTTLE" badge pill cleanly into the bottle base
            h, w = img.shape[:2]
            img = _inpaint_badge_rect(img, int(w * 0.14), int(h * 0.80), int(w * 0.86), int(h * 0.965))
        elif stem == "notebook_seed_01":
            # Inpaint the bottom "NOTEBOOK" pill into the pink cover
            h, w = img.shape[:2]
            img = _inpaint_badge_rect(img, int(w * 0.22), int(h * 0.84), int(w * 0.78), int(h * 0.945))
        elif stem == "laptop_seed_02":
            img, box = _crop_bottom_and_adjust_box(img, box, keep_bottom_ratio=0.90)
            box = (0.50, 0.57, 0.98, 0.84)

        out_img = CLEAN_SEEDS_DIR / img_path.name
        out_txt = CLEAN_SEEDS_DIR / txt_path.name
        cv2.imwrite(str(out_img), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        out_txt.write_text(
            f"{cls_id} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n",
            encoding="utf-8",
        )
        records.append((CLASSES[cls_id], out_img, (cls_id, *box)))

    return records


def _make_synthetic_background(rng: random.Random, w: int = 640, h: int = 480) -> np.ndarray:
    """Create diverse desk, wall, fabric, and indoor lighting backgrounds."""
    mode = rng.choice(["desk_split", "wood_grain", "gradient_wall", "textured_fabric", "grid_tile"])
    bg = np.zeros((h, w, 3), dtype=np.uint8)

    if mode == "desk_split":
        wall_c = np.array([rng.randint(150, 235), rng.randint(150, 235), rng.randint(150, 235)], dtype=np.float32)
        desk_c = np.array([rng.randint(85, 195), rng.randint(85, 185), rng.randint(85, 185)], dtype=np.float32)
        split_y = rng.randint(int(h * 0.28), int(h * 0.58))
        bg[:split_y, :] = wall_c
        bg[split_y:, :] = desk_c
        cv2.line(bg, (0, split_y), (w, split_y), (int(desk_c[0] * 0.7), int(desk_c[1] * 0.7), int(desk_c[2] * 0.7)), 2)
    elif mode == "wood_grain":
        base = np.array([rng.randint(70, 140), rng.randint(95, 165), rng.randint(120, 195)], dtype=np.float32)
        bg[:, :] = base
        for y in range(0, h, rng.randint(6, 14)):
            delta = rng.randint(-15, 15)
            col = np.clip(base + delta, 0, 255).astype(np.uint8).tolist()
            cv2.line(bg, (0, y), (w, y + rng.randint(-4, 4)), col, rng.randint(1, 3))
    elif mode == "gradient_wall":
        c1 = np.array([rng.randint(100, 235), rng.randint(100, 235), rng.randint(100, 235)], dtype=np.float32)
        c2 = np.clip(c1 + np.array([rng.randint(-45, 45), rng.randint(-45, 45), rng.randint(-45, 45)]), 30, 245)
        alpha = np.linspace(0.0, 1.0, h)[:, None, None]
        grad = np.clip(c1 * (1 - alpha) + c2 * alpha, 0, 255).astype(np.uint8)
        bg = np.broadcast_to(grad, (h, w, 3)).copy()
    elif mode == "textured_fabric":
        base = np.array([rng.randint(90, 210), rng.randint(90, 210), rng.randint(90, 210)], dtype=np.uint8)
        bg[:, :] = base
        for _ in range(rng.randint(18, 45)):
            pt = (rng.randint(0, w), rng.randint(0, h))
            rad = rng.randint(12, 48)
            col = np.clip(base.astype(np.int32) + rng.randint(-35, 35), 20, 245).astype(np.uint8).tolist()
            cv2.circle(bg, pt, rad, col, rng.choice([-1, 2]))
    else:
        base = np.array([rng.randint(135, 225), rng.randint(135, 225), rng.randint(135, 225)], dtype=np.uint8)
        bg[:, :] = base
        step = rng.randint(48, 96)
        line_c = np.clip(base.astype(np.int32) - 24, 0, 255).astype(np.uint8).tolist()
        for x in range(0, w, step):
            cv2.line(bg, (x, 0), (x, h), line_c, 1)
        for y in range(0, h, step):
            cv2.line(bg, (0, y), (w, y), line_c, 1)

    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(2.0, 7.0), bg.shape)
    bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return bg


def _augment_patch(patch: np.ndarray, rng: random.Random, allow_full_rot: bool) -> tuple[np.ndarray, np.ndarray]:
    """Apply lighting, blur, and rotation augmentation while tracking valid pixel mask."""
    out = patch.astype(np.float32)
    # Brightness & contrast jitter (reduce color-only dependence)
    alpha = rng.uniform(0.78, 1.24)
    beta = rng.uniform(-24, 24)
    out = np.clip(out * alpha + beta, 0, 255).astype(np.uint8)

    # Mild saturation jitter
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.75, 1.25), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if rng.random() < 0.25:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)

    if rng.random() < 0.35:
        out = cv2.flip(out, 1)

    h, w = out.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    angle = rng.uniform(-22, 22) if allow_full_rot else rng.uniform(-10, 10)
    if abs(angle) > 1.5:
        diag = int(np.ceil(np.hypot(w, h)))
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        M[0, 2] += (diag - w) / 2.0
        M[1, 2] += (diag - h) / 2.0
        out = cv2.warpAffine(out, M, (diag, diag), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, M, (diag, diag), flags=cv2.INTER_NEAREST, borderValue=0)

    return out, mask


def _compose_scene(
    rng: random.Random,
    seed_pool: list[tuple[str, Path, tuple[int, float, float, float, float]]],
    chosen_indices: list[int],
    use_tight_object_crop: bool,
    canvas_w: int = 640,
    canvas_h: int = 480,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Place 1-2 objects onto a realistic background at varied webcam scales."""
    bg = _make_synthetic_background(rng, canvas_w, canvas_h)
    labels: list[tuple[int, float, float, float, float]] = []
    occupied: list[tuple[int, int, int, int]] = []

    for idx in chosen_indices:
        cls_name, img_path, (cls_id, cx, cy, bw, bh) = seed_pool[idx]
        src = cv2.imread(str(img_path))
        sh, sw = src.shape[:2]

        if use_tight_object_crop:
            # Crop tightly around the object (small 6% context margin) so model learns object shape, not seed background
            pad_x = bw * 0.06
            pad_y = bh * 0.06
            x1 = max(0, int((cx - bw / 2.0 - pad_x) * sw))
            y1 = max(0, int((cy - bh / 2.0 - pad_y) * sh))
            x2 = min(sw, int((cx + bw / 2.0 + pad_x) * sw))
            y2 = min(sh, int((cy + bh / 2.0 + pad_y) * sh))
            patch = src[y1:y2, x1:x2]
            # Object occupies ~88% of tight patch
            rel_box = (0.5, 0.5, min(0.96, (bw * sw) / max(1, x2 - x1)), min(0.96, (bh * sh) / max(1, y2 - y1)))
        else:
            patch = src
            rel_box = (cx, cy, bw, bh)

        allow_full_rot = cls_name not in {"laptop", "water_bottle", "notebook"}
        aug_patch, valid_mask = _augment_patch(patch, rng, allow_full_rot=allow_full_rot)
        ph, pw = aug_patch.shape[:2]

        # Target scale on 640x480 webcam frame: small objects (ring/eraser/pen/hair_clip) ~ 0.16..0.42, larger ~ 0.28..0.68
        small_set = {"ring", "eraser", "hair_clip", "wireless_earbuds", "pen", "lip_treatment", "wrist_watch"}
        if cls_name in small_set:
            target_frac = rng.uniform(0.18, 0.48)
        else:
            target_frac = rng.uniform(0.28, 0.66)

        max_side = max(pw, ph)
        target_px = int(min(canvas_w, canvas_h) * target_frac)
        scale = max(0.35, min(2.4, target_px / float(max_side)))
        nw = max(24, min(canvas_w - 24, int(round(pw * scale))))
        nh = max(24, min(canvas_h - 24, int(round(ph * scale))))

        resized_patch = cv2.resize(aug_patch, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        resized_mask = cv2.resize(valid_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

        # Find a non-overlapping placement
        max_px = max(8, canvas_w - nw - 8)
        max_py = max(8, canvas_h - nh - 8)
        placed = False
        for _ in range(18):
            px = rng.randint(8, max_px)
            py = rng.randint(8, max_py)
            if px + nw > canvas_w or py + nh > canvas_h:
                continue
            if not any(
                not (px + nw < ox1 or px > ox2 or py + nh < oy1 or py > oy2)
                for (ox1, oy1, ox2, oy2) in occupied
            ):
                placed = True
                break
        if not placed:
            continue

        # Feather edges of mask so paste edges don't create sharp synthetic rectangles
        alpha = (resized_mask > 127).astype(np.float32)
        border_fade = np.ones((nh, nw), dtype=np.float32)
        fade = max(3, min(10, min(nw, nh) // 10))
        for k in range(fade):
            w_val = (k + 1) / float(fade)
            border_fade[k, :] = np.minimum(border_fade[k, :], w_val)
            border_fade[nh - 1 - k, :] = np.minimum(border_fade[nh - 1 - k, :], w_val)
            border_fade[:, k] = np.minimum(border_fade[:, k], w_val)
            border_fade[:, nw - 1 - k] = np.minimum(border_fade[:, nw - 1 - k], w_val)
        alpha = cv2.GaussianBlur(alpha * border_fade, (5, 5), 0)[..., None]

        roi = bg[py : py + nh, px : px + nw].astype(np.float32)
        blended = resized_patch.astype(np.float32) * alpha + roi * (1.0 - alpha)
        bg[py : py + nh, px : px + nw] = np.clip(blended, 0, 255).astype(np.uint8)
        occupied.append((px, py, px + nw, py + nh))

        if use_tight_object_crop:
            ys, xs = np.where(resized_mask > 127)
            if len(xs) < 10:
                continue
            bx1 = px + int(xs.min())
            by1 = py + int(ys.min())
            bx2 = px + int(xs.max())
            by2 = py + int(ys.max())
        else:
            rcx, rcy, rbw, rbh = rel_box
            bx1 = int(px + (rcx - rbw / 2.0) * nw)
            by1 = int(py + (rcy - rbh / 2.0) * nh)
            bx2 = int(px + (rcx + rbw / 2.0) * nw)
            by2 = int(py + (rcy + rbh / 2.0) * nh)

        ncx, ncy, nbw, nbh = _clamp_box(
            ((bx1 + bx2) / 2.0) / canvas_w,
            ((by1 + by2) / 2.0) / canvas_h,
            (bx2 - bx1) / float(canvas_w),
            (by2 - by1) / float(canvas_h),
        )
        labels.append((cls_id, ncx, ncy, nbw, nbh))

    return bg, labels


def build_multiscale_dataset(records: list[tuple[str, Path, tuple[int, float, float, float, float]]]) -> Path:
    """Create train/val dataset with multi-scale object scenes + hard-negative backgrounds."""
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)

    for split in ("train", "val"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)

    def save_item(split: str, name: str, img: np.ndarray, boxes: list[tuple[int, float, float, float, float]]) -> None:
        cv2.imwrite(str(DATASET_DIR / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for (c, x, y, w, h) in boxes]
        (DATASET_DIR / "labels" / split / f"{name}.txt").write_text(
            ("\n".join(lines) + "\n") if lines else "",
            encoding="utf-8",
        )

    # 1. Original clean seed tiles in train (augmented jitter copy too) & val
    for i, (cls_name, img_path, box) in enumerate(records):
        img = cv2.imread(str(img_path))
        save_item("train", f"seed_orig_{cls_name}_{i}", img, [box])
        # Brightness-shifted original for val
        val_img = np.clip(img.astype(np.float32) * 0.92 + 8, 0, 255).astype(np.uint8)
        save_item("val", f"seed_val_{cls_name}_{i}", val_img, [box])

    # 2. Multi-scale single-object scenes (both tight-crop and full-tile context)
    for i, (cls_name, _, _) in enumerate(records):
        # 5 train scenes per seed record (mix of tight-crop & context-tile across scales)
        for k in range(5):
            scene, boxes = _compose_scene(
                rng,
                records,
                [i],
                use_tight_object_crop=(k < 4),
            )
            if boxes:
                save_item("train", f"ms_{cls_name}_{i}_{k}", scene, boxes)

        # 2 val scenes per seed record
        for k in range(2):
            scene, boxes = _compose_scene(
                rng,
                records,
                [i],
                use_tight_object_crop=(k == 0),
            )
            if boxes:
                save_item("val", f"ms_val_{cls_name}_{i}_{k}", scene, boxes)

    # 3. Multi-object pair scenes (especially confusable pairs: chargers, earbuds/clip, laptop/charger, pen/ruler)
    by_cls = {}
    for idx, (cls_name, _, _) in enumerate(records):
        by_cls.setdefault(cls_name, []).append(idx)

    pair_groups = [
        ("phone_charger", "laptop_charger"),
        ("laptop", "laptop_charger"),
        ("wireless_earbuds", "hair_clip"),
        ("ring", "wrist_watch"),
        ("pen", "ruler"),
        ("medicine_strip", "id_card"),
        ("eraser", "lip_treatment"),
        ("spoon", "water_bottle"),
        ("notebook", "pen"),
    ]
    for p_idx, (c1, c2) in enumerate(pair_groups):
        for k in range(3):
            i1 = rng.choice(by_cls[c1])
            i2 = rng.choice(by_cls[c2])
            split = "val" if k == 2 else "train"
            scene, boxes = _compose_scene(rng, records, [i1, i2], use_tight_object_crop=True)
            if boxes:
                save_item(split, f"pair_{p_idx}_{k}", scene, boxes)

    # 4. Hard-negative background images (empty labels -> suppresses false positives on walls/desks/COCO)
    for k in range(14):
        save_item("train", f"neg_bg_{k}", _make_synthetic_background(rng), [])
    for k in range(4):
        save_item("val", f"neg_val_bg_{k}", _make_synthetic_background(rng), [])

    try:
        import ultralytics
        assets = Path(ultralytics.__file__).resolve().parent / "assets"
        for asset_name in ("bus.jpg", "zidane.jpg"):
            ap = assets / asset_name
            if ap.exists():
                aimg = cv2.imread(str(ap))
                if aimg is not None:
                    aimg = cv2.resize(aimg, (640, 480))
                    save_item("train", f"neg_coco_{ap.stem}", aimg, [])
    except Exception:
        pass

    yaml_path = DATASET_DIR / "data.yaml"
    names_yaml = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    yaml_path.write_text(
        f"path: {DATASET_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(CLASSES)}\n"
        f"names:\n{names_yaml}\n",
        encoding="utf-8",
    )
    return yaml_path


def export_clip_prototypes(records: list[tuple[str, Path, tuple[int, float, float, float, float]]]) -> Path:
    """Precompute L2-normalized CLIP ViT-B/32 visual embeddings from clean object crops."""
    import clip
    import torch
    from PIL import Image

    clip_dir = BASE_DIR / ".clip"
    clip_dir.mkdir(exist_ok=True)
    model, preprocess = clip.load("ViT-B/32", device="cpu", download_root=str(clip_dir))
    model.eval()

    per_class_vecs: dict[str, list[torch.Tensor]] = {c: [] for c in CLASSES}
    for cls_name, img_path, (_, cx, cy, bw, bh) in records:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        x1 = max(0, int((cx - bw / 2.0) * w))
        y1 = max(0, int((cy - bh / 2.0) * h))
        x2 = min(w, int((cx + bw / 2.0) * w))
        y2 = min(h, int((cy + bh / 2.0) * h))
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        for variant in (rgb, cv2.flip(rgb, 1)):
            tensor = preprocess(Image.fromarray(variant)).unsqueeze(0)
            with torch.no_grad():
                feat = model.encode_image(tensor)
                feat = feat / feat.norm(dim=-1, keepdim=True)
            per_class_vecs[cls_name].append(feat[0])

    proto_dict: dict[str, torch.Tensor] = {}
    for cls_name, vecs in per_class_vecs.items():
        if vecs:
            mean_vec = torch.stack(vecs, dim=0).mean(dim=0)
            proto_dict[cls_name] = mean_vec / mean_vec.norm(dim=-1, keepdim=True)

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    proto_path = WEIGHTS_DIR / "custom_riya_16_clip_protos.pt"
    torch.save(proto_dict, str(proto_path))
    return proto_path


def train_model(data_yaml: Path, epochs: int = 28, imgsz: int = 480) -> dict:
    from ultralytics import YOLO

    base_weights = BASE_DIR / "yolov8n.pt"
    model = YOLO(str(base_weights) if base_weights.exists() else "yolov8n.pt")

    t0 = time.time()
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=8,
        device="cpu",
        workers=0,
        project=str(RUNS_DIR),
        name="riya_16_v2",
        exist_ok=True,
        patience=12,
        lr0=0.008,
        lrf=0.05,
        hsv_h=0.015,
        hsv_s=0.40,
        hsv_v=0.35,
        degrees=12.0,
        translate=0.08,
        scale=0.35,
        fliplr=0.5,
        mosaic=0.65,
        verbose=False,
    )
    elapsed = round(time.time() - t0, 1)

    best_pt = RUNS_DIR / "riya_16_v2" / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = RUNS_DIR / "riya_16_v2" / "weights" / "last.pt"

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    dst_pt = WEIGHTS_DIR / "custom_riya_16.pt"
    shutil.copy2(best_pt, dst_pt)

    val_res = YOLO(str(dst_pt)).val(data=str(data_yaml), imgsz=imgsz, device="cpu", verbose=False)
    train_count = len(list((DATASET_DIR / "images" / "train").glob("*.jpg")))
    val_count = len(list((DATASET_DIR / "images" / "val").glob("*.jpg")))

    meta = {
        "weights_path": str(dst_pt),
        "base_model": "yolov8n.pt",
        "classes": CLASSES,
        "epochs": epochs,
        "imgsz": imgsz,
        "train_seconds": elapsed,
        "trained_at": time.time(),
        "metrics": {
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            "train_images": train_count,
            "val_images": val_count,
        },
    }
    (WEIGHTS_DIR / "custom_riya_16_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--imgsz", type=int, default=480)
    args = parser.parse_args()

    records = prepare_clean_seeds()
    yaml_path = build_multiscale_dataset(records)
    proto_path = export_clip_prototypes(records)
    print(f"Prepared {len(records)} clean seeds, dataset at {yaml_path}, CLIP protos at {proto_path}")

    if not args.prepare_only:
        meta = train_model(yaml_path, epochs=args.epochs, imgsz=args.imgsz)
        print("Training complete:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
