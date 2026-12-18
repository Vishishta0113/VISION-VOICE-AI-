"""
Multi-model object detection combining:
1. Pretrained YOLOv8s (all 80 COCO classes preserved)
2. Open-vocabulary YOLOWorld (doors, windows, everyday items)
3. Custom-trained YOLOv8n for the 16 personal objects (weights/custom_riya_16.pt)
4. High-res center small-object zoom scanning
5. CLIP ViT-B/32 visual prototype + structural text verification/disambiguation
6. OpenCV HSV color extraction, distance/obstacle estimation, spatial analysis, and IoU tracking.
"""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from typing import Any

import clip
import cv2
import numpy as np
import torch
from PIL import Image

os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".ultralytics")
)

from ultralytics import YOLO, YOLOWorld


CUSTOM_PERSONAL_CLASSES: list[str] = [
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

CUSTOM_PERSONAL_SET: set[str] = set(CUSTOM_PERSONAL_CLASSES)

CUSTOM_DISPLAY_NAMES: dict[str, str] = {
    "wrist_watch": "wrist watch",
    "hair_clip": "hair clip",
    "medicine_strip": "medicine strip",
    "phone_charger": "phone charger",
    "id_card": "id card",
    "laptop_charger": "laptop charger",
    "wireless_earbuds": "wireless earbuds",
    "eraser": "eraser",
    "pen": "pen",
    "ruler": "ruler",
    "ring": "ring",
    "water_bottle": "water bottle",
    "laptop": "laptop",
    "spoon": "spoon",
    "notebook": "notebook",
    "lip_treatment": "lip balm",
}

# Equivalent or confusable-suppression labels when a strong custom personal object is detected
CUSTOM_SUPPRESS_OVERLAP_MAP: dict[str, set[str]] = {
    "wrist_watch": {"wrist_watch", "watch", "clock", "bracelet"},
    "hair_clip": {"hair_clip", "bracelet", "ring"},
    "medicine_strip": {"medicine_strip", "mobile phone", "television remote", "id card"},
    "phone_charger": {"phone_charger", "charger", "television remote", "mobile phone", "computer mouse"},
    "id_card": {"id_card", "id card", "mobile phone", "book"},
    "laptop_charger": {"laptop_charger", "charger", "mobile phone", "television remote", "power bank"},
    "wireless_earbuds": {"wireless_earbuds", "airpods", "computer mouse", "bowl", "cup"},
    "eraser": {"eraser", "computer mouse", "ring"},
    "pen": {"pen", "pencil", "toothbrush"},
    "ruler": {"ruler"},
    "ring": {"ring", "bracelet", "watch"},
    "water_bottle": {"water_bottle", "bottle"},
    "laptop": {"laptop"},
    "spoon": {"spoon", "fork", "knife"},
    "notebook": {"notebook", "book"},
    "lip_treatment": {"lip_treatment", "toothbrush", "bottle", "pen"},
}

EQUIVALENT_LABEL_MAP: dict[str, set[str]] = {
    "water_bottle": {"water_bottle", "bottle"},
    "wrist_watch": {"wrist_watch", "watch"},
    "wireless_earbuds": {"wireless_earbuds", "airpods"},
    "phone_charger": {"phone_charger", "charger"},
    "laptop_charger": {"laptop_charger", "charger"},
    "id_card": {"id_card", "id card"},
    "notebook": {"notebook", "book"},
    "laptop": {"laptop"},
    "pen": {"pen", "pencil"},
    "spoon": {"spoon"},
    "ring": {"ring"},
}

OPEN_VOCAB_CLASSES = [
    "person",
    "book",
    "pen",
    "pencil",
    "notebook",
    "computer mouse",
    "airpods",
    "charger",
    "mobile phone",
    "laptop",
    "ring",
    "watch",
    "id card",
    "bracelet",
    "spectacles",
    "bottle",
    "bowl",
    "bench",
    "chair",
    "table",
    "sofa",
    "water glass",
    "cup",
    "bag",
    "backpack",
    "keys",
    "wallet",
    "shoes",
    "keyboard",
    "television",
    "television remote",
    "power bank",
    "headphones",
    "clock",
    "calendar",
    "door",
    "window",
    "fan",
    "apple",
    "banana",
    "orange",
    "food",
    "car",
    "bicycle",
    "motorcycle",
    "bus",
    "dog",
    "cat",
]

# Map supervised COCO class names directly to RIYA's clean everyday names
COCO_TO_RIYA_LABEL: dict[str, str] = {
    "person": "person",
    "cell phone": "mobile phone",
    "tv": "television",
    "book": "book",
    "bottle": "bottle",
    "wine glass": "water glass",
    "cup": "cup",
    "bowl": "bowl",
    "bench": "bench",
    "chair": "chair",
    "dining table": "table",
    "couch": "sofa",
    "laptop": "laptop",
    "keyboard": "keyboard",
    "mouse": "computer mouse",
    "remote": "television remote",
    "clock": "clock",
    "backpack": "backpack",
    "handbag": "handbag",
    "suitcase": "bag",
    "apple": "apple",
    "banana": "banana",
    "orange": "orange",
    "sandwich": "food",
    "pizza": "food",
    "donut": "food",
    "cake": "food",
    "car": "car",
    "bicycle": "bicycle",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "dog": "dog",
    "cat": "cat",
}

HIGH_PRIORITY_LABELS = {
    "person",
    "car",
    "bus",
    "motorcycle",
    "bicycle",
    "dog",
    "cat",
}

HANDHELD_LABELS = {
    "mobile phone",
    "power bank",
    "television remote",
    "book",
    "notebook",
    "pen",
    "pencil",
    "bottle",
    "water glass",
    "cup",
    "bowl",
    "charger",
    "airpods",
    "headphones",
    "bag",
    "handbag",
    "backpack",
    "spectacles",
    "keys",
    "wallet",
    "watch",
    "wrist_watch",
    "hair_clip",
    "medicine_strip",
    "phone_charger",
    "laptop_charger",
    "wireless_earbuds",
    "eraser",
    "ruler",
    "water_bottle",
    "spoon",
    "lip_treatment",
    "ring",
    "bracelet",
    "id card",
    "id_card",
    "computer mouse",
    "apple",
    "banana",
    "orange",
    "food",
}

SMALL_EVERYDAY_LABELS = {
    "pen",
    "pencil",
    "ring",
    "bracelet",
    "watch",
    "wrist_watch",
    "hair_clip",
    "medicine_strip",
    "phone_charger",
    "id_card",
    "id card",
    "laptop_charger",
    "wireless_earbuds",
    "airpods",
    "charger",
    "eraser",
    "ruler",
    "spoon",
    "lip_treatment",
    "keys",
    "wallet",
    "spectacles",
    "mobile phone",
    "power bank",
    "television remote",
    "computer mouse",
    "cup",
    "water glass",
    "bowl",
    "apple",
    "banana",
    "orange",
    "food",
}

# Small items that trigger the high-res center zoom crop scan
TINY_ZOOM_LABELS = {
    "pen",
    "pencil",
    "ring",
    "bracelet",
    "watch",
    "wrist_watch",
    "hair_clip",
    "medicine_strip",
    "phone_charger",
    "id card",
    "id_card",
    "laptop_charger",
    "wireless_earbuds",
    "airpods",
    "charger",
    "eraser",
    "ruler",
    "spoon",
    "lip_treatment",
    "keys",
    "wallet",
    "spectacles",
    "computer mouse",
}

OBSTACLE_LABELS = {
    "person",
    "chair",
    "table",
    "sofa",
    "bench",
    "door",
    "car",
    "bus",
    "bicycle",
    "motorcycle",
    "bed",
    "refrigerator",
    "stop sign",
}

FURNITURE_AND_ROOM_LABELS = {
    "sofa",
    "chair",
    "bench",
    "table",
    "door",
    "window",
    "fan",
    "television",
    "clock",
    "calendar",
    "laptop",
    "keyboard",
    "computer mouse",
}

ARCHITECTURAL_STRICT_LABELS = {
    "door",
    "window",
    "fan",
    "television",
    "sofa",
    "table",
    "bench",
    "clock",
    "shoes",
}

CLIP_PROMPT_MAP: dict[str, str] = {
    "mobile phone": "a handheld smartphone or mobile phone with a screen",
    "television": "a large television screen or TV monitor",
    "laptop": "an open laptop computer",
    "power bank": "a rectangular portable power bank battery charger",
    "television remote": "a television remote control with buttons",
    "pen": "a plastic or metal ink ballpoint pen",
    "pencil": "a wooden graphite pencil with a sharpened tip",
    "book": "a printed book",
    "notebook": "a paper notebook with ruled pages",
    "ring": "a small finger ring worn on a hand or placed on a surface",
    "bracelet": "a wrist bracelet or bangle",
    "watch": "a wristwatch or smartwatch",
    "id card": "a plastic or laminated identification ID card with photo and text",
    "airpods": "a pair of wireless earbuds or AirPods in a compact hinged charging case of any color",
    "headphones": "over-ear headphones",
    "charger": "a phone wall charger adapter or USB charging cable",
    "computer mouse": "a computer mouse",
    "keyboard": "a computer keyboard",
    "keys": "metal house or car keys on a keyring",
    "wallet": "a folded leather pocket wallet",
    "spectacles": "eyeglasses or spectacles",
    "bottle": "a water bottle or plastic drinking bottle",
    "water glass": "a clear drinking water glass",
    "cup": "a coffee cup or mug",
    "bowl": "a kitchen bowl or serving bowl",
    "bench": "a long wooden or metal bench seat",
    "chair": "a single chair",
    "apple": "a red or green apple fruit",
    "banana": "a yellow banana fruit",
    "orange": "an orange citrus fruit",
    "food": "a plate of food or snack",
    "calendar": "a printed calendar with month and dates",
    "clock": "a wall or desk clock",
    "bag": "a carry bag",
    "handbag": "a handbag or purse",
    "backpack": "a backpack",
    "wrist_watch": "a wristwatch with dial and strap",
    "hair_clip": "a plastic or metal hair claw clip with gripping teeth",
    "medicine_strip": "a rectangular blister pack medicine strip with pill pockets",
    "phone_charger": "a compact wall phone charger plug adapter with thin USB cable of any color",
    "id_card": "a laminated rectangular identification ID card with photo and QR code",
    "laptop_charger": "a large rectangular laptop power brick adapter with thick AC cable",
    "wireless_earbuds": "wireless earbuds or earphones inside a small hinged oval or rectangular charging case of any color",
    "eraser": "a small rectangular rubber stationery eraser",
    "ruler": "a straight transparent or metal measurement ruler with markings",
    "water_bottle": "a drinking water bottle with cap and cylindrical body of any color",
    "spoon": "a metallic spoon with oval bowl and slender handle",
    "lip_treatment": "a cylindrical lip balm tube or stick of any color",
    "bus": "a passenger bus vehicle on a road",
    "car": "a passenger car vehicle",
    "person": "a human person",
    "chair": "a chair seat",
    "table": "a table or desk",
    "background": "a plain wall, wooden desk, fabric, floor, or blurry shadow with no distinct object",
}

DISAMBIGUATION_GROUPS: list[list[str]] = [
    ["mobile phone", "television", "laptop", "power bank", "television remote", "id card", "id_card"],
    ["phone_charger", "laptop_charger", "charger", "laptop"],
    ["wireless_earbuds", "hair_clip", "eraser", "computer mouse", "airpods", "ring", "bowl"],
    ["medicine_strip", "id_card", "notebook", "mobile phone"],
    ["pen", "pencil", "ruler", "lip_treatment", "spoon"],
    ["ring", "eraser", "wrist_watch", "hair_clip", "bracelet", "watch", "clock"],
    ["airpods", "headphones", "charger", "computer mouse"],
    ["book", "notebook", "calendar"],
    ["bottle", "water_bottle", "water glass", "cup", "bowl", "lip_treatment"],
    ["bench", "chair", "sofa"],
    ["keys", "wallet", "spectacles"],
    ["apple", "banana", "orange", "food"],
]

INDOOR_CONTEXT_LABELS = {
    "sofa",
    "chair",
    "bench",
    "table",
    "laptop",
    "television",
    "fan",
    "door",
    "window",
    "clock",
    "calendar",
    "book",
    "notebook",
}

OUTDOOR_CONTEXT_LABELS = {"car", "bus", "bicycle", "motorcycle"}


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter_area
    return inter_area / denom if denom > 0.0 else 0.0


def extract_dominant_color(frame: np.ndarray, bbox: list[float]) -> str:
    """Estimate the dominant visual color inside the inner crop of an object's bounding box."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    cx1 = max(0, min(w - 1, x1 + int(bw * 0.20)))
    cy1 = max(0, min(h - 1, y1 + int(bh * 0.20)))
    cx2 = max(cx1 + 1, min(w, x2 - int(bw * 0.20)))
    cy2 = max(cy1 + 1, min(h, y2 - int(bh * 0.20)))

    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return "unknown"

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3)

    if len(pixels) > 2500:
        step = len(pixels) // 2500
        pixels = pixels[::step]

    s_vals = pixels[:, 1]
    v_vals = pixels[:, 2]

    med_v = float(np.median(v_vals))
    med_s = float(np.median(s_vals))

    if med_v < 58:
        return "black"
    if med_s < 42:
        return "white" if med_v > 185 else "gray"

    chromatic = pixels[s_vals >= 42]
    if len(chromatic) == 0:
        return "gray"

    hue = float(np.median(chromatic[:, 0]))
    val = float(np.median(chromatic[:, 2]))

    if hue < 10 or hue >= 168:
        return "brown" if val < 115 and hue < 15 else "red"
    if hue < 23:
        return "brown" if val < 130 else "orange"
    if hue < 36:
        return "yellow"
    if hue < 82:
        return "green"
    if hue < 128:
        return "blue"
    if hue < 152:
        return "purple"
    return "pink"


class ObjectDetector:
    """
    Combines supervised YOLOv8s (all 80 COCO classes) + open-vocabulary YOLOWorld +
    custom 16-class personal YOLO + high-res center small-object scan +
    CLIP ViT-B/32 visual prototype & structural text verification.
    """

    def __init__(self):
        base_dir = Path(__file__).resolve().parent

        coco_path = base_dir / "yolov8s.pt"
        self.coco_model_name = str(coco_path) if coco_path.exists() else "yolov8s.pt"
        self.coco_model = YOLO(self.coco_model_name)

        custom_world = base_dir / "yolov8s-worldv2-riya.pt"
        if custom_world.exists():
            self.model_name = str(custom_world)
            self.world_model = YOLOWorld(self.model_name)
        else:
            fallback = base_dir / "yolov8s-worldv2.pt"
            self.model_name = str(fallback) if fallback.exists() else "yolov8s-worldv2.pt"
            self.world_model = YOLOWorld(self.model_name)
            self.world_model.set_classes(OPEN_VOCAB_CLASSES)

        custom_weights = base_dir / "weights" / "custom_riya_16.pt"
        self.custom_model_name = str(custom_weights) if custom_weights.exists() else None
        self.custom_model = YOLO(str(custom_weights)) if custom_weights.exists() else None

        clip_dir = base_dir / ".clip"
        clip_dir.mkdir(exist_ok=True)
        self.clip_model, self.clip_preprocess = clip.load(
            "ViT-B/32", device="cpu", download_root=str(clip_dir)
        )
        self.clip_model.eval()
        self.clip_text_features = self._encode_clip_prompts()

        proto_path = base_dir / "weights" / "custom_riya_16_clip_protos.pt"
        self.clip_prototypes: dict[str, torch.Tensor] = {}
        if proto_path.exists():
            loaded = torch.load(str(proto_path), map_location="cpu", weights_only=True)
            if isinstance(loaded, dict):
                self.clip_prototypes = {
                    str(k): v.float() for k, v in loaded.items() if isinstance(v, torch.Tensor)
                }

        self.next_track_id = 1

    def _encode_clip_prompts(self) -> dict[str, torch.Tensor]:
        labels = list(CLIP_PROMPT_MAP.keys())
        prompts = [CLIP_PROMPT_MAP[k] for k in labels]
        tokens = clip.tokenize(prompts)
        with torch.no_grad():
            text_feats = self.clip_model.encode_text(tokens)
            text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
        return {label: text_feats[i] for i, label in enumerate(labels)}

    @staticmethod
    def decode_image(image_bytes: bytes) -> np.ndarray:
        if not image_bytes:
            raise ValueError("Empty image payload received.")
        np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise ValueError("Could not decode image frame.")
        return frame

    @staticmethod
    def preprocess_frame(frame: np.ndarray, max_dim: int = 800) -> np.ndarray:
        height, width = frame.shape[:2]
        longest = max(height, width)
        if longest <= max_dim:
            return frame
        scale = max_dim / float(longest)
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    @staticmethod
    def estimate_position(nx1: float, nx2: float) -> str:
        center_x = (nx1 + nx2) / 2.0
        if center_x < 0.28:
            return "Left"
        if center_x > 0.72:
            return "Right"
        return "Center"

    @staticmethod
    def _display_name_for(label: str) -> str:
        return CUSTOM_DISPLAY_NAMES.get(label, label.replace("_", " ") if label in CUSTOM_PERSONAL_SET else label)

    @staticmethod
    def _containment_ratio(box_a: list[float], box_b: list[float]) -> float:
        """Fraction of the smaller box covered by the intersection of box_a and box_b."""
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0.0:
            return 0.0
        area_a = max(1e-6, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
        area_b = max(1e-6, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
        return inter / min(area_a, area_b)

    @staticmethod
    def _are_equivalent_labels(lbl_a: str, lbl_b: str) -> bool:
        if lbl_a == lbl_b:
            return True
        for eq_set in EQUIVALENT_LABEL_MAP.values():
            if lbl_a in eq_set and lbl_b in eq_set:
                return True
        return False

    @staticmethod
    def _estimate_distance_and_obstacle(det: dict[str, Any]) -> tuple[str, bool]:
        area = float(det.get("area_ratio", 0.0))
        if area >= 0.36:
            dist = "very close"
        elif area >= 0.14:
            dist = "near"
        elif area >= 0.04:
            dist = "medium"
        else:
            dist = "far"

        is_obstacle = det["label"] in OBSTACLE_LABELS and (
            (det.get("position") == "Center" and area >= 0.14)
            or det.get("movement") == "approaching"
        )
        return dist, is_obstacle

    def _verify_crop_with_clip(
        self,
        frame: np.ndarray,
        bbox: list[float],
        candidate_labels: list[str],
        use_prototypes: bool = True,
    ) -> list[tuple[str, float]]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        pad_x = max(6, int((x2 - x1) * 0.14))
        pad_y = max(6, int((y2 - y1) * 0.14))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)

        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return []

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        img_tensor = self.clip_preprocess(pil_img).unsqueeze(0)

        valid_labels = list(dict.fromkeys(lbl for lbl in candidate_labels if lbl in self.clip_text_features))
        if not valid_labels:
            return []

        text_matrix = torch.stack([self.clip_text_features[lbl] for lbl in valid_labels])
        with torch.no_grad():
            img_feat = self.clip_model.encode_image(img_tensor)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            text_probs = (100.0 * img_feat @ text_matrix.T).softmax(dim=-1)[0]

        scores: dict[str, float] = {lbl: float(text_probs[i].item()) for i, lbl in enumerate(valid_labels)}

        if use_prototypes and self.clip_prototypes:
            proto_labels = [lbl for lbl in valid_labels if lbl in self.clip_prototypes]
            if len(proto_labels) >= 2:
                proto_matrix = torch.stack([self.clip_prototypes[lbl] for lbl in proto_labels])
                with torch.no_grad():
                    proto_probs = (28.0 * img_feat @ proto_matrix.T).softmax(dim=-1)[0]
                bg_prob = scores.get("background", 0.0)
                non_proto_mass = sum(scores[l] for l in valid_labels if l != "background" and l not in proto_labels)
                proto_budget = max(0.0, 1.0 - bg_prob - non_proto_mass)
                proto_text_mass = sum(scores[l] for l in proto_labels)
                for idx, lbl in enumerate(proto_labels):
                    t_share = scores[lbl]
                    p_share = float(proto_probs[idx].item()) * proto_budget
                    if proto_text_mass > 0:
                        scores[lbl] = 0.78 * t_share + 0.22 * p_share

        scored = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return scored

    def _disambiguate_custom_candidate(
        self,
        frame: np.ndarray,
        det: dict[str, Any],
        other_match: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Validate custom 16-class detections using structural CLIP + visual prototypes + cross-model anchors."""
        label = det["label"]
        conf = det["confidence"]
        area = det["area_ratio"]

        # Reject implausibly huge tiny-object hallucinations (e.g., whole bus/wall predicted as earbuds/ring)
        if label in {"ring", "eraser", "hair_clip", "wireless_earbuds", "lip_treatment"} and area > 0.62 and conf < 0.78:
            scored_bg = self._verify_crop_with_clip(frame, det["bbox"], [label, "bus", "person", "chair", "background"])
            if not scored_bg or scored_bg[0][0] != label or scored_bg[0][1] < 0.48:
                det["rejected_by_clip"] = True
                return det

        # Check conflict with a strong non-equivalent COCO/World object on the same box
        if other_match and not self._are_equivalent_labels(label, other_match["label"]):
            other_lbl = other_match["label"]
            other_conf = other_match["confidence"]
            # Special check: laptop vs laptop_charger
            if {label, other_lbl} == {"laptop", "laptop_charger"}:
                if other_lbl == "laptop" and other_conf >= 0.55 and conf < 0.72:
                    det["rejected_by_clip"] = True
                    return det
            elif other_conf >= 0.46:
                pair_cands = [label, other_lbl, "background"]
                scored_pair = self._verify_crop_with_clip(frame, det["bbox"], pair_cands)
                if scored_pair:
                    top_lbl, top_p = scored_pair[0]
                    if top_lbl != label or (other_conf >= 0.60 and conf < 0.55 and top_p < 0.55):
                        det["rejected_by_clip"] = True
                        return det

        # Disambiguate within confusable custom groups using shape/structure CLIP + visual prototypes
        group = next((g for g in DISAMBIGUATION_GROUPS if label in g), None)
        needs_verify = conf < 0.68 or (group is not None and conf < 0.74)
        if needs_verify:
            cands = list(group) if group else [label]
            if label not in cands:
                cands.insert(0, label)
            if "background" not in cands:
                cands.append("background")

            scored = self._verify_crop_with_clip(frame, det["bbox"], cands, use_prototypes=True)
            if scored:
                top_label, top_prob = scored[0]
                second_label, second_prob = scored[1] if len(scored) > 1 else (None, 0.0)
                margin = top_prob - second_prob

                if top_label == "background" and (top_prob >= 0.34 or conf < 0.55):
                    det["rejected_by_clip"] = True
                    return det

                # Treat equivalent CLIP labels (e.g. 'airpods' for 'wireless_earbuds') as confirming the custom class
                mapped_top = (
                    "wireless_earbuds"
                    if top_label == "airpods"
                    else ("wrist_watch" if top_label == "watch" else ("water_bottle" if top_label == "bottle" else top_label))
                )
                if mapped_top == label and top_prob >= 0.36:
                    det["verified_by_clip"] = True
                    return det

                # Switch between closely related custom classes if CLIP strongly prefers the sibling
                if (
                    mapped_top in CUSTOM_PERSONAL_SET
                    and mapped_top != label
                    and top_prob >= 0.42
                    and margin >= 0.09
                    and conf < 0.75
                ):
                    det["label"] = mapped_top
                    det["display_name"] = self._display_name_for(mapped_top)
                    det["custom_class"] = mapped_top
                    det["verified_by_clip"] = True
                    return det

                if top_label == label and top_prob >= 0.36:
                    det["verified_by_clip"] = True
                    return det

                # Low confidence & ambiguous CLIP margin -> do not guess!
                if conf < 0.46 and margin < 0.07 and second_label and second_label != "background":
                    det["uncertain"] = True
                    det["alternatives"] = [
                        self._display_name_for(top_label),
                        self._display_name_for(second_label),
                    ]

        return det

    def _disambiguate_candidate(
        self,
        frame: np.ndarray,
        det: dict[str, Any],
        coco_match: dict[str, Any] | None,
    ) -> dict[str, Any]:
        label = det["label"]
        conf = det["confidence"]
        area = det["area_ratio"]

        # Supervised COCO strongly anchors mobile phone vs TV
        if coco_match and coco_match["label"] == "mobile phone" and coco_match["confidence"] >= 0.40:
            det["label"] = "mobile phone"
            det["display_name"] = "mobile phone"
            det["confidence"] = max(conf, coco_match["confidence"])
            det["source"] = "coco+world"
            return det

        group = next((g for g in DISAMBIGUATION_GROUPS if label in g), None)
        if not group:
            return det

        needs_clip = (
            label == "television"
            or (label in SMALL_EVERYDAY_LABELS and conf < 0.58)
            or conf < 0.50
        )
        if not needs_clip:
            return det

        clip_candidates = list(group)
        if label in SMALL_EVERYDAY_LABELS and conf < 0.48:
            clip_candidates.append("background")

        scored = self._verify_crop_with_clip(frame, det["bbox"], clip_candidates)
        if not scored:
            return det

        top_label, top_prob = scored[0]
        second_label, second_prob = scored[1] if len(scored) > 1 else (None, 0.0)
        margin = top_prob - second_prob

        if top_label == "background":
            det["rejected_by_clip"] = True
            return det

        if label == "television" and top_label in {"mobile phone", "power bank", "television remote", "id card"}:
            if top_prob >= 0.34 or (area < 0.30 and margin >= 0.08):
                det["label"] = top_label
                det["display_name"] = top_label
                det["verified_by_clip"] = True
                return det

        # Avoid confusing pen vs pencil when CLIP margin is very tight at low YOLO conf
        if label in {"pen", "pencil"} and top_label in {"pen", "pencil"}:
            if conf < 0.42 and margin < 0.08:
                det["uncertain"] = True
                det["alternatives"] = ["pen", "pencil"]
                return det

        if label in SMALL_EVERYDAY_LABELS and top_label in group and top_prob >= 0.38:
            if top_label in {"airpods", "wireless_earbuds"}:
                det["label"] = "wireless_earbuds"
                det["display_name"] = "wireless earbuds"
                det["custom_class"] = "wireless_earbuds"
                det["is_personal"] = True
            else:
                det["label"] = top_label
                det["display_name"] = self._display_name_for(top_label)
            det["verified_by_clip"] = True
            return det

        if conf < 0.42 and margin < 0.08 and second_label and second_label != "background":
            det["uncertain"] = True
            det["alternatives"] = [top_label, second_label]

        return det

    @staticmethod
    def _has_unknown_center_object(
        frame: np.ndarray,
        confirmed_detections: list[dict[str, Any]],
        low_conf_proposals: list[dict[str, Any]],
    ) -> bool:
        center_objects = [
            d
            for d in confirmed_detections
            if d["label"] != "person" and d["position"] == "Center"
        ]
        if center_objects:
            return False

        for prop in low_conf_proposals:
            if prop["label"] != "person" and prop["position"] == "Center" and prop["area_ratio"] >= 0.015:
                return True

        h, w = frame.shape[:2]
        roi = frame[int(h * 0.30) : int(h * 0.80), int(w * 0.30) : int(w * 0.70)]
        if roi.size == 0:
            return False

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 70, 170)
        edge_density = float(np.count_nonzero(edges)) / float(edges.size)
        if 0.035 <= edge_density <= 0.35 and not any(
            d["label"] == "person" and d["area_ratio"] > 0.40 for d in confirmed_detections
        ):
            return True

        return False

    def _assign_track_ids(
        self,
        detections: list[dict[str, Any]],
        prev_detections: list[dict[str, Any]],
    ) -> None:
        used_prev: set[int] = set()
        for det in detections:
            best_idx = -1
            best_iou = 0.25
            for idx, prev in enumerate(prev_detections):
                if idx in used_prev or prev["label"] != det["label"]:
                    continue
                iou = compute_iou(det["normalized_bbox"], prev["normalized_bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            # Fallback center-proximity matching for people moving smoothly between frames
            if best_idx < 0 and det["label"] == "person":
                bx1, by1, bx2, by2 = det["normalized_bbox"]
                bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                best_dist = 0.18
                for idx, prev in enumerate(prev_detections):
                    if idx in used_prev or prev["label"] != "person":
                        continue
                    px1, py1, px2, py2 = prev["normalized_bbox"]
                    pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
                    dist = float(np.hypot(bcx - pcx, bcy - pcy))
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = idx
            if best_idx >= 0:
                used_prev.add(best_idx)
                det["track_id"] = prev_detections[best_idx].get("track_id", self.next_track_id)
            else:
                det["track_id"] = self.next_track_id
                self.next_track_id += 1

    @staticmethod
    def _annotate_spatial_relations(detections: list[dict[str, Any]]) -> None:
        for det in detections:
            bx1, by1, bx2, by2 = det["normalized_bbox"]
            bcx = (bx1 + bx2) / 2.0
            bcy = (by1 + by2) / 2.0
            beside: list[str] = []
            behind: list[str] = []
            on_surface: str | None = None

            for other in detections:
                if other is det:
                    continue
                ox1, oy1, ox2, oy2 = other["normalized_bbox"]
                ocx = (ox1 + ox2) / 2.0
                ocy = (oy1 + oy2) / 2.0
                horiz_dist = abs(bcx - ocx)
                vert_dist = abs(bcy - ocy)

                if horiz_dist <= 0.38 and vert_dist <= 0.32:
                    beside.append(other["label"])

                if (
                    det["label"] != "person"
                    and other["label"] in {"table", "chair", "bench", "sofa"}
                    and other["area_ratio"] > det["area_ratio"] * 1.5
                    and ox1 - 0.04 <= bcx <= ox2 + 0.04
                    and oy1 - 0.05 <= by2 <= oy2 + 0.05
                ):
                    on_surface = other["label"]

                if (
                    det["label"] == "person"
                    and other["label"] != "person"
                    and det["area_ratio"] > other["area_ratio"] * 2.0
                    and oy2 < by2 - 0.08
                    and other["position"] == det["position"]
                ):
                    behind.append(other["label"])

            det["nearby_labels"] = list(dict.fromkeys(beside))[:5]
            det["behind_labels"] = list(dict.fromkeys(behind))[:3]
            det["on_surface"] = on_surface

    @staticmethod
    def infer_environment_hint(detections: list[dict[str, Any]]) -> str | None:
        labels = {d["label"] for d in detections}
        if labels & OUTDOOR_CONTEXT_LABELS:
            return "outdoor area or street"
        if len(labels & INDOOR_CONTEXT_LABELS) >= 2 or (
            labels & {"sofa", "television", "fan", "calendar", "laptop"}
        ):
            return "room"
        return None

    def _run_raw_inference(
        self, model: Any, frame: np.ndarray, conf: float, is_coco: bool, is_custom: bool = False
    ) -> list[dict[str, Any]]:
        if model is None:
            return []
        height, width = frame.shape[:2]
        results = model.predict(
            source=frame,
            conf=conf,
            iou=0.45,
            agnostic_nms=True,
            verbose=False,
        )
        items: list[dict[str, Any]] = []
        if not results:
            return items

        res = results[0]
        names = res.names
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return items

        source_tag = "custom" if is_custom else ("coco" if is_coco else "world")
        for idx, (coords, box_conf, cls_idx) in enumerate(
            zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist())
        ):
            raw_name = str(names[int(cls_idx)])
            label = COCO_TO_RIYA_LABEL.get(raw_name, raw_name) if is_coco else raw_name

            x1, y1, x2, y2 = [float(v) for v in coords]
            nx1 = max(0.0, min(1.0, x1 / width))
            ny1 = max(0.0, min(1.0, y1 / height))
            nx2 = max(0.0, min(1.0, x2 / width))
            ny2 = max(0.0, min(1.0, y2 / height))
            cy = (ny1 + ny2) / 2.0
            conf_val = float(box_conf)

            if label == "shoes" and cy < 0.45 and conf_val < 0.60:
                continue

            is_personal = is_custom or (label in CUSTOM_PERSONAL_SET)
            display_name = self._display_name_for(label)

            items.append(
                {
                    "id": f"{label.replace(' ', '_')}_{idx}",
                    "label": label,
                    "display_name": display_name,
                    "custom_class": label if is_personal else None,
                    "is_personal": is_personal,
                    "confidence": round(conf_val, 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "normalized_bbox": [round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)],
                    "position": self.estimate_position(nx1, nx2),
                    "area_ratio": round(max(0.0, (nx2 - nx1) * (ny2 - ny1)), 4),
                    "distance_hint": "medium",
                    "is_obstacle": False,
                    "color": "unknown",
                    "movement": "stationary",
                    "walking": False,
                    "running": False,
                    "gesture": None,
                    "posture": None,
                    "facing": None,
                    "activity": None,
                    "shoulder_width": None,
                    "keypoints": None,
                    "nearby_labels": [],
                    "behind_labels": [],
                    "on_surface": None,
                    "uncertain": False,
                    "alternatives": [],
                    "source": source_tag,
                    "priority": label in HIGH_PRIORITY_LABELS,
                }
            )
        return items

    def _scan_center_zoom_for_tiny_objects(
        self, frame: np.ndarray, existing: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Crop the central 56% region of the frame and run YOLOWorld + custom 16-class YOLO
        so tiny items (ring, pen, eraser, hair_clip, earbuds, id_card, wrist_watch) appear clearly.
        """
        has_large_center = any(
            d["position"] == "Center" and d["label"] != "person" and d["area_ratio"] >= 0.25 and d["confidence"] >= 0.55
            for d in existing
        )
        if has_large_center:
            return []

        has_center_custom = any(
            d["position"] == "Center" and "custom" in d.get("source", "") and d["confidence"] >= 0.45
            for d in existing
        )
        has_center_world = any(
            d["position"] == "Center" and d["label"] in SMALL_EVERYDAY_LABELS and d["confidence"] >= 0.48
            for d in existing
        )
        if has_center_custom and has_center_world:
            return []

        h, w = frame.shape[:2]
        x0, y0 = int(w * 0.22), int(h * 0.22)
        x1, y1 = int(w * 0.78), int(h * 0.85)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return []

        world_zoom = [] if has_center_world else self._run_raw_inference(self.world_model, crop, conf=0.22, is_coco=False)
        custom_zoom = [] if has_center_custom else self._run_raw_inference(self.custom_model, crop, conf=0.28, is_coco=False, is_custom=True)
        mapped: list[dict[str, Any]] = []

        for item in custom_zoom + world_zoom:
            if item["label"] not in TINY_ZOOM_LABELS:
                continue
            bx1, by1, bx2, by2 = item["bbox"]
            gx1 = max(0.0, float(x0 + bx1))
            gy1 = max(0.0, float(y0 + by1))
            gx2 = min(float(w), float(x0 + bx2))
            gy2 = min(float(h), float(y0 + by2))
            nx1, ny1, nx2, ny2 = gx1 / w, gy1 / h, gx2 / w, gy2 / h

            if any(
                compute_iou([nx1, ny1, nx2, ny2], e["normalized_bbox"]) >= 0.35
                or (
                    self._are_equivalent_labels(item["label"], e["label"])
                    and self._containment_ratio([nx1, ny1, nx2, ny2], e["normalized_bbox"]) >= 0.60
                )
                for e in existing
            ):
                continue
            if any(compute_iou([nx1, ny1, nx2, ny2], m["normalized_bbox"]) >= 0.45 for m in mapped):
                continue

            item["bbox"] = [round(gx1, 1), round(gy1, 1), round(gx2, 1), round(gy2, 1)]
            item["normalized_bbox"] = [round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)]
            item["position"] = self.estimate_position(nx1, nx2)
            item["area_ratio"] = round(max(0.0, (nx2 - nx1) * (ny2 - ny1)), 4)
            item["source"] = f"{item['source']}+zoom"
            mapped.append(item)

        return mapped

    def detect(
        self,
        frame: np.ndarray,
        raw_label_history: deque[set[str]],
        prev_confirmed: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Run combined YOLOv8s (COCO) + YOLOWorld + Custom 16-class YOLO + center zoom + CLIP verification."""
        if float(frame.mean()) < 10.0:
            return {
                "detections": [],
                "unknown_center_object": False,
                "environment_hint": None,
                "raw_labels": set(),
            }

        coco_items = self._run_raw_inference(self.coco_model, frame, conf=0.36, is_coco=True)
        world_items = self._run_raw_inference(self.world_model, frame, conf=0.22, is_coco=False)
        custom_items = self._run_raw_inference(self.custom_model, frame, conf=0.26, is_coco=False, is_custom=True)

        # Shape/structure fallback: if RGB custom pass found no center personal object (and center is not
        # already dominated by a high-confidence large non-personal COCO item like bus/chair/sofa/table),
        # run a luminance-only pass so colour-varied items (e.g. pink/black AirPods) are proposed by shape.
        has_center_custom = any(d["position"] == "Center" for d in custom_items)
        has_strong_large_center = any(
            d["position"] == "Center"
            and d["label"] in {"bus", "car", "truck", "bicycle", "motorcycle", "chair", "table", "sofa", "bed", "television", "laptop"}
            and d["confidence"] >= 0.50
            for d in coco_items + world_items
        )
        if self.custom_model is not None and not has_center_custom and not has_strong_large_center:
            gray_bgr = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            lum_items = self._run_raw_inference(self.custom_model, gray_bgr, conf=0.28, is_coco=False, is_custom=True)
            for l_det in lum_items:
                if not any(compute_iou(l_det["normalized_bbox"], c["normalized_bbox"]) >= 0.45 for c in custom_items):
                    l_det["source"] = "custom+shape"
                    custom_items.append(l_det)

        merged: list[dict[str, Any]] = []
        matched_coco_indices: set[int] = set()
        matched_world_indices: set[int] = set()

        # 1. Verify custom personal object detections and merge overlapping equivalent COCO/World detections
        for cust_det in custom_items:
            best_c_idx = -1
            best_c_iou = 0.42
            for ci, c_det in enumerate(coco_items):
                iou = compute_iou(cust_det["normalized_bbox"], c_det["normalized_bbox"])
                if iou > best_c_iou:
                    best_c_iou = iou
                    best_c_idx = ci

            best_w_idx = -1
            best_w_iou = 0.42
            for wi, w_det in enumerate(world_items):
                iou = compute_iou(cust_det["normalized_bbox"], w_det["normalized_bbox"])
                if iou > best_w_iou:
                    best_w_iou = iou
                    best_w_idx = wi

            other_match = (
                coco_items[best_c_idx]
                if best_c_idx >= 0 and (best_w_idx < 0 or best_c_iou >= best_w_iou)
                else (world_items[best_w_idx] if best_w_idx >= 0 else None)
            )
            verified_cust = self._disambiguate_custom_candidate(frame, cust_det, other_match)
            if verified_cust.get("rejected_by_clip"):
                continue

            sources = ["custom"]
            if best_c_idx >= 0 and self._are_equivalent_labels(verified_cust["label"], coco_items[best_c_idx]["label"]):
                matched_coco_indices.add(best_c_idx)
                verified_cust["confidence"] = max(verified_cust["confidence"], coco_items[best_c_idx]["confidence"])
                sources.append("coco")
            if best_w_idx >= 0 and self._are_equivalent_labels(verified_cust["label"], world_items[best_w_idx]["label"]):
                matched_world_indices.add(best_w_idx)
                verified_cust["confidence"] = max(verified_cust["confidence"], world_items[best_w_idx]["confidence"])
                sources.append("world")

            verified_cust["source"] = "+".join(sources)
            merged.append(verified_cust)

        # 2. Merge remaining YOLOWorld detections with COCO detections
        for wi, w_det in enumerate(world_items):
            if wi in matched_world_indices:
                continue
            if any(
                compute_iou(w_det["normalized_bbox"], m["normalized_bbox"]) >= 0.50
                and self._are_equivalent_labels(w_det["label"], m["label"])
                for m in merged
            ):
                continue

            best_c_idx = -1
            best_iou = 0.45
            for ci, c_det in enumerate(coco_items):
                if ci in matched_coco_indices:
                    continue
                iou = compute_iou(w_det["normalized_bbox"], c_det["normalized_bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_c_idx = ci

            coco_match = coco_items[best_c_idx] if best_c_idx >= 0 else None
            disamb = self._disambiguate_candidate(frame, w_det, coco_match)
            if disamb.get("rejected_by_clip"):
                continue
            if best_c_idx >= 0:
                matched_coco_indices.add(best_c_idx)
            merged.append(disamb)

        # 3. Preserve all remaining pretrained COCO detections (person, chair, bus, handbag, etc.)
        for ci, c_det in enumerate(coco_items):
            if ci in matched_coco_indices:
                continue
            if not any(
                compute_iou(c_det["normalized_bbox"], m["normalized_bbox"]) >= 0.48
                and (
                    self._are_equivalent_labels(c_det["label"], m["label"])
                    or m.get("source", "").startswith("custom")
                )
                for m in merged
            ):
                merged.append(c_det)

        # 4. High-resolution center zoom scan for tiny objects (custom + world)
        zoom_items = self._scan_center_zoom_for_tiny_objects(frame, merged)
        for z_det in zoom_items:
            if "custom" in z_det.get("source", ""):
                z_out = self._disambiguate_custom_candidate(frame, z_det, None)
            else:
                z_out = self._disambiguate_candidate(frame, z_det, None)
            if not z_out.get("rejected_by_clip"):
                merged.append(z_out)

        prev_labels = raw_label_history[-1] if raw_label_history else set()
        confirmed: list[dict[str, Any]] = []
        low_conf_proposals: list[dict[str, Any]] = []
        raw_labels_this_frame: set[str] = set()

        for idx, det in enumerate(merged):
            if det.get("rejected_by_clip"):
                continue
            det["id"] = f"{det['label'].replace(' ', '_')}_{idx}"
            label = det["label"]
            conf = det["confidence"]
            verified_by_clip = det.get("verified_by_clip", False)
            src = det.get("source", "")
            is_coco = "coco" in src
            is_custom = "custom" in src

            if label in ARCHITECTURAL_STRICT_LABELS:
                min_keep = 0.46
                strong = 0.56
            elif is_custom:
                min_keep = 0.28 if verified_by_clip else 0.34
                strong = 0.36 if verified_by_clip else 0.44
            elif label in SMALL_EVERYDAY_LABELS:
                min_keep = 0.29 if (verified_by_clip or is_coco) else 0.33
                strong = 0.38 if verified_by_clip else 0.44
            else:
                min_keep = 0.35
                strong = 0.44

            if conf < min_keep:
                low_conf_proposals.append(det)
                continue

            raw_labels_this_frame.add(label)
            if conf >= strong or verified_by_clip or is_coco or label in prev_labels:
                confirmed.append(det)

        # Sort so personal/high-reliability or higher-confidence detections win deduplication cleanly
        confirmed.sort(
            key=lambda d: (1 if d.get("is_personal") and "custom" in d.get("source", "") else 0, d["confidence"]),
            reverse=True,
        )
        deduped: list[dict[str, Any]] = []
        for det in confirmed:
            duplicate = False
            for kept in deduped:
                iou = compute_iou(det["normalized_bbox"], kept["normalized_bbox"])
                contain = self._containment_ratio(det["normalized_bbox"], kept["normalized_bbox"])
                same_or_eq = self._are_equivalent_labels(det["label"], kept["label"])
                suppressed_by_custom = (
                    "custom" in kept.get("source", "")
                    and kept.get("confidence", 0.0) >= 0.55
                    and det["label"] in CUSTOM_SUPPRESS_OVERLAP_MAP.get(kept["label"], set())
                    and (iou >= 0.25 or contain >= 0.55)
                )
                if (
                    iou >= 0.58
                    or (same_or_eq and (iou >= 0.35 or contain >= 0.65))
                    or suppressed_by_custom
                ):
                    duplicate = True
                    break
            if not duplicate:
                deduped.append(det)

        for det in deduped:
            det["color"] = extract_dominant_color(frame, det["bbox"])

        self._assign_track_ids(deduped, prev_confirmed)
        self._annotate_spatial_relations(deduped)
        for det in deduped:
            dist, is_obs = self._estimate_distance_and_obstacle(det)
            det["distance_hint"] = dist
            det["is_obstacle"] = is_obs

        unknown_center = self._has_unknown_center_object(
            frame=frame,
            confirmed_detections=deduped,
            low_conf_proposals=low_conf_proposals,
        )

        return {
            "detections": deduped,
            "unknown_center_object": unknown_center,
            "environment_hint": self.infer_environment_hint(deduped),
            "raw_labels": raw_labels_this_frame,
        }
