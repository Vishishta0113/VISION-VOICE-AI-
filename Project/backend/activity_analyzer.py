"""
Human posture, orientation, phone/study/daily activity, object interaction,
and multi-frame movement analyzer using YOLOv8s-pose keypoints + OpenCV.
"""

from __future__ import annotations

import math
import os
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

os.environ.setdefault(
    "YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".ultralytics")
)

from ultralytics import YOLO

from object_detector import HANDHELD_LABELS, compute_iou


KP_NOSE = 0
KP_L_EYE = 1
KP_R_EYE = 2
KP_L_EAR = 3
KP_R_EAR = 4
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12
KP_L_KNEE = 13
KP_R_KNEE = 14
KP_L_ANKLE = 15
KP_R_ANKLE = 16


class ActivityAnalyzer:
    """
    Recognizes human postures, phone/study/daily activities, and person-object
    interactions using pose landmarks, hand-object proximity, and frame history.
    """

    def __init__(self, pose_model_name: str | None = None, har_model_name: str | None = None):
        base_dir = Path(__file__).resolve().parent
        configured = pose_model_name or "yolov8s-pose.pt"
        local_weights = base_dir / configured
        self.model_name = str(local_weights) if local_weights.exists() else configured
        self.pose_model = YOLO(self.model_name)
        self.prev_mouth_rois: dict[int, np.ndarray] = {}

        if har_model_name:
            har_path = Path(har_model_name)
        elif (base_dir / "weights" / "riya_har_15_cls.pt").exists():
            har_path = base_dir / "weights" / "riya_har_15_cls.pt"
        else:
            har_path = base_dir / "weights" / "riya_har_cls.pt"
        self.har_model_name = str(har_path) if har_path.exists() else None
        self.har_model = YOLO(self.har_model_name) if self.har_model_name else None

    def _predict_har_activity(
        self, frame: np.ndarray, person_det: dict[str, Any]
    ) -> tuple[str | None, float]:
        if self.har_model is None:
            return None, 0.0
        h, w = frame.shape[:2]
        nx1, ny1, nx2, ny2 = person_det["normalized_bbox"]
        pad_x = (nx2 - nx1) * 0.08
        pad_y = (ny2 - ny1) * 0.08
        x1 = max(0, int((nx1 - pad_x) * w))
        y1 = max(0, int((ny1 - pad_y) * h))
        x2 = min(w, int((nx2 + pad_x) * w))
        y2 = min(h, int((ny2 + pad_y) * h))
        if (x2 - x1) < 32 or (y2 - y1) < 32:
            return None, 0.0
        crop = frame[y1:y2, x1:x2]
        try:
            results = self.har_model.predict(source=crop, imgsz=224, verbose=False)
        except Exception:
            return None, 0.0
        if not results or results[0].probs is None:
            return None, 0.0
        probs = results[0].probs
        top_idx = int(probs.top1)
        top_conf = float(probs.top1conf)
        label = str(self.har_model.names.get(top_idx, ""))
        return (label or None), top_conf

    def _extract_poses(
        self, frame: np.ndarray, width: int, height: int
    ) -> list[dict[str, Any]]:
        results = self.pose_model.predict(
            source=frame,
            conf=0.45,
            iou=0.45,
            verbose=False,
        )
        entries: list[dict[str, Any]] = []
        if not results:
            return entries

        res = results[0]
        if res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            return entries

        boxes_xyxy = res.boxes.xyxy.cpu().tolist()
        kpts_data = res.keypoints.data.cpu().tolist()

        for box, kpts in zip(boxes_xyxy, kpts_data):
            nx1 = max(0.0, min(1.0, float(box[0]) / width))
            ny1 = max(0.0, min(1.0, float(box[1]) / height))
            nx2 = max(0.0, min(1.0, float(box[2]) / width))
            ny2 = max(0.0, min(1.0, float(box[3]) / height))

            kpts_norm = [
                [
                    round(max(0.0, min(1.0, float(kx) / width)), 4),
                    round(max(0.0, min(1.0, float(ky) / height)), 4),
                    round(float(kc), 3),
                ]
                for kx, ky, kc in kpts
            ]
            entries.append({"normalized_bbox": [nx1, ny1, nx2, ny2], "keypoints": kpts_norm})

        return entries

    @staticmethod
    def _analyze_keypoints(
        kpts: list[list[float]], bbox_norm: list[float]
    ) -> dict[str, Any]:
        if len(kpts) < 17:
            return {
                "posture": None,
                "facing": None,
                "gesture": None,
                "shoulder_width": None,
                "torso_h": 0.25,
                "wrists": [],
                "nose": None,
                "ears": [],
                "head_looking_down": False,
            }

        def valid(idx: int, min_conf: float = 0.40) -> bool:
            return kpts[idx][2] >= min_conf

        bbox_h = max(0.05, bbox_norm[3] - bbox_norm[1])

        shoulder_width = None
        if valid(KP_L_SHOULDER) and valid(KP_R_SHOULDER):
            shoulder_width = math.hypot(
                kpts[KP_L_SHOULDER][0] - kpts[KP_R_SHOULDER][0],
                kpts[KP_L_SHOULDER][1] - kpts[KP_R_SHOULDER][1],
            )

        hip_ys = [kpts[i][1] for i in (KP_L_HIP, KP_R_HIP) if valid(i, 0.35)]
        sh_ys = [kpts[i][1] for i in (KP_L_SHOULDER, KP_R_SHOULDER) if valid(i, 0.35)]
        if hip_ys and sh_ys:
            torso_h = max(0.08, (sum(hip_ys) / len(hip_ys)) - (sum(sh_ys) / len(sh_ys)))
        elif shoulder_width is not None:
            torso_h = max(0.08, shoulder_width * 1.35)
        else:
            torso_h = max(0.08, bbox_h * 0.32)

        left_raised = False
        if valid(KP_L_WRIST) and valid(KP_L_SHOULDER):
            left_raised = kpts[KP_L_WRIST][1] < (kpts[KP_L_SHOULDER][1] - 0.12 * torso_h)
        elif valid(KP_L_WRIST) and valid(KP_NOSE):
            left_raised = kpts[KP_L_WRIST][1] < (kpts[KP_NOSE][1] + 0.03)

        right_raised = False
        if valid(KP_R_WRIST) and valid(KP_R_SHOULDER):
            right_raised = kpts[KP_R_WRIST][1] < (kpts[KP_R_SHOULDER][1] - 0.12 * torso_h)
        elif valid(KP_R_WRIST) and valid(KP_NOSE):
            right_raised = kpts[KP_R_WRIST][1] < (kpts[KP_NOSE][1] + 0.03)

        gesture = None
        if left_raised and right_raised:
            gesture = "raising both hands"
        elif left_raised or right_raised:
            gesture = "raising a hand"

        posture = None
        knee_ys = [kpts[i][1] for i in (KP_L_KNEE, KP_R_KNEE) if valid(i, 0.42)]
        ankle_ys = [kpts[i][1] for i in (KP_L_ANKLE, KP_R_ANKLE) if valid(i, 0.35)]
        if hip_ys and knee_ys:
            hip_y = sum(hip_ys) / len(hip_ys)
            knee_y = sum(knee_ys) / len(knee_ys)
            thigh_dy = knee_y - hip_y

            if ankle_ys:
                ankle_y = sum(ankle_ys) / len(ankle_ys)
                shin_dy = max(0.0, ankle_y - knee_y)
                if thigh_dy < 0.45 * max(shin_dy, torso_h * 0.65):
                    posture = "sitting"
                elif thigh_dy >= 0.55 * torso_h and shin_dy >= 0.45 * torso_h:
                    posture = "standing"
            else:
                if thigh_dy < 0.42 * torso_h:
                    posture = "sitting"
                elif thigh_dy >= 0.58 * torso_h:
                    posture = "standing"

        facing = None
        if (
            valid(KP_NOSE, 0.50)
            and valid(KP_L_EYE, 0.45)
            and valid(KP_R_EYE, 0.45)
            and valid(KP_L_SHOULDER, 0.45)
            and valid(KP_R_SHOULDER, 0.45)
        ):
            nose_x = kpts[KP_NOSE][0]
            l_sh_x = kpts[KP_L_SHOULDER][0]
            r_sh_x = kpts[KP_R_SHOULDER][0]
            min_sx, max_sx = min(l_sh_x, r_sh_x), max(l_sh_x, r_sh_x)
            if min_sx <= nose_x <= max_sx and (max_sx - min_sx) >= 0.05:
                facing = "towards you"

        head_looking_down = False
        if valid(KP_NOSE, 0.45) and sh_ys:
            avg_sh_y = sum(sh_ys) / len(sh_ys)
            eye_ys = [kpts[i][1] for i in (KP_L_EYE, KP_R_EYE) if valid(i, 0.40)]
            if eye_ys:
                avg_eye_y = sum(eye_ys) / len(eye_ys)
                if (avg_sh_y - kpts[KP_NOSE][1]) < (kpts[KP_NOSE][1] - avg_eye_y) * 2.2:
                    head_looking_down = True

        wrists = [kpts[i][:2] for i in (KP_L_WRIST, KP_R_WRIST) if valid(i, 0.36)]
        nose = kpts[KP_NOSE][:2] if valid(KP_NOSE, 0.36) else None
        ears = [kpts[i][:2] for i in (KP_L_EAR, KP_R_EAR) if valid(i, 0.32)]

        return {
            "posture": posture,
            "facing": facing,
            "gesture": gesture,
            "shoulder_width": round(shoulder_width, 4) if shoulder_width is not None else None,
            "torso_h": torso_h,
            "wrists": wrists,
            "nose": nose,
            "ears": ears,
            "head_looking_down": head_looking_down,
        }

    def _detect_mouth_talking(
        self, frame: np.ndarray, person_det: dict[str, Any], pose_meta: dict[str, Any]
    ) -> bool:
        track_id = person_det.get("track_id")
        nose = pose_meta.get("nose")
        if track_id is None or not nose or pose_meta.get("facing") != "towards you":
            return False

        for wx, wy in pose_meta.get("wrists", []):
            if math.hypot(wx - nose[0], wy - nose[1]) < 0.11:
                return False

        h, w = frame.shape[:2]
        torso_h = pose_meta.get("torso_h", 0.25)
        mx1 = max(0, int((nose[0] - 0.03) * w))
        mx2 = min(w, int((nose[0] + 0.03) * w))
        my1 = max(0, int((nose[1] + 0.01) * h))
        my2 = min(h, int((nose[1] + min(0.06, torso_h * 0.22)) * h))
        if mx2 - mx1 < 8 or my2 - my1 < 6:
            return False

        roi = cv2.resize(cv2.cvtColor(frame[my1:my2, mx1:mx2], cv2.COLOR_BGR2GRAY), (24, 16))
        prev_roi = self.prev_mouth_rois.get(track_id)
        self.prev_mouth_rois[track_id] = roi
        if prev_roi is None:
            return False

        diff = float(np.mean(np.abs(roi.astype(np.float32) - prev_roi.astype(np.float32))))
        return 7.5 <= diff <= 28.0

    @staticmethod
    def _detect_person_object_interaction(
        person_det: dict[str, Any],
        pose_meta: dict[str, Any],
        all_detections: list[dict[str, Any]],
        history: deque[list[dict[str, Any]]],
        mouth_moving: bool = False,
    ) -> dict[str, Any]:
        """
        Infer specific phone, study, and daily activities ONLY with pose/hand/location evidence.
        Returns structured interaction metadata: activity, interacting_objects, evidence, seat_label.
        """
        p_box = person_det["normalized_bbox"]
        wrists = pose_meta.get("wrists", [])
        nose = pose_meta.get("nose")
        ears = pose_meta.get("ears", [])
        torso_h = pose_meta.get("torso_h", 0.25)
        looking_down = pose_meta.get("head_looking_down", False)

        def near_wrist(obj_box: list[float], max_dist: float = 0.16) -> bool:
            ocx = (obj_box[0] + obj_box[2]) / 2.0
            ocy = (obj_box[1] + obj_box[3]) / 2.0
            for wx, wy in wrists:
                if math.hypot(wx - ocx, wy - ocy) <= max_dist:
                    return True
                if (
                    obj_box[0] - 0.05 <= wx <= obj_box[2] + 0.05
                    and obj_box[1] - 0.05 <= wy <= obj_box[3] + 0.05
                ):
                    return True
            return False

        def near_mouth(obj_box: list[float], max_dist: float = 0.14) -> bool:
            if not nose:
                return False
            ocx = (obj_box[0] + obj_box[2]) / 2.0
            ocy = (obj_box[1] + obj_box[3]) / 2.0
            return math.hypot(nose[0] - ocx, nose[1] - ocy) <= max_dist

        def near_ear_or_face(obj_box: list[float]) -> tuple[bool, bool]:
            ocx = (obj_box[0] + obj_box[2]) / 2.0
            ocy = (obj_box[1] + obj_box[3]) / 2.0
            is_near_ear = any(math.hypot(ex - ocx, ey - ocy) <= 0.13 for ex, ey in ears)
            if not is_near_ear and nose:
                # If ear occluded, side of head near nose at eye/ear height counts as near ear
                dx = abs(ocx - nose[0])
                dy = abs(ocy - nose[1])
                if 0.04 <= dx <= 0.14 and dy <= 0.09:
                    is_near_ear = True
            is_near_face = bool(nose and math.hypot(nose[0] - ocx, nose[1] - ocy) <= 0.22)
            return is_near_ear, is_near_face

        def inside_person_upper(obj_box: list[float]) -> bool:
            ocx = (obj_box[0] + obj_box[2]) / 2.0
            ocy = (obj_box[1] + obj_box[3]) / 2.0
            upper_y2 = p_box[1] + (p_box[3] - p_box[1]) * 0.78
            return (
                p_box[0] - 0.04 <= ocx <= p_box[2] + 0.04
                and p_box[1] <= ocy <= upper_y2
            )

        seat_label = None
        for obj in all_detections:
            if obj["label"] in {"chair", "bench", "sofa"}:
                if compute_iou(p_box, obj["normalized_bbox"]) >= 0.15:
                    seat_label = obj["label"]
                    break

        def res(
            activity: str | None,
            objs: list[str] | None = None,
            evidence: str | None = None,
        ) -> dict[str, Any]:
            return {
                "activity": activity,
                "interacting_objects": objs or [],
                "evidence": evidence,
                "seat_label": seat_label,
            }

        # 1. Drinking water from bottle / water glass / cup near mouth
        for obj in all_detections:
            if obj["label"] in {"bottle", "water_bottle", "water glass", "cup"}:
                if near_mouth(obj["normalized_bbox"], 0.14) and (
                    not wrists or near_wrist(obj["normalized_bbox"], 0.18)
                ):
                    act = (
                        "drinking water"
                        if obj["label"] in {"bottle", "water_bottle"}
                        else f"drinking from a {obj['display_name']}"
                    )
                    return res(
                        act,
                        [obj["label"]],
                        f"{obj['display_name']} raised near mouth",
                    )

        # 2. Eating food
        for obj in all_detections:
            if obj["label"] in {"food", "bowl", "apple", "banana", "orange"}:
                if near_mouth(obj["normalized_bbox"], 0.15) and (
                    not wrists or near_wrist(obj["normalized_bbox"], 0.18)
                ):
                    return res(
                        "eating food",
                        [obj["label"]],
                        f"{obj['display_name']} brought near mouth",
                    )

        # 3. Biting nails (wrist right at mouth with NO bottle/cup/food/phone near mouth)
        if nose and wrists:
            mouth_y = nose[1] + min(0.05, torso_h * 0.18)
            for wx, wy in wrists:
                if abs(wx - nose[0]) <= 0.065 and abs(wy - mouth_y) <= 0.065:
                    obj_near_mouth = any(
                        obj["label"] != "person" and near_mouth(obj["normalized_bbox"], 0.16)
                        for obj in all_detections
                    )
                    if not obj_near_mouth:
                        return res("biting their nails", [], "hand positioned at mouth")

        # 4. Phone-related activities (holding near ear / talking / texting / looking / holding)
        for obj in all_detections:
            if obj["label"] == "mobile phone":
                o_box = obj["normalized_bbox"]
                in_hand = near_wrist(o_box, 0.18) or (not wrists and inside_person_upper(o_box))
                if not in_hand and not inside_person_upper(o_box):
                    continue

                near_ear, near_face = near_ear_or_face(o_box)
                if near_ear:
                    if mouth_moving:
                        return res(
                            "talking on their phone",
                            ["mobile phone"],
                            "mobile phone held near ear while speaking",
                        )
                    return res(
                        "holding a mobile phone near their ear",
                        ["mobile phone"],
                        "mobile phone held near ear",
                    )

                # Typing / texting if both wrists are close to the phone
                two_hands_on_phone = (
                    len(wrists) >= 2
                    and all(
                        math.hypot(wx - (o_box[0] + o_box[2]) / 2.0, wy - (o_box[1] + o_box[3]) / 2.0) <= 0.16
                        for wx, wy in wrists
                    )
                )
                if two_hands_on_phone:
                    return res(
                        "typing on a mobile phone",
                        ["mobile phone"],
                        "both hands positioned on mobile phone",
                    )

                if looking_down or near_face or (nose and o_box[1] > nose[1]):
                    ev = (
                        "mobile phone held near face"
                        if near_face
                        else "mobile phone held in hand while looking at the screen"
                    )
                    return res("using a mobile phone", ["mobile phone"], ev)

                return res(
                    "holding a mobile phone",
                    ["mobile phone"],
                    "mobile phone held in hand",
                )

        # 5. Writing with a pen or pencil in a notebook / book
        writing_tool = next(
            (
                obj
                for obj in all_detections
                if obj["label"] in {"pen", "pencil"} and near_wrist(obj["normalized_bbox"], 0.16)
            ),
            None,
        )
        surface_book = next(
            (
                obj
                for obj in all_detections
                if obj["label"] in {"notebook", "book"}
                and (
                    near_wrist(obj["normalized_bbox"], 0.22)
                    or inside_person_upper(obj["normalized_bbox"])
                )
            ),
            None,
        )
        if writing_tool and surface_book:
            if surface_book["label"] == "notebook":
                return res(
                    f"writing in a notebook using a {writing_tool['label']}",
                    [writing_tool["label"], "notebook"],
                    f"{writing_tool['label']} held over notebook",
                )
            return res(
                f"writing with a {writing_tool['label']}",
                [writing_tool["label"], surface_book["label"]],
                f"{writing_tool['label']} held over book",
            )

        # 6. Reading / turning pages in a book or notebook
        if surface_book:
            o_box = surface_book["normalized_bbox"]
            if near_wrist(o_box, 0.20) or looking_down:
                # Check wrist horizontal sweep across book for "turning book pages"
                if len(history) >= 2 and wrists:
                    prev_p = next(
                        (p for p in history[-2] if p.get("track_id") == person_det.get("track_id")),
                        None,
                    )
                    if prev_p and prev_p.get("keypoints"):
                        prev_xs = [
                            prev_p["keypoints"][idx][0]
                            for idx in (KP_L_WRIST, KP_R_WRIST)
                            if prev_p["keypoints"][idx][2] >= 0.36
                        ]
                        if prev_xs and any(abs(wx - px) >= 0.08 for wx, _ in wrists for px in prev_xs):
                            return res(
                                "turning book pages",
                                [surface_book["label"]],
                                f"hand moving across {surface_book['label']}",
                            )

                if surface_book["label"] == "notebook":
                    return res(
                        "reading a notebook",
                        ["notebook"],
                        "looking at notebook",
                    )
                if near_wrist(o_box, 0.18) and not looking_down:
                    return res(
                        "holding a book",
                        ["book"],
                        "book held in hand",
                    )
                return res(
                    "reading a book",
                    ["book"],
                    "book held in front while looking at its pages",
                )

        # 7. Typing on a laptop / using a computer mouse
        for obj in all_detections:
            if obj["label"] == "laptop":
                o_box = obj["normalized_bbox"]
                if near_wrist(o_box, 0.22) or (len(wrists) >= 1 and compute_iou(p_box, o_box) >= 0.05):
                    return res(
                        "typing on a laptop",
                        ["laptop"],
                        "hands positioned over laptop keyboard",
                    )

        for obj in all_detections:
            if obj["label"] == "computer mouse" and near_wrist(obj["normalized_bbox"], 0.15):
                return res(
                    "using a computer mouse",
                    ["computer mouse"],
                    "hand resting on computer mouse",
                )

        # 8. Holding / picking up / putting down any handheld object
        for obj in all_detections:
            if obj["label"] in HANDHELD_LABELS and near_wrist(obj["normalized_bbox"], 0.16):
                if len(history) >= 2:
                    prev_objs = [
                        p
                        for p in history[-2]
                        if p.get("track_id") == obj.get("track_id") and obj.get("track_id") is not None
                    ]
                    if prev_objs:
                        prev_cy = (prev_objs[0]["normalized_bbox"][1] + prev_objs[0]["normalized_bbox"][3]) / 2.0
                        curr_cy = (obj["normalized_bbox"][1] + obj["normalized_bbox"][3]) / 2.0
                        dy = curr_cy - prev_cy
                        if dy <= -0.055:
                            return res(
                                f"picking up a {obj['display_name']}",
                                [obj["label"]],
                                f"hand lifting {obj['display_name']}",
                            )
                        if dy >= 0.055:
                            return res(
                                f"putting down a {obj['display_name']}",
                                [obj["label"]],
                                f"hand lowering {obj['display_name']}",
                            )

                return res(
                    f"holding a {obj['display_name']}",
                    [obj["label"]],
                    f"{obj['display_name']} held in hand",
                )

        return res(None)

    @staticmethod
    def _check_waving(
        person_det: dict[str, Any],
        history: deque[list[dict[str, Any]]],
    ) -> bool:
        if not person_det.get("gesture") or not person_det.get("keypoints") or len(history) < 2:
            return False

        track_id = person_det.get("track_id")
        xs: list[float] = []
        for frame_dets in list(history)[-3:]:
            match = next((d for d in frame_dets if d.get("track_id") == track_id), None)
            if not match or not match.get("keypoints"):
                continue
            kpts = match["keypoints"]
            for idx in (KP_L_WRIST, KP_R_WRIST):
                if kpts[idx][2] >= 0.40:
                    xs.append(kpts[idx][0])
                    break

        return len(xs) >= 2 and (max(xs) - min(xs)) >= 0.04

    @staticmethod
    def _estimate_movement(
        det: dict[str, Any],
        history: deque[list[dict[str, Any]]],
    ) -> tuple[str, bool, bool]:
        if len(history) < 3:
            return "stationary", False, False

        reference_frame = history[0]
        track_id = det.get("track_id")
        best_match = next(
            (p for p in reference_frame if p.get("track_id") == track_id and track_id is not None),
            None,
        )

        if best_match is None:
            best_iou = 0.20
            for prev in reference_frame:
                if prev["label"] != det["label"]:
                    continue
                iou = compute_iou(det["normalized_bbox"], prev["normalized_bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_match = prev

        if best_match is None:
            return "stationary", False, False

        prev_box = best_match["normalized_bbox"]
        curr_box = det["normalized_bbox"]
        prev_cx = (prev_box[0] + prev_box[2]) / 2.0
        curr_cx = (curr_box[0] + curr_box[2]) / 2.0
        dx = abs(curr_cx - prev_cx)

        prev_h = max(0.01, prev_box[3] - prev_box[1])
        curr_h = max(0.01, curr_box[3] - curr_box[1])
        height_change = (curr_h - prev_h) / prev_h

        prev_area = max(0.001, best_match["area_ratio"])
        curr_area = det["area_ratio"]
        area_change = (curr_area - prev_area) / prev_area

        movement = "stationary"
        if area_change >= 0.25 and height_change >= 0.12:
            movement = "approaching"
        elif area_change <= -0.22 and height_change <= -0.10:
            movement = "moving_away"

        is_sitting = det.get("posture") == "sitting"
        is_standing = det.get("posture") == "standing"

        running = dx >= 0.28 and not is_sitting
        walking = running or (
            not is_sitting and (dx >= 0.16 or (is_standing and movement != "stationary"))
        )

        return movement, walking, running

    @staticmethod
    def _assess_threat(
        person_det: dict[str, Any],
        pose_meta: dict[str, Any],
        history: deque[list[dict[str, Any]]],
        movement: str,
        running: bool,
    ) -> tuple[str, str | None]:
        """
        Detect visible signs of aggressive approach or hitting/attacking movements
        using multi-frame approach velocity, raised striking arm / fists, and sudden
        wrist velocity — without falsely flagging normal walking or handheld objects.
        """
        if not history or person_det.get("posture") == "sitting":
            return "none", None

        # Never flag holding benign objects (phone, bottle, book, pen, etc.) as an attack
        if person_det.get("interacting_objects"):
            return "none", None

        kpts = person_det.get("keypoints")
        if not kpts or len(kpts) < 17:
            return "none", None

        torso_h = float(pose_meta.get("torso_h", 0.25))
        sh_ys = [kpts[i][1] for i in (KP_L_SHOULDER, KP_R_SHOULDER) if kpts[i][2] >= 0.35]
        sh_y = sum(sh_ys) / len(sh_ys) if sh_ys else (person_det["normalized_bbox"][1] + 0.22)

        # Raised striking arm / fist posture (wrist in shoulder-to-head strike zone)
        raised_strike_arm = False
        for w_idx, e_idx in ((KP_L_WRIST, KP_L_ELBOW), (KP_R_WRIST, KP_R_ELBOW)):
            if kpts[w_idx][2] >= 0.36:
                wy = kpts[w_idx][1]
                in_strike_zone = (sh_y - 0.32 * torso_h) <= wy <= (sh_y + 0.30 * torso_h)
                elbow_bent_or_up = (
                    kpts[e_idx][2] < 0.35 or wy <= kpts[e_idx][1] + 0.08
                )
                if in_strike_zone and elbow_bent_or_up:
                    raised_strike_arm = True
                    break

        track_id = person_det.get("track_id")

        def find_match(frame_dets: list[dict[str, Any]]) -> dict[str, Any] | None:
            m = next(
                (p for p in frame_dets if p.get("track_id") == track_id and track_id is not None),
                None,
            )
            if m is not None:
                return m
            best_m = None
            best_iou = 0.20
            for p in frame_dets:
                if p.get("label") != "person":
                    continue
                iou = compute_iou(person_det["normalized_bbox"], p["normalized_bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_m = p
            return best_m

        # Measure wrist velocity between previous frame and current frame
        wrist_speed = 0.0
        prev_recent = find_match(history[-1])
        if prev_recent and prev_recent.get("keypoints"):
            pkpts = prev_recent["keypoints"]
            for idx in (KP_L_WRIST, KP_R_WRIST):
                if kpts[idx][2] >= 0.36 and pkpts[idx][2] >= 0.36:
                    spd = math.hypot(kpts[idx][0] - pkpts[idx][0], kpts[idx][1] - pkpts[idx][1])
                    wrist_speed = max(wrist_speed, spd)

        # Measure approach speed across oldest & previous frame
        step_area_change = 0.0
        if prev_recent and prev_recent.get("area_ratio", 0.0) > 0.001:
            step_area_change = (
                person_det["area_ratio"] - prev_recent["area_ratio"]
            ) / prev_recent["area_ratio"]

        oldest_match = find_match(history[0])
        total_area_change = 0.0
        if oldest_match and oldest_match.get("area_ratio", 0.0) > 0.001:
            total_area_change = (
                person_det["area_ratio"] - oldest_match["area_ratio"]
            ) / oldest_match["area_ratio"]

        rapid_approach = (
            movement == "approaching"
            and (total_area_change >= 0.36 or step_area_change >= 0.20 or running)
        )
        facing_you = pose_meta.get("facing") == "towards you"
        close_or_approaching = (
            movement == "approaching"
            or person_det["area_ratio"] >= 0.14
            or facing_you
        )

        # Sudden hitting / striking movement
        if wrist_speed >= 0.13 and raised_strike_arm and close_or_approaching:
            return "attack", "rapid arm strike movement towards you"

        # HAR visual fighting corroboration across consecutive frames + physical approach/arm motion
        har_fighting = (
            person_det.get("har_activity") == "fighting"
            and float(person_det.get("har_confidence", 0.0)) >= 0.76
        )
        prev_fighting = bool(
            prev_recent
            and prev_recent.get("har_activity") == "fighting"
            and float(prev_recent.get("har_confidence", 0.0)) >= 0.70
        )
        if (
            har_fighting
            and prev_fighting
            and close_or_approaching
            and (raised_strike_arm or wrist_speed >= 0.08 or movement == "approaching")
        ):
            return "aggressive_approach", "sustained fighting posture while approaching"

        # Aggressive approach with raised fist/arm or rapid charging
        if (
            (rapid_approach and (raised_strike_arm or wrist_speed >= 0.10 or running))
            or (
                movement == "approaching"
                and raised_strike_arm
                and facing_you
                and person_det["area_ratio"] >= 0.12
            )
        ):
            return "aggressive_approach", "rapid approach with raised or swinging arm"

        return "none", None

    @staticmethod
    def _confirm_multiframe_activity(
        person_det: dict[str, Any],
        raw_activity: str | None,
        history: deque[list[dict[str, Any]]],
    ) -> str | None:
        if raw_activity is None:
            return None

        requires_confirm = {
            "biting their nails",
            "talking",
            "talking to another person",
            "talking on their phone",
            "holding a mobile phone near their ear",
            "typing on a mobile phone",
            "typing on a laptop",
            "drinking water",
            "eating food",
            "reading a book",
            "reading a notebook",
            "sleeping",
            "clapping",
            "laughing",
            "dancing",
            "cycling",
            "hugging someone",
            "listening to music",
        }
        if raw_activity not in requires_confirm and not raw_activity.startswith("writing"):
            return raw_activity

        if not history:
            return None

        track_id = person_det.get("track_id")
        prev_match = next(
            (p for p in history[-1] if p.get("track_id") == track_id and track_id is not None),
            None,
        )
        if prev_match and prev_match.get("raw_activity") == raw_activity:
            return raw_activity
        return None

    def analyze(
        self,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
        history: deque[list[dict[str, Any]]],
    ) -> None:
        persons = [d for d in detections if d["label"] == "person"]
        if not persons:
            return

        height, width = frame.shape[:2]
        pose_entries = self._extract_poses(frame, width, height)

        for p in persons:
            best_pose = None
            best_iou = 0.25
            for pe in pose_entries:
                iou = compute_iou(p["normalized_bbox"], pe["normalized_bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_pose = pe

            pose_meta: dict[str, Any] = {
                "posture": None,
                "facing": None,
                "gesture": None,
                "shoulder_width": None,
                "torso_h": 0.25,
                "wrists": [],
                "nose": None,
                "ears": [],
                "head_looking_down": False,
            }
            if best_pose:
                p["keypoints"] = best_pose["keypoints"]
                pose_meta = self._analyze_keypoints(best_pose["keypoints"], p["normalized_bbox"])
                p["posture"] = pose_meta["posture"]
                p["facing"] = pose_meta["facing"]
                p["gesture"] = pose_meta["gesture"]
                p["shoulder_width"] = pose_meta["shoulder_width"]

            mouth_moving = self._detect_mouth_talking(frame, p, pose_meta)

            interaction = self._detect_person_object_interaction(
                person_det=p,
                pose_meta=pose_meta,
                all_detections=detections,
                history=history,
                mouth_moving=mouth_moving,
            )

            raw_activity = interaction["activity"]
            seat_label = interaction["seat_label"]

            har_label, har_conf = self._predict_har_activity(frame, p)
            if har_label and har_conf >= 0.45:
                p["har_activity"] = har_label
                p["har_confidence"] = round(har_conf, 3)
            else:
                p["har_activity"] = None
                p["har_confidence"] = 0.0

            if p["posture"] is None and har_label == "sitting" and har_conf >= 0.65:
                p["posture"] = "sitting"

            if raw_activity is None and har_label:
                if har_label == "using_laptop" and har_conf >= 0.64:
                    raw_activity = "typing on a laptop"
                    if p["posture"] is None and seat_label:
                        p["posture"] = "sitting"
                elif har_label == "calling" and har_conf >= 0.66:
                    raw_activity = (
                        "talking on their phone"
                        if mouth_moving
                        else "holding a mobile phone near their ear"
                    )
                elif har_label == "texting" and har_conf >= 0.66:
                    raw_activity = "typing on a mobile phone"
                elif har_label == "drinking" and har_conf >= 0.70:
                    raw_activity = "drinking water"
                elif har_label == "eating" and har_conf >= 0.70:
                    raw_activity = "eating food"
                elif har_label == "sleeping" and har_conf >= 0.72:
                    raw_activity = "sleeping"
                elif har_label == "clapping" and har_conf >= 0.74:
                    raw_activity = "clapping"
                elif har_label == "laughing" and har_conf >= 0.76:
                    raw_activity = "laughing"
                elif har_label == "dancing" and har_conf >= 0.76:
                    raw_activity = "dancing"
                elif har_label == "cycling" and har_conf >= 0.76:
                    raw_activity = "cycling"
                elif har_label == "hugging" and har_conf >= 0.76:
                    raw_activity = "hugging someone"
                elif har_label == "listening_to_music" and har_conf >= 0.76:
                    raw_activity = "listening to music"

            if raw_activity is None and mouth_moving:
                raw_activity = "talking to another person" if len(persons) >= 2 else "talking"

            if p["posture"] is None and seat_label and not raw_activity:
                p["posture"] = "sitting"

            if p["gesture"] and self._check_waving(p, history):
                p["gesture"] = "waving a hand"

            p["seat_label"] = seat_label
            p["interacting_objects"] = interaction["interacting_objects"]
            p["interaction_evidence"] = interaction["evidence"]
            p["raw_activity"] = raw_activity
            p["activity"] = self._confirm_multiframe_activity(p, raw_activity, history)

            movement, walking, running = self._estimate_movement(p, history)
            if not running and har_label == "running" and har_conf >= 0.75 and p.get("posture") != "sitting" and movement != "stationary":
                running = True
                walking = True
            p["movement"] = movement
            p["walking"] = walking
            p["running"] = running

            threat_level, threat_evidence = self._assess_threat(
                person_det=p,
                pose_meta=pose_meta,
                history=history,
                movement=movement,
                running=running,
            )
            p["threat_level"] = threat_level
            p["threat_evidence"] = threat_evidence
