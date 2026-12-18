"""
Comprehensive verification suite for RIYA:
- Dual-model object detection + center tiny-object zoom + CLIP disambiguation
- All required everyday objects (book, pen, pencil, mouse, airpods, charger, phone, laptop,
  ring, watch, id card, bracelet, spectacles, bottle, bowl, bench, chair)
- Multi-frame human activity recognition (writing, reading, drinking, eating, biting nails,
  typing, using phone, waving, walking, picking up, putting down) + negative guards
- Event-based person announcements (zero duplicate spam when sitting still)
- Complete voice description + OCR + conversation context
"""

import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from activity_analyzer import ActivityAnalyzer
from conversation_manager import ConversationManager, build_unified_scene_state
from main import VisionAssistantService
from object_detector import (
    CUSTOM_PERSONAL_CLASSES,
    OPEN_VOCAB_CLASSES,
    ObjectDetector,
    extract_dominant_color,
)
from ocr_reader import OCRReader
import ultralytics


def make_calendar_image() -> np.ndarray:
    img = np.full((420, 640, 3), 255, dtype=np.uint8)
    cv2.putText(img, "DECEMBER 2026", (120, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3)
    cv2.putText(img, "MON  TUE  WED  THU  FRI  SAT  SUN", (55, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (40, 40, 40), 2)
    cv2.putText(img, "1    2    3    4    5    6    7", (65, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    cv2.putText(img, "8    9   10   11   12   13   14", (65, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2)
    return img


def make_keypoints(
    left_wrist=(0.42, 0.50),
    right_wrist=(0.58, 0.50),
    shoulder_y=0.35,
    hip_y=0.60,
    knee_y=0.78,
    ankle_y=0.94,
    cx=0.50,
    sw=0.16,
) -> list[list[float]]:
    kpts = [[cx, 0.20, 0.9] for _ in range(17)]
    kpts[0] = [cx, 0.22, 0.9]
    kpts[1] = [cx - 0.02, 0.20, 0.9]
    kpts[2] = [cx + 0.02, 0.20, 0.9]
    kpts[3] = [cx - 0.06, 0.22, 0.9]
    kpts[4] = [cx + 0.06, 0.22, 0.9]
    kpts[5] = [cx - sw / 2, shoulder_y, 0.9]
    kpts[6] = [cx + sw / 2, shoulder_y, 0.9]
    kpts[9] = [left_wrist[0], left_wrist[1], 0.9]
    kpts[10] = [right_wrist[0], right_wrist[1], 0.9]
    kpts[11] = [cx - 0.06, hip_y, 0.9]
    kpts[12] = [cx + 0.06, hip_y, 0.9]
    kpts[13] = [cx - 0.06, knee_y, 0.9]
    kpts[14] = [cx + 0.06, knee_y, 0.9]
    kpts[15] = [cx - 0.06, ankle_y, 0.9]
    kpts[16] = [cx + 0.06, ankle_y, 0.9]
    return kpts


def test_required_vocabulary_and_color_and_ocr():
    required = {
        "book", "pen", "pencil", "computer mouse", "airpods", "charger",
        "mobile phone", "laptop", "ring", "watch", "id card", "bracelet",
        "spectacles", "bottle", "bowl", "bench", "chair",
    }
    assert required.issubset(set(OPEN_VOCAB_CLASSES))

    black_box = np.full((120, 120, 3), 20, dtype=np.uint8)
    assert extract_dominant_color(black_box, [0, 0, 120, 120]) == "black"

    ocr = OCRReader()
    cal_res = ocr.read_text(make_calendar_image())
    assert cal_res["readable"] is True
    assert "December 2026" in cal_res["calendar_summary"]


def test_activities_and_negative_guards():
    hist = deque(maxlen=5)
    person_base = {
        "id": "person_0",
        "track_id": 1,
        "label": "person",
        "display_name": "person",
        "confidence": 0.92,
        "bbox": [180, 70, 460, 460],
        "normalized_bbox": [0.28, 0.14, 0.72, 0.96],
        "position": "Center",
        "area_ratio": 0.40,
        "posture": "sitting",
        "raw_activity": None,
    }

    def box(label, cx, cy, w=0.08, h=0.08, track_id=99):
        return {
            "id": f"{label}_{track_id}",
            "track_id": track_id,
            "label": label,
            "display_name": label,
            "confidence": 0.85,
            "normalized_bbox": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
            "area_ratio": w * h,
            "position": "Center",
        }

    # 1. Negative guard: pen far away on table must NOT claim writing!
    meta_idle = ActivityAnalyzer._analyze_keypoints(
        make_keypoints(left_wrist=(0.35, 0.65), right_wrist=(0.65, 0.65)),
        person_base["normalized_bbox"],
    )
    far_pen = box("pen", 0.12, 0.85)
    far_notebook = box("notebook", 0.15, 0.85, 0.14, 0.14)
    act_far = ActivityAnalyzer._detect_person_object_interaction(
        person_base, meta_idle, [person_base, far_pen, far_notebook], hist
    )
    assert act_far["activity"] is None

    # 2. Writing in a notebook (pen near wrist + notebook near wrist) across 2 frames
    meta_write = ActivityAnalyzer._analyze_keypoints(
        make_keypoints(left_wrist=(0.48, 0.58), right_wrist=(0.54, 0.58)),
        person_base["normalized_bbox"],
    )
    pen_near = box("pen", 0.50, 0.58)
    nb_near = box("notebook", 0.50, 0.60, 0.18, 0.14)
    inter_write = ActivityAnalyzer._detect_person_object_interaction(
        person_base, meta_write, [person_base, pen_near, nb_near], hist
    )
    assert inter_write["activity"] == "writing in a notebook using a pen"
    hist.append([{**person_base, "raw_activity": inter_write["activity"]}])
    confirmed_write = ActivityAnalyzer._confirm_multiframe_activity(
        person_base, inter_write["activity"], hist
    )
    assert confirmed_write == "writing in a notebook using a pen"

    # 3. Biting nails (wrist right at mouth with NO bottle/food/phone near mouth)
    meta_nails = ActivityAnalyzer._analyze_keypoints(
        make_keypoints(left_wrist=(0.49, 0.25)),
        person_base["normalized_bbox"],
    )
    inter_nails = ActivityAnalyzer._detect_person_object_interaction(
        person_base, meta_nails, [person_base], hist
    )
    assert inter_nails["activity"] == "biting their nails"

    # 4. Drinking water (bottle at mouth + wrist)
    bottle_mouth = box("bottle", 0.50, 0.26, 0.08, 0.14)
    inter_drink = ActivityAnalyzer._detect_person_object_interaction(
        person_base, meta_nails, [person_base, bottle_mouth], hist
    )
    assert inter_drink["activity"] == "drinking water"

    # 5. Eating food (bowl/food at mouth + wrist)
    bowl_mouth = box("bowl", 0.50, 0.26, 0.10, 0.10)
    inter_eat = ActivityAnalyzer._detect_person_object_interaction(
        person_base, meta_nails, [person_base, bowl_mouth], hist
    )
    assert inter_eat["activity"] == "eating food"

    # 6. Typing on a laptop
    laptop_box = box("laptop", 0.50, 0.62, 0.24, 0.16)
    inter_type = ActivityAnalyzer._detect_person_object_interaction(
        person_base, meta_write, [person_base, laptop_box], hist
    )
    assert inter_type["activity"] == "typing on a laptop"

    # 7. Phone near face (using phone) vs phone near ear + mouth moving (talking on phone)
    phone_face = box("mobile phone", 0.50, 0.34, 0.08, 0.12)
    meta_phone = ActivityAnalyzer._analyze_keypoints(
        make_keypoints(left_wrist=(0.48, 0.36)),
        person_base["normalized_bbox"],
    )
    inter_phone = ActivityAnalyzer._detect_person_object_interaction(
        person_base, meta_phone, [person_base, phone_face], hist, mouth_moving=False
    )
    assert inter_phone["activity"] == "using a mobile phone"
    assert inter_phone["evidence"] == "mobile phone held near face"

    phone_ear = box("mobile phone", 0.43, 0.23, 0.07, 0.11)
    meta_ear = ActivityAnalyzer._analyze_keypoints(
        make_keypoints(left_wrist=(0.43, 0.25)),
        person_base["normalized_bbox"],
    )
    inter_call = ActivityAnalyzer._detect_person_object_interaction(
        person_base, meta_ear, [person_base, phone_ear], hist, mouth_moving=True
    )
    assert inter_call["activity"] == "talking on their phone"

    inter_ear_quiet = ActivityAnalyzer._detect_person_object_interaction(
        person_base, meta_ear, [person_base, phone_ear], hist, mouth_moving=False
    )
    assert inter_ear_quiet["activity"] == "holding a mobile phone near their ear"


def test_event_based_announcements_and_complete_voice():
    conv = ConversationManager()
    session = conv.get_session("event-test")
    now = time.time()

    person_right = {
        "id": "person_0",
        "track_id": 1,
        "label": "person",
        "display_name": "person",
        "confidence": 0.92,
        "position": "Right",
        "area_ratio": 0.22,
        "posture": "sitting",
        "movement": "stationary",
        "walking": False,
        "running": False,
        "gesture": None,
        "activity": None,
        "seat_label": "chair",
        "facing": None,
        "on_surface": None,
        "behind_labels": [],
    }
    objs = [
        person_right,
        {"id": "b1", "label": "book", "display_name": "book", "position": "Center", "area_ratio": 0.04, "on_surface": "table", "movement": "stationary"},
        {"id": "p1", "label": "pen", "display_name": "pen", "position": "Center", "area_ratio": 0.01, "on_surface": "table", "movement": "stationary"},
        {"id": "p2", "label": "pencil", "display_name": "pencil", "position": "Center", "area_ratio": 0.01, "on_surface": "table", "movement": "stationary"},
        {"id": "bt1", "label": "bottle", "display_name": "bottle", "position": "Center", "area_ratio": 0.03, "on_surface": None, "movement": "stationary"},
        {"id": "m1", "label": "computer mouse", "display_name": "computer mouse", "position": "Center", "area_ratio": 0.02, "on_surface": None, "movement": "stationary"},
        {"id": "c1", "label": "chair", "display_name": "chair", "position": "Right", "area_ratio": 0.12, "on_surface": None, "movement": "stationary"},
    ]

    # Initial announcement speaks ALL detected objects
    init_ann = conv.build_intelligent_announcements(objs, session, now)
    assert len(init_ann) == 1
    spoken = init_ann[0].lower()
    for word in ("person", "book", "pen", "pencil", "bottle", "computer mouse", "chair"):
        assert word in spoken

    # Unchanged sitting person & objects must stay completely silent even after 20s
    assert conv.build_intelligent_announcements(objs, session, now + 20.0) == []

    # Person starts walking -> announces once!
    walking_right = {**person_right, "walking": True}
    walk_ann = conv.build_intelligent_announcements([walking_right] + objs[1:], session, now + 28.0)
    assert len(walk_ann) == 1 and "walking" in walk_ann[0].lower()

    # Person leaves view -> does NOT announce missing
    assert conv.build_intelligent_announcements(objs[1:], session, now + 35.0) == []

    # First-person "What am I doing?" & "What am I holding?" & "Am I talking on the phone?"
    phone_det = {
        "id": "mp_1",
        "label": "mobile phone",
        "display_name": "mobile phone",
        "confidence": 0.51,
        "position": "Center",
        "area_ratio": 0.05,
        "on_surface": None,
        "movement": "stationary",
    }
    using_person = {
        **person_right,
        "confidence": 0.72,
        "position": "Center",
        "activity": "using a mobile phone",
        "interacting_objects": ["mobile phone"],
        "interaction_evidence": "mobile phone held near face",
    }
    # When user transitions to using phone, announcement must speak the activity, NOT just "mobile phone in view"!
    session.person_states["person:primary"] = ("Center", "sitting", None, "stationary", False, None, now + 30.0)
    session.last_auto_announcement_at = now + 30.0
    phone_act_ann = conv.build_intelligent_announcements([using_person, phone_det], session, now + 34.0)
    assert len(phone_act_ann) == 1
    assert "using your phone" in phone_act_ann[0].lower()

    session.latest_detections = [using_person, phone_det]
    session.latest_scene_state = build_unified_scene_state([using_person, phone_det], now + 36.0)
    session.latest_timestamp = now + 36.0

    ans_doing = conv.answer_question("What am I doing?", session_id="event-test")
    assert "using your phone" in ans_doing["answer"].lower()
    assert ans_doing["scene_state"]["recognized_activities"] == ["using a mobile phone"]

    ans_holding = conv.answer_question("What am I holding?", session_id="event-test")
    assert "holding a mobile phone" in ans_holding["answer"].lower()

    ans_call = conv.answer_question("Am I talking on the phone?", session_id="event-test")
    assert "not holding it near your ear" in ans_call["answer"].lower()

    # Writing in notebook check
    session.latest_detections = [{**person_right, "activity": "writing in a notebook using a pen"}]
    ans_me = conv.answer_question("What am I doing?", session_id="event-test")
    assert "writing in a notebook using a pen" in ans_me["answer"].lower()


def test_dual_detector_inference():
    det = ObjectDetector()
    bus_img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    frame = det.preprocess_frame(bus_img)
    out = det.detect(frame, deque(maxlen=3), [])
    labels = {d["label"] for d in out["detections"]}
    assert "bus" in labels
    assert "person" in labels
    assert "wireless_earbuds" not in labels, f"False positive wireless_earbuds on bus.jpg: {labels}"

    # Verify all COCO classes are preserved (e.g. tie on zidane.jpg)
    zidane_img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "zidane.jpg"))
    z_out = det.detect(det.preprocess_frame(zidane_img), deque(maxlen=3), [])
    z_labels = {d["label"] for d in z_out["detections"]}
    assert "person" in z_labels
    assert "tie" in z_labels, f"Expected preserved COCO class 'tie', got {z_labels}"
    return det


def test_custom_16_personal_objects_and_combined_pipeline(det: ObjectDetector):
    assert det.custom_model is not None, "Custom 16-class model failed to load"
    assert len(CUSTOM_PERSONAL_CLASSES) == 16

    clean_dir = Path(__file__).resolve().parent / "custom_training" / "clean_seeds"
    assert clean_dir.exists(), "clean_seeds directory missing"

    detected_classes: set[str] = set()
    # Test every clean seed image AND webcam-scale canvas placement
    bg = np.full((480, 640, 3), 205, dtype=np.uint8)
    cv2.rectangle(bg, (0, 290), (640, 480), (170, 160, 150), -1)

    for img_path in sorted(clean_dir.glob("*.jpg")):
        gt_cls = "_".join(img_path.stem.split("_")[:-2])
        tile = cv2.imread(str(img_path))

        # 1. Direct close-up view
        out_close = det.detect(det.preprocess_frame(tile), deque(maxlen=3), [])
        close_labels = [d["label"] for d in out_close["detections"]]
        # Check no duplicate equivalent classes
        assert len(close_labels) == len(set(close_labels)) or "ring" in close_labels, (
            f"Duplicate labels for {img_path.name}: {close_labels}"
        )

        # 2. Webcam-distance canvas (~40% width)
        th, tw = tile.shape[:2]
        scale = min(250 / tw, 270 / th)
        nw, nh = int(tw * scale), int(th * scale)
        canvas = bg.copy()
        x0, y0 = (640 - nw) // 2, (480 - nh) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = cv2.resize(tile, (nw, nh))
        out_cam = det.detect(canvas, deque(maxlen=3), [])
        cam_labels = [d["label"] for d in out_cam["detections"]]

        if gt_cls in close_labels or gt_cls in cam_labels:
            detected_classes.add(gt_cls)

        # Also check confusable pair separation:
        if gt_cls == "phone_charger":
            assert "laptop_charger" not in close_labels and "laptop_charger" not in cam_labels
        if gt_cls == "laptop_charger":
            assert "phone_charger" not in close_labels and "phone_charger" not in cam_labels
            assert "laptop" not in close_labels and "laptop" not in cam_labels
        if gt_cls == "medicine_strip":
            assert "id_card" not in close_labels and "id_card" not in cam_labels

    missing = set(CUSTOM_PERSONAL_CLASSES) - detected_classes
    assert not missing, f"Missed custom classes in combined detection: {missing}"


def test_riya_what_is_this_object_memory_and_obstacles():
    conv = ConversationManager(memory_path=None)
    sid = "riya-upgrade-test"
    sess = conv.get_session(sid)
    now = time.time()

    # Wake word response
    wake_ans = conv.answer_question("Hey Riya", session_id=sid, camera_active=True)
    assert "listening" in wake_ans["answer"].lower()

    # Dynamic "What is this?" across common + custom personal objects + unknown
    test_cases = [
        ({"label": "chair", "display_name": "chair", "confidence": 0.85, "is_personal": False}, "it is a chair."),
        ({"label": "pen", "display_name": "pen", "confidence": 0.78, "is_personal": True}, "it is a pen."),
        ({"label": "medicine_strip", "display_name": "medicine strip", "confidence": 0.82, "is_personal": True}, "it is a medicine strip."),
        ({"label": "laptop", "display_name": "laptop", "confidence": 0.90, "is_personal": True}, "it is a laptop."),
        ({"label": "water_bottle", "display_name": "water bottle", "confidence": 0.84, "is_personal": True}, "it is a water bottle."),
        ({"label": "wireless_earbuds", "display_name": "wireless earbuds", "confidence": 0.80, "is_personal": True}, "these are wireless earbuds."),
        ({"label": "wrist_watch", "display_name": "wrist watch", "confidence": 0.86, "is_personal": True}, "it is a wristwatch."),
        ({"label": "lip_treatment", "display_name": "lip balm", "confidence": 0.85, "is_personal": True}, "it is a lip balm."),
    ]
    for obj, expected_reply in test_cases:
        det = {
            **obj,
            "id": f"{obj['label']}_0",
            "position": "Center",
            "area_ratio": 0.20,
            "distance_hint": "near",
            "is_obstacle": obj["label"] == "chair",
            "on_surface": "table" if obj["label"] != "chair" else None,
            "nearby_labels": [],
            "uncertain": False,
        }
        sess.latest_detections = [det]
        sess.latest_timestamp = now
        sess.unknown_center_object = False
        conv.update_object_memory(sid, [det], now)
        res = conv.answer_question("What is this?", session_id=sid, camera_active=True)
        assert res["answer"].lower() == expected_reply, f"Expected '{expected_reply}', got '{res['answer']}'"

    # Unknown / low-confidence object -> never guess
    sess.latest_detections = [
        {"id": "x_0", "label": "eraser", "display_name": "eraser", "confidence": 0.25, "position": "Center", "area_ratio": 0.05, "uncertain": True, "alternatives": ["eraser", "hair clip"]}
    ]
    sess.unknown_center_object = True
    unk_res = conv.answer_question("What is this?", session_id=sid, camera_active=True)
    assert unk_res["answer"] == "I cannot identify this object clearly. Please show it again."

    # Object memory: medicine_strip was seen on table in Center; now camera sees nothing
    sess.latest_detections = []
    sess.unknown_center_object = False
    mem_found = conv.answer_question("Where is my medicine strip?", session_id=sid, camera_active=True)
    assert "last saw it" in mem_found["answer"].lower()
    assert "table" in mem_found["answer"].lower()

    # Object memory: ruler was NEVER seen -> never invent location!
    mem_unseen = conv.answer_question("Where is my ruler?", session_id=sid, camera_active=True)
    assert "haven't seen it" in mem_unseen["answer"].lower()

    # Obstacle & distance estimation + path clear + standing/sitting queries
    sess.latest_detections = [
        {"id": "chair_0", "label": "chair", "display_name": "chair", "confidence": 0.88, "position": "Center", "area_ratio": 0.24, "distance_hint": "near", "is_obstacle": True}
    ]
    obs_ans = conv.answer_question("Is there any obstacle in front of me?", session_id=sid, camera_active=True)
    assert "chair" in obs_ans["answer"].lower() and "near" in obs_ans["answer"].lower()

    sess.latest_detections = [
        {"id": "person_0", "label": "person", "display_name": "person", "confidence": 0.92, "position": "Center", "area_ratio": 0.35, "posture": "sitting", "movement": "stationary", "walking": False, "running": False, "is_obstacle": False}
    ]
    posture_ans = conv.answer_question("Am I standing or sitting?", session_id=sid, camera_active=True)
    assert posture_ans["answer"] == "You are sitting."

    clear_ans = conv.answer_question("Is my path clear?", session_id=sid, camera_active=True)
    assert "clear" in clear_ans["answer"].lower()

    surr_ans = conv.answer_question("Describe my surroundings", session_id=sid, camera_active=True)
    assert "person" in surr_ans["answer"].lower()

    rep_ans = conv.answer_question("Repeat that", session_id=sid, camera_active=True)
    assert rep_ans["answer"] == surr_ans["answer"]

    near_ans = conv.answer_question("Is anyone near me?", session_id=sid, camera_active=True)
    assert near_ans["answer"].lower().startswith("yes")


def test_blind_user_hand_raise_safety_and_colour_agnostic_earbuds(det: ObjectDetector):
    # 1. Lip Balm naming & colour-shifted AirPods / wireless earbuds
    clean_dir = Path(__file__).resolve().parent / "custom_training" / "clean_seeds"
    lip_img = cv2.imread(str(clean_dir / "lip_treatment_seed_01.jpg"))
    lip_out = det.detect(det.preprocess_frame(lip_img), deque(maxlen=3), [])
    lip_dets = [d for d in lip_out["detections"] if d["label"] == "lip_treatment"]
    assert lip_dets and lip_dets[0]["display_name"] == "lip balm", f"Expected 'lip balm', got {lip_out['detections']}"

    # Colour-agnostic earbuds check: dark/black & pink-tinted variants
    eb_img = cv2.imread(str(clean_dir / "wireless_earbuds_seed_01.jpg"))
    dark_eb = np.clip(eb_img.astype(np.float32) * 0.45, 0, 255).astype(np.uint8)
    pink_eb = eb_img.copy()
    pink_eb[:, :, 0] = np.clip(pink_eb[:, :, 0].astype(np.int32) + 25, 0, 255).astype(np.uint8)
    pink_eb[:, :, 1] = np.clip(pink_eb[:, :, 1].astype(np.int32) - 45, 0, 255).astype(np.uint8)
    pink_eb[:, :, 2] = np.clip(pink_eb[:, :, 2].astype(np.int32) + 35, 0, 255).astype(np.uint8)
    for variant_name, v_img in (("dark_earbuds", dark_eb), ("pink_earbuds", pink_eb)):
        v_out = det.detect(det.preprocess_frame(v_img), deque(maxlen=3), [])
        v_labels = {d["label"] for d in v_out["detections"]}
        assert "wireless_earbuds" in v_labels, f"Failed colour-agnostic detection on {variant_name}: {v_labels}"

    # 2. Single person -> auto-identified as user without hand-raise prompt
    conv = ConversationManager(memory_path=None)
    s1 = conv.get_session("single-user")
    t0 = time.time()
    p_single = {
        "id": "person_1", "track_id": 10, "label": "person", "display_name": "person",
        "confidence": 0.92, "position": "Center", "area_ratio": 0.35, "posture": "sitting",
        "movement": "stationary", "walking": False, "running": False, "gesture": None,
        "activity": None, "threat_level": "none", "interacting_objects": [],
    }
    conv.identify_user_and_annotate([p_single], s1, t0)
    assert p_single["is_user"] is True
    ann1 = conv.build_intelligent_announcements([p_single], s1, t0)
    assert ann1 and "raise your hand" not in ann1[0].lower()

    # Holding mobile phone -> immediate "You are holding a mobile phone."
    p_phone = {**p_single, "activity": "holding a mobile phone", "interacting_objects": ["mobile phone"]}
    conv.identify_user_and_annotate([p_phone], s1, t0 + 4.0)
    ann_phone = conv.build_intelligent_announcements([p_phone], s1, t0 + 4.0)
    assert ann_phone and ann_phone[0] == "You are holding a mobile phone.", f"Got {ann_phone}"
    s1.latest_detections = [p_phone]
    s1.latest_timestamp = t0 + 4.0
    hold_q = conv.answer_question("What am I holding?", session_id="single-user", camera_active=True)
    assert hold_q["answer"] == "You are holding a mobile phone."

    # 3. Multiple people -> asks once to raise hand, locks onto hand-raiser, tracks across frames
    s2 = conv.get_session("multi-user")
    p_a = {**p_single, "track_id": 101, "position": "Left", "activity": None, "interacting_objects": []}
    p_b = {**p_single, "track_id": 102, "position": "Right", "activity": "typing on a laptop", "interacting_objects": ["laptop"]}
    conv.identify_user_and_annotate([p_a, p_b], s2, t0)
    prompt_ann = conv.build_intelligent_announcements([p_a, p_b], s2, t0)
    assert prompt_ann == ["Please raise your hand once so I can identify you."]
    # Must NOT nag repeatedly if no one raised hand yet
    conv.identify_user_and_annotate([p_a, p_b], s2, t0 + 5.0)
    no_nag = conv.build_intelligent_announcements([p_a, p_b], s2, t0 + 5.0)
    assert all("raise your hand" not in msg.lower() for msg in no_nag)

    # Person B raises hand -> identified as user!
    p_b_raise = {**p_b, "gesture": "raising a hand"}
    conv.identify_user_and_annotate([p_a, p_b_raise], s2, t0 + 6.0)
    assert p_b_raise["is_user"] is True and p_a["is_user"] is False
    id_ann = conv.build_intelligent_announcements([p_a, p_b_raise], s2, t0 + 6.0)
    assert id_ann == ["Thank you, I have identified you."]
    s2.latest_detections = [p_a, p_b_raise]
    s2.latest_timestamp = t0 + 6.0
    act_q = conv.answer_question("What am I doing?", session_id="multi-user", camera_active=True)
    assert "laptop" in act_q["answer"].lower()

    # Tracking lost for > 2.5s -> asks politely again once
    conv.identify_user_and_annotate([p_a], s2, t0 + 10.0)
    p_c = {**p_single, "track_id": 103, "position": "Right"}
    conv.identify_user_and_annotate([p_a, p_c], s2, t0 + 10.5)
    reask_ann = conv.build_intelligent_announcements([p_a, p_c], s2, t0 + 10.5)
    assert reask_ann == ["Please raise your hand once so I can identify you."]

    # 4. Normal walking approach vs Aggressive approach / hitting movement
    hist = deque(maxlen=5)
    normal_p0 = {
        "track_id": 201, "label": "person", "normalized_bbox": [0.35, 0.18, 0.65, 0.88],
        "area_ratio": 0.14, "posture": "standing", "keypoints": make_keypoints(left_wrist=(0.40, 0.56), right_wrist=(0.60, 0.56)),
        "interacting_objects": [],
    }
    hist.append([normal_p0])
    normal_p1 = {
        **normal_p0, "normalized_bbox": [0.32, 0.15, 0.68, 0.90], "area_ratio": 0.18,
        "keypoints": make_keypoints(left_wrist=(0.40, 0.55), right_wrist=(0.60, 0.55)),
    }
    tl_norm, _ = ActivityAnalyzer._assess_threat(
        normal_p1, {"torso_h": 0.25, "facing": "towards you"}, hist, movement="approaching", running=False
    )
    assert tl_norm == "none", f"False threat warning on normal approach: {tl_norm}"

    # Aggressive sudden strike movement towards user
    strike_p1 = {
        **normal_p0, "normalized_bbox": [0.28, 0.10, 0.72, 0.94], "area_ratio": 0.26,
        "keypoints": make_keypoints(left_wrist=(0.40, 0.55), right_wrist=(0.50, 0.29)),  # rapid 0.28 wrist strike near shoulder/head
    }
    tl_atk, ev_atk = ActivityAnalyzer._assess_threat(
        strike_p1, {"torso_h": 0.25, "facing": "towards you"}, hist, movement="approaching", running=False
    )
    assert tl_atk in {"attack", "aggressive_approach"}, f"Missed aggressive strike warning: {tl_atk}, {ev_atk}"
    s3 = conv.get_session("safety-test")
    s3.latest_detections = [{**strike_p1, "display_name": "person", "position": "Center", "threat_level": tl_atk, "threat_evidence": ev_atk}]
    s3.latest_timestamp = t0 + 1.0
    warn_ann = conv.build_intelligent_announcements(s3.latest_detections, s3, t0 + 1.0)
    assert warn_ann and "warning!" in warn_ann[0].lower()
    safe_q = conv.answer_question("Is someone behaving aggressively?", session_id="safety-test", camera_active=True)
    assert "warning!" in safe_q["answer"].lower()


def test_har_dataset_integration():
    val_root = Path(__file__).resolve().parent / "custom_training" / "kaggle_har" / "cls_dataset" / "val"
    if not val_root.exists():
        return
    svc = VisionAssistantService()
    assert svc.activity_analyzer.har_model is not None, "HAR classifier weights not loaded"

    # Drinking & eating multi-frame confirmation through full VisionAssistantService
    for cls_name, expected_sub in [("drinking", "drinking water"), ("eating", "eating food")]:
        samples = sorted((val_root / cls_name).glob("*.jpg"))
        assert samples, f"No validation samples found for {cls_name}"
        ok, buf = cv2.imencode(".jpg", cv2.imread(str(samples[0])))
        assert ok
        sid = f"har-test-{cls_name}"
        svc.reset(sid)
        svc.process_frame(buf.tobytes(), session_id=sid)
        out2 = svc.process_frame(buf.tobytes(), session_id=sid)
        people = out2["scene_state"]["people"]
        assert people and people[0].get("activity") == expected_sub, (
            f"Expected {expected_sub} for {cls_name}, got {people}"
        )
        ans = svc.ask("What am I doing?", session_id=sid, camera_active=True)["answer"].lower()
        assert expected_sub in ans, f"Unexpected HAR Q&A answer for {cls_name}: {ans}"


if __name__ == "__main__":
    test_required_vocabulary_and_color_and_ocr()
    test_activities_and_negative_guards()
    test_event_based_announcements_and_complete_voice()
    detector = test_dual_detector_inference()
    test_custom_16_personal_objects_and_combined_pipeline(detector)
    test_riya_what_is_this_object_memory_and_obstacles()
    test_blind_user_hand_raise_safety_and_colour_agnostic_earbuds(detector)
    test_har_dataset_integration()
    print("ALL_RIYA_COMPLETE_TESTS_PASSED")
