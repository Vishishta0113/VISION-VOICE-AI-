"""
Natural human-like conversation manager for RIYA.
Uses a single unified scene_state structure (people, objects, positions,
person-object interactions, recognized activities, confidences, timestamp)
so spoken responses always match what is detected on screen.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from object_detector import (
    CUSTOM_DISPLAY_NAMES,
    CUSTOM_PERSONAL_SET,
    FURNITURE_AND_ROOM_LABELS,
    HANDHELD_LABELS,
    HIGH_PRIORITY_LABELS,
)

MEMORY_STORE_PATH = Path(__file__).resolve().parent / "weights" / "object_memory.json"

PLURAL_NO_ARTICLE = {"wireless earbuds", "airpods", "scissors", "shoes", "spectacles", "glasses", "keys"}

QUERY_OBJECT_ALIASES: list[tuple[str, tuple[str, ...]]] = [
    ("wireless earbuds", ("wireless_earbuds", "airpods")),
    ("medicine strip", ("medicine_strip",)),
    ("laptop charger", ("laptop_charger", "charger")),
    ("phone charger", ("phone_charger", "charger")),
    ("hair claw clip", ("hair_clip",)),
    ("lip balm", ("lip_treatment",)),
    ("lip treatment", ("lip_treatment",)),
    ("water bottle", ("water_bottle", "bottle")),
    ("wrist watch", ("wrist_watch", "watch")),
    ("computer mouse", ("computer mouse",)),
    ("television remote", ("television remote",)),
    ("mobile phone", ("mobile phone",)),
    ("water glass", ("water glass",)),
    ("power bank", ("power bank",)),
    ("hair clip", ("hair_clip",)),
    ("id card", ("id_card", "id card")),
    ("claw clip", ("hair_clip",)),
    ("cell phone", ("mobile phone",)),
    ("smartphone", ("mobile phone",)),
    ("tv remote", ("television remote",)),
    ("medicine", ("medicine_strip",)),
    ("tablets", ("medicine_strip",)),
    ("earbuds", ("wireless_earbuds", "airpods")),
    ("airpods", ("wireless_earbuds", "airpods")),
    ("charger", ("phone_charger", "laptop_charger", "charger")),
    ("eyeglasses", ("spectacles",)),
    ("glasses", ("spectacles",)),
    ("handbag", ("handbag", "bag")),
    ("backpack", ("backpack",)),
    ("notebook", ("notebook",)),
    ("eraser", ("eraser",)),
    ("rubber", ("eraser",)),
    ("ruler", ("ruler",)),
    ("scale", ("ruler",)),
    ("spoon", ("spoon",)),
    ("watch", ("wrist_watch", "watch")),
    ("ring", ("ring",)),
    ("pen", ("pen",)),
    ("pencil", ("pencil",)),
    ("laptop", ("laptop",)),
    ("bottle", ("water_bottle", "bottle")),
    ("mouse", ("computer mouse",)),
    ("remote", ("television remote",)),
    ("phone", ("mobile phone",)),
    ("glass", ("water glass",)),
    ("couch", ("sofa",)),
    ("sofa", ("sofa",)),
    ("desk", ("table",)),
    ("tv", ("television",)),
    ("id", ("id_card", "id card")),
    ("key", ("keys",)),
    ("shoe", ("shoes",)),
    ("fruits", ("fruit",)),
]


def with_article(word: str) -> str:
    if not word:
        return "an object"
    if word.lower() in PLURAL_NO_ARTICLE:
        return word
    article = "an" if word[0].lower() in {"a", "e", "i", "o", "u"} else "a"
    return f"{article} {word}"


def format_position_phrase(position: str) -> str:
    if position == "Left":
        return "on your left side"
    if position == "Right":
        return "on your right side"
    return "in front of you"


def format_grouped_items(objs: list[dict[str, Any]]) -> str:
    counts = Counter(d["display_name"] for d in objs)
    phrases: list[str] = []
    for name, count in counts.most_common():
        if count == 1:
            if name == "shoes":
                phrases.append("a pair of shoes")
            elif name in {"spectacles", "glasses", "keys"}:
                phrases.append(f"a pair of {name}" if name != "keys" else "keys")
            else:
                phrases.append(with_article(name))
        elif name == "person":
            phrases.append(f"{count} people")
        elif name.endswith("s"):
            phrases.append(f"{count} pairs of {name}" if name == "shoes" else f"{count} {name}")
        else:
            phrases.append(f"{count} {name}s")

    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]} and {phrases[1]}"
    return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


def build_unified_scene_state(
    detections: list[dict[str, Any]],
    timestamp: float,
    environment_hint: str | None = None,
    unknown_center_object: bool = False,
) -> dict[str, Any]:
    """
    Create the single unified scene information structure shared between
    the UI overlay, activity monitor, and Riya's voice response generator.
    """
    people: list[dict[str, Any]] = []
    objects: list[dict[str, Any]] = []
    interactions: list[dict[str, Any]] = []
    recognized_activities: list[str] = []
    held_object_labels: set[str] = set()

    for det in detections:
        if det["label"] == "person":
            act = det.get("activity")
            if act:
                recognized_activities.append(act)
            for lbl in det.get("interacting_objects") or []:
                held_object_labels.add(lbl)
                if act:
                    interactions.append(
                        {
                            "person_track_id": det.get("track_id"),
                            "object": lbl,
                            "interaction": act,
                            "confidence": det.get("confidence", 0.0),
                            "evidence": det.get("interaction_evidence"),
                        }
                    )
            people.append(
                {
                    "track_id": det.get("track_id"),
                    "is_user": bool(det.get("is_user", False)),
                    "position": det.get("position", "Center"),
                    "confidence": det.get("confidence", 0.0),
                    "area_ratio": det.get("area_ratio", 0.0),
                    "posture": det.get("posture"),
                    "facing": det.get("facing"),
                    "activity": act,
                    "har_activity": det.get("har_activity"),
                    "har_confidence": det.get("har_confidence", 0.0),
                    "gesture": det.get("gesture"),
                    "movement": det.get("movement", "stationary"),
                    "walking": bool(det.get("walking", False)),
                    "running": bool(det.get("running", False)),
                    "threat_level": det.get("threat_level", "none"),
                    "threat_evidence": det.get("threat_evidence"),
                    "seat_label": det.get("seat_label"),
                    "interacting_objects": det.get("interacting_objects") or [],
                    "interaction_evidence": det.get("interaction_evidence"),
                    "behind_labels": det.get("behind_labels") or [],
                }
            )
        else:
            objects.append(
                {
                    "label": det["label"],
                    "display_name": det.get("display_name", det["label"]),
                    "custom_class": det.get("custom_class"),
                    "is_personal": bool(det.get("is_personal", det["label"] in CUSTOM_PERSONAL_SET)),
                    "position": det.get("position", "Center"),
                    "distance_hint": det.get("distance_hint", "medium"),
                    "is_obstacle": bool(det.get("is_obstacle", False)),
                    "confidence": det.get("confidence", 0.0),
                    "area_ratio": det.get("area_ratio", 0.0),
                    "color": det.get("color", "unknown"),
                    "on_surface": det.get("on_surface"),
                    "nearby_labels": det.get("nearby_labels") or [],
                    "held_by_person": det["label"] in held_object_labels,
                    "uncertain": bool(det.get("uncertain", False)),
                    "alternatives": det.get("alternatives") or [],
                    "source": det.get("source", "world"),
                }
            )

    return {
        "timestamp": timestamp,
        "environment_hint": environment_hint,
        "unknown_center_object": unknown_center_object,
        "user_identified": any(p.get("is_user") for p in people),
        "urgent_warning": None,
        "people": people,
        "objects": objects,
        "interactions": interactions,
        "recognized_activities": list(dict.fromkeys(recognized_activities)),
    }


def describe_person_second_person(p: dict[str, Any]) -> str:
    """Format the primary person's activity naturally in second person ('You are ...')."""
    activity = p.get("activity")
    evidence = p.get("interaction_evidence")
    gesture = p.get("gesture")
    posture = p.get("posture")
    walking = bool(p.get("walking", False))
    running = bool(p.get("running", False))

    if activity == "talking on their phone":
        return "It looks like you are talking on your phone."
    if activity == "holding a mobile phone near their ear":
        return "You are holding a mobile phone near your ear, though I cannot be sure whether you are on a call."
    if activity == "using a mobile phone":
        if evidence == "mobile phone held near face":
            return "I can see you holding a mobile phone near your face. It looks like you are using your phone."
        return "You appear to be using your mobile phone."
    if activity == "typing on a mobile phone":
        return "You appear to be typing on your mobile phone."
    if activity == "holding a mobile phone":
        return "You are holding a mobile phone."
    if activity == "holding a book":
        return "You are holding a book in front of you."
    if activity == "reading while holding a book":
        return "You are reading while holding a book."
    if activity == "reading a book":
        return "You are reading a book."
    if activity == "reading a notebook":
        return "You are reading a notebook."
    if activity == "turning book pages":
        return "You appear to be turning pages in a book."
    if activity == "biting their nails":
        return "It looks like you are biting your nails."
    if activity and activity.startswith("writing"):
        return f"You appear to be {activity}."
    if activity == "drinking water":
        return "You appear to be drinking water."
    if activity and activity.startswith("drinking from"):
        return f"You are {activity}."
    if activity == "eating food":
        return "You appear to be eating food."
    if activity == "typing on a laptop":
        if posture == "sitting":
            return "You are sitting and using your laptop."
        return "You are typing on a laptop."
    if activity == "using a computer mouse":
        return "You appear to be using a computer mouse."
    if activity == "talking to another person":
        return "It looks like you are talking to another person."
    if activity:
        return f"You appear to be {activity}."
    if gesture == "waving a hand":
        return "You are waving your hand."
    if gesture == "raising a hand":
        return "You are raising your hand."
    if gesture:
        return f"You are {gesture}."
    if running:
        return "You appear to be running."
    if walking:
        return "You appear to be walking."
    if posture == "sitting":
        return "You appear to be sitting still."
    if posture == "standing":
        return "You appear to be standing still."
    return "I can see you in front of the camera, though I cannot clearly identify a specific activity right now."


def describe_person_naturally(p: dict[str, Any], detailed: bool = True) -> str:
    """Describe a detected person's posture, movement, orientation, and activity naturally."""
    loc = format_position_phrase(p["position"])
    movement = p.get("movement", "stationary")
    walking = bool(p.get("walking", False))
    running = bool(p.get("running", False))
    posture = p.get("posture")
    gesture = p.get("gesture")
    activity = p.get("activity")
    evidence = p.get("interaction_evidence")
    seat = p.get("seat_label")
    facing = p.get("facing")

    if movement == "approaching":
        if walking:
            return f"Someone is coming towards you {loc if p['position'] != 'Center' else ''}".strip() + "."
        return "Someone is coming towards you."
    if movement == "moving_away":
        return "The person is moving away from you."
    if running:
        return f"Someone is running past you {loc if p['position'] != 'Center' else ''}".strip() + "."
    if walking:
        if p["position"] != "Center":
            return f"The person {loc} is walking."
        return "Someone is walking past you."

    if activity == "using a mobile phone" and evidence == "mobile phone held near face" and p["position"] == "Center":
        return "I can see you holding a mobile phone near your face. It looks like you are using your phone."

    clauses: list[str] = []
    if posture == "sitting":
        if seat:
            clauses.append(f"sitting on {with_article(seat)}")
        else:
            clauses.append("sitting")
    elif posture == "standing":
        clauses.append("standing")

    if activity:
        clauses.append(activity)
    elif gesture:
        clauses.append(gesture)

    if clauses:
        body = " and ".join(clauses)
        sentence = f"There is a person {body} {loc}."
        if detailed and facing == "towards you" and not activity:
            sentence += " They are facing towards you."
        return sentence

    if detailed:
        return f"There is a person {loc}, but I cannot clearly identify what they are doing."
    return f"There is a person {loc}."


@dataclass
class ConversationSession:
    """Stores unified visual memory and multi-turn conversational context per session."""

    history: deque[list[dict[str, Any]]] = field(default_factory=lambda: deque(maxlen=5))
    raw_label_history: deque[set[str]] = field(default_factory=lambda: deque(maxlen=3))
    latest_detections: list[dict[str, Any]] = field(default_factory=list)
    latest_scene_state: dict[str, Any] = field(default_factory=dict)
    latest_timestamp: float = 0.0
    unknown_center_object: bool = False
    environment_hint: str | None = None
    last_announced: dict[str, tuple[float, str]] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    last_referenced_object: dict[str, Any] | None = None
    last_mentioned_labels: list[str] = field(default_factory=list)
    recent_turns: deque[tuple[str, str]] = field(default_factory=lambda: deque(maxlen=6))
    initial_scene_announced: bool = False
    last_auto_announcement_at: float = 0.0
    last_user_interaction_at: float = 0.0
    person_states: dict[str, tuple[str, str | None, str | None, str, bool, str | None, float]] = field(
        default_factory=dict
    )
    object_memory: dict[str, dict[str, Any]] = field(default_factory=dict)
    user_track_id: int | None = None
    user_identified_by_hand: bool = False
    awaiting_hand_raise_identification: bool = False
    hand_raise_prompted_at: float = 0.0
    last_user_seen_at: float = 0.0
    pending_identification_notice: str | None = None
    non_user_track_ids: set[int] = field(default_factory=set)
    last_threat_alert_at: float = 0.0
    last_threat_level: str = "none"


def _format_time_ago(elapsed_seconds: float) -> str:
    secs = max(0, int(round(elapsed_seconds)))
    if secs < 10:
        return "just moments ago"
    if secs < 60:
        return f"{secs} seconds ago"
    mins = secs // 60
    if mins == 1:
        return "1 minute ago"
    if mins < 60:
        return f"{mins} minutes ago"
    hours = mins // 60
    return "1 hour ago" if hours == 1 else f"{hours} hours ago"


class ConversationManager:
    """Generates natural spoken answers directly from unified scene_state + dialogue context + object memory."""

    def __init__(self, memory_path: Path | None = MEMORY_STORE_PATH):
        self.sessions: dict[str, ConversationSession] = {}
        self.memory_path = memory_path
        self._persisted_memory: dict[str, dict[str, dict[str, Any]]] = self._load_memory_store()

    def _load_memory_store(self) -> dict[str, dict[str, dict[str, Any]]]:
        if not self.memory_path or not self.memory_path.exists():
            return {}
        try:
            data = json.loads(self.memory_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_memory_store(self) -> None:
        if not self.memory_path:
            return
        try:
            self.memory_path.parent.mkdir(parents=True, exist_ok=True)
            self.memory_path.write_text(
                json.dumps(self._persisted_memory, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    def get_session(self, session_id: str = "default") -> ConversationSession:
        if session_id not in self.sessions:
            sess = ConversationSession()
            if session_id in self._persisted_memory:
                sess.object_memory = dict(self._persisted_memory[session_id])
            self.sessions[session_id] = sess
        return self.sessions[session_id]

    def update_object_memory(
        self, session_id: str, detections: list[dict[str, Any]], now: float
    ) -> dict[str, dict[str, Any]]:
        """Remember last-seen locations for personal objects and notable scene objects."""
        session = self.get_session(session_id)
        changed = False
        for det in detections:
            label = det.get("label")
            if not label or label == "person" or det.get("uncertain"):
                continue
            if float(det.get("confidence", 0.0)) < 0.34:
                continue

            is_personal = bool(det.get("is_personal") or label in CUSTOM_PERSONAL_SET)
            entry = {
                "label": label,
                "display_name": det.get("display_name", CUSTOM_DISPLAY_NAMES.get(label, label)),
                "position": det.get("position", "Center"),
                "on_surface": det.get("on_surface"),
                "nearby_labels": [
                    n for n in (det.get("nearby_labels") or []) if n != "person"
                ][:3],
                "color": det.get("color", "unknown"),
                "distance_hint": det.get("distance_hint", "medium"),
                "confidence": round(float(det.get("confidence", 0.0)), 3),
                "is_personal": is_personal,
                "last_seen_at": now,
            }
            session.object_memory[label] = entry
            if is_personal:
                changed = True

        if changed or session.object_memory:
            self._persisted_memory[session_id] = dict(session.object_memory)
            self._save_memory_store()
        return session.object_memory

    def get_object_memory(self, session_id: str = "default") -> dict[str, dict[str, Any]]:
        return self.get_session(session_id).object_memory

    def reset_session(self, session_id: str = "default", clear_memory: bool = False) -> None:
        existing = self.sessions.pop(session_id, None)
        if clear_memory:
            self._persisted_memory.pop(session_id, None)
            self._save_memory_store()
        elif existing and existing.object_memory:
            self._persisted_memory[session_id] = dict(existing.object_memory)
            self._save_memory_store()

    def identify_user_and_annotate(
        self,
        detections: list[dict[str, Any]],
        session: ConversationSession,
        now: float,
    ) -> None:
        """
        Identify the blind user across camera frames:
        - Single person in view: treat directly as the user without asking for a hand raise.
        - Multiple people in view: ask once to raise a hand, lock onto whichever person raises
          their hand, track across frames, and only ask again if tracking is lost.
        """
        persons = [d for d in detections if d["label"] == "person"]
        for p in persons:
            p["is_user"] = False

        if not persons:
            if session.user_track_id is not None and (now - session.last_user_seen_at) > 2.5:
                session.user_track_id = None
                session.user_identified_by_hand = False
                session.awaiting_hand_raise_identification = False
            return

        if session.user_track_id is not None:
            matched = next(
                (p for p in persons if p.get("track_id") == session.user_track_id),
                None,
            )
            if matched is not None:
                matched["is_user"] = True
                session.last_user_seen_at = now
                return

            # Single-person brief track-id flicker re-bind when not multi-person locked
            if len(persons) == 1 and not session.user_identified_by_hand:
                persons[0]["is_user"] = True
                session.user_track_id = persons[0].get("track_id")
                session.last_user_seen_at = now
                return

            if (now - session.last_user_seen_at) <= 2.5:
                return

            # Tracking genuinely lost
            session.user_track_id = None
            session.user_identified_by_hand = False
            session.awaiting_hand_raise_identification = False

        if len(persons) == 1:
            p0 = persons[0]
            tid = p0.get("track_id")
            if p0.get("threat_level", "none") == "none" and tid not in session.non_user_track_ids:
                p0["is_user"] = True
                session.user_track_id = tid
                session.user_identified_by_hand = False
                session.awaiting_hand_raise_identification = False
                session.last_user_seen_at = now
            return

        # Multiple people visible: look for hand-raise action
        hand_raiser = next(
            (
                p
                for p in persons
                if p.get("gesture") in {"raising a hand", "raising both hands", "waving a hand"}
            ),
            None,
        )
        if hand_raiser is not None:
            hand_raiser["is_user"] = True
            tid = hand_raiser.get("track_id")
            session.user_track_id = tid
            session.non_user_track_ids = {
                p.get("track_id") for p in persons if p.get("track_id") is not None and p.get("track_id") != tid
            }
            session.user_identified_by_hand = True
            session.awaiting_hand_raise_identification = False
            session.last_user_seen_at = now
            session.pending_identification_notice = "Thank you, I have identified you."
            return

        if not session.awaiting_hand_raise_identification:
            session.awaiting_hand_raise_identification = True
            session.hand_raise_prompted_at = now
            session.pending_identification_notice = (
                "Please raise your hand once so I can identify you."
            )

    @staticmethod
    def evaluate_safety_warning(
        detections: list[dict[str, Any]],
        session: ConversationSession,
        now: float,
    ) -> str | None:
        """
        Return an urgent safety warning when another person exhibits visible
        aggressive approach or hitting/attacking movements.
        """
        persons = [d for d in detections if d["label"] == "person"]
        highest_level = "none"
        for p in persons:
            if p.get("is_user") and session.user_identified_by_hand:
                continue
            lvl = p.get("threat_level", "none")
            if lvl == "attack":
                highest_level = "attack"
                break
            if lvl == "aggressive_approach":
                highest_level = "aggressive_approach"

        if highest_level == "none":
            session.last_threat_level = "none"
            return None

        cooldown = 4.0 if highest_level == "attack" else 5.0
        if (
            highest_level == session.last_threat_level
            and (now - session.last_threat_alert_at) < cooldown
        ):
            return None

        session.last_threat_level = highest_level
        session.last_threat_alert_at = now
        if highest_level == "attack":
            return "Urgent warning! Someone is making a sudden hitting movement towards you. Please step back and move to a safe place immediately!"
        return "Warning! Someone appears to be approaching you aggressively. Please move to a safe place."

    def build_intelligent_announcements(
        self,
        detections: list[dict[str, Any]],
        session: ConversationSession,
        now: float,
    ) -> list[str]:
        """
        Event-based announcements synchronized with unified scene_state:
        - Safety warnings always take immediate top priority.
        - Handles multi-person hand-raise user identification once (no nagging).
        - Gives ONE initial complete description when detection starts.
        - Announces immediately when the user holds a mobile phone or starts a new activity.
        """
        if not detections:
            return []

        # 1. Safety warning ALWAYS has top priority over cooldowns & normal descriptions
        urgent_warning = self.evaluate_safety_warning(detections, session, now)
        if urgent_warning:
            session.last_auto_announcement_at = now
            return [urgent_warning]

        # 2. Multi-person user identification prompt / confirmation
        if session.pending_identification_notice:
            notice = session.pending_identification_notice
            session.pending_identification_notice = None
            session.last_auto_announcement_at = now
            return [notice]

        if session.last_user_interaction_at and (now - session.last_user_interaction_at) < 5.0:
            return []

        persons = [d for d in detections if d["label"] == "person"]

        def person_sig(p: dict[str, Any]) -> tuple[str, str | None, str | None, str, bool, str | None]:
            return (
                p["position"],
                p.get("posture"),
                p.get("activity"),
                p.get("movement", "stationary"),
                bool(p.get("walking", False)),
                p.get("gesture"),
            )

        def person_key(idx: int, p: dict[str, Any]) -> str:
            return "person:primary" if len(persons) == 1 else f"person:{p.get('track_id', idx)}"

        if not session.initial_scene_announced:
            session.initial_scene_announced = True
            session.last_auto_announcement_at = now
            for idx, p in enumerate(persons):
                session.person_states[person_key(idx, p)] = (*person_sig(p), now)
            for det in detections:
                if det["label"] != "person":
                    session.last_announced[f"obj:{det['label']}:{det['position']}"] = (now, "seen")
            return [self._build_surroundings_description(session, detections)]

        if (now - session.last_auto_announcement_at) < 3.5:
            return []

        sentences: list[str] = []
        new_other_objects: list[dict[str, Any]] = []
        active_obj_keys: set[str] = set()
        covered_by_person_activity: set[str] = set()

        for idx, p in enumerate(persons):
            pk = person_key(idx, p)
            sig = person_sig(p)
            prev = session.person_states.get(pk)

            if prev is None:
                if p.get("is_user") and p.get("activity") == "holding a mobile phone":
                    sentences.append("You are holding a mobile phone.")
                elif p.get("is_user") and session.user_identified_by_hand and p.get("activity"):
                    sentences.append(describe_person_second_person(p))
                else:
                    sentences.append(describe_person_naturally(p, detailed=True))
                covered_by_person_activity.update(p.get("interacting_objects") or [])
                session.person_states[pk] = (*sig, now)
            else:
                prev_pos, prev_posture, prev_act, prev_mov, prev_walk, prev_gest, prev_ts = prev
                pos_changed = sig[0] != prev_pos
                activity_changed = sig[2] is not None and sig[2] != prev_act
                walking_started = sig[4] and not prev_walk
                movement_changed = sig[3] != "stationary" and sig[3] != prev_mov
                gesture_changed = sig[5] is not None and sig[5] != prev_gest

                min_gap = 2.0 if (activity_changed or gesture_changed or walking_started) else 7.0

                if (now - prev_ts) >= min_gap and (
                    pos_changed or walking_started or movement_changed or activity_changed or gesture_changed
                ):
                    if pos_changed and not walking_started and not movement_changed and not activity_changed:
                        subj = "You moved" if (p.get("is_user") and session.user_identified_by_hand) else "The person moved"
                        sentences.append(f"{subj} {format_position_phrase(sig[0])}.")
                    elif walking_started and prev_pos != "Center" and not activity_changed:
                        sentences.append(f"The person {format_position_phrase(prev_pos)} is now walking.")
                    else:
                        if p.get("is_user") and sig[2] in {"holding a mobile phone"}:
                            sentences.append("You are holding a mobile phone.")
                        elif p.get("is_user") and session.user_identified_by_hand and sig[2]:
                            sentences.append(describe_person_second_person(p))
                        else:
                            sentences.append(describe_person_naturally(p, detailed=True))
                        covered_by_person_activity.update(p.get("interacting_objects") or [])
                    session.person_states[pk] = (*sig, now)

        for det in detections:
            if det["label"] == "person":
                continue
            obj_key = f"obj:{det['label']}:{det['position']}"
            active_obj_keys.add(obj_key)
            prev = session.last_announced.get(obj_key)
            movement = det.get("movement", "stationary")

            if det["label"] in covered_by_person_activity:
                session.last_announced[obj_key] = (now, "seen")
                continue

            if det["label"] in HIGH_PRIORITY_LABELS and movement == "approaching":
                if prev is None or prev[1] != "approaching" or (now - prev[0]) >= 8.0:
                    sentences.append(
                        f"There is {with_article(det['display_name'])} coming towards you {format_position_phrase(det['position'])}."
                    )
                    session.last_announced[obj_key] = (now, "approaching")
            else:
                if prev is None:
                    new_other_objects.append(det)
                session.last_announced[obj_key] = (now, "seen")

        if new_other_objects:
            grouped = format_grouped_items(new_other_objects)
            if sentences:
                sentences.append(f"I can also see {grouped}.")
            else:
                verb = "are" if grouped[0].isdigit() or " and " in grouped else "is"
                sentences.append(f"There {verb} {grouped} in view.")

        stale = [
            k
            for k, (ts, _) in session.last_announced.items()
            if k not in active_obj_keys and (now - ts) > 10.0
        ]
        for k in stale:
            session.last_announced.pop(k, None)

        if sentences:
            session.last_auto_announcement_at = now
            return [" ".join(sentences)]
        return []

    def _remember(
        self,
        session: ConversationSession,
        question: str,
        answer: str,
        referenced: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if referenced:
            session.last_mentioned_labels = [d["label"] for d in referenced]
            non_persons = [d for d in referenced if d["label"] != "person"]
            session.last_referenced_object = non_persons[0] if non_persons else referenced[0]
        session.recent_turns.append((question, answer))
        return {
            "answer": answer,
            "referenced_objects": [d["label"] for d in (referenced or [])],
            "scene_state": session.latest_scene_state,
        }

    def _resolve_target_candidates(self, q_lower: str) -> tuple[str | None, tuple[str, ...]]:
        """Extract normalized object label candidates and readable target name from a user question."""
        for alias, targets in QUERY_OBJECT_ALIASES:
            if re.search(rf"\b{re.escape(alias)}\b", q_lower):
                display = CUSTOM_DISPLAY_NAMES.get(targets[0], alias)
                return display, targets
        for cls_name in CUSTOM_PERSONAL_SET:
            if re.search(rf"\b{re.escape(cls_name)}\b", q_lower):
                return CUSTOM_DISPLAY_NAMES[cls_name], (cls_name,)
        return None, ()

    def _find_object_in_question(
        self, q_lower: str, detections: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        _, targets = self._resolve_target_candidates(q_lower)
        for t in targets:
            match = next((d for d in detections if d["label"] == t), None)
            if match:
                return match
        for det in detections:
            lbl = det["label"]
            disp = det.get("display_name", lbl)
            if re.search(rf"\b{re.escape(lbl)}\b", q_lower) or (
                disp != lbl and re.search(rf"\b{re.escape(disp)}\b", q_lower)
            ):
                return det
        return None

    def _answer_where_is_object(
        self,
        session: ConversationSession,
        session_id: str,
        cleaned: str,
        q_lower: str,
        camera_active: bool,
    ) -> dict[str, Any]:
        """Answer 'Where is my ...?' using live detections first, then last-seen object memory."""
        now = time.time()
        fresh_live = camera_active and session.latest_timestamp > 0.0 and (now - session.latest_timestamp) <= 15.0
        detections = session.latest_detections if fresh_live else []

        target_display, targets = self._resolve_target_candidates(q_lower)
        live_det = self._find_object_in_question(q_lower, detections)

        # Handle generic "Where is the object?" / "Where is it?" using last referenced or main visible object
        if not live_det and not targets and any(w in q_lower for w in ("object", "it", "that")):
            if session.last_referenced_object and session.last_referenced_object.get("label") != "person":
                ref_lbl = session.last_referenced_object["label"]
                live_det = next((d for d in detections if d["label"] == ref_lbl), None)
                targets = (ref_lbl,)
                target_display = session.last_referenced_object.get("display_name", ref_lbl)
            elif detections:
                non_p = [d for d in detections if d["label"] != "person"]
                if non_p:
                    live_det = max(non_p, key=lambda d: (1 if d.get("is_personal") else 0, d.get("area_ratio", 0.0)))

        if live_det:
            loc_phrase = format_position_phrase(live_det["position"])
            extra = ""
            if live_det.get("on_surface"):
                extra = f", on the {live_det['on_surface']}"
            else:
                nearby = [
                    n.replace("_", " ")
                    for n in (live_det.get("nearby_labels") or [])
                    if n != "person"
                ]
                if nearby:
                    extra = f", near the {nearby[0]}"
            return self._remember(
                session,
                cleaned,
                f"Your {live_det['display_name']} is right here {loc_phrase}{extra}.",
                referenced=[live_det],
            )

        memory = self.get_object_memory(session_id)
        mem_entry = None
        for t in targets:
            if t in memory:
                mem_entry = memory[t]
                break
        if mem_entry is None and not targets:
            for lbl, entry in memory.items():
                disp = entry.get("display_name", lbl)
                if re.search(rf"\b{re.escape(lbl)}\b", q_lower) or re.search(rf"\b{re.escape(disp)}\b", q_lower):
                    mem_entry = entry
                    target_display = disp
                    break

        if mem_entry:
            ago = _format_time_ago(now - float(mem_entry.get("last_seen_at", now)))
            loc_phrase = format_position_phrase(mem_entry.get("position", "Center"))
            extra = ""
            if mem_entry.get("on_surface"):
                extra = f" on the {mem_entry['on_surface']}"
            else:
                nearby = [n.replace("_", " ") for n in (mem_entry.get("nearby_labels") or []) if n != "person"]
                if nearby:
                    extra = f" near the {nearby[0]}"
            return self._remember(
                session,
                cleaned,
                f"I don't see your {mem_entry['display_name']} right now, but I last saw it {ago} {loc_phrase}{extra}.",
            )

        if target_display:
            return self._remember(
                session,
                cleaned,
                f"I don't know where your {target_display} is. I haven't seen it on camera yet.",
            )
        return self._remember(
            session,
            cleaned,
            "I haven't seen that object on camera yet, so I don't know its location.",
        )

    def _build_surroundings_description(
        self, session: ConversationSession, detections: list[dict[str, Any]]
    ) -> str:
        """Build complete scene description directly from people, objects, interactions, and activities."""
        parts: list[str] = []
        if session.environment_hint == "room":
            parts.append("You appear to be in a room.")
        elif session.environment_hint:
            parts.append(f"You appear to be in an {session.environment_hint}.")

        persons = [d for d in detections if d["label"] == "person"]
        others = [d for d in detections if d["label"] != "person"]
        held_labels: set[str] = set()

        if persons:
            for person_det in persons[:2]:
                p_desc = describe_person_naturally(person_det, detailed=True)
                held_labels.update(person_det.get("interacting_objects") or [])
                behind = person_det.get("behind_labels") or []
                if behind:
                    p_desc += f" There is {with_article(behind[0])} behind them."
                parts.append(p_desc)

        # Include held objects explicitly if the person had no named activity covering them
        non_covered_others = [
            o for o in others if o["label"] not in held_labels or not persons
        ]
        if non_covered_others:
            described_clauses: list[str] = []
            used_indices: set[int] = set()

            for idx, obj in enumerate(non_covered_others):
                if idx in used_indices:
                    continue
                if obj.get("uncertain") and len(obj.get("alternatives", [])) >= 2:
                    alts = obj["alternatives"]
                    described_clauses.append(
                        f"something that looks like {with_article(alts[0])} or {with_article(alts[1])} {format_position_phrase(obj['position'])}"
                    )
                    used_indices.add(idx)
                    continue
                if obj.get("on_surface"):
                    described_clauses.append(
                        f"{with_article(obj['display_name'])} on the {obj['on_surface']}"
                    )
                    used_indices.add(idx)

            remaining = [o for i, o in enumerate(non_covered_others) if i not in used_indices]
            for pos in ("Center", "Left", "Right"):
                pos_items = [d for d in remaining if d["position"] == pos]
                if pos_items:
                    grouped = format_grouped_items(pos_items)
                    described_clauses.append(f"{grouped} {format_position_phrase(pos)}")

            if described_clauses:
                if len(described_clauses) == 1:
                    body = described_clauses[0]
                elif len(described_clauses) == 2:
                    body = f"{described_clauses[0]} and {described_clauses[1]}"
                else:
                    body = ", ".join(described_clauses[:-1]) + f", and {described_clauses[-1]}"
                lead = "I can also see" if parts and any("I can see" in s or "There is" in s for s in parts) else "I can see"
                parts.append(f"{lead} {body}.")

        return " ".join(parts) if parts else "I don't see any recognized objects around you right now."

    def answer_question(
        self,
        question: str,
        session_id: str = "default",
        camera_active: bool = True,
        ocr_result: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        cleaned = question.strip()
        session = self.get_session(session_id)
        session.last_user_interaction_at = time.time()

        if not cleaned:
            return self._remember(session, cleaned, "I'm listening. How can I help you?")

        q_without_wake = re.sub(
            r"\b(?:(?:hey|hi|hello|ok|okay)\s+)?(?:riya|ria|reya|rya|rhea|riyah|reeya|riah|riha|rihaa|riyaa|liya)(?:'s|s)?\b[,.:!?\s]*",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        ).strip(" .,!?")
        q_lower = (q_without_wake if q_without_wake else cleaned.strip(" .,!?")).lower()

        if not q_without_wake or q_lower in {
            "riya", "ria", "reya", "rya", "rhea", "riyah", "reeya", "riah", "riha",
            "hey riya", "hey ria", "hey reya", "ok riya", "okay riya",
        }:
            return self._remember(
                session,
                cleaned,
                "Yes, I'm listening. How can I help you?",
            )

        if q_lower in {"hello", "hi", "hey"} or (
            any(p in q_lower for p in ("hello", "hi riya", "hi ria", "hey riya"))
            and len(q_lower.split()) <= 4
        ):
            return self._remember(
                session,
                cleaned,
                "Hello! How are you doing? I'm here. How can I help you?",
            )

        if any(p in q_lower for p in ("how are you", "how r u", "how're you")):
            return self._remember(
                session,
                cleaned,
                "I'm doing well! How can I help you today?",
            )

        if any(p in q_lower for p in ("who are you", "your name")):
            return self._remember(
                session,
                cleaned,
                "I'm Riya, your personal vision assistant. Just ask me anytime about what is around you or what activity you are doing.",
            )

        if any(p in q_lower for p in ("thank you", "thanks", "thank u")):
            return self._remember(
                session,
                cleaned,
                "You're welcome! Let me know anytime you need anything else.",
            )

        if any(p in q_lower for p in ("repeat that", "say that again", "say again", "what did you say")) or q_lower == "repeat":
            if session.recent_turns:
                last_ans = session.recent_turns[-1][1]
                session.recent_turns.append((question, last_ans))
                return {
                    "answer": last_ans,
                    "referenced_objects": [],
                    "scene_state": session.latest_scene_state,
                }
            return self._remember(session, cleaned, "I haven't answered anything yet. How can I help you?")

        if any(p in q_lower for p in ("what can you do", "help me")):
            return self._remember(
                session,
                cleaned,
                "I can look through the camera to identify common and personal objects around you, remember where I last saw your personal items, tell you what you or someone else is doing, and read visible text.",
            )

        # Memory / object location queries: "Where is my pen?" / "Find my wrist watch" / "What do you remember?"
        if any(p in q_lower for p in ("remember", "last seen", "personal objects have you seen")):
            mem = self.get_object_memory(session_id)
            personal_entries = sorted(
                (v for v in mem.values() if v.get("is_personal")),
                key=lambda e: e.get("last_seen_at", 0.0),
                reverse=True,
            )
            if not personal_entries:
                return self._remember(
                    session,
                    cleaned,
                    "I haven't spotted any of your personal objects yet.",
                )
            now = time.time()
            snippets = [
                f"{e['display_name']} ({format_position_phrase(e['position'])}, {_format_time_ago(now - float(e.get('last_seen_at', now)))})"
                for e in personal_entries[:5]
            ]
            return self._remember(
                session,
                cleaned,
                "Here are the personal objects I remember seeing: " + "; ".join(snippets) + ".",
            )

        if any(
            p in q_lower
            for p in (
                "where is",
                "where's",
                "wheres",
                "where did",
                "have you seen",
                "did you see",
                "find my",
                "locate my",
            )
        ):
            return self._answer_where_is_object(session, session_id, cleaned, q_lower, camera_active)

        if not camera_active:
            return self._remember(
                session,
                cleaned,
                "The camera is currently turned off. Just say turn on the camera whenever you want me to take a look.",
            )

        if session.latest_timestamp == 0.0 or (time.time() - session.latest_timestamp) > 15.0:
            return self._remember(
                session,
                cleaned,
                "Give me just a second to check the camera view, and ask me again.",
            )

        detections = session.latest_detections
        persons = [d for d in detections if d["label"] == "person"]

        # 2. OCR / text-reading questions
        if any(
            p in q_lower
            for p in (
                "read",
                "written",
                "text",
                "calendar",
                "page",
                "sign",
                "board",
                "document",
                "what does it say",
            )
        ):
            if ocr_result and ocr_result.get("readable"):
                if ocr_result.get("is_calendar") and ocr_result.get("calendar_summary"):
                    cal = ocr_result["calendar_summary"]
                    return self._remember(
                        session,
                        cleaned,
                        f"The calendar shows {cal}. I can read the dates and visible month information: {ocr_result['full_text']}",
                    )
                return self._remember(
                    session,
                    cleaned,
                    f"Here is the visible text I can read: {ocr_result['full_text']}",
                )
            return self._remember(
                session,
                cleaned,
                "I'm sorry, the text isn't clear enough for me to read reliably. Could you hold it a bit closer and steadier?",
            )

        # 3. Specific call/phone-interaction check ("Am I talking on the phone?")
        if any(p in q_lower for p in ("talking on the phone", "on a call", "on the call", "calling")):
            if persons:
                main_p = max(persons, key=lambda p: p["area_ratio"])
                act = main_p.get("activity")
                if act == "talking on their phone":
                    return self._remember(session, cleaned, "It looks like you are talking on your phone.", referenced=[main_p])
                if act == "holding a mobile phone near their ear":
                    return self._remember(
                        session,
                        cleaned,
                        "You are holding a mobile phone near your ear, though I cannot be sure whether you are on a call.",
                        referenced=[main_p],
                    )
                if "mobile phone" in (main_p.get("interacting_objects") or []):
                    return self._remember(
                        session,
                        cleaned,
                        "No, you appear to be holding or using your mobile phone in front of you, not holding it near your ear.",
                        referenced=[main_p],
                    )
            has_phone = any(d["label"] == "mobile phone" for d in detections)
            if has_phone:
                return self._remember(session, cleaned, "I see a mobile phone nearby, but nobody is holding it to their ear.")
            return self._remember(session, cleaned, "No, I do not see anyone talking on a phone right now.")

        # 4. Follow-up: "What colour is it?"
        if "colour" in q_lower or "color" in q_lower:
            target = self._find_object_in_question(q_lower, detections)
            if target is None and any(w in q_lower for w in ("it", "that", "this")):
                if session.last_referenced_object:
                    ref_label = session.last_referenced_object["label"]
                    target = next((d for d in detections if d["label"] == ref_label), session.last_referenced_object)

            if target:
                color = target.get("color", "unknown")
                if color and color != "unknown":
                    return self._remember(
                        session,
                        cleaned,
                        f"The {target['display_name']} appears to be {color}.",
                        referenced=[target],
                    )
                return self._remember(
                    session,
                    cleaned,
                    f"I can see the {target['display_name']}, but I cannot determine its color clearly in this lighting.",
                    referenced=[target],
                )
            return self._remember(
                session,
                cleaned,
                "I'm not sure which object you mean right now. Could you tell me its name or hold it in front of the camera?",
            )

        # 5. Follow-up: "What is beside the laptop?"
        if any(p in q_lower for p in ("beside", "next to", "near it", "around it")) and not any(
            p in q_lower for p in ("beside me", "around me", "near me")
        ):
            anchor = self._find_object_in_question(q_lower, detections)
            if anchor is None and session.last_referenced_object:
                ref_label = session.last_referenced_object["label"]
                anchor = next((d for d in detections if d["label"] == ref_label), None)

            if anchor:
                nearby_names = anchor.get("nearby_labels", [])
                nearby_dets = [
                    d
                    for d in detections
                    if d["label"] in nearby_names
                    and d is not anchor
                    and d["label"] not in {"table", "sofa", "bed", "door", "window"}
                ]
                if not nearby_dets:
                    nearby_dets = [d for d in detections if d["label"] in nearby_names and d is not anchor]
                if not nearby_dets:
                    nearby_dets = [d for d in detections if d is not anchor]
                if nearby_dets:
                    grouped = format_grouped_items(nearby_dets[:3])
                    verb = "are" if grouped[0].isdigit() or " and " in grouped else "is"
                    return self._remember(
                        session,
                        cleaned,
                        f"There {verb} {grouped} beside the {anchor['display_name']}.",
                        referenced=nearby_dets[:3],
                    )
                return self._remember(
                    session,
                    cleaned,
                    f"I don't see anything else right beside the {anchor['display_name']} at the moment.",
                    referenced=[anchor],
                )

        # 6. Follow-up: "What else is there?"
        if any(p in q_lower for p in ("what else", "anything else", "other objects")):
            remaining = [
                d for d in detections if d["label"] not in set(session.last_mentioned_labels)
            ]
            if remaining:
                grouped = format_grouped_items(remaining)
                return self._remember(
                    session,
                    cleaned,
                    f"I can also see {grouped} nearby.",
                    referenced=remaining[:4],
                )
            if detections:
                return self._remember(
                    session,
                    cleaned,
                    "That's all I can clearly identify in view right now.",
                )

        # 7. Hand-object interaction & direct identification:
        # "What is this?" / "What's this?" / "Identify this" vs "What am I holding?"
        is_what_is_this = any(
            p in q_lower for p in ("what is this", "what's this", "whats this", "identify this", "what object is this")
        )
        is_holding_query = any(
            p in q_lower for p in ("showing you", "what am i holding", "in my hand", "holding")
        )
        if is_what_is_this or is_holding_query:
            if is_what_is_this and not any(p in q_lower for p in ("what am i holding", "in my hand")):
                non_person_center = [
                    d for d in detections if d["label"] != "person" and d["position"] == "Center"
                ]
                held_or_center = non_person_center
                if not held_or_center and persons:
                    main_p = max(persons, key=lambda p: p["area_ratio"])
                    held_names = main_p.get("interacting_objects") or []
                    if held_names:
                        held_or_center = [d for d in detections if d["label"] == held_names[0]]
                if not held_or_center:
                    held_or_center = [d for d in detections if d["label"] != "person"]

                if held_or_center:
                    # Prefer personal/handheld item if overlapping or multiple, else largest/most central
                    best = max(
                        held_or_center,
                        key=lambda d: (
                            1 if d.get("is_personal") else 0,
                            1 if d["position"] == "Center" else 0,
                            d.get("confidence", 0.0) + min(0.35, d.get("area_ratio", 0.0)),
                        ),
                    )
                    if best.get("uncertain") or float(best.get("confidence", 0.0)) < 0.34:
                        return self._remember(
                            session,
                            cleaned,
                            "I cannot identify this object clearly. Please show it again.",
                            referenced=[best],
                        )
                    disp_name = best["display_name"]
                    if disp_name in {"wireless earbuds", "airpods"}:
                        phrase = f"These are {disp_name}."
                    elif disp_name == "wrist watch":
                        phrase = "It is a wristwatch."
                    else:
                        phrase = f"It is {with_article(disp_name)}."
                    return self._remember(
                        session,
                        cleaned,
                        phrase,
                        referenced=[best],
                    )
                return self._remember(
                    session,
                    cleaned,
                    "I cannot identify this object clearly. Please show it again.",
                )

            # Prioritize the identified user's hand-object interaction results first!
            if persons:
                main_p = next(
                    (p for p in persons if p.get("is_user")),
                    max(persons, key=lambda p: p["area_ratio"]),
                )
                held_names = main_p.get("interacting_objects") or []
                if held_names:
                    held_det = next((d for d in detections if d["label"] == held_names[0]), None)
                    if held_det and held_det.get("uncertain") and len(held_det.get("alternatives", [])) >= 2:
                        return self._remember(
                            session,
                            cleaned,
                            "I cannot identify this object clearly. Please show it again.",
                            referenced=[held_det],
                        )
                    disp_held = held_det["display_name"] if held_det else CUSTOM_DISPLAY_NAMES.get(held_names[0], held_names[0])
                    if held_names[0] == "mobile phone":
                        return self._remember(
                            session,
                            cleaned,
                            "You are holding a mobile phone.",
                            referenced=[held_det] if held_det else [main_p],
                        )
                    extra = ""
                    if main_p.get("activity") and not main_p["activity"].startswith("holding"):
                        extra = f" It looks like you are {main_p['activity'].replace('their', 'your')}."
                    return self._remember(
                        session,
                        cleaned,
                        f"You are holding {with_article(disp_held)}.{extra}",
                        referenced=[held_det] if held_det else [main_p],
                    )

            center_non_person = [
                d for d in detections if d["label"] != "person" and d["position"] == "Center"
            ]
            held = [d for d in detections if d["label"] in HANDHELD_LABELS]
            target_list = center_non_person or held
            if target_list:
                best = max(target_list, key=lambda d: d["area_ratio"])
                if best.get("uncertain") or float(best.get("confidence", 0.0)) < 0.34:
                    return self._remember(
                        session,
                        cleaned,
                        "I cannot identify this object clearly. Please show it again.",
                        referenced=[best],
                    )
                if best["label"] == "mobile phone":
                    return self._remember(
                        session,
                        cleaned,
                        "You are holding a mobile phone.",
                        referenced=[best],
                    )
                return self._remember(
                    session,
                    cleaned,
                    f"You are holding {with_article(best['display_name'])}.",
                    referenced=[best],
                )
            if session.unknown_center_object:
                return self._remember(
                    session,
                    cleaned,
                    "I cannot identify this object clearly. Please show it again.",
                )
            return self._remember(
                session,
                cleaned,
                "I don't see a specific object being held in your hand right now.",
            )

        if not detections:
            if session.unknown_center_object:
                return self._remember(
                    session,
                    cleaned,
                    "I can see an object here, but I cannot identify its exact name.",
                )
            return self._remember(
                session,
                cleaned,
                "I don't see any recognized objects or people in front of the camera right now.",
            )

        # 8. Person posture & activity queries ("Am I standing or sitting?", "What am I doing?")
        if any(
            p in q_lower
            for p in (
                "standing or sitting",
                "sitting or standing",
                "am i sitting",
                "am i standing",
            )
        ):
            if persons:
                main_person = max(persons, key=lambda p: p["area_ratio"])
                posture = main_person.get("posture")
                if posture in {"sitting", "standing"}:
                    return self._remember(
                        session,
                        cleaned,
                        f"You are {posture}.",
                        referenced=[main_person],
                    )
                return self._remember(
                    session,
                    cleaned,
                    "It is not clear whether you are sitting or standing right now.",
                    referenced=[main_person],
                )
            return self._remember(
                session,
                cleaned,
                "I don't see a person in front of the camera right now.",
            )

        if any(
            p in q_lower
            for p in (
                "doing",
                "action",
                "raising",
                "waving",
                "sitting",
                "standing",
                "reading",
                "writing",
                "drinking",
                "eating",
                "biting",
                "typing",
                "talking",
                "using my phone",
                "using the phone",
            )
        ):
            if persons:
                if any(p in q_lower for p in ("am i", "what am i", "i am", "i'm")):
                    main_person = next(
                        (p for p in persons if p.get("is_user")),
                        max(persons, key=lambda p: p["area_ratio"]),
                    )
                    ans = describe_person_second_person(main_person)
                    # Also mention other nearby objects if helpful and no specific activity matched
                    other_objs = [d for d in detections if d["label"] != "person" and d["label"] not in (main_person.get("interacting_objects") or [])]
                    if other_objs and not main_person.get("activity") and not main_person.get("gesture"):
                        ans += f" Nearby, I can see {format_grouped_items(other_objs)}."
                    return self._remember(
                        session,
                        cleaned,
                        ans,
                        referenced=[main_person],
                    )
                return self._remember(
                    session,
                    cleaned,
                    " ".join(describe_person_naturally(p, detailed=True) for p in persons[:2]),
                    referenced=persons[:2],
                )
            return self._remember(
                session,
                cleaned,
                "I don't see a person in front of the camera right now.",
            )

        # 8b. Safety & aggressive behavior queries ("Is someone behaving aggressively?", "Am I safe?")
        if any(
            p in q_lower
            for p in ("aggressiv", "attack", "hitting", "danger", "threat", "am i safe", "safe around")
        ):
            threats = [
                p
                for p in persons
                if p.get("threat_level", "none") in {"attack", "aggressive_approach"}
                and not (p.get("is_user") and session.user_identified_by_hand)
            ]
            if threats:
                lead = threats[0]
                if lead.get("threat_level") == "attack":
                    return self._remember(
                        session,
                        cleaned,
                        "Urgent warning! Someone is making a sudden hitting movement towards you. Please step back and move to a safe place immediately!",
                        referenced=[lead],
                    )
                return self._remember(
                    session,
                    cleaned,
                    "Warning! Someone appears to be approaching you aggressively. Please move to a safe place.",
                    referenced=[lead],
                )
            approaching = [p for p in persons if p.get("movement") == "approaching"]
            if approaching:
                return self._remember(
                    session,
                    cleaned,
                    "Someone is walking towards you normally, with no aggressive movement detected.",
                    referenced=[approaching[0]],
                )
            return self._remember(
                session,
                cleaned,
                "I don't see any aggressive movement or safety threat around you right now.",
            )

        # 9. Person movement queries ("Is anyone coming towards me?")
        if any(
            p in q_lower
            for p in ("moving", "approaching", "walking", "coming", "going far", "towards me")
        ):
            if not persons:
                return self._remember(session, cleaned, "I don't see anyone in front of the camera right now.")
            threat_p = next(
                (p for p in persons if p.get("threat_level") in {"attack", "aggressive_approach"}),
                None,
            )
            if threat_p:
                msg = (
                    "Urgent warning! Someone is making a sudden hitting movement towards you. Please step back and move to a safe place immediately!"
                    if threat_p.get("threat_level") == "attack"
                    else "Warning! Someone appears to be approaching you aggressively. Please move to a safe place."
                )
                return self._remember(session, cleaned, msg, referenced=[threat_p])
            active = [
                p
                for p in persons
                if p.get("movement", "stationary") != "stationary"
                or p.get("walking")
                or p.get("running")
            ]
            if active:
                return self._remember(
                    session,
                    cleaned,
                    " ".join(describe_person_naturally(p, detailed=False) for p in active[:2]),
                    referenced=active[:2],
                )
            p0 = persons[0]
            if p0.get("posture") == "sitting":
                return self._remember(session, cleaned, "No, the person appears to be sitting still.", referenced=[p0])
            if p0.get("posture") == "standing":
                return self._remember(session, cleaned, "No, the person is standing still.", referenced=[p0])
            return self._remember(session, cleaned, "No, the person appears to be still right now.", referenced=[p0])

        # 10. "Is anyone in front of me?" / "What is beside me?"
        if any(p in q_lower for p in ("beside me", "next to me")):
            side_people = [p for p in persons if p["position"] != "Center"]
            side_objs = [d for d in detections if d["label"] != "person" and d["position"] != "Center"]
            parts: list[str] = []
            if side_people:
                parts.append(describe_person_naturally(side_people[0], detailed=True))
            if side_objs:
                parts.append(f"I can also see {format_grouped_items(side_objs)} beside you.")
            if parts:
                return self._remember(session, cleaned, " ".join(parts), referenced=side_people + side_objs)
            if persons:
                return self._remember(session, cleaned, describe_person_naturally(persons[0], detailed=True), referenced=[persons[0]])
            return self._remember(session, cleaned, "I don't see anyone beside you right now.")

        if any(p in q_lower for p in ("anyone", "someone", "who is in front", "who's in front", "person", "people")):
            if persons:
                count_word = "one person" if len(persons) == 1 else f"{len(persons)} people"
                lead = f"Yes, there are {count_word}. " if len(persons) > 1 else "Yes, "
                first_desc = describe_person_naturally(persons[0], detailed=True)
                if len(persons) == 1:
                    return self._remember(
                        session,
                        cleaned,
                        f"Yes, {first_desc[0].lower() + first_desc[1:]}",
                        referenced=[persons[0]],
                    )
                return self._remember(session, cleaned, lead + first_desc, referenced=persons[:2])
            return self._remember(
                session,
                cleaned,
                "No, I don't see anyone in front of you right now.",
            )

        # 11. Obstacle and distance queries (checked before generic "in front" directional summary)
        if any(
            p in q_lower
            for p in (
                "obstacle",
                "blocking",
                "in my way",
                "path clear",
                "is my path",
                "clear path",
                "way clear",
                "how far",
                "how close",
                "distance",
            )
        ):
            obstacles = [d for d in detections if d.get("is_obstacle")]
            if obstacles:
                lead = obstacles[0]
                return self._remember(
                    session,
                    cleaned,
                    f"There is {with_article(lead['display_name'])} {format_position_phrase(lead['position'])}, at {lead.get('distance_hint', 'near')} distance.",
                    referenced=[lead],
                )
            if detections and any(p in q_lower for p in ("how far", "how close", "distance")):
                nearest = max(detections, key=lambda d: d.get("area_ratio", 0.0))
                return self._remember(
                    session,
                    cleaned,
                    f"The closest object is {with_article(nearest['display_name'])} {format_position_phrase(nearest['position'])}, at {nearest.get('distance_hint', 'medium')} distance.",
                    referenced=[nearest],
                )
            return self._remember(session, cleaned, "Yes, your path ahead looks clear right now.")

        # 11b. Directional queries: left / right / in front of me / around me
        if "left" in q_lower:
            left_objs = [d for d in detections if d["position"] == "Left"]
            if not left_objs:
                return self._remember(session, cleaned, "I don't see anything clearly on your left side right now.")
            grouped = format_grouped_items(left_objs)
            verb = "are" if grouped[0].isdigit() or " and " in grouped else "is"
            return self._remember(
                session,
                cleaned,
                f"There {verb} {grouped} on your left side.",
                referenced=left_objs[:3],
            )

        if "right" in q_lower:
            right_objs = [d for d in detections if d["position"] == "Right"]
            if not right_objs:
                return self._remember(session, cleaned, "I don't see anything clearly on your right side right now.")
            grouped = format_grouped_items(right_objs)
            verb = "are" if grouped[0].isdigit() or " and " in grouped else "is"
            return self._remember(
                session,
                cleaned,
                f"There {verb} {grouped} on your right side.",
                referenced=right_objs[:3],
            )

        if any(
            p in q_lower
            for p in ("in front", "ahead", "center", "what is there", "around me", "happening", "surroundings", "describe")
        ):
            summary = self._build_surroundings_description(session, detections)
            return self._remember(session, cleaned, summary, referenced=detections)

        # 12. Specific named object check
        named_det = self._find_object_in_question(q_lower, detections)
        if named_det:
            return self._remember(
                session,
                cleaned,
                f"Yes, there is {with_article(named_det['display_name'])} {format_position_phrase(named_det['position'])}.",
                referenced=[named_det],
            )

        for known in (
            "wrist watch",
            "hair clip",
            "medicine strip",
            "phone charger",
            "laptop charger",
            "wireless earbuds",
            "lip balm",
            "lip treatment",
            "water bottle",
            "id card",
            "eraser",
            "ruler",
            "spoon",
            "chair",
            "bench",
            "table",
            "sofa",
            "laptop",
            "keyboard",
            "computer mouse",
            "mouse",
            "phone",
            "mobile phone",
            "pen",
            "pencil",
            "notebook",
            "bottle",
            "water glass",
            "cup",
            "bowl",
            "book",
            "remote",
            "television remote",
            "tv",
            "television",
            "power bank",
            "airpods",
            "charger",
            "headphones",
            "handbag",
            "backpack",
            "bag",
            "keys",
            "wallet",
            "watch",
            "ring",
            "bracelet",
            "spectacles",
            "shoes",
            "door",
            "window",
            "fan",
            "clock",
            "apple",
            "banana",
            "orange",
            "fruit",
            "food",
            "dog",
            "cat",
            "car",
            "bus",
            "bicycle",
        ):
            if re.search(rf"\b{re.escape(known)}\b", q_lower):
                return self._remember(
                    session,
                    cleaned,
                    f"No, I don't see any {known} right now.",
                )

        # 13. Full scene fallback
        summary = self._build_surroundings_description(session, detections)
        if "can you see" in q_lower:
            return self._remember(
                session,
                cleaned,
                f"Yes! Let me take a look. {summary}",
                referenced=detections,
            )
        return self._remember(session, cleaned, summary, referenced=detections)
