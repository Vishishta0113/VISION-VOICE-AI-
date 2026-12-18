"""
FastAPI backend for RIYA – Natural AI Vision & Voice Assistant.
Wires separate modules for:
- Object detection & tracking (object_detector.py)
- Human activity & movement analysis (activity_analyzer.py)
- OCR text reading (ocr_reader.py)
- Natural conversation & context memory (conversation_manager.py)
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from activity_analyzer import ActivityAnalyzer
from conversation_manager import ConversationManager, build_unified_scene_state
from object_detector import CUSTOM_PERSONAL_CLASSES, ObjectDetector
from ocr_reader import OCRReader


class VisionAssistantService:
    """Coordinates modular vision, activity, OCR, and conversation components."""

    def __init__(self):
        self.object_detector = ObjectDetector()
        self.activity_analyzer = ActivityAnalyzer()
        self.ocr_reader = OCRReader()
        self.conversation = ConversationManager()
        self.latest_frames: dict[str, object] = {}

    def process_frame(self, image_bytes: bytes, session_id: str = "default") -> dict:
        raw_frame = self.object_detector.decode_image(image_bytes)
        frame = self.object_detector.preprocess_frame(raw_frame)
        height, width = frame.shape[:2]

        session = self.conversation.get_session(session_id)
        now = time.time()

        det_output = self.object_detector.detect(
            frame=frame,
            raw_label_history=session.raw_label_history,
            prev_confirmed=session.latest_detections,
        )
        detections = det_output["detections"]

        # Enrich person detections with pose, activities, and movement
        self.activity_analyzer.analyze(
            frame=frame,
            detections=detections,
            history=session.history,
        )

        session.raw_label_history.append(det_output["raw_labels"])
        session.history.append(detections)
        session.latest_detections = detections
        session.latest_timestamp = now
        session.unknown_center_object = det_output["unknown_center_object"]
        session.environment_hint = det_output["environment_hint"]
        self.latest_frames[session_id] = frame

        self.conversation.identify_user_and_annotate(
            detections=detections,
            session=session,
            now=now,
        )
        object_memory = self.conversation.update_object_memory(
            session_id=session_id,
            detections=detections,
            now=now,
        )

        scene_state = build_unified_scene_state(
            detections=detections,
            timestamp=now,
            environment_hint=det_output["environment_hint"],
            unknown_center_object=det_output["unknown_center_object"],
        )
        scene_state["object_memory"] = object_memory

        announcements = self.conversation.build_intelligent_announcements(
            detections=detections,
            session=session,
            now=now,
        )
        urgent_warning = (
            announcements[0]
            if announcements and ("warning!" in announcements[0].lower())
            else None
        )
        scene_state["urgent_warning"] = urgent_warning
        session.latest_scene_state = scene_state
        summary = self.conversation._build_surroundings_description(session, detections)

        return {
            "frame_size": {"width": width, "height": height},
            "count": len(detections),
            "detections": detections,
            "scene_state": scene_state,
            "object_memory": object_memory,
            "urgent_warning": urgent_warning,
            "unknown_center_object": det_output["unknown_center_object"],
            "environment_hint": det_output["environment_hint"],
            "summary": summary,
            "announcements": announcements,
            "timestamp": now,
        }

    def read_current_text(self, session_id: str = "default") -> dict:
        frame = self.latest_frames.get(session_id)
        if frame is None:
            return {"readable": False, "lines": [], "full_text": "", "is_calendar": False}
        return self.ocr_reader.read_text(frame)

    def ask(self, question: str, session_id: str = "default", camera_active: bool = True) -> dict:
        q_lower = question.lower()
        ocr_result = None
        if camera_active and any(
            kw in q_lower
            for kw in ("read", "written", "text", "calendar", "page", "sign", "board", "document", "what does it say")
        ):
            ocr_result = self.read_current_text(session_id)

        return self.conversation.answer_question(
            question=question,
            session_id=session_id,
            camera_active=camera_active,
            ocr_result=ocr_result,
        )

    def reset(self, session_id: str = "default", clear_memory: bool = False) -> None:
        self.conversation.reset_session(session_id, clear_memory=clear_memory)
        self.latest_frames.pop(session_id, None)


service_instance: Optional[VisionAssistantService] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize vision, pose, OCR, and conversation modules on startup."""
    global service_instance
    service_instance = VisionAssistantService()
    yield
    service_instance = None


app = FastAPI(
    title="RIYA – Natural AI Vision & Voice Assistant API",
    description="Modular FastAPI backend with YOLOWorld open-vocabulary detection, YOLOv8-pose activity analysis, RapidOCR, and conversational context.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    session_id: str = "default"
    camera_active: bool = True


class ResetRequest(BaseModel):
    session_id: str = "default"
    clear_memory: bool = False


def get_service() -> VisionAssistantService:
    if service_instance is None:
        raise HTTPException(status_code=503, detail="RIYA vision service is still starting.")
    return service_instance


@app.get("/api/health")
def health_check():
    """Verify server and model readiness."""
    return {
        "status": "ok",
        "model_loaded": service_instance is not None,
        "object_model": service_instance.object_detector.model_name if service_instance else None,
        "coco_model": service_instance.object_detector.coco_model_name if service_instance else None,
        "custom_model": service_instance.object_detector.custom_model_name if service_instance else None,
        "custom_classes": CUSTOM_PERSONAL_CLASSES,
        "pose_model": service_instance.activity_analyzer.model_name if service_instance else None,
        "har_model": service_instance.activity_analyzer.har_model_name if service_instance else None,
    }


@app.get("/api/memory")
def get_object_memory(session_id: str = "default"):
    """Return remembered personal and scene objects for a session."""
    svc = get_service()
    return {
        "session_id": session_id,
        "object_memory": svc.conversation.get_object_memory(session_id),
    }


@app.post("/api/detect")
async def detect_objects(
    file: UploadFile = File(...),
    session_id: str = Form("default"),
):
    """Process a live camera frame for objects, colors, pose activities, and movement."""
    svc = get_service()
    image_bytes = await file.read()
    try:
        return svc.process_frame(image_bytes=image_bytes, session_id=session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ocr")
async def read_text_from_frame(
    file: UploadFile = File(...),
):
    """Run OCR directly on an uploaded camera frame."""
    svc = get_service()
    image_bytes = await file.read()
    try:
        raw_frame = svc.object_detector.decode_image(image_bytes)
        frame = svc.object_detector.preprocess_frame(raw_frame)
        return svc.ocr_reader.read_text(frame)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ask")
def ask_riya(payload: AskRequest):
    """Answer user questions naturally using latest visual observations, OCR, and dialogue context."""
    svc = get_service()
    return svc.ask(
        question=payload.question,
        session_id=payload.session_id,
        camera_active=payload.camera_active,
    )


@app.post("/api/reset")
def reset_session(payload: ResetRequest):
    """Clear stored visual and conversation state when the camera stops."""
    svc = get_service()
    svc.reset(payload.session_id, clear_memory=payload.clear_memory)
    return {"status": "reset", "session_id": payload.session_id}
