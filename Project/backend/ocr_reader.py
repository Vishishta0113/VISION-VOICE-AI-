"""
OCR module for reading visible text from calendars, books, printed pages,
notices, and signboards using OpenCV preprocessing and RapidOCR.
"""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR


MONTH_NAMES = {
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "jan",
    "feb",
    "mar",
    "apr",
    "jun",
    "jul",
    "aug",
    "sep",
    "sept",
    "oct",
    "nov",
    "dec",
}


class OCRReader:
    """Extracts and validates readable text from live camera frames."""

    def __init__(self, min_confidence: float = 0.55):
        self.engine = RapidOCR()
        self.min_confidence = min_confidence

    @staticmethod
    def _prepare_variants(frame: np.ndarray) -> list[np.ndarray]:
        """Create clear image variants using OpenCV to improve OCR legibility."""
        variants = [frame]

        # Upscale smaller frames slightly if text may be small
        h, w = frame.shape[:2]
        if max(h, w) < 900:
            upscaled = cv2.resize(frame, (int(w * 1.35), int(h * 1.35)), interpolation=cv2.INTER_CUBIC)
            variants.append(upscaled)
        else:
            # Sharpened high-contrast variant
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = cv2.cvtColor(cv2.merge((clahe.apply(l_chan), a_chan, b_chan)), cv2.COLOR_LAB2BGR)
            variants.append(enhanced)

        return variants

    @staticmethod
    def _is_meaningful_line(text: str) -> bool:
        """Reject isolated punctuation or single-character OCR noise."""
        cleaned = text.strip()
        if len(cleaned) < 2:
            return False
        alnum_count = sum(1 for ch in cleaned if ch.isalnum())
        return alnum_count >= 2

    def read_text(self, frame: np.ndarray) -> dict[str, Any]:
        """
        Run OCR on the provided BGR frame and return verified lines,
        combined text, calendar metadata if detected, and clarity flag.
        """
        if frame is None or frame.size == 0 or float(frame.mean()) < 10.0:
            return {
                "readable": False,
                "lines": [],
                "full_text": "",
                "is_calendar": False,
                "calendar_summary": None,
            }

        best_lines: list[str] = []
        best_score = 0.0

        for img_variant in self._prepare_variants(frame):
            result, _ = self.engine(img_variant)
            if not result:
                continue

            accepted: list[str] = []
            confs: list[float] = []
            for item in result:
                # RapidOCR returns [box, text, confidence]
                if len(item) < 3:
                    continue
                text = str(item[1]).strip()
                conf = float(item[2])
                if conf >= self.min_confidence and self._is_meaningful_line(text):
                    accepted.append(text)
                    confs.append(conf)

            score = sum(confs) if confs else 0.0
            if len(accepted) > len(best_lines) or (
                len(accepted) == len(best_lines) and score > best_score
            ):
                best_lines = accepted
                best_score = score

            # Stop immediately on pass 1 if readable text is already extracted
            if len(best_lines) >= 1:
                break

        if not best_lines:
            return {
                "readable": False,
                "lines": [],
                "full_text": "",
                "is_calendar": False,
                "calendar_summary": None,
            }

        full_text = " ".join(best_lines)
        lower_tokens = set(re.findall(r"[a-z]+", full_text.lower()))
        years = re.findall(r"\b(?:19|20)\d{2}\b", full_text)
        months_found = [m for m in MONTH_NAMES if m in lower_tokens]
        day_numbers = re.findall(r"\b(?:[1-9]|[12]\d|3[01])\b", full_text)

        is_calendar = bool(months_found and (years or len(day_numbers) >= 4))
        calendar_summary = None
        if is_calendar:
            month_str = months_found[0].capitalize()
            year_str = f" {years[0]}" if years else ""
            calendar_summary = f"{month_str}{year_str}"

        return {
            "readable": True,
            "lines": best_lines[:15],
            "full_text": full_text[:600],
            "is_calendar": is_calendar,
            "calendar_summary": calendar_summary,
        }
