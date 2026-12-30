from __future__ import annotations

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse
import json
from pathlib import Path
from collections import defaultdict, Counter

import cv2
import numpy as np
from tqdm import tqdm
from deepface import DeepFace
from sqlalchemy.orm import Session
from dotenv import load_dotenv

from src.db import get_session
from src.tracker import PersonTracker, center_dist, iou, size_similarity
from src.models import City, Video, Frame, Face, CityEmotionSummary, TimeEmotionSummary
from src.utils import ensure_dir, timestamp_ms

load_dotenv()

ANALYSIS_PROFILES = {
    "city": {
        "MIN_FACE_SIZE_PX": 20,
        "MIN_FACE_AREA": 360,
        "MIN_FACE_RATIO": 0.45,
        "MAX_FACE_RATIO": 1.95,
        "MAX_FACE_REGION_RATIO": 0.55,

        "EDGE_MARGIN": 6,
        "TOP_REGION_BLOCK": False,
        "MIN_DOMINANT_SCORE": 26.0,

        "TRACKER_MAX_AGE": 28,
        "TRACKER_MIN_HITS": 2,
        "IOU_THRESHOLD": 0.06,
        "DIST_THRESHOLD": 120,

        "MIN_DRAW_HITS": 2,
        "MIN_DRAW_FACE_SIZE": 18,

        "DETECTOR": "retinaface",
        "BLUR_THRESHOLD": 12.0,
        "SKIN_TONE_CHECK": True,
        "MIN_SKIN_RATIO": 0.04,

        "CONFIRM_MIN_HITS": 2,
        "MIN_EMOTION_SAMPLES": 2,
        "FRAME_STEP_DEFAULT": 0.10,

        "MASK_LOW": 0.35,
        "MASK_HIGH": 0.78,
        "MIN_MASK_FACE_PX": 36,
        "MIN_FACEDET_CONF": 0.88,

        "MIN_EMBED_FACE_PX": 52,
        "MIN_EMOTION_FACE_PX": 36,
        "MIN_STABLE_TRACK_HITS_FOR_EMOTION": 2,

        "MIN_DRAW_EMOTION_SAMPLES": 2,
        "MIN_FINAL_EMOTION_SAMPLES": 2,
        "MIN_FINAL_SAFE_EMOTION_HITS": 2,

        "STRICT_UNMASKED_SCORE_MAX": 0.26,
        "MIN_LOWER_FACE_SKIN_RATIO": 0.025,
        "MAX_OCCLUSION_FOR_EMOTION": 0.82,

        "MODEL_MIN_FACE_SIDE": 160,

        "ALLOW_UNKNOWN_RECOVERY": True,
        "RECOVER_UNKNOWN_VISIBLE_OCCLUSION": 0.55,
        "FORCE_MASKED_OCCLUSION": 0.88,
        "RECOVERED_MASK_SCORE": 0.12,
    },

    "city_dense": {
        "MIN_FACE_SIZE_PX": 18,
        "MIN_FACE_AREA": 300,
        "MIN_FACE_RATIO": 0.42,
        "MAX_FACE_RATIO": 2.05,
        "MAX_FACE_REGION_RATIO": 0.58,

        "EDGE_MARGIN": 4,
        "TOP_REGION_BLOCK": False,
        "MIN_DOMINANT_SCORE": 22.0,

        "TRACKER_MAX_AGE": 30,
        "TRACKER_MIN_HITS": 2,
        "IOU_THRESHOLD": 0.05,
        "DIST_THRESHOLD": 115,

        "MIN_DRAW_HITS": 2,
        "MIN_DRAW_FACE_SIZE": 14,

        "DETECTOR": "retinaface",
        "BLUR_THRESHOLD": 8.0,
        "SKIN_TONE_CHECK": True,
        "MIN_SKIN_RATIO": 0.035,

        "CONFIRM_MIN_HITS": 2,
        "MIN_EMOTION_SAMPLES": 2,
        "FRAME_STEP_DEFAULT": 0.08,

        "MASK_LOW": 0.35,
        "MASK_HIGH": 0.78,
        "MIN_MASK_FACE_PX": 42,
        "MIN_FACEDET_CONF": 0.86,

        "MIN_EMBED_FACE_PX": 48,
        "MIN_EMOTION_FACE_PX": 44,
        "MIN_STABLE_TRACK_HITS_FOR_EMOTION": 2,

        "MIN_DRAW_EMOTION_SAMPLES": 2,
        "MIN_FINAL_EMOTION_SAMPLES": 2,
        "MIN_FINAL_SAFE_EMOTION_HITS": 2,

        "STRICT_UNMASKED_SCORE_MAX": 0.24,
        "MIN_LOWER_FACE_SKIN_RATIO": 0.04,
        "MAX_OCCLUSION_FOR_EMOTION": 0.84,

        "MODEL_MIN_FACE_SIDE": 160,

        "ALLOW_UNKNOWN_RECOVERY": True,
        "RECOVER_UNKNOWN_VISIBLE_OCCLUSION": 0.58,
        "FORCE_MASKED_OCCLUSION": 0.88,
        "RECOVERED_MASK_SCORE": 0.12,
    },

    "generic_video": {
        "MIN_FACE_SIZE_PX": 8,
        "MIN_FACE_AREA": 48,
        "MIN_FACE_RATIO": 0.35,
        "MAX_FACE_RATIO": 2.40,
        "MAX_FACE_REGION_RATIO": 0.60,

        "EDGE_MARGIN": 0,
        "TOP_REGION_BLOCK": False,
        "MIN_DOMINANT_SCORE": 18.0,

        "TRACKER_MAX_AGE": 24,
        "TRACKER_MIN_HITS": 2,
        "IOU_THRESHOLD": 0.05,
        "DIST_THRESHOLD": 130,

        "MIN_DRAW_HITS": 1,
        "MIN_DRAW_FACE_SIZE": 8,

        "DETECTOR": "retinaface",
        "BLUR_THRESHOLD": 0.0,
        "SKIN_TONE_CHECK": False,
        "MIN_SKIN_RATIO": 0.00,

        "CONFIRM_MIN_HITS": 2,
        "MIN_EMOTION_SAMPLES": 1,
        "FRAME_STEP_DEFAULT": 0.10,

        "MASK_LOW": 0.34,
        "MASK_HIGH": 0.78,
        "MIN_MASK_FACE_PX": 8,
        "MIN_FACEDET_CONF": 0.0,

        "MIN_EMBED_FACE_PX": 1,
        "MIN_EMOTION_FACE_PX": 1,
        "MIN_STABLE_TRACK_HITS_FOR_EMOTION": 2,

        "MIN_DRAW_EMOTION_SAMPLES": 1,
        "MIN_FINAL_EMOTION_SAMPLES": 1,
        "MIN_FINAL_SAFE_EMOTION_HITS": 1,

        "STRICT_UNMASKED_SCORE_MAX": 0.90,
        "MIN_LOWER_FACE_SKIN_RATIO": 0.00,
        "MAX_OCCLUSION_FOR_EMOTION": 0.99,

        "MODEL_MIN_FACE_SIDE": 224,

        "ALLOW_STATIC_PEOPLE": True,
        "PUBLISH_STATIC_PEOPLE": True,
        "GENERIC_BYPASS_MASK_AND_LOWER_FACE": True,
        "GENERIC_SKIP_LOWER_FACE_OCCLUSION": True,
        "GENERIC_ALLOW_EMOTION_WITHOUT_EMBEDDING": True,
        "GENERIC_RECOVER_UNKNOWN_AS_UNMASKED": True,
    },

    "realtime": {
        "MIN_FACE_SIZE_PX": 26,
        "MIN_FACE_AREA": 520,
        "MIN_FACE_RATIO": 0.50,
        "MAX_FACE_RATIO": 1.80,
        "MAX_FACE_REGION_RATIO": 0.55,

        "EDGE_MARGIN": 8,
        "TOP_REGION_BLOCK": False,
        "MIN_DOMINANT_SCORE": 32.0,

        "TRACKER_MAX_AGE": 12,
        "TRACKER_MIN_HITS": 2,
        "IOU_THRESHOLD": 0.08,
        "DIST_THRESHOLD": 105,

        "MIN_DRAW_HITS": 2,
        "MIN_DRAW_FACE_SIZE": 26,

        "DETECTOR": "retinaface",
        "BLUR_THRESHOLD": 18.0,
        "SKIN_TONE_CHECK": True,
        "MIN_SKIN_RATIO": 0.05,

        "CONFIRM_MIN_HITS": 2,
        "MIN_EMOTION_SAMPLES": 2,
        "FRAME_STEP_DEFAULT": 0.08,

        "MASK_LOW": 0.34,
        "MASK_HIGH": 0.78,
        "MIN_MASK_FACE_PX": 52,
        "MIN_FACEDET_CONF": 0.90,

        "MIN_EMBED_FACE_PX": 56,
        "MIN_EMOTION_FACE_PX": 52,
        "MIN_STABLE_TRACK_HITS_FOR_EMOTION": 3,

        "MIN_DRAW_EMOTION_SAMPLES": 2,
        "MIN_FINAL_EMOTION_SAMPLES": 2,
        "MIN_FINAL_SAFE_EMOTION_HITS": 1,

        "STRICT_UNMASKED_SCORE_MAX": 0.23,
        "MIN_LOWER_FACE_SKIN_RATIO": 0.04,
    },

    "test": {
        "MIN_FACE_SIZE_PX": 15,
        "MIN_FACE_AREA": 225,
        "MIN_FACE_RATIO": 0.30,
        "MAX_FACE_RATIO": 3.20,
        "MAX_FACE_REGION_RATIO": 0.60,

        "EDGE_MARGIN": 0,
        "TOP_REGION_BLOCK": False,
        "MIN_DOMINANT_SCORE": 15.0,

        "TRACKER_MAX_AGE": 30,
        "TRACKER_MIN_HITS": 2,
        "IOU_THRESHOLD": 0.05,
        "DIST_THRESHOLD": 150,

        "MIN_DRAW_HITS": 1,
        "MIN_DRAW_FACE_SIZE": 15,

        "DETECTOR": "mtcnn",
        "BLUR_THRESHOLD": 0.0,
        "SKIN_TONE_CHECK": False,
        "MIN_SKIN_RATIO": 0.0,

        "CONFIRM_MIN_HITS": 2,
        "MIN_EMOTION_SAMPLES": 1,
        "FRAME_STEP_DEFAULT": 0.10,

        "MASK_LOW": 0.35,
        "MASK_HIGH": 0.78,
        "MIN_MASK_FACE_PX": 40,
        "MIN_FACEDET_CONF": 0.70,

        "MIN_EMBED_FACE_PX": 44,
        "MIN_EMOTION_FACE_PX": 40,
        "MIN_STABLE_TRACK_HITS_FOR_EMOTION": 3,

        "MIN_DRAW_EMOTION_SAMPLES": 2,
        "MIN_FINAL_EMOTION_SAMPLES": 1,
        "MIN_FINAL_SAFE_EMOTION_HITS": 1,

        "STRICT_UNMASKED_SCORE_MAX": 0.22,
        "MIN_LOWER_FACE_SKIN_RATIO": 0.10,
    },

    "city_legacy_dense": {
    "MIN_FACE_SIZE_PX": 14,
    "MIN_FACE_AREA": 160,
    "MIN_FACE_RATIO": 0.35,
    "MAX_FACE_RATIO": 2.40,
    "MAX_FACE_REGION_RATIO": 0.65,

    "EDGE_MARGIN": 2,
    "TOP_REGION_BLOCK": False,
    "MIN_DOMINANT_SCORE": 18.0,

    "TRACKER_MAX_AGE": 35,
    "TRACKER_MIN_HITS": 1,
    "IOU_THRESHOLD": 0.04,
    "DIST_THRESHOLD": 145,

    "MIN_DRAW_HITS": 1,
    "MIN_DRAW_FACE_SIZE": 12,

    "DETECTOR": "retinaface",
    "BLUR_THRESHOLD": 3.0,
    "SKIN_TONE_CHECK": False,
    "MIN_SKIN_RATIO": 0.0,

    "CONFIRM_MIN_HITS": 1,
    "MIN_EMOTION_SAMPLES": 1,
    "FRAME_STEP_DEFAULT": 0.15,

    "MASK_LOW": 0.35,
    "MASK_HIGH": 0.90,
    "MIN_MASK_FACE_PX": 32,
    "MIN_FACEDET_CONF": 0.65,

    "MIN_EMBED_FACE_PX": 36,
    "MIN_EMOTION_FACE_PX": 30,
    "MIN_STABLE_TRACK_HITS_FOR_EMOTION": 1,

    "MIN_DRAW_EMOTION_SAMPLES": 1,
    "MIN_FINAL_EMOTION_SAMPLES": 1,
    "MIN_FINAL_SAFE_EMOTION_HITS": 1,

    "STRICT_UNMASKED_SCORE_MAX": 0.55,
    "MIN_LOWER_FACE_SKIN_RATIO": 0.0,
    "MAX_OCCLUSION_FOR_EMOTION": 0.95,

    "MODEL_MIN_FACE_SIDE": 160,

    "ALLOW_UNKNOWN_RECOVERY": True,
    "RECOVER_UNKNOWN_VISIBLE_OCCLUSION": 0.75,
    "FORCE_MASKED_OCCLUSION": 0.98,
    "RECOVERED_MASK_SCORE": 0.18,
}
}


def get_profile_settings(profile_name: str) -> dict:
    return ANALYSIS_PROFILES.get(profile_name, ANALYSIS_PROFILES["city"])


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def is_sharp_enough(crop: np.ndarray, threshold: float) -> bool:
    if threshold <= 0:
        return True
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) >= threshold


def upscale_for_model(crop: np.ndarray, min_side: int = 96) -> np.ndarray:
    """Small faces are upscaled before DeepFace emotion/embedding.
    This is especially important for workshop/user-upload videos."""
    try:
        h, w = crop.shape[:2]
        if h <= 0 or w <= 0:
            return crop
        scale = max(1.0, float(min_side) / float(min(h, w)))
        if scale <= 1.05:
            return crop
        return cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    except Exception:
        return crop


def has_skin_tone(crop: np.ndarray, min_ratio: float) -> bool:
    if min_ratio <= 0:
        return True
    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    mask = (
        (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127) &
        (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173)
    )
    return float(mask.sum()) / max(mask.size, 1) >= min_ratio


def is_valid_face_region(x, y, w, h, fw, fh, s) -> tuple[bool, str]:
    if w < s["MIN_FACE_SIZE_PX"] or h < s["MIN_FACE_SIZE_PX"]:
        return False, "too_small"
    area = w * h
    if area < s["MIN_FACE_AREA"]:
        return False, "too_small_area"
    ratio = w / max(1.0, h)
    if ratio < s["MIN_FACE_RATIO"] or ratio > s["MAX_FACE_RATIO"]:
        return False, "bad_ratio"
    max_region = float(s.get("MAX_FACE_REGION_RATIO", 0.34))
    if w > fw * max_region or h > fh * max_region:
        return False, "too_large_region"
    m = s["EDGE_MARGIN"]
    if m > 0 and (x <= m or y <= m or x + w >= fw - m or y + h >= fh - m):
        return False, "edge_face"
    return True, ""


def should_draw_track(tr, s: dict) -> bool:
    if tr.hit_count < s["MIN_DRAW_HITS"]:
        return False
    if tr.w < s["MIN_DRAW_FACE_SIZE"] or tr.h < s["MIN_DRAW_FACE_SIZE"]:
        return False
    ratio = tr.w / max(1.0, tr.h)
    if ratio < s["MIN_FACE_RATIO"] or ratio > s["MAX_FACE_RATIO"]:
        return False
    if tr.w * tr.h < s["MIN_FACE_AREA"]:
        return False
    return True


def compute_mask_state(crop: np.ndarray, det_conf: float, s: dict) -> tuple[str, float]:
    try:
        h, w = crop.shape[:2]

        if h < s["MIN_MASK_FACE_PX"] or w < s["MIN_MASK_FACE_PX"]:
            return "unknown", 0.50

        if det_conf < s["MIN_FACEDET_CONF"]:
            return "unknown", 0.50

        lower = crop[h // 2 :, :]
        gray = cv2.cvtColor(lower, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(lower, cv2.COLOR_BGR2YCrCb)

        tex = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        edges = cv2.Canny(gray, 60, 140)
        edge_ratio = float((edges > 0).sum()) / max(edges.size, 1)

        skin_mask = (
            (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127) &
            (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173)
        )
        skin_ratio = float(skin_mask.sum()) / max(skin_mask.size, 1)

        sat_mean = float(np.mean(hsv[:, :, 1]))
        sat_std = float(np.std(hsv[:, :, 1]))
        val_mean = float(np.mean(hsv[:, :, 2]))
        val_std = float(np.std(hsv[:, :, 2]))

        uniform_score = 1.0 if (sat_std < 20 and val_std < 28) else 0.0
        low_texture_score = 1.0 if tex < 10 else 0.0
        low_skin_score = 1.0 if skin_ratio < 0.08 else 0.0
        low_edge_score = 1.0 if edge_ratio < 0.018 else 0.0

        white_mask_score = 1.0 if (val_mean > 160 and sat_mean < 30 and sat_std < 18) else 0.0
        dark_mask_score = 1.0 if (val_mean < 85 and sat_mean < 40 and tex < 12 and skin_ratio < 0.06) else 0.0

        score = (
            0.22 * uniform_score +
            0.18 * low_texture_score +
            0.22 * low_skin_score +
            0.18 * low_edge_score +
            0.10 * white_mask_score +
            0.10 * dark_mask_score
        )

        if skin_ratio > 0.18 and edge_ratio > 0.025 and tex > 18:
            score *= 0.35

        if score >= s["MASK_HIGH"]:
            return "masked", float(score)
        if score <= s["MASK_LOW"]:
            return "unmasked", float(score)
        return "unknown", float(score)

    except Exception:
        return "unknown", 0.50


def compute_lower_face_occlusion(crop: np.ndarray) -> dict:
    try:
        h, w = crop.shape[:2]
        lower = crop[int(h * 0.52):, :]
        if lower.size == 0:
            return {"score": 1.0, "skin_ratio": 0.0, "edge_ratio": 0.0, "mouth_edge_ratio": 0.0}

        gray = cv2.cvtColor(lower, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(lower, cv2.COLOR_BGR2YCrCb)
        skin_mask = (
            (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127) &
            (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173)
        )
        skin_ratio = float(skin_mask.sum()) / max(skin_mask.size, 1)
        edge_ratio = float((cv2.Canny(gray, 60, 140) > 0).sum()) / max(gray.size, 1)
        tex = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sat_std = float(np.std(hsv[:, :, 1]))
        val_std = float(np.std(hsv[:, :, 2]))
        sat_mean = float(np.mean(hsv[:, :, 1]))
        val_mean = float(np.mean(hsv[:, :, 2]))

        mx1, mx2 = int(lower.shape[1] * 0.20), int(lower.shape[1] * 0.80)
        my1, my2 = int(lower.shape[0] * 0.22), int(lower.shape[0] * 0.78)
        mouth_band = lower[my1:my2, mx1:mx2]
        if mouth_band.size == 0:
            mouth_edge_ratio = 0.0
            mouth_tex = 0.0
        else:
            mouth_gray = cv2.cvtColor(mouth_band, cv2.COLOR_BGR2GRAY)
            mouth_edge_ratio = float((cv2.Canny(mouth_gray, 50, 130) > 0).sum()) / max(mouth_gray.size, 1)
            mouth_tex = float(cv2.Laplacian(mouth_gray, cv2.CV_64F).var())

        score = 0.0
        if skin_ratio < 0.070:
            score += 0.32
        if edge_ratio < 0.014:
            score += 0.18
        if mouth_edge_ratio < 0.016:
            score += 0.22
        if mouth_tex < 9.0:
            score += 0.14
        if sat_std < 18 and val_std < 24:
            score += 0.08
        if val_mean > 160 and sat_mean < 34:
            score += 0.10
        if val_mean < 85 and sat_mean < 42 and tex < 12:
            score += 0.08

        if skin_ratio > 0.18 and edge_ratio > 0.020 and mouth_edge_ratio > 0.020 and mouth_tex > 16:
            score *= 0.45

        return {
            "score": float(np.clip(score, 0.0, 1.0)),
            "skin_ratio": skin_ratio,
            "edge_ratio": edge_ratio,
            "mouth_edge_ratio": mouth_edge_ratio,
            "mouth_tex": mouth_tex,
        }
    except Exception:
        return {"score": 1.0, "skin_ratio": 0.0, "edge_ratio": 0.0, "mouth_edge_ratio": 0.0, "mouth_tex": 0.0}


def resolve_effective_mask_state(crop: np.ndarray, mask_state: str, mask_score: float, s: dict) -> tuple[str, float, dict]:
    occ = compute_lower_face_occlusion(crop)
    score = float(occ.get("score", 1.0))
    skin_ratio = float(occ.get("skin_ratio", 0.0))
    mouth_edge_ratio = float(occ.get("mouth_edge_ratio", 0.0))
    eff_state = str(mask_state)
    eff_score = float(mask_score)
    profile = str(s.get("PROFILE_NAME", "city"))

    if profile in ("city", "city_dense"):
        if score >= float(s.get("FORCE_MASKED_OCCLUSION", 0.50)) or (skin_ratio < 0.09 and mouth_edge_ratio < 0.020):
            eff_state = "masked"
            eff_score = max(eff_score, 0.90)
        elif (
            bool(s.get("ALLOW_UNKNOWN_RECOVERY", False))
            and eff_state == "unknown"
            and score <= float(s.get("RECOVER_UNKNOWN_VISIBLE_OCCLUSION", 0.10))
            and skin_ratio >= float(s.get("MIN_LOWER_FACE_SKIN_RATIO", 0.10))
            and mouth_edge_ratio >= 0.020
        ):
            eff_state = "unmasked"
            eff_score = min(eff_score, float(s.get("RECOVERED_MASK_SCORE", 0.14)))
    else:
        if score >= float(s.get("FORCE_MASKED_OCCLUSION", 0.54)):
            eff_state = "masked"
            eff_score = max(eff_score, 0.85)
        elif (
            bool(s.get("ALLOW_UNKNOWN_RECOVERY", False))
            and eff_state == "unknown"
            and score <= float(s.get("RECOVER_UNKNOWN_VISIBLE_OCCLUSION", 0.20))
        ):
            eff_state = "unmasked"
            eff_score = min(eff_score, float(s.get("RECOVERED_MASK_SCORE", 0.16)))

    return eff_state, eff_score, occ


def is_emotion_safe_face(crop: np.ndarray, mask_state: str, mask_score: float, s: dict) -> bool:
    profile = str(s.get("PROFILE_NAME", "city"))
    # FINAL WORKSHOP FIX: generic/user-upload videos are not mask-heavy city CCTV.
    # Do not let the lower-face/mask heuristic block all expressive close-up faces.
    if profile in ("generic_video", "test") and bool(s.get("GENERIC_BYPASS_MASK_AND_LOWER_FACE", True)):
        try:
            h, w = crop.shape[:2]
            return h >= int(s.get("MIN_EMOTION_FACE_PX", 1)) and w >= int(s.get("MIN_EMOTION_FACE_PX", 1))
        except Exception:
            return True
    if mask_state != "unmasked":
        return False
    profile = str(s.get("PROFILE_NAME", "city"))
    max_mask_score = float(s.get("STRICT_UNMASKED_SCORE_MAX", 0.20))
    min_mouth_edge = 0.018 if profile in ("city", "city_dense") else 0.004
    max_occ = 0.22 if profile in ("city", "city_dense") else float(s.get("MAX_OCCLUSION_FOR_EMOTION", 0.62))
    if float(mask_score) > max_mask_score:
        return False
    try:
        h, w = crop.shape[:2]
        if h < s["MIN_EMOTION_FACE_PX"] or w < s["MIN_EMOTION_FACE_PX"]:
            return False
        occ = compute_lower_face_occlusion(crop)

        # FINAL FIX: generic/workshop videos should not be blocked by the
        # city-video lower-face mask heuristic. These videos are close-up and
        # intentionally expressive, so we keep basic size + unmasked checks only.
        if profile in ("generic_video", "test") and bool(s.get("GENERIC_SKIP_LOWER_FACE_OCCLUSION", True)):
            return True

        if float(occ.get("score", 1.0)) > max_occ:
            return False
        if profile in ("city", "city_dense"):
            if float(occ.get("skin_ratio", 0.0)) < float(s.get("MIN_LOWER_FACE_SKIN_RATIO", 0.08)):
                return False
            if float(occ.get("mouth_edge_ratio", 0.0)) < min_mouth_edge:
                return False
        else:
            # Generic/workshop mode: do NOT use lower-face occlusion as a hard gate.
            # Workshop/user videos contain intentional expressions; the previous hard
            # lower-face gate blocked almost every face as unsafe_lower_face_for_emotion.
            if bool(s.get("GENERIC_SKIP_LOWER_FACE_OCCLUSION", False)):
                return True
            if float(occ.get("score", 1.0)) > float(s.get("MAX_OCCLUSION_FOR_EMOTION", 0.99)):
                return False
        return True
    except Exception:
        # City videos stay conservative; generic videos should not collapse to zero.
        return profile in ("generic_video", "test")


def compute_face_embedding(crop: np.ndarray, s: dict) -> np.ndarray | None:
    try:
        h, w = crop.shape[:2]
        if h < s["MIN_EMBED_FACE_PX"] or w < s["MIN_EMBED_FACE_PX"]:
            return None

        model_crop = upscale_for_model(crop, min_side=int(s.get("MODEL_MIN_FACE_SIDE", 96)))
        reps = DeepFace.represent(
            img_path=model_crop,
            model_name="Facenet512",
            detector_backend="skip",
            enforce_detection=False,
        )

        if isinstance(reps, list) and len(reps) > 0:
            item = reps[0]
            if isinstance(item, dict) and "embedding" in item:
                return np.asarray(item["embedding"], dtype=np.float32)
            if isinstance(item, (list, tuple, np.ndarray)):
                return np.asarray(item, dtype=np.float32)

        if isinstance(reps, dict) and "embedding" in reps:
            return np.asarray(reps["embedding"], dtype=np.float32)

        return None
    except Exception:
        return None


def is_poster_like_face(crop: np.ndarray) -> bool:
    try:
        h, w = crop.shape[:2]
        if h < 30 or w < 30:
            return False

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        sat_std = float(np.std(hsv[:, :, 1]))
        val_std = float(np.std(hsv[:, :, 2]))

        basic_poster = lap_var < 12 and sat_std < 18 and val_std < 24

        freq_poster = False
        if h >= 48 and w >= 48:
            try:
                dft = np.fft.fft2(gray.astype(np.float32))
                dft_shift = np.fft.fftshift(dft)
                magnitude = np.log(np.abs(dft_shift) + 1)
                cy, cx = h // 2, w // 2
                r = min(cy, cx) // 3
                low_freq = float(np.mean(magnitude[cy-r:cy+r, cx-r:cx+r]))
                high_freq = float(np.mean(
                    np.concatenate([
                        magnitude[:r, :].flatten(),
                        magnitude[-r:, :].flatten(),
                    ])
                ))
                if low_freq > 0:
                    freq_ratio = high_freq / low_freq
                    freq_poster = freq_ratio < 0.12 and lap_var < 20
            except Exception:
                pass

        b, g, r = cv2.split(crop)
        channel_var = float(np.std([np.mean(b), np.mean(g), np.mean(r)]))
        low_channel_diversity = channel_var < 8.0

        return basic_poster or freq_poster or (lap_var < 18 and low_channel_diversity and val_std < 30)

    except Exception:
        return False


EMOTION_COLORS = {
    "happy": (0, 220, 80),
    "angry": (0, 0, 220),
    "neutral": (200, 200, 200),
    "sad": (200, 150, 0),
    "surprise": (220, 0, 220),
    "fear": (0, 128, 255),
    "disgust": (150, 50, 200),
    "unknown": (160, 160, 160),
    "masked": (120, 120, 120),
    "poster": (80, 80, 80),
}

def anonymize_face_region(frame, x, y, w, h, mode="mosaic"):
    H, W = frame.shape[:2]

    pad = int(max(w, h) * 0.15)

    x1 = max(0, int(x - pad))
    y1 = max(0, int(y - pad))
    x2 = min(W, int(x + w + pad))
    y2 = min(H, int(y + h + pad))

    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return frame

    if mode == "blur":
        k = max(15, ((min(w, h) // 2) * 2 + 1))
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(
            roi,
            (k, k),
            0
        )
    else:
        small = cv2.resize(
            roi,
            (12, 12),
            interpolation=cv2.INTER_LINEAR
        )

        mosaic = cv2.resize(
            small,
            (x2 - x1, y2 - y1),
            interpolation=cv2.INTER_NEAREST
        )

        frame[y1:y2, x1:x2] = mosaic

    return frame


def decide_public_emotion(tr, profile: str = "city") -> tuple[str, float, float]:
    """Single source of truth for both video labels and JSON export.

    Returns (label, score, confidence_margin).
    The goal is not to force an emotion for every face; it is to publish
    only stable, defensible emotions.
    """
    if (
        getattr(tr, "is_masked", False)
        or getattr(tr, "is_poster_like", False)
        or (getattr(tr, "is_static_suspect", False) and not getattr(tr, "allow_static_people", False))
        or getattr(tr, "mask_state", "unknown") != "unmasked"
    ):
        return "unknown", 0.0, 0.0

    samples = int(tr.emotion_sample_count())
    safe_hits = int(getattr(tr, "safe_emotion_hits", 0))
    emb = int(getattr(tr, "embedding_count", 0))

    min_samples = 1 if profile in ("generic_video", "test") else 3
    min_emb = 0 if profile in ("generic_video", "test") else 2
    if samples < min_samples or safe_hits < min_samples or emb < min_emb:
        return "unknown", 0.0, 0.0

    summary = tr.get_recent_emotion_summary(window=10) if profile in ("generic_video", "test") and hasattr(tr, "get_recent_emotion_summary") else tr.get_emotion_summary()
    labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    scores = {l: float(summary.get(l, 0.0)) for l in labels}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top, top_score = ranked[0]
    second, second_score = ranked[1]
    margin = top_score - second_score

    # If the model is unsure, do not publish a dramatic emotion.
    # For presentation reliability: low-margin results become neutral only
    # when neutral is clearly present; otherwise they become unknown.
    if margin < 12.0:
        # Very close scores are not reliable enough for a public label.
        # Keep neutral only when it is clearly dominant, not tied with sad/angry.
        if top == "neutral" and scores["neutral"] >= 65.0:
            return "neutral", scores["neutral"], margin
        return "unknown", top_score, margin

    # Negative classes are the most unstable in DeepFace on street footage.
    # Publish them only when they are clearly dominant.
    if top in ("angry", "fear", "sad", "disgust"):
        required_score = 58.0 if profile in ("city", "city_dense") else 50.0
        required_margin = 14.0 if profile in ("city", "city_dense") else 10.0
        if top_score < required_score or margin < required_margin:
            if scores["neutral"] >= 30.0:
                return "neutral", scores["neutral"], margin
            return "unknown", top_score, margin

    if top == "happy" and top_score < 45.0 and margin < 12.0:
        if scores["neutral"] >= 30.0:
            return "neutral", scores["neutral"], margin
        return "unknown", top_score, margin

    if top == "neutral" and top_score < 35.0:
        return "unknown", top_score, margin

    return top, top_score, margin


def is_publishable_track(tr, settings: dict) -> bool:
    profile = str(settings.get("PROFILE_NAME", "city"))
    label, _, _ = decide_public_emotion(tr, profile)
    if label == "unknown":
        return False
    if tr.hit_count < settings.get("CONFIRM_MIN_HITS", 2):
        return False
    if tr.w < settings["MIN_FACE_SIZE_PX"] or tr.h < settings["MIN_FACE_SIZE_PX"]:
        return False
    ratio = tr.w / max(1.0, tr.h)
    if ratio < settings["MIN_FACE_RATIO"] or ratio > settings["MAX_FACE_RATIO"]:
        return False
    return True


class TrackDrawState:
    def draw(self, frame, active_tracks, settings: dict):
        for tr in active_tracks:
            if tr.age > 0:
                continue
            if not should_draw_track(tr, settings):
                continue
            if getattr(tr, "is_poster_like", False) or (getattr(tr, "is_static_suspect", False) and not getattr(tr, "allow_static_people", False)):
                continue

            state = getattr(tr, "mask_state", "unknown")

            if state == "masked":
                label = f"#{tr.display_id or tr.track_id} Masked"
                color = EMOTION_COLORS["masked"]
            elif state == "unknown":
                label = f"#{tr.display_id or tr.track_id} Tracking"
                color = EMOTION_COLORS["unknown"]
            else:
                min_draw_samples = settings.get("MIN_DRAW_EMOTION_SAMPLES", 2)
                min_safe_hits = max(1, min_draw_samples - 1)
                if (
                    tr.emotion_sample_count() < min_draw_samples
                    or tr.unmasked_streak < 2
                    or getattr(tr, "safe_emotion_hits", 0) < min_safe_hits
                ):
                    label = f"#{tr.display_id or tr.track_id} Tracking"
                    color = EMOTION_COLORS["unknown"]
                else:
                    profile = str(settings.get("PROFILE_NAME", "city"))
                    dom, score, margin = decide_public_emotion(tr, profile)
                    if dom == "unknown":
                        label = f"#{tr.display_id or tr.track_id} Tracking"
                        color = EMOTION_COLORS["unknown"]
                    else:
                        label = f"#{tr.display_id or tr.track_id} {dom.capitalize()} {score:.0f}%"
                        color = EMOTION_COLORS.get(dom, (180, 180, 180))

            frame = anonymize_face_region(
            frame,
            tr.x,
            tr.y,
            tr.w,
            tr.h,
            mode="mosaic"
            )

            _draw_box(frame, tr.x, tr.y, tr.w, tr.h, label, color)


# ---------------------------------------------------------------------------
# DB HELPERS
# ---------------------------------------------------------------------------

def get_or_create_city(db: Session, name: str):
    city = db.query(City).filter(City.name == name).first()
    if city:
        return city
    city = City(name=name)
    db.add(city)
    db.commit()
    db.refresh(city)
    return city


def build_person_level_summary(confirmed_tracks) -> dict:
    if not confirmed_tracks:
        return {
            "total_persons": 0,
            "dominant_emotion_counts": {},
            "avg_emotion_scores": {}
        }

    dominant_counts = defaultdict(int)
    emotion_score_lists = defaultdict(list)
    all_labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

    for track in confirmed_tracks:
        if (
            getattr(track, "is_masked", False)
            or getattr(track, "is_poster_like", False)
            or (getattr(track, "is_static_suspect", False) and not getattr(track, "allow_static_people", False))
            or getattr(track, "mask_state", "unknown") != "unmasked"
        ):
            continue

        summary = track.get_emotion_summary()
        dominant, _ = track.get_dominant_emotion()
        if dominant != "unknown":
            dominant_counts[dominant] += 1

        for label in all_labels:
            emotion_score_lists[label].append(float(summary.get(label, 0.0)))

    total = 0.0
    raw = {}
    for label in all_labels:
        vals = emotion_score_lists[label]
        v = sum(vals) / len(vals) if vals else 0.0
        raw[label] = v
        total += v

    return {
        "total_persons": len(confirmed_tracks),
        "dominant_emotion_counts": dict(dominant_counts),
        "avg_emotion_scores": {
            l: (raw[l] / total if total > 0 else 0.0) for l in all_labels
        },
    }

def summarize_city(db, city_name, run_tag, confirmed_tracks, filtered_out_count):
    profile = "city_legacy_dense"

    reliable_tracks, rejected_tracks = filter_reliable_city_tracks(
        confirmed_tracks,
        profile=profile
    )

    summary = build_person_level_summary(reliable_tracks)

    if summary["total_persons"] == 0:
        print(f"  [UYARI] {city_name}: Güvenilir kişi bulunamadı.")
        return

    s = summary["avg_emotion_scores"]

    db.add(CityEmotionSummary(
        city=city_name,
        total_faces=summary["total_persons"],
        unique_people=summary["total_persons"],
        filtered_out=filtered_out_count + len(rejected_tracks),
        angry=s.get("angry", 0),
        disgust=s.get("disgust", 0),
        fear=s.get("fear", 0),
        happy=s.get("happy", 0),
        sad=s.get("sad", 0),
        surprise=s.get("surprise", 0),
        neutral=s.get("neutral", 0),
        dominant_counts_json=json.dumps(summary["dominant_emotion_counts"]),
        run_tag=run_tag,
    ))

    db.commit()

    print(f"  [OK] {city_name}: {summary['total_persons']} güvenilir kişi özetlendi.")
    print(f"  [INFO] {city_name}: {len(rejected_tracks)} kişi güvenilirlik filtresinden çıkarıldı.")


def summarize_video_time_segment(db, city_name, video_id, time_period, run_tag, confirmed_tracks):
    profile = "city_legacy_dense"

    reliable_tracks, _ = filter_reliable_city_tracks(
        confirmed_tracks,
        profile=profile
    )

    summary = build_person_level_summary(reliable_tracks)

    if summary["total_persons"] == 0:
        return

    s = summary["avg_emotion_scores"]

    db.add(TimeEmotionSummary(
        city=city_name,
        video_id=video_id,
        time_period=time_period,
        segment_index=0,
        segment_start_s=0.0,
        segment_end_s=99999.0,
        total_faces=summary["total_persons"],
        happy=s.get("happy", 0),
        sad=s.get("sad", 0),
        angry=s.get("angry", 0),
        fear=s.get("fear", 0),
        disgust=s.get("disgust", 0),
        surprise=s.get("surprise", 0),
        neutral=s.get("neutral", 0),
        run_tag=run_tag,
    ))

    db.commit()


def analyze_face_crop(crop, min_side: int = 96) -> dict | None:
    try:
        model_crop = upscale_for_model(crop, min_side=min_side)
        result = DeepFace.analyze(
            model_crop,
            actions=["emotion"],
            detector_backend="skip",
            enforce_detection=True,
            silent=True,
        )
        return result[0] if isinstance(result, list) else result
    except Exception:
        return None


def extract_faces_from_frame(frame, detector_backend: str) -> list[dict]:
    try:
        faces = DeepFace.extract_faces(
            img_path=frame,
            detector_backend=detector_backend,
            enforce_detection=False,
            align=True,
        )
        return faces if isinstance(faces, list) else []
    except Exception:
        return []




# ---------------------------------------------------------------------------
# GENERIC / WORKSHOP HIGH-QUALITY ANALYSIS
# ---------------------------------------------------------------------------

def _generic_label_from_emotions(emotions: dict) -> tuple[str, float, float]:
    """Aggressive user-upload/workshop emotion decision.

    City videos stay conservative elsewhere, but generic/workshop videos are
    expected to show clear expressions. Therefore a strong raw DeepFace result
    is published directly instead of being pushed to neutral.
    """
    labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    scores = {l: float(emotions.get(l, 0.0)) for l in labels}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top, top_score = ranked[0]
    second, second_score = ranked[1]
    margin = float(top_score - second_score)

    # Strong emotion: publish it exactly as the model sees it.
    if top_score >= 55.0 and margin >= 15.0:
        return top, top_score, margin

    # Medium but still usable: publish it if it has a clear margin.
    if top_score >= 42.0 and margin >= 10.0:
        return top, top_score, margin

    # Weak/uncertain: neutral only if neutral itself is the strongest useful signal.
    if top == "neutral" and top_score >= 35.0:
        return "neutral", top_score, margin

    if top_score < 30.0 or margin < 6.0:
        return "unknown", top_score, margin

    return top, top_score, margin


def _smooth_label(history: list[str], current: str, window: int = 5, current_score: float = 0.0, margin: float = 0.0) -> str:
    """Temporal smoothing without suppressing clear expressions.

    If the current frame is strongly confident, keep it. Otherwise smooth only
    weak/unstable labels across a short window.
    """
    if current != "unknown" and current_score >= 55.0 and margin >= 15.0:
        return current
    vals = [x for x in (history[-(window - 1):] + [current]) if x != "unknown"]
    if not vals:
        return current
    counts = Counter(vals)
    label, count = counts.most_common(1)[0]
    # If there is no clear majority, keep current instead of forcing neutral.
    if count < max(2, len(vals) // 2 + 1):
        return current
    return label


def _generic_segments(timeline: list[dict], gap_s: float = 0.55) -> list[dict]:
    if not timeline:
        return []
    segs = []
    current = {"emotion": timeline[0]["emotion"], "start_s": float(timeline[0]["timestamp_s"]), "end_s": float(timeline[0]["timestamp_s"]), "scores": [float(timeline[0].get("score", 0.0))]}
    prev_t = float(timeline[0]["timestamp_s"])
    for item in timeline[1:]:
        t = float(item["timestamp_s"])
        lab = item["emotion"]
        if lab == current["emotion"] and (t - prev_t) <= gap_s:
            current["end_s"] = t
            current["scores"].append(float(item.get("score", 0.0)))
        else:
            current["avg_score"] = round(sum(current["scores"]) / max(1, len(current["scores"])), 2)
            current.pop("scores", None)
            segs.append(current)
            current = {"emotion": lab, "start_s": t, "end_s": t, "scores": [float(item.get("score", 0.0))]}
        prev_t = t
    current["avg_score"] = round(sum(current["scores"]) / max(1, len(current["scores"])), 2)
    current.pop("scores", None)
    segs.append(current)
    return segs


def _draw_label_generic(frame, x, y, w, h, label, score):
    color = EMOTION_COLORS.get(label, (180, 180, 180))
    text = f"{label.capitalize()} {score:.0f}%" if label != "unknown" else "Tracking"
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    ty = max(0, y - th - 8)
    cv2.rectangle(frame, (x, ty), (x + tw + 8, y), color, -1)
    cv2.putText(frame, text, (x + 4, max(15, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 2, cv2.LINE_AA)




def _track_center_stats(person: dict) -> dict:
    """Return robust position/time stats for final unique-person clustering."""
    tl = person.get("emotion_timeline", []) or []
    if not tl:
        return {"cx": 0.0, "cy": 0.0, "w": 0.0, "h": 0.0, "start": 0.0, "end": 0.0}
    cxs, cys, ws, hs, ts = [], [], [], [], []
    for item in tl:
        b = item.get("bbox", [0, 0, 0, 0])
        if len(b) >= 4:
            x, y, w, h = [float(v) for v in b[:4]]
            cxs.append(x + w / 2.0)
            cys.append(y + h / 2.0)
            ws.append(w)
            hs.append(h)
        ts.append(float(item.get("timestamp_s", 0.0)))
    import statistics
    return {
        "cx": float(statistics.median(cxs)) if cxs else 0.0,
        "cy": float(statistics.median(cys)) if cys else 0.0,
        "w": float(statistics.median(ws)) if ws else 0.0,
        "h": float(statistics.median(hs)) if hs else 0.0,
        "start": min(ts) if ts else 0.0,
        "end": max(ts) if ts else 0.0,
    }


def _same_estimated_person(a: dict, b: dict) -> bool:
    """Conservative final clustering for workshop/generic videos."""
    sa = a.get("_stats") or _track_center_stats(a)
    sb = b.get("_stats") or _track_center_stats(b)
    dx = abs(sa["cx"] - sb["cx"])
    dy = abs(sa["cy"] - sb["cy"])
    dist = (dx * dx + dy * dy) ** 0.5
    diag = max(28.0, (((sa["w"] + sb["w"]) / 2.0) ** 2 + ((sa["h"] + sb["h"]) / 2.0) ** 2) ** 0.5)
    area_a = max(sa["w"] * sa["h"], 1.0)
    area_b = max(sb["w"] * sb["h"], 1.0)
    size_ratio = min(area_a, area_b) / max(area_a, area_b)
    overlap_time = not (sa["end"] < sb["start"] or sb["end"] < sa["start"])
    if overlap_time:
        return dist <= max(18.0, diag * 0.45) and size_ratio >= 0.55
    return dist <= max(42.0, diag * 1.15) and size_ratio >= 0.35


def _estimate_unique_persons(persons: list[dict]) -> tuple[int, list[list[int]]]:
    usable = [p for p in persons if int(p.get("frames_seen", 0)) >= 8]
    for p in usable:
        p["_stats"] = _track_center_stats(p)
    clusters: list[list[dict]] = []
    for p in sorted(usable, key=lambda x: -int(x.get("frames_seen", 0))):
        placed = False
        for cl in clusters:
            if any(_same_estimated_person(p, q) for q in cl):
                cl.append(p)
                placed = True
                break
        if not placed:
            clusters.append([p])
    cluster_ids = []
    for idx, cl in enumerate(clusters, start=1):
        ids = []
        for p in cl:
            p["estimated_person_id"] = idx
            ids.append(int(p.get("person_id", 0)))
            p.pop("_stats", None)
        cluster_ids.append(ids)
    return len(clusters), cluster_ids

def analyze_generic_video_high_quality(video_path: str, city_name: str, frame_step: float | None, detector: str | None, out_dir: Path, time_period: str | None = None):
    """Close-up/user-upload video mode: per-person + per-time emotion analysis."""
    s = dict(get_profile_settings("generic_video"))
    detector_backend = detector or s.get("DETECTOR", "retinaface")
    effective_frame_step = 0.06 if frame_step is None else float(frame_step)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Video açılamadı: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 240:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step_frames = max(1, int(effective_frame_step * fps))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_dir = ensure_dir(out_dir)
    annotated_path = str((out_dir / f"annotated_{Path(video_path).stem}.mp4").resolve())
    writer = cv2.VideoWriter(annotated_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    tracks = []
    next_id = 1
    valid_total = 0
    filtered_total = 0
    reject_reasons = Counter()

    def match_track(box, matched_now=None):
        matched_now = matched_now or set()
        best_i, best_cost = -1, 9999.0
        for i, tr in enumerate(tracks):
            if i in matched_now:
                continue
            # Generic/workshop mode: people can leave the frame and come back.
            # Keep lost tracks longer and allow re-attachment if the new face is
            # close to the last known position and has a compatible size.
            if tr.get("miss", 0) > 120:
                continue
            old = tr["box"]
            d = center_dist(box, old)
            diag = max(35.0, (old[2] * old[2] + old[3] * old[3]) ** 0.5)
            ov = iou(box, old)
            ss = size_similarity(box, old)

            lost = tr.get("miss", 0) > 3
            dist_gate = max(48.0, diag * (1.25 if lost else 0.80))
            if d > dist_gate and ov < (0.08 if lost else 0.12):
                continue
            if ss < (0.32 if lost else 0.42):
                continue
            cost = (d / max(diag, 1.0)) * 0.50 + (1.0 - ov) * 0.25 + (1.0 - ss) * 0.25
            if cost < best_cost:
                best_i, best_cost = i, cost
        return best_i

    pbar = tqdm(total=max(1, total_frames // step_frames + 1), desc=f"Analiz: {city_name}", unit="frame")
    frame_idx = -1
    active_draws = []

    while True:
        ret = cap.grab()
        if not ret:
            break
        frame_idx += 1
        ret, frame = cap.retrieve()
        if not ret:
            break

        if frame_idx % step_frames == 0:
            timestamp_s = frame_idx / fps
            active_draws = []
            faces = extract_faces_from_frame(frame, detector_backend)
            matched = set()

            for f in faces:
                fa = f.get("facial_area", {})
                if not fa:
                    continue
                x = max(0, int(fa.get("x", 0)))
                y = max(0, int(fa.get("y", 0)))
                w = min(max(1, int(fa.get("w", 1))), W - x)
                h = min(max(1, int(fa.get("h", 1))), H - y)
                if w <= 0 or h <= 0:
                    continue
                ok, reason = is_valid_face_region(x, y, w, h, W, H, s)
                if not ok:
                    filtered_total += 1
                    reject_reasons[reason] += 1
                    continue
                crop = frame[y:y+h, x:x+w]
                if crop.size == 0:
                    continue

                valid_total += 1
                result = analyze_face_crop(crop, min_side=int(s.get("MODEL_MIN_FACE_SIDE", 224)))
                if not result or not result.get("emotion"):
                    reject_reasons["emotion_failed"] += 1
                    continue
                emotions = result.get("emotion", {})
                raw_label, raw_score, margin = _generic_label_from_emotions(emotions)

                box = (x, y, w, h)
                idx = match_track(box, matched)
                if idx < 0:
                    tr = {"track_id": next_id, "box": box, "hits": 0, "miss": 0, "timeline": [], "history": []}
                    tracks.append(tr)
                    idx = len(tracks) - 1
                    next_id += 1

                tr = tracks[idx]
                tr["box"] = box
                tr["hits"] += 1
                tr["miss"] = 0
                matched.add(idx)
                smoothed = _smooth_label(tr["history"], raw_label, window=5, current_score=raw_score, margin=margin)
                tr["history"].append(smoothed)
                if len(tr["history"]) > 12:
                    tr["history"] = tr["history"][-12:]

                item = {"frame_index": int(frame_idx), "timestamp_s": round(float(timestamp_s), 2), "emotion": smoothed, "raw_emotion": raw_label, "score": round(float(raw_score), 2), "confidence_margin": round(float(margin), 2), "bbox": [int(x), int(y), int(w), int(h)], "scores": {k: round(float(v), 2) for k, v in emotions.items()}}
                tr["timeline"].append(item)
                active_draws.append((x, y, w, h, smoothed, raw_score))

            for i, tr in enumerate(tracks):
                if i not in matched:
                    tr["miss"] = tr.get("miss", 0) + 1
            pbar.update(1)

        for x, y, w, h, lab, score in active_draws:
            _draw_label_generic(frame, x, y, w, h, lab, score)
        writer.write(frame)

    pbar.close()
    cap.release()
    writer.release()

    persons = []
    for tr in tracks:
        if tr["hits"] < 8 or len(tr["timeline"]) < 5:
            continue
        counts = Counter([i["emotion"] for i in tr["timeline"] if i["emotion"] != "unknown"])
        if not counts:
            dominant = "unknown"; dominant_score = 0.0
        else:
            dominant = counts.most_common(1)[0][0]
            vals = [i["score"] for i in tr["timeline"] if i["emotion"] == dominant]
            dominant_score = sum(vals) / max(1, len(vals))
        labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
        avg = {}
        for lab in labels:
            vals = [float(i["scores"].get(lab, 0.0)) for i in tr["timeline"]]
            avg[lab] = round(sum(vals) / max(1, len(vals)), 2)
        persons.append({"person_id": len(persons)+1, "internal_track_id": int(tr["track_id"]), "frames_seen": int(tr["hits"]), "emotion_samples": int(len(tr["timeline"])), "dominant_emotion": dominant, "dominant_score_avg": round(float(dominant_score), 2), "emotion_counts": dict(counts), "emotion_averages": avg, "emotion_periods": _generic_segments(tr["timeline"]), "emotion_timeline": tr["timeline"]})

    by_time = defaultdict(list)
    for p in persons:
        for item in p["emotion_timeline"]:
            if item["emotion"] != "unknown":
                by_time[item["timestamp_s"]].append(item["emotion"])
    video_timeline = []
    for t in sorted(by_time.keys()):
        c = Counter(by_time[t])
        video_timeline.append({"timestamp_s": t, "dominant_emotion": c.most_common(1)[0][0], "visible_emotions": dict(c)})

    run_tag = f"run-{timestamp_ms()}"
    out_path = out_dir / f"persons_{city_name}_{run_tag}.json"
    total_tracks = len(persons)
    estimated_unique_persons, estimated_groups = _estimate_unique_persons(persons)
    payload = {
        "city": city_name,
        "run_tag": run_tag,
        "profile": "generic_video",
        "total_tracks": total_tracks,
        "estimated_unique_persons": estimated_unique_persons,
        "total_persons": estimated_unique_persons,
        "annotated_path": annotated_path,
        "persons": persons,
        "estimated_person_groups": estimated_groups,
        "video_emotion_timeline": video_timeline,
        "analysis_note": "generic_video modunda total_tracks takip parçalarını, estimated_unique_persons ise kadrajdan çıkıp tekrar giren benzer tracklerin birleştirilmiş tahmini kişi sayısını gösterir."
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n  Video tamamlandı: {city_name}")
    print("  Profil                     : generic_video")
    print(f"  Geçerli tespit sayısı          : {valid_total}")
    print(f"  Onaylanmış track sayısı        : {total_tracks}")
    print(f"  Tahmini benzersiz kişi sayısı  : {estimated_unique_persons}")
    print(f"  Elenen geçersiz tespit         : {filtered_total}")
    if reject_reasons:
        print(f"  Eleme / analiz notları         : {dict(reject_reasons)}")
    print(f"  Kişi bazlı JSON: {out_path}")
    return {"run_tag": run_tag, "total_tracks": total_tracks, "estimated_unique_persons": estimated_unique_persons, "total_persons": estimated_unique_persons, "filtered_out": filtered_total, "valid_detections": valid_total, "tracked_without_emotion": 0, "reject_reasons": dict(reject_reasons)}

# ---------------------------------------------------------------------------
# CORE ANALYSIS
# ---------------------------------------------------------------------------

def analyze_video(
    video_path: str,
    city_name: str,
    frame_step: float | None,
    detector: str | None,
    out_dir: Path,
    time_period: str | None = None,
    tracker_max_age: int | None = None,
    tracker_min_hits: int | None = None,
    profile: str = "city",
):
    city_name = city_name.strip()
    if profile in ("generic_video", "test"):
        return analyze_generic_video_high_quality(video_path, city_name, frame_step, detector, out_dir, time_period=time_period)

    s = dict(get_profile_settings(profile))
    s["PROFILE_NAME"] = profile
    # Profile-aware emotion policy
    if profile in ("generic_video", "realtime", "test"):
        s.setdefault("ALLOW_UNKNOWN_RECOVERY", True)
        s.setdefault("RECOVER_UNKNOWN_VISIBLE_OCCLUSION", 0.20)
        s.setdefault("FORCE_MASKED_OCCLUSION", 0.54)
        s.setdefault("RECOVERED_MASK_SCORE", 0.16)
    else:
        s.setdefault("ALLOW_UNKNOWN_RECOVERY", True)
        s.setdefault("RECOVER_UNKNOWN_VISIBLE_OCCLUSION", 0.10)
        s.setdefault("FORCE_MASKED_OCCLUSION", 0.46)
        s.setdefault("RECOVERED_MASK_SCORE", 0.14)
    s.setdefault("MAX_OCCLUSION_FOR_EMOTION", 0.99 if profile in ("generic_video", "test") else 0.34)
    s.setdefault("MODEL_MIN_FACE_SIDE", 224 if profile in ("generic_video", "test") else 96)
    s.setdefault("MAX_FACE_REGION_RATIO", 0.42 if profile in ("generic_video", "test") else 0.34)
    detector_backend = detector or s["DETECTOR"]
    effective_frame_step = frame_step if frame_step is not None else s["FRAME_STEP_DEFAULT"]

    with next(get_session()) as db:
        city = get_or_create_city(db, city_name)
        v = Video(city_id=city.id, path=video_path, time_period=time_period)
        db.add(v)
        db.commit()
        db.refresh(v)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise SystemExit(f"Video açılamadı: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or fps > 240:
            fps = 30.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step_frames = max(1, int(effective_frame_step * fps))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_dir = ensure_dir(out_dir)
        annotated_path = str((out_dir / f"annotated_{Path(video_path).stem}.mp4").resolve())
        writer = cv2.VideoWriter(
            annotated_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (W, H),
        )

        print(f"  Profil                     : {profile}")
        if profile in ("generic_video", "test"):
            print("  Generic video modu          : agresif duygu modu, maske/alt-yüz kilidi kapalı, küçük yüz upscale açık")

        tracker = PersonTracker(
            max_age=tracker_max_age if tracker_max_age is not None else s["TRACKER_MAX_AGE"],
            min_hits=tracker_min_hits if tracker_min_hits is not None else s["TRACKER_MIN_HITS"],
            iou_threshold=s["IOU_THRESHOLD"],
            dist_threshold=s["DIST_THRESHOLD"],
        )

        draw_state = TrackDrawState()
        frame_idx = -1
        filtered_total = 0
        reject_reasons = Counter()
        valid_total = 0
        tracked_without_emotion = 0

        pbar = tqdm(
            total=max(1, total_frames // step_frames + 1),
            desc=f"Analiz: {city_name}",
            unit="frame",
        )

        while True:
            ret = cap.grab()
            if not ret:
                break
            frame_idx += 1
            ret, frame = cap.retrieve()
            if not ret:
                break

            if frame_idx % step_frames == 0:
                detections = []
                faces = extract_faces_from_frame(frame, detector_backend)

                for f in faces:
                    fa = f.get("facial_area", {})
                    if not fa:
                        continue

                    det_conf = float(f.get("confidence", 1.0))

                    x = max(0, int(fa.get("x", 0)))
                    y = max(0, int(fa.get("y", 0)))
                    w = min(max(1, int(fa.get("w", 1))), W - x)
                    h = min(max(1, int(fa.get("h", 1))), H - y)
                    if w <= 0 or h <= 0:
                        continue

                    ok, reason = is_valid_face_region(x, y, w, h, W, H, s)
                    if not ok:
                        filtered_total += 1
                        reject_reasons[reason] += 1
                        continue

                    crop = frame[y:y + h, x:x + w]
                    if crop.size == 0:
                        continue

                    poster_like = is_poster_like_face(crop)

                    mask_state = "unknown"
                    mask_score = 0.50
                    occlusion = {"score": 1.0}
                    if not poster_like:
                        mask_state, mask_score = compute_mask_state(crop, det_conf, s)
                        mask_state, mask_score, occlusion = resolve_effective_mask_state(crop, mask_state, mask_score, s)

                    embedding = None
                    if not poster_like and (mask_state == "unmasked" or float(occlusion.get("score", 1.0)) <= 0.18):
                        embedding = compute_face_embedding(crop, s)

                    det = {
                        "x": x,
                        "y": y,
                        "w": w,
                        "h": h,
                        "crop": crop,
                        "is_poster_like": poster_like,
                        "mask_state": mask_state,
                        "mask_score": mask_score,
                        "embedding": embedding,
                        "emotion_safe": False,
                        "occlusion_score": float(occlusion.get("score", 1.0)),
                        "allow_emotion_without_embedding": bool(s.get("GENERIC_ALLOW_EMOTION_WITHOUT_EMBEDDING", False)) and profile in ("generic_video", "test"),
                        "allow_static_people": bool(s.get("ALLOW_STATIC_PEOPLE", False)) and profile in ("generic_video", "test"),
                    }

                    # poster ve masked/unknown track edilir ama emotion yapılmaz
                    if poster_like:
                        reject_reasons["poster_like_face"] += 1
                        tracked_without_emotion += 1
                        valid_total += 1
                        detections.append(det)
                        continue

                    # Generic/workshop videolarında maske yok varsayımına yakın çalışıyoruz.
                    # Önceki sürümlerde workshop yüzlerinin tamamı unsafe gate'te kalıyordu.
                    if profile in ("generic_video", "test") and bool(s.get("GENERIC_BYPASS_MASK_AND_LOWER_FACE", True)):
                        # Workshop/user-upload demo mode: assume detected faces are unmasked unless poster-like.
                        # This prevents the old lower-face/mask heuristic from turning the whole video into Tracking.
                        mask_state = "unmasked"
                        mask_score = 0.01
                        det["mask_state"] = mask_state
                        det["mask_score"] = mask_score
                    elif profile in ("generic_video", "test") and mask_state == "unknown" and bool(s.get("GENERIC_RECOVER_UNKNOWN_AS_UNMASKED", True)):
                        mask_state = "unmasked"
                        mask_score = min(float(mask_score), 0.20)
                        det["mask_state"] = mask_state
                        det["mask_score"] = mask_score

                    if mask_state in ("masked", "unknown"):
                        if mask_state == "masked":
                            reject_reasons["masked_face"] += 1
                        else:
                            reject_reasons["mask_unknown"] += 1
                        tracked_without_emotion += 1
                        valid_total += 1
                        detections.append(det)
                        continue

                    # emotion için ek kalite filtresi
                    if profile in ("city", "city_dense", "realtime") and min(w, h) < s["MIN_EMOTION_FACE_PX"]:
                        reject_reasons["emotion_face_too_small"] += 1
                        tracked_without_emotion += 1
                        valid_total += 1
                        detections.append(det)
                        continue

                    if profile not in ("generic_video", "test") and not is_emotion_safe_face(crop, mask_state, mask_score, s):
                        reject_reasons["unsafe_lower_face_for_emotion"] += 1
                        tracked_without_emotion += 1
                        valid_total += 1
                        detections.append(det)
                        continue
                    elif profile in ("generic_video", "test"):
                        det["emotion_safe"] = True

                    emotion_allowed = True
                    if not is_sharp_enough(crop, s.get("BLUR_THRESHOLD", 0.0)):
                        emotion_allowed = False
                        reject_reasons["blur_too_low"] += 1

                    if s.get("SKIN_TONE_CHECK") and not has_skin_tone(crop, s.get("MIN_SKIN_RATIO", 0.0)):
                        emotion_allowed = False
                        reject_reasons["no_skin_tone"] += 1

                    generic_no_embed_ok = bool(s.get("GENERIC_ALLOW_EMOTION_WITHOUT_EMBEDDING", False)) and profile in ("generic_video", "test")
                    if emotion_allowed and (embedding is not None or generic_no_embed_ok) and det_conf >= s["MIN_FACEDET_CONF"]:
                        det["emotion_safe"] = True
                        result = analyze_face_crop(crop, min_side=int(s.get("MODEL_MIN_FACE_SIDE", 96)))
                        if result:
                            emotions = result.get("emotion", {}) or {}
                            if emotions:
                                dom_label = max(emotions, key=emotions.get)
                                dom_score = float(emotions[dom_label])
                                if dom_score >= s["MIN_DOMINANT_SCORE"]:
                                    det["emotions"] = emotions
                                    det["emotion_weight"] = max(0.6, min(2.0, dom_score / 55.0))
                                else:
                                    reject_reasons["low_dominant_score"] += 1
                            else:
                                reject_reasons["no_emotion"] += 1
                        else:
                            reject_reasons["emotion_failed"] += 1

                    if "emotions" not in det:
                        tracked_without_emotion += 1

                    valid_total += 1
                    detections.append(det)

                active_tracks = tracker.update(detections, frame_idx)

                frame_row = Frame(
                    video_id=v.id,
                    frame_index=frame_idx,
                    timestamp_s=frame_idx / fps
                    )
                db.add(frame_row)
                db.flush()

                for tr in active_tracks:
                    if getattr(tr, "age", 0) > 0:
                        continue

                    db.add(Face(
                        frame_id=frame_row.id,
                        x=int(getattr(tr, "x", 0) or 0),
                        y=int(getattr(tr, "y", 0) or 0),
                        w=int(getattr(tr, "w", 0) or 0),
                        h=int(getattr(tr, "h", 0) or 0),
                        person_id=int(getattr(tr, "display_id", None) or getattr(tr, "track_id", 0) or 0)
                    ))

                db.commit()
                pbar.update(1)
            else:
                active_tracks = [tr for tr in tracker._tracks if tr.is_confirmed]

            draw_state.draw(frame, active_tracks, s)
            writer.write(frame)

        pbar.close()
        cap.release()
        writer.release()
        db.commit()

        final_tracks = tracker.finalize()
        confirm_hits = s.get("CONFIRM_MIN_HITS", 3)
        min_emotion_samples = s.get("MIN_FINAL_EMOTION_SAMPLES", s.get("MIN_EMOTION_SAMPLES", 1))
        min_safe_emotion_hits = s.get("MIN_FINAL_SAFE_EMOTION_HITS", min_emotion_samples)

        confirmed_tracks = [
            tr for tr in final_tracks
            if is_publishable_track(tr, s)
        ]

        confirmed_tracks.sort(key=lambda tr: (tr.display_id or 999999, tr.track_id))

        print(f"\n  Video tamamlandı: {city_name}")
        print(f"  Geçerli tespit sayısı          : {valid_total}")
        print(f"  Duygusuz ama track edilen yüz  : {tracked_without_emotion}")
        print(f"  Onaylanmış kişi sayısı         : {len(confirmed_tracks)}")
        print(f"  Elenen geçersiz tespit         : {filtered_total}")
        if reject_reasons:
            print(f"  Eleme / analiz notları         : {dict(reject_reasons)}")

        run_tag = f"run-{timestamp_ms()}"
        summarize_city(db, city_name, run_tag, confirmed_tracks, filtered_total)
        summarize_video_time_segment(db, city_name, v.id, time_period, run_tag, confirmed_tracks)

        v.annotated_path = annotated_path
        db.add(v)
        db.commit()

        _export_person_level_json(confirmed_tracks, city_name, run_tag, out_dir, profile, fps=fps)

        return {
            "run_tag": run_tag,
            "total_persons": len(confirmed_tracks),
            "filtered_out": filtered_total,
            "valid_detections": valid_total,
            "tracked_without_emotion": tracked_without_emotion,
            "reject_reasons": dict(reject_reasons),
        }


def _draw_box(frame, x, y, w, h, label, color):
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    top_y = max(0, y - th - 8)
    cv2.rectangle(frame, (x, top_y), (x + tw + 6, y), color, -1)
    cv2.putText(
        frame,
        label,
        (x + 3, max(15, y - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _event_public_label(scores: dict, profile: str = "generic_video") -> tuple[str, float, float]:
    labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    scores = {l: float(scores.get(l, 0.0)) for l in labels}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top, top_score = ranked[0]
    _, second_score = ranked[1]
    margin = top_score - second_score
    if profile in ("generic_video", "test"):
        if margin < 7.0:
            if scores["neutral"] >= 35.0:
                return "neutral", scores["neutral"], margin
            return "unknown", top_score, margin
        if top in ("angry", "fear", "sad", "disgust") and top_score < 35.0:
            return "neutral" if scores["neutral"] >= 30.0 else "unknown", scores.get("neutral", top_score), margin
        return top, top_score, margin
    # city already handled by decide_public_emotion; keep conservative fallback
    if margin < 12.0:
        return ("neutral", scores["neutral"], margin) if top == "neutral" and scores["neutral"] >= 65.0 else ("unknown", top_score, margin)
    return top, top_score, margin


def _build_emotion_timeline(tr, profile: str = "generic_video", fps: float = 30.0, segment_seconds: float = 1.0) -> list[dict]:
    events = sorted(getattr(tr, "emotion_events", []), key=lambda e: int(e.get("frame_idx", 0)))
    if not events:
        return []
    seg_frames = max(1, int(segment_seconds * max(fps, 1.0)))
    buckets = defaultdict(list)
    for ev in events:
        frame = int(ev.get("frame_idx", 0))
        buckets[frame // seg_frames].append(ev)

    timeline = []
    labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
    for seg_idx in sorted(buckets):
        evs = buckets[seg_idx]
        totals = {label: 0.0 for label in labels}
        total_w = 0.0
        for i, ev in enumerate(evs):
            w = float(ev.get("weight", 1.0))
            scores = ev.get("scores", {}) or {}
            for label in labels:
                totals[label] += float(scores.get(label, 0.0)) * w
            total_w += w
        avg = {label: totals[label] / max(total_w, 1e-6) for label in labels}
        label, score, margin = _event_public_label(avg, profile)
        # Çok kısa tek örnekli segmentleri final sunumda sert duygu gibi göstermeyelim
        if len(evs) < 2 and label not in ("happy", "neutral"):
            label = "unknown"
        timeline.append({
            "segment_index": int(seg_idx),
            "start_s": round((seg_idx * seg_frames) / max(fps, 1.0), 2),
            "end_s": round(((seg_idx + 1) * seg_frames) / max(fps, 1.0), 2),
            "samples": len(evs),
            "dominant_emotion": label,
            "dominant_score": round(float(score), 2),
            "confidence_margin": round(float(margin), 2),
            "emotion_averages": {k: round(float(v), 2) for k, v in avg.items()},
        })
    return timeline


def _compress_timeline(timeline: list[dict]) -> list[dict]:
    if not timeline:
        return []
    out = []
    cur = dict(timeline[0])
    for item in timeline[1:]:
        if item["dominant_emotion"] == cur["dominant_emotion"]:
            cur["end_s"] = item["end_s"]
            cur["samples"] += item.get("samples", 0)
            cur["dominant_score"] = round(max(cur.get("dominant_score", 0.0), item.get("dominant_score", 0.0)), 2)
        else:
            out.append(cur)
            cur = dict(item)
    out.append(cur)
    return out


def _export_person_level_json(confirmed_tracks, city_name, run_tag, out_dir, profile="city", fps: float = 30.0):
    def sort_key(tr):
        return (
            -int(getattr(tr, "hit_count", 0)),
            -int(tr.emotion_sample_count()),
            int(getattr(tr, "last_seen_frame", 0)),
            int(getattr(tr, "track_id", 0)),
        )

    sorted_tracks = sorted(confirmed_tracks, key=sort_key)

    records = []
    global_segments = defaultdict(lambda: defaultdict(float))
    global_counts = defaultdict(int)

    for new_person_id, tr in enumerate(sorted_tracks, start=1):
        if (
            getattr(tr, "is_masked", False)
            or getattr(tr, "is_poster_like", False)
            or (getattr(tr, "is_static_suspect", False) and not getattr(tr, "allow_static_people", False))
            or getattr(tr, "mask_state", "unknown") != "unmasked"
        ):
            summary = {"angry": 0.0, "disgust": 0.0, "fear": 0.0, "happy": 0.0, "sad": 0.0, "surprise": 0.0, "neutral": 0.0}
            dominant = "unknown"
            dominant_score = 0.0
            margin = 0.0
        else:
            summary = tr.get_emotion_summary()
            dominant, dominant_score, margin = decide_public_emotion(tr, profile)

        timeline = _build_emotion_timeline(tr, profile=profile, fps=fps, segment_seconds=1.0) if profile in ("generic_video", "test") else []
        compressed_timeline = _compress_timeline(timeline) if timeline else []

        for seg in timeline:
            if seg["dominant_emotion"] == "unknown":
                continue
            idx = int(seg["segment_index"])
            global_segments[idx][seg["dominant_emotion"]] += float(seg["dominant_score"]) * max(1, int(seg.get("samples", 1)))
            global_counts[(idx, seg["dominant_emotion"])] += max(1, int(seg.get("samples", 1)))

        rec = {
            "person_id": new_person_id,
            "internal_track_id": tr.track_id,
            "frames_seen": tr.hit_count,
            "emotion_samples": tr.emotion_sample_count(),
            "is_masked": bool(getattr(tr, "is_masked", False)),
            "mask_state": str(getattr(tr, "mask_state", "unknown")),
            "mask_score_ema": round(float(getattr(tr, "mask_score_ema", 0.5)), 3),
            "embedding_count": int(getattr(tr, "embedding_count", 0)),
            "safe_emotion_hits": int(getattr(tr, "safe_emotion_hits", 0)),
            "is_poster_like": bool(getattr(tr, "is_poster_like", False)),
            "is_static_suspect": bool(getattr(tr, "is_static_suspect", False)),
            "dominant_emotion": dominant,
            "dominant_score_avg": round(float(dominant_score), 2),
            "confidence_margin": round(float(margin), 2),
            "emotion_averages": {
                "angry": round(float(summary.get("angry", 0.0)), 2),
                "disgust": round(float(summary.get("disgust", 0.0)), 2),
                "fear": round(float(summary.get("fear", 0.0)), 2),
                "happy": round(float(summary.get("happy", 0.0)), 2),
                "sad": round(float(summary.get("sad", 0.0)), 2),
                "surprise": round(float(summary.get("surprise", 0.0)), 2),
                "neutral": round(float(summary.get("neutral", 0.0)), 2),
            },
        }
        if profile in ("generic_video", "test"):
            rec["emotion_timeline"] = timeline
            rec["emotion_periods"] = compressed_timeline
        records.append(rec)

    video_timeline = []
    if profile in ("generic_video", "test"):
        for idx in sorted(global_segments):
            label_scores = {}
            for label, weighted_sum in global_segments[idx].items():
                cnt = max(1, global_counts.get((idx, label), 1))
                label_scores[label] = weighted_sum / cnt
            if not label_scores:
                continue
            label, score = max(label_scores.items(), key=lambda kv: kv[1])
            video_timeline.append({
                "segment_index": int(idx),
                "start_s": round(idx * 1.0, 2),
                "end_s": round((idx + 1) * 1.0, 2),
                "dominant_emotion": label,
                "dominant_score": round(float(score), 2),
            })

    out_path = out_dir / f"persons_{city_name}_{run_tag}.json"
    payload = {
        "city": city_name,
        "run_tag": run_tag,
        "profile": profile,
        "total_persons": len(records),
        "persons": records,
    }
    if profile in ("generic_video", "test"):
        payload["video_emotion_timeline"] = video_timeline
        payload["analysis_note"] = "Generic/workshop modunda genel kişi ortalamasına ek olarak zaman bazlı duygu akışı verilir. Bu modda aynı kişi farklı saniyelerde farklı duygu gösterebilir."

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"  Kişi bazlı JSON: {out_path}")

def main():
    parser = argparse.ArgumentParser(description="Şehir videosu duygu analizi")
    parser.add_argument("--video", required=True)
    parser.add_argument("--city", required=True)
    parser.add_argument("--frame-step", type=float, default=None)
    parser.add_argument("--detector", default=None)
    parser.add_argument("--out-dir", default=os.getenv("VIDEO_OUTPUT_DIR", "data/outputs"))
    parser.add_argument("--time-period", default=None)
    parser.add_argument("--tracker-max-age", type=int, default=None)
    parser.add_argument("--tracker-min-hits", type=int, default=None)
    parser.add_argument(
    "--profile",
    default="city",
    choices=["city", "city_walking", "city_dense", "city_legacy_dense", "generic_video", "realtime", "test"],
    help="Analiz profili"
)
    args = parser.parse_args()

    result = analyze_video(
        video_path=args.video,
        city_name=args.city,
        frame_step=args.frame_step,
        detector=args.detector,
        out_dir=Path(args.out_dir),
        time_period=args.time_period,
        tracker_max_age=args.tracker_max_age,
        tracker_min_hits=args.tracker_min_hits,
        profile=args.profile,
    )
    print(f"\nAnaliz tamamlandı: {result}")


def is_reliable_for_city_summary(track, profile: str = "city") -> bool:
    frames_seen = int(getattr(track, "hit_count", 0))
    emotion_samples = int(track.emotion_sample_count())
    safe_hits = int(getattr(track, "safe_emotion_hits", 0))
    embedding_count = int(getattr(track, "embedding_count", 0))

    if getattr(track, "is_masked", False):
        return False
    if getattr(track, "is_poster_like", False):
        return False
    if getattr(track, "is_static_suspect", False) and not getattr(track, "allow_static_people", False):
        return False
    if getattr(track, "mask_state", "unknown") != "unmasked":
        return False

    # Şehir videosu için güvenilir minimumlar
    if frames_seen < 10:
        return False
    if emotion_samples < 5:
        return False
    if safe_hits < 5:
        return False
    if embedding_count < 3:
        return False

    dominant, score, margin = decide_public_emotion(track, profile)

    if dominant == "unknown":
        return False

    # Negatif duygular küçük/uzak yüzlerde fazla agresif çıkabiliyor.
    if dominant in ("angry", "fear", "sad", "disgust"):
        if score < 65.0 or margin < 35.0:
            return False

    return True


def filter_reliable_city_tracks(confirmed_tracks, profile: str = "city"):
    reliable = []
    rejected = []

    for tr in confirmed_tracks:
        if is_reliable_for_city_summary(tr, profile):
            reliable.append(tr)
        else:
            rejected.append(tr)

    return reliable, rejected

if __name__ == "__main__":
    main()