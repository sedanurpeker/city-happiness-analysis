from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, List, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def iou(box_a: tuple, box_b: tuple) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax1 + aw, bx1 + bw)
    iy2 = min(ay1 + ah, by1 + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = max(1, aw * ah + bw * bh - inter)
    return inter / union


def center_dist(box_a: tuple, box_b: tuple) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    acx, acy = ax + aw / 2.0, ay + ah / 2.0
    bcx, bcy = bx + bw / 2.0, by + bh / 2.0
    return math.hypot(acx - bcx, acy - bcy)


def size_similarity(box_a: tuple, box_b: tuple) -> float:
    area_a = max(1, box_a[2] * box_a[3])
    area_b = max(1, box_b[2] * box_b[3])
    return min(area_a, area_b) / max(area_a, area_b)


def aspect_similarity(box_a: tuple, box_b: tuple) -> float:
    ra = box_a[2] / max(1.0, box_a[3])
    rb = box_b[2] / max(1.0, box_b[3])
    return min(ra, rb) / max(ra, rb)


def color_hist_sim(crop_a: np.ndarray | None, crop_b: np.ndarray | None) -> float:
    if crop_a is None or crop_b is None:
        return 0.5
    if crop_a.size == 0 or crop_b.size == 0:
        return 0.5

    try:
        def hist(img: np.ndarray) -> np.ndarray:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            h = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(h, h)
            return h.flatten().astype(np.float32)

        dist = cv2.compareHist(
            hist(crop_a).reshape(-1, 1),
            hist(crop_b).reshape(-1, 1),
            cv2.HISTCMP_BHATTACHARYYA,
        )
        return float(np.clip(1.0 - dist, 0.0, 1.0))
    except Exception:
        return 0.5


def cosine_distance(vec_a: np.ndarray | None, vec_b: np.ndarray | None) -> float:
    if vec_a is None or vec_b is None:
        return 0.50
    try:
        a = np.asarray(vec_a, dtype=np.float32)
        b = np.asarray(vec_b, dtype=np.float32)
        an = np.linalg.norm(a) + 1e-6
        bn = np.linalg.norm(b) + 1e-6
        sim = float(np.dot(a / an, b / bn))
        return float(np.clip(1.0 - sim, 0.0, 2.0))
    except Exception:
        return 0.50


def _hungarian(cost: np.ndarray) -> List[Tuple[int, int]]:
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(cost)
        return list(zip(r.tolist(), c.tolist()))
    except Exception:
        out, used = [], set()
        for i in range(cost.shape[0]):
            best_j, best_c = -1, float("inf")
            for j in range(cost.shape[1]):
                if j not in used and cost[i, j] < best_c:
                    best_j, best_c = j, cost[i, j]
            if best_j >= 0:
                out.append((i, best_j))
                used.add(best_j)
        return out


# ---------------------------------------------------------------------------
# DATA CLASSES
# ---------------------------------------------------------------------------

@dataclass
class PendingDetection:
    x: int
    y: int
    w: int
    h: int
    first_seen_frame: int
    last_seen_frame: int
    hits: int = 1
    best_crop: np.ndarray | None = None
    embedding: np.ndarray | None = None
    mask_state: str = "unknown"
    mask_score: float = 0.50
    is_poster_like: bool = False
    allow_static_people: bool = False

    @property
    def bbox(self) -> tuple:
        return (self.x, self.y, self.w, self.h)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)


@dataclass
class Track:
    track_id: int
    x: int
    y: int
    w: int
    h: int
    last_seen_frame: int
    display_id: int | None = None

    age: int = 0
    miss_count: int = 0
    hit_count: int = 1
    consecutive_hits: int = 1
    is_confirmed: bool = False
    is_finished: bool = False

    vx: float = 0.0
    vy: float = 0.0

    is_masked: bool = False
    is_poster_like: bool = False
    is_static_suspect: bool = False
    static_frame_count: int = 0
    allow_static_people: bool = False

    mask_state: str = "unknown"
    mask_score_ema: float = 0.50
    masked_streak: int = 0
    unmasked_streak: int = 0
    safe_emotion_streak: int = 0
    safe_emotion_hits: int = 0

    embedding: np.ndarray | None = None
    embedding_count: int = 0
    embedding_history: list = field(default_factory=list)

    emotion_scores: dict = field(default_factory=lambda: defaultdict(list))
    emotion_weights: dict = field(default_factory=lambda: defaultdict(list))
    # Her emotion örneğini zaman/kare bazlı da saklarız. Workshop/generic videoda
    # kişi tek olabilir ama duygu zaman içinde değişebilir; sadece genel ortalama
    # sunum için yanıltıcı olur.
    emotion_events: list = field(default_factory=list)

    _crops: list = field(default_factory=list, repr=False)
    _MAX_CROPS: int = field(default=8, init=False, repr=False)
    _centers: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=8), repr=False)

    def __post_init__(self):
        self._centers.append(self.center)

    @property
    def bbox(self) -> tuple:
        return (self.x, self.y, self.w, self.h)

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    def predict_bbox(self) -> tuple:
        px = int(round(self.x + self.vx))
        py = int(round(self.y + self.vy))
        return (px, py, self.w, self.h)

    def mark_missed(self):
        self.age += 1
        self.miss_count += 1
        self.consecutive_hits = 0

    def update(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        frame_idx: int,
        crop=None,
        is_poster_like: bool = False,
        mask_state: str = "unknown",
        mask_score: float = 0.50,
        embedding: np.ndarray | None = None,
        emotion_safe: bool = False,
        allow_static_people: bool = False,
    ):
        prev_cx, prev_cy = self.center
        new_cx = x + w / 2.0
        new_cy = y + h / 2.0

        alpha = 0.65
        self.vx = alpha * (new_cx - prev_cx) + (1.0 - alpha) * self.vx
        self.vy = alpha * (new_cy - prev_cy) + (1.0 - alpha) * self.vy

        move_dist = math.hypot(new_cx - prev_cx, new_cy - prev_cy)

        self.x, self.y, self.w, self.h = x, y, w, h
        self.last_seen_frame = frame_idx
        self.age = 0
        self.miss_count = 0
        self.hit_count += 1
        self.consecutive_hits += 1
        self._centers.append(self.center)
        self.allow_static_people = self.allow_static_people or bool(allow_static_people)

        if self.allow_static_people:
            self.static_frame_count = 0
            self.is_static_suspect = False
        elif move_dist < 2.0:
            self.static_frame_count += 1
        else:
            self.static_frame_count = 0

        if self.static_frame_count >= 8:
            self.is_static_suspect = True

        if crop is not None and getattr(crop, "size", 0) > 0:
            self._crops.append(crop.copy())
            if len(self._crops) > self._MAX_CROPS:
                self._crops.pop(0)

        self.is_poster_like = bool(is_poster_like)

        self.mask_score_ema = 0.65 * self.mask_score_ema + 0.35 * float(mask_score)

        high_thr = 0.78
        low_thr = 0.35

        if self.mask_score_ema >= high_thr:
            self.masked_streak += 1
            self.unmasked_streak = 0
        elif self.mask_score_ema <= low_thr:
            self.unmasked_streak += 1
            self.masked_streak = 0
        else:
            self.masked_streak = 0
            self.unmasked_streak = 0

        if self.masked_streak >= 2 and self.mask_score_ema >= 0.74:
            self.is_masked = True
            self.mask_state = "masked"
        elif (
            (self.unmasked_streak >= 2 and self.mask_score_ema <= 0.22)
            or (self.unmasked_streak >= 3 and self.mask_score_ema <= 0.28)
        ):
            self.is_masked = False
            self.mask_state = "unmasked"
        else:
            self.mask_state = "unknown"

        if (
            emotion_safe
            and not self.is_masked
            and not self.is_poster_like
            and self.mask_state == "unmasked"
        ):
            self.safe_emotion_streak += 1
            self.safe_emotion_hits += 1
        else:
            self.safe_emotion_streak = 0

        if embedding is not None:
            vec = np.asarray(embedding, dtype=np.float32)
            if self.embedding is None:
                self.embedding = vec.copy()
                self.embedding_count = 1
            else:
                self.embedding = (
                    self.embedding * self.embedding_count + vec
                ) / float(self.embedding_count + 1)
                self.embedding_count += 1

            self.embedding_history.append(vec)
            if len(self.embedding_history) > 10:
                self.embedding_history.pop(0)

        if self.is_masked or self.is_poster_like or self.mask_state != "unmasked":
            self.emotion_scores.clear()
            self.emotion_weights.clear()
            self.emotion_events.clear()
            self.safe_emotion_streak = 0

    def get_representative_crop(self) -> np.ndarray | None:
        return self._crops[-1] if self._crops else None

    def _sanitize(self, emotions: dict) -> dict:
        e = {str(k).lower(): float(v) for k, v in emotions.items()}
        happy = e.get("happy", 0.0)
        sad = e.get("sad", 0.0)
        neutral = e.get("neutral", 0.0)
        surprise = e.get("surprise", 0.0)

        if happy >= 12.0:
            e["sad"] = sad * 0.84
        if happy >= 10.0 and neutral >= 20.0:
            e["sad"] = e.get("sad", 0.0) * 0.88
        if surprise >= 8.0 and happy >= 10.0:
            e["happy"] = max(happy, happy + surprise * 0.12)
        if e.get("sad", 0.0) < 48.0:
            e["sad"] = e.get("sad", 0.0) * 0.94
        return e

    def add_emotion(self, emotions: dict, weight: float = 1.0, frame_idx: int | None = None):
        if self.is_masked or self.is_poster_like or (self.is_static_suspect and not self.allow_static_people) or self.mask_state != "unmasked":
            return

        sanitized = self._sanitize(emotions)
        w = float(max(0.1, weight))
        for label, score in sanitized.items():
            self.emotion_scores[label].append(float(score))
            self.emotion_weights[label].append(w)

        labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
        scores = {label: float(sanitized.get(label, 0.0)) for label in labels}
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        self.emotion_events.append({
            "frame_idx": int(frame_idx) if frame_idx is not None else int(self.last_seen_frame),
            "dominant": top,
            "score": float(top_score),
            "margin": float(top_score - second_score),
            "scores": scores,
            "weight": w,
        })
        if len(self.emotion_events) > 500:
            self.emotion_events = self.emotion_events[-500:]

    def emotion_sample_count(self) -> int:
        return max((len(v) for v in self.emotion_scores.values()), default=0)

    def get_emotion_summary(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for label, scores in self.emotion_scores.items():
            if not scores:
                continue
            weights = self.emotion_weights.get(label, [1.0] * len(scores))
            weighted_total = 0.0
            total_w = 0.0
            for i, (score, base_w) in enumerate(zip(scores, weights)):
                recency_w = 1.0 + (i / max(1, len(scores) - 1)) * 0.35
                w = base_w * recency_w
                weighted_total += score * w
                total_w += w
            out[label] = weighted_total / max(total_w, 1e-6)
        return out

    def get_recent_emotion_summary(self, window: int = 12) -> dict[str, float]:
        events = getattr(self, "emotion_events", [])[-max(1, int(window)):]
        if not events:
            return self.get_emotion_summary()
        labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
        totals = {label: 0.0 for label in labels}
        total_w = 0.0
        for idx, ev in enumerate(events):
            recency_w = 1.0 + (idx / max(1, len(events) - 1)) * 0.60
            base_w = float(ev.get("weight", 1.0)) * recency_w
            scores = ev.get("scores", {}) or {}
            for label in labels:
                totals[label] += float(scores.get(label, 0.0)) * base_w
            total_w += base_w
        return {label: (totals[label] / max(total_w, 1e-6)) for label in labels}

    def get_dominant_emotion(self) -> tuple[str, float]:
        if self.is_masked or self.is_poster_like or (self.is_static_suspect and not self.allow_static_people) or self.mask_state != "unmasked":
            return "unknown", 0.0

        s = self.get_emotion_summary()
        if not s:
            return "unknown", 0.0

        labels = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
        scores = {label: float(s.get(label, 0.0)) for label in labels}

        sorted_items = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_score = sorted_items[0]
        _, second_score = sorted_items[1]

        if abs(top_score - second_score) <= 4.0 and scores["neutral"] >= top_score - 3.0:
            return "neutral", scores["neutral"]
        if top_label in {"fear", "disgust", "angry"} and top_score < 55.0 and scores["neutral"] >= top_score - 8.0:
            return "neutral", scores["neutral"]
        if top_label == "sad" and top_score < 58.0 and scores["neutral"] >= top_score - 10.0:
            return "neutral", scores["neutral"]

        return top_label, top_score


# ---------------------------------------------------------------------------
# TRACKER
# ---------------------------------------------------------------------------

class PersonTracker:
    MATCH_THRESHOLD = 0.88
    EMBED_REID_THRESHOLD = 0.34
    PENDING_MAX_AGE = 18
    PENDING_CONFIRM_HITS = 2
    LOST_REID_WINDOW = 90
    MAX_ARCHIVE = 400
    MIN_TRACK_HITS_FOR_EMOTION = 3
    MIN_UNMASKED_STREAK_FOR_EMOTION = 2
    MIN_SAFE_STREAK_FOR_EMOTION = 1
    MIN_SAFE_HITS_FOR_EMOTION = 1

    def __init__(
        self,
        max_age: int = 25,
        min_hits: int = 2,
        iou_threshold: float = 0.08,
        dist_threshold: float = 120.0,
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.dist_threshold = dist_threshold

        self._tracks: list[Track] = []
        self._finished_tracks: list[Track] = []
        self._pending: list[PendingDetection] = []

        self._next_id = 1
        self._next_display_id = 1

    def _adaptive_dist(self, box_or_track) -> float:
        if hasattr(box_or_track, "w"):
            w, h = box_or_track.w, box_or_track.h
            miss_count = getattr(box_or_track, "miss_count", 0)
        else:
            w, h = box_or_track[2], box_or_track[3]
            miss_count = 0

        diag = math.sqrt(w ** 2 + h ** 2)
        scale = float(np.clip(diag / 90.0, 0.65, 1.6))
        miss_penalty = 1.0 + min(0.8, miss_count * 0.12)
        return self.dist_threshold * scale * miss_penalty

    def _pending_match_index(self, det: dict) -> int:
        best_idx = -1
        best_cost = 999.0
        det_box = (det["x"], det["y"], det["w"], det["h"])

        for i, pd in enumerate(self._pending):
            pd_box = pd.bbox
            d = center_dist(det_box, pd_box)
            ss = size_similarity(det_box, pd_box)
            asp = aspect_similarity(det_box, pd_box)
            if d > self._adaptive_dist(det_box) * 0.8:
                continue
            if ss < 0.45 or asp < 0.55:
                continue

            emb_cost = cosine_distance(det.get("embedding"), pd.embedding)
            cost = (d / max(self._adaptive_dist(det_box), 1.0)) * 0.55 + (1.0 - ss) * 0.20 + emb_cost * 0.25
            if cost < best_cost:
                best_cost = cost
                best_idx = i

        return best_idx

    def _update_pending(self, unmatched_detections: list[dict], frame_idx: int):
        updated_indices = set()

        for det in unmatched_detections:
            idx = self._pending_match_index(det)
            if idx >= 0:
                pd = self._pending[idx]
                pd.x = det["x"]
                pd.y = det["y"]
                pd.w = det["w"]
                pd.h = det["h"]
                pd.last_seen_frame = frame_idx
                pd.hits += 1
                pd.best_crop = det.get("crop")
                pd.mask_state = det.get("mask_state", "unknown")
                pd.mask_score = float(det.get("mask_score", 0.50))
                pd.is_poster_like = bool(det.get("is_poster_like", False))
                pd.allow_static_people = pd.allow_static_people or bool(det.get("allow_static_people", False))

                emb = det.get("embedding")
                if emb is not None:
                    emb = np.asarray(emb, dtype=np.float32)
                    if pd.embedding is None:
                        pd.embedding = emb.copy()
                    else:
                        pd.embedding = (pd.embedding * 0.7) + (emb * 0.3)

                updated_indices.add(idx)
            else:
                self._pending.append(
                    PendingDetection(
                        x=det["x"],
                        y=det["y"],
                        w=det["w"],
                        h=det["h"],
                        first_seen_frame=frame_idx,
                        last_seen_frame=frame_idx,
                        hits=1,
                        best_crop=det.get("crop"),
                        embedding=det.get("embedding"),
                        mask_state=det.get("mask_state", "unknown"),
                        mask_score=float(det.get("mask_score", 0.50)),
                        is_poster_like=bool(det.get("is_poster_like", False)),
                        allow_static_people=bool(det.get("allow_static_people", False)),
                    )
                )

        fresh_pending = []
        for pd in self._pending:
            if frame_idx - pd.last_seen_frame <= self.PENDING_MAX_AGE:
                fresh_pending.append(pd)
        self._pending = fresh_pending

    def _promote_pending_to_tracks(self, frame_idx: int):
        still_pending = []
        for pd in self._pending:
            if pd.hits >= self.PENDING_CONFIRM_HITS:
                if self._try_attach_pending_to_existing_track(pd, frame_idx):
                    continue

                tr = Track(
                    track_id=self._next_id,
                    x=pd.x,
                    y=pd.y,
                    w=pd.w,
                    h=pd.h,
                    last_seen_frame=frame_idx,
                    is_masked=(pd.mask_state == "masked"),
                    is_poster_like=pd.is_poster_like,
                    allow_static_people=pd.allow_static_people,
                    mask_state=pd.mask_state,
                    mask_score_ema=pd.mask_score,
                    embedding=pd.embedding,
                    embedding_count=1 if pd.embedding is not None else 0,
                )
                tr.hit_count = pd.hits
                tr.consecutive_hits = pd.hits
                tr.is_confirmed = (pd.hits >= self.min_hits)
                if tr.is_confirmed:
                    self._ensure_display_id(tr)
                if pd.best_crop is not None and getattr(pd.best_crop, "size", 0) > 0:
                    tr._crops.append(pd.best_crop.copy())

                self._tracks.append(tr)
                self._next_id += 1
            else:
                still_pending.append(pd)

        self._pending = still_pending
        self._merge_duplicate_tracks()

    def _prune_dead_tracks(self):
        alive, dead = [], []
        for tr in self._tracks:
            if tr.miss_count > self.max_age:
                tr.is_finished = True
                dead.append(tr)
            else:
                alive.append(tr)
        self._tracks = alive
        if dead:
            self._finished_tracks.extend(dead)
            if len(self._finished_tracks) > self.MAX_ARCHIVE:
                self._finished_tracks = self._finished_tracks[-self.MAX_ARCHIVE:]

    def _ensure_display_id(self, tr: Track):
        if tr.display_id is None:
            tr.display_id = self._next_display_id
            self._next_display_id += 1


    def _can_accept_emotion(self, tr: Track, det: dict) -> bool:
        if not det.get("emotions"):
            return False
        if tr.is_masked or tr.is_poster_like or (tr.is_static_suspect and not getattr(tr, "allow_static_people", False)):
            return False
        if tr.mask_state != "unmasked":
            return False
        if tr.hit_count < self.MIN_TRACK_HITS_FOR_EMOTION:
            return False
        if tr.unmasked_streak < self.MIN_UNMASKED_STREAK_FOR_EMOTION:
            return False
        if tr.safe_emotion_streak < self.MIN_SAFE_STREAK_FOR_EMOTION:
            return False
        if tr.safe_emotion_hits < self.MIN_SAFE_HITS_FOR_EMOTION:
            return False
        if det.get("embedding") is None and not bool(det.get("allow_emotion_without_embedding", False)):
            return False
        if not bool(det.get("emotion_safe", False)):
            return False
        return True

    def _merge_track_into(self, keep: Track, drop: Track):
        if keep.track_id == drop.track_id:
            return
        keep.hit_count += drop.hit_count
        keep.consecutive_hits = max(keep.consecutive_hits, drop.consecutive_hits)
        keep.last_seen_frame = max(keep.last_seen_frame, drop.last_seen_frame)
        keep.age = min(keep.age, drop.age)
        keep.miss_count = min(keep.miss_count, drop.miss_count)
        keep.static_frame_count = max(keep.static_frame_count, drop.static_frame_count)
        keep.allow_static_people = getattr(keep, "allow_static_people", False) or getattr(drop, "allow_static_people", False)
        keep.is_poster_like = keep.is_poster_like or drop.is_poster_like
        keep.is_static_suspect = False if keep.allow_static_people else (keep.is_static_suspect or drop.is_static_suspect)
        keep.is_masked = keep.is_masked or drop.is_masked
        keep.mask_score_ema = min(keep.mask_score_ema, drop.mask_score_ema) if keep.mask_state == "unmasked" or drop.mask_state == "unmasked" else max(keep.mask_score_ema, drop.mask_score_ema)
        keep.safe_emotion_streak = max(keep.safe_emotion_streak, drop.safe_emotion_streak)
        keep.safe_emotion_hits += drop.safe_emotion_hits

        if keep.mask_state != "unmasked" and drop.mask_state == "unmasked":
            keep.mask_state = "unmasked"
        elif keep.mask_state == "unknown" and drop.mask_state == "masked":
            keep.mask_state = "masked"

        if drop.embedding is not None:
            if keep.embedding is None:
                keep.embedding = np.asarray(drop.embedding, dtype=np.float32).copy()
                keep.embedding_count = max(1, drop.embedding_count)
            else:
                dc = max(1, drop.embedding_count)
                kc = max(1, keep.embedding_count)
                keep.embedding = (
                    keep.embedding * kc + np.asarray(drop.embedding, dtype=np.float32) * dc
                ) / float(kc + dc)
                keep.embedding_count = kc + dc

        for crop in getattr(drop, '_crops', []):
            keep._crops.append(crop)
            if len(keep._crops) > keep._MAX_CROPS:
                keep._crops.pop(0)

        for label, vals in drop.emotion_scores.items():
            keep.emotion_scores[label].extend(vals)
        for label, vals in drop.emotion_weights.items():
            keep.emotion_weights[label].extend(vals)
        keep.emotion_events.extend(getattr(drop, "emotion_events", []))
        keep.emotion_events = sorted(keep.emotion_events, key=lambda e: int(e.get("frame_idx", 0)))[-500:]

        if drop in self._tracks:
            self._tracks.remove(drop)
        if drop in self._finished_tracks:
            self._finished_tracks.remove(drop)

    def _try_attach_pending_to_existing_track(self, pd: PendingDetection, frame_idx: int) -> bool:
        pd_box = pd.bbox
        best_tr = None
        best_cost = 999.0

        for tr in self._tracks:
            if tr.is_finished:
                continue
            if tr.is_poster_like != pd.is_poster_like:
                continue

            pred_box = tr.predict_bbox()
            dist = center_dist(pd_box, pred_box)
            adist = self._adaptive_dist(tr)
            ssize = size_similarity(pd_box, pred_box)
            asim = aspect_similarity(pd_box, pred_box)
            emb_cost = cosine_distance(pd.embedding, tr.embedding)
            i = iou(pd_box, pred_box)

            if ssize < 0.45 or asim < 0.55:
                continue
            if emb_cost > 0.42 and dist > adist * 0.85:
                continue
            if i < self.iou_threshold and dist > adist * 0.60 and emb_cost > 0.30:
                continue

            cost = emb_cost * 0.45 + (dist / max(adist, 1.0)) * 0.25 + (1.0 - ssize) * 0.15 + (1.0 - max(i, 0.0)) * 0.15
            if cost < best_cost:
                best_cost = cost
                best_tr = tr

        if best_tr is None:
            return False

        best_tr.update(
            pd.x, pd.y, pd.w, pd.h, frame_idx,
            crop=pd.best_crop,
            is_poster_like=pd.is_poster_like,
            mask_state=pd.mask_state,
            mask_score=pd.mask_score,
            embedding=pd.embedding,
            emotion_safe=False,
        )
        if best_tr.hit_count >= self.min_hits:
            best_tr.is_confirmed = True
            self._ensure_display_id(best_tr)
        return True

    def _merge_duplicate_tracks(self):
        if len(self._tracks) < 2:
            return

        changed = True
        while changed:
            changed = False
            for i in range(len(self._tracks)):
                if changed:
                    break
                a = self._tracks[i]
                for j in range(i + 1, len(self._tracks)):
                    b = self._tracks[j]
                    if a.is_poster_like != b.is_poster_like:
                        continue
                    if a.track_id == b.track_id:
                        continue
                    emb_cost = cosine_distance(a.embedding, b.embedding)
                    dist = center_dist(a.predict_bbox(), b.predict_bbox())
                    adist = max(self._adaptive_dist(a), self._adaptive_dist(b))
                    ov = iou(a.predict_bbox(), b.predict_bbox())
                    ssize = size_similarity(a.bbox, b.bbox)
                    if emb_cost <= 0.24 and (ov >= 0.18 or dist <= adist * 0.45) and ssize >= 0.60:
                        keep, drop = (a, b) if a.hit_count >= b.hit_count else (b, a)
                        self._merge_track_into(keep, drop)
                        changed = True
                        break

    def _match_cost(self, det: dict, tr: Track) -> float:
        det_box = (det["x"], det["y"], det["w"], det["h"])
        pred_box = tr.predict_bbox()

        tr_iou = iou(det_box, pred_box)
        tr_dist = center_dist(det_box, pred_box)
        sz_sim = size_similarity(det_box, pred_box)
        ar_sim = aspect_similarity(det_box, pred_box)
        adist = self._adaptive_dist(tr)

        det_emb = det.get("embedding")
        emb_cost = cosine_distance(det_emb, tr.embedding)
        col_sim = color_hist_sim(det.get("crop"), tr.get_representative_crop())

        has_embed = det_emb is not None and tr.embedding is not None

        if has_embed:
            # embedding varsa motion daha gevşek olabilir
            if sz_sim < 0.35 or ar_sim < 0.45:
                return float("inf")
            if emb_cost > 0.55 and tr_dist > adist:
                return float("inf")
            return (
                emb_cost * 0.48
                + (tr_dist / max(adist, 1.0)) * 0.18
                + (1.0 - max(tr_iou, 0.0)) * 0.12
                + (1.0 - sz_sim) * 0.10
                + (1.0 - ar_sim) * 0.05
                + (1.0 - col_sim) * 0.07
            )

        # embedding yoksa yeni track açmayı zorlaştıracak daha katı motion gate
        if tr_iou < self.iou_threshold and tr_dist > adist * 0.75:
            return float("inf")
        if sz_sim < 0.45 or ar_sim < 0.55:
            return float("inf")
        if col_sim < 0.26:
            return float("inf")

        return (
            (1.0 - max(tr_iou, 0.0)) * 0.28
            + (tr_dist / max(adist, 1.0)) * 0.30
            + (1.0 - sz_sim) * 0.16
            + (1.0 - ar_sim) * 0.08
            + (1.0 - col_sim) * 0.18
        )

    def _try_reid_by_embedding(self, det: dict, frame_idx: int) -> Track | None:
        det_emb = det.get("embedding")
        if det_emb is None:
            return None

        best_track = None
        best_dist = self.EMBED_REID_THRESHOLD

        for tr in list(self._finished_tracks):
            if not tr.is_confirmed:
                continue
            if tr.is_poster_like or tr.is_static_suspect:
                continue
            if tr.embedding is None:
                continue
            if frame_idx - tr.last_seen_frame > self.LOST_REID_WINDOW:
                continue

            dist = cosine_distance(det_emb, tr.embedding)
            if dist < best_dist:
                best_dist = dist
                best_track = tr

        if best_track is not None:
            self._finished_tracks.remove(best_track)
            best_track.is_finished = False
            best_track.age = 0
            best_track.miss_count = 0
            best_track.consecutive_hits = 1
            return best_track

        return None

    def update(self, detections: list[dict], frame_idx: int) -> list[Track]:
        self._prune_dead_tracks()

        if not detections:
            for tr in self._tracks:
                tr.mark_missed()
            self._promote_pending_to_tracks(frame_idx)
            return [tr for tr in self._tracks if tr.is_confirmed]

        n_d = len(detections)
        n_t = len(self._tracks)

        cost = np.full((n_d, n_t), 1e6, dtype=np.float64)

        for i, det in enumerate(detections):
            for j, tr in enumerate(self._tracks):
                c = self._match_cost(det, tr)
                cost[i, j] = c if not math.isinf(c) else 1e6

        matched_det_ids = set()
        matched_track_ids = set()

        if n_d > 0 and n_t > 0:
            for di, tj in _hungarian(cost):
                if cost[di, tj] >= self.MATCH_THRESHOLD:
                    continue

                det = detections[di]
                tr = self._tracks[tj]

                tr.update(
                    det["x"], det["y"], det["w"], det["h"], frame_idx,
                    crop=det.get("crop"),
                    is_poster_like=bool(det.get("is_poster_like", False)),
                    mask_state=str(det.get("mask_state", "unknown")),
                    mask_score=float(det.get("mask_score", 0.50)),
                    embedding=det.get("embedding"),
                    emotion_safe=bool(det.get("emotion_safe", False)),
                    allow_static_people=bool(det.get("allow_static_people", False)),
                )

                if self._can_accept_emotion(tr, det):
                    tr.add_emotion(det["emotions"], weight=float(det.get("emotion_weight", 1.0)), frame_idx=frame_idx)

                if tr.hit_count >= self.min_hits:
                    tr.is_confirmed = True
                    self._ensure_display_id(tr)

                matched_det_ids.add(di)
                matched_track_ids.add(tr.track_id)

        unmatched_dets = []
        for i, det in enumerate(detections):
            if i in matched_det_ids:
                continue

            reid = self._try_reid_by_embedding(det, frame_idx)
            if reid is not None:
                reid.update(
                    det["x"], det["y"], det["w"], det["h"], frame_idx,
                    crop=det.get("crop"),
                    is_poster_like=bool(det.get("is_poster_like", False)),
                    mask_state=str(det.get("mask_state", "unknown")),
                    mask_score=float(det.get("mask_score", 0.50)),
                    embedding=det.get("embedding"),
                    emotion_safe=bool(det.get("emotion_safe", False)),
                    allow_static_people=bool(det.get("allow_static_people", False)),
                )

                if self._can_accept_emotion(reid, det):
                    reid.add_emotion(det["emotions"], weight=float(det.get("emotion_weight", 1.0)), frame_idx=frame_idx)

                reid.is_confirmed = True
                self._ensure_display_id(reid)
                self._tracks.append(reid)
                matched_track_ids.add(reid.track_id)
            else:
                unmatched_dets.append(det)

        self._update_pending(unmatched_dets, frame_idx)
        self._promote_pending_to_tracks(frame_idx)
        self._merge_duplicate_tracks()

        for tr in self._tracks:
            if tr.track_id not in matched_track_ids:
                # pending’den yeni oluşan aynı frame track'leri boş yere miss etme
                if tr.last_seen_frame != frame_idx:
                    tr.mark_missed()
            elif tr.hit_count >= self.min_hits:
                tr.is_confirmed = True
                self._ensure_display_id(tr)

        return [tr for tr in self._tracks if tr.is_confirmed]

    def finalize(self) -> list[Track]:
        for tr in self._tracks:
            tr.is_finished = True
            if tr.hit_count >= self.min_hits:
                tr.is_confirmed = True
                self._ensure_display_id(tr)
                self._finished_tracks.append(tr)
        self._tracks = []

        unique = {}
        for tr in self._finished_tracks:
            if not tr.is_confirmed:
                continue
            unique[tr.track_id] = tr
        return list(unique.values())