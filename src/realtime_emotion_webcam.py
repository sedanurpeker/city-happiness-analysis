from __future__ import annotations

"""
Canlı Duygu Analizi — hsemotion tabanlı, kalibrasyon destekli

Kurulum:
    pip install hsemotion-onnx opencv-python pillow numpy

Çalıştırma:
    python src/realtime_emotion_webcam.py --camera 0 --analyze-every 2 --min-face 80

Debug için:
    python src/realtime_emotion_webcam.py --camera 0 --analyze-every 2 --min-face 80 --debug
"""

import argparse
import collections
import math
import os
import time
from dataclasses import dataclass, field
from typing import Deque

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from hsemotion_onnx.facial_emotions import HSEmotionRecognizer
except ImportError:
    raise SystemExit(
        "hsemotion-onnx bulunamadı.\n"
        "Kurmak için: pip install hsemotion-onnx"
    )


# hsemotion 8 sınıf döndürür:
# Anger, Contempt, Disgust, Fear, Happiness, Neutral, Sadness, Surprise
# Burada 5 ana sınıfa indiriyoruz.
# ÖNEMLİ: Fear artık sad'e çevrilmedi. Çünkü sende gereksiz üzgün sonucuna kayıyordu.
HSEQ_TO_5 = {
    "Anger": "angry",
    "Contempt": "angry",
    "Disgust": "angry",
    "Fear": "unknown",
    "Happiness": "happy",
    "Neutral": "neutral",
    "Sadness": "sad",
    "Surprise": "surprise",
}

SHOW_EMOTIONS = ["happy", "sad", "neutral", "angry", "surprise"]

EMOTION_TR = {
    "happy": "Mutlu",
    "sad": "Üzgün",
    "neutral": "Nötr",
    "angry": "Kızgın",
    "surprise": "Şaşkın",
    "unknown": "Analiz ediliyor",
}

COLORS = {
    "happy": (0, 210, 80),
    "sad": (255, 160, 0),
    "neutral": (190, 190, 190),
    "angry": (0, 0, 210),
    "surprise": (210, 0, 210),
    "unknown": (150, 150, 150),
}

# Son çıktına göre surprise fazla tetikleniyordu.
# Bu yüzden surprise eşiğini yükselttik.
DELTA_WIN = {
    "happy": 12,
    "sad": 18,
    "angry": 18,
    "surprise": 28,
}

FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def get_font(size=22):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


FONT = get_font(22)
FONT_BIG = get_font(36)
FONT_SMALL = get_font(17)


def draw_box_label(frame, x, y, w, h, text, color):
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)

    draw.rectangle([(x, y), (x + w, y + h)], outline=color, width=3)

    bbox = draw.textbbox((0, 0), text, font=FONT)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    top = max(0, y - th - 12)
    draw.rectangle([(x, top), (x + tw + 12, y)], fill=color)
    draw.text((x + 6, top + 3), text, font=FONT, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_status(frame, text):
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.rectangle([(10, 10), (390, 45)], fill=(60, 60, 60))
    draw.text((18, 15), text, font=FONT_SMALL, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def draw_calib_overlay(frame, secs_left, n):
    fh, fw = frame.shape[:2]

    dark = frame.copy()
    cv2.rectangle(dark, (0, 0), (fw, fh), (20, 20, 20), -1)
    ov = cv2.addWeighted(dark, 0.6, frame, 0.4, 0)

    pil = Image.fromarray(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)

    lines = [
        ("KALİBRASYON", FONT_BIG, fh // 2 - 90),
        ("Nötr yüzle kameraya düz bakın", FONT, fh // 2 - 25),
        (f"{math.ceil(secs_left)} sn", FONT_BIG, fh // 2 + 25),
        (f"Toplanan örnek: {n}", FONT_SMALL, fh // 2 + 85),
    ]

    for msg, font, yp in lines:
        bbox = draw.textbbox((0, 0), msg, font=font)
        tw = bbox[2] - bbox[0]
        draw.text(((fw - tw) // 2, yp), msg, font=font, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


class EmotionDetector:
    def __init__(self, model_name="enet_b0_8_best_afew", debug=False):
        self.debug = debug
        self.rec = HSEmotionRecognizer(model_name=model_name)

        self.default_labels = [
            "Anger",
            "Contempt",
            "Disgust",
            "Fear",
            "Happiness",
            "Neutral",
            "Sadness",
            "Surprise",
        ]

        print("Model labels:", getattr(self.rec, "labels", None))

    def scores(self, face_bgr: np.ndarray) -> dict[str, float]:
        try:
            if face_bgr is None or face_bgr.size == 0:
                return {e: 0.0 for e in SHOW_EMOTIONS}

            result = self.rec.predict_emotions(face_bgr, logits=False)

            if self.debug:
                print("RAW RESULT:", result)

            emotion_probs = None
            predicted_label = None

            if isinstance(result, tuple):
                first = result[0] if len(result) > 0 else None
                second = result[1] if len(result) > 1 else None

                if isinstance(first, str):
                    predicted_label = first
                elif isinstance(first, (list, tuple, np.ndarray)):
                    emotion_probs = first

                if isinstance(second, str):
                    predicted_label = second
                elif isinstance(second, (list, tuple, np.ndarray)):
                    emotion_probs = second

            elif isinstance(result, (list, tuple, np.ndarray)):
                emotion_probs = result

            elif isinstance(result, str):
                predicted_label = result

            labels = getattr(self.rec, "labels", None) or self.default_labels

            five = {e: 0.0 for e in SHOW_EMOTIONS}

            if emotion_probs is not None:
                arr = np.asarray(emotion_probs, dtype=np.float32).flatten()

                if arr.size == len(labels):
                    raw = {
                        lbl: float(prob) * 100.0
                        for lbl, prob in zip(labels, arr)
                    }

                    unknown_score = 0.0

                    for hse_lbl, prob in raw.items():
                        target = HSEQ_TO_5.get(hse_lbl)

                        if target in SHOW_EMOTIONS:
                            five[target] += prob
                        elif target == "unknown":
                            unknown_score += prob

                    total = sum(five.values())

                    if total > 0:
                        five = {k: v / total * 100.0 for k, v in five.items()}

                    # Fear çok yüksekse ama diğer net duygu yoksa bunu zorla sad yapmıyoruz.
                    # Böylece nötr yüzün üzgün/sürpriz sanılması azalır.
                    if unknown_score >= 45 and max(five.values()) < 45:
                        return {
                            "happy": 0.0,
                            "sad": 0.0,
                            "neutral": 100.0,
                            "angry": 0.0,
                            "surprise": 0.0,
                        }

                    return five

                if self.debug:
                    print("[WARN] Prob length uyumsuz:", arr.size, "labels:", len(labels))

            if predicted_label:
                mapped = HSEQ_TO_5.get(predicted_label)

                if mapped in SHOW_EMOTIONS:
                    five[mapped] = 100.0
                else:
                    five["neutral"] = 100.0

                return five

            print("[WARN] Model sonucu okunamadı:", result)
            return {e: 0.0 for e in SHOW_EMOTIONS}

        except Exception as ex:
            print("[EmotionDetector ERROR]", repr(ex))
            return {e: 0.0 for e in SHOW_EMOTIONS}


def detect_faces(face_cascade, frame, min_face):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_face, min_face),
    )

    return faces


def run_calibration(cap, detector, face_cascade, min_face, duration=5.0):
    print("Kalibrasyon başlıyor — nötr yüzle düz bakın...")

    accum = {e: [] for e in SHOW_EMOTIONS}
    start = time.time()

    while True:
        elapsed = time.time() - start

        if elapsed >= duration:
            break

        ok, frame = cap.read()

        if not ok:
            continue

        faces = detect_faces(face_cascade, frame, min_face)

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

            x = max(0, x)
            y = max(0, y)
            w = min(w, frame.shape[1] - x)
            h = min(h, frame.shape[0] - y)

            crop = frame[y:y + h, x:x + w]
            s = detector.scores(crop)

            if sum(s.values()) > 0:
                for e in SHOW_EMOTIONS:
                    accum[e].append(s.get(e, 0.0))

        n = sum(len(v) for v in accum.values())
        disp = draw_calib_overlay(frame, duration - elapsed, n)
        cv2.imshow("Canli Duygu Analizi", disp)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise SystemExit("Kullanıcı çıktı.")

    total_samples = sum(len(v) for v in accum.values())

    if total_samples == 0:
        print("[UYARI] Kalibrasyonda geçerli duygu skoru alınamadı.")
        print("[UYARI] Baseline varsayılan nötr ayarlandı.")

        baseline = {
            "happy": 5.0,
            "sad": 8.0,
            "neutral": 75.0,
            "angry": 8.0,
            "surprise": 4.0,
        }

        bstd = {e: 5.0 for e in SHOW_EMOTIONS}
        return baseline, bstd

    baseline = {
        e: float(np.mean(accum[e])) if accum[e] else 0.0
        for e in SHOW_EMOTIONS
    }

    bstd = {
        e: float(np.std(accum[e])) if len(accum[e]) > 1 else 5.0
        for e in SHOW_EMOTIONS
    }

    print("Baseline mean:", {e: f"{v:.1f}" for e, v in baseline.items()})
    print("Baseline std: ", {e: f"{v:.1f}" for e, v in bstd.items()})

    return baseline, bstd


def decide_emotion(scores, baseline, bstd):
    if sum(scores.values()) <= 0:
        return "unknown", 0.0

    raw_winner = max(scores, key=scores.get)
    raw_score = scores.get(raw_winner, 0.0)

    # Nötr skoru makulse önce nötrü koru.
    # Çünkü çıktında nötr yüz bazen sad/angry tarafına kayıyordu.
    neutral_score = scores.get("neutral", 0.0)

    if raw_winner == "neutral" and neutral_score >= 25:
        return "neutral", neutral_score

    if neutral_score >= 35 and raw_score < 55:
        return "neutral", neutral_score

    deltas = {
        e: scores.get(e, 0.0) - baseline.get(e, 0.0)
        for e in SHOW_EMOTIONS
    }

    non_neutral = {
        e: d
        for e, d in deltas.items()
        if e != "neutral"
    }

    def thr(e):
        base_thr = DELTA_WIN.get(e, 18)
        adapt_thr = baseline.get(e, 0.0) * 0.30 + bstd.get(e, 5.0) * 2.2
        return max(base_thr, adapt_thr)

    candidates = {
        e: d
        for e, d in non_neutral.items()
        if d >= thr(e)
    }

    if candidates:
        winner = max(candidates, key=lambda e: candidates[e])
        return winner, scores.get(winner, 0.0)

    # Çok net skor varsa baseline'a rağmen göster.
    if raw_winner == "happy" and raw_score >= 60:
        return "happy", raw_score

    if raw_winner == "angry" and raw_score >= 65:
        return "angry", raw_score

    if raw_winner == "sad" and raw_score >= 65:
        return "sad", raw_score

    if raw_winner == "surprise" and raw_score >= 75:
        return "surprise", raw_score

    return "neutral", neutral_score


@dataclass
class Track:
    tid: int
    x: int
    y: int
    w: int
    h: int
    last_seen: float
    history: Deque[tuple[str, float]] = field(
        default_factory=lambda: collections.deque(maxlen=7)
    )

    @property
    def center(self):
        return self.x + self.w / 2.0, self.y + self.h / 2.0


def closest_track(tracks, cx, cy, ww, hh):
    best = None
    best_d = 1e9

    for tr in tracks:
        tcx, tcy = tr.center
        d = math.hypot(cx - tcx, cy - tcy)

        if d < max(ww, hh) * 0.9 and d < best_d:
            best = tr
            best_d = d

    return best


def majority(history):
    labels = [e for e, _ in history if e != "unknown"]

    if not labels:
        return "unknown", 0.0

    lbl = collections.Counter(labels).most_common(1)[0][0]
    vals = [s for e, s in history if e == lbl]

    avg = float(np.mean(vals)) if vals else 0.0
    return lbl, avg


def main():
    parser = argparse.ArgumentParser(description="Canlı duygu analizi — hsemotion")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--analyze-every", type=int, default=2)
    parser.add_argument("--min-face", type=int, default=80)
    parser.add_argument("--calib-secs", type=float, default=5.0)
    parser.add_argument("--no-calib", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--model",
        default="enet_b0_8_best_afew",
        choices=["enet_b0_8_best_afew", "enet_b2_8"],
    )

    args = parser.parse_args()

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    if face_cascade.empty():
        raise SystemExit("Haar cascade yüklenemedi.")

    print("Model yükleniyor...")
    detector = EmotionDetector(model_name=args.model, debug=args.debug)
    print("Model hazır.")

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise SystemExit("Kamera açılamadı.")

    if args.no_calib:
        baseline = {
            "happy": 5.0,
            "sad": 8.0,
            "neutral": 75.0,
            "angry": 8.0,
            "surprise": 4.0,
        }
        bstd = {e: 5.0 for e in SHOW_EMOTIONS}
        print("Kalibrasyon atlandı.")
    else:
        baseline, bstd = run_calibration(
            cap,
            detector,
            face_cascade,
            args.min_face,
            args.calib_secs,
        )

    frame_idx = 0
    next_id = 1
    tracks = []

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            display = frame.copy()
            now = time.time()

            faces = detect_faces(face_cascade, frame, args.min_face)

            for x, y, w, h in faces:
                x = max(0, x)
                y = max(0, y)
                w = min(w, frame.shape[1] - x)
                h = min(h, frame.shape[0] - y)

                crop = frame[y:y + h, x:x + w]

                cx = x + w / 2.0
                cy = y + h / 2.0

                tr = closest_track(tracks, cx, cy, w, h)

                if tr is None:
                    tr = Track(next_id, x, y, w, h, now)
                    tracks.append(tr)
                    next_id += 1

                tr.x = x
                tr.y = y
                tr.w = w
                tr.h = h
                tr.last_seen = now

                if frame_idx % max(1, args.analyze_every) == 0:
                    s = detector.scores(crop)
                    emotion, score = decide_emotion(s, baseline, bstd)
                    tr.history.append((emotion, score))

                    if args.debug:
                        print(
                            "SCORES:",
                            {k: round(v, 1) for k, v in s.items()},
                            "=>",
                            emotion,
                        )

                lbl, avg = majority(tr.history)

                if lbl == "unknown":
                    text = EMOTION_TR["unknown"]
                else:
                    text = f"{EMOTION_TR.get(lbl, lbl)} {avg:.0f}%"

                color = COLORS.get(lbl, COLORS["unknown"])
                display = draw_box_label(display, x, y, w, h, text, color)

            tracks = [tr for tr in tracks if now - tr.last_seen < 1.5]

            display = draw_status(display, "R: kalibre et   Q: cikis")

            cv2.imshow("Canli Duygu Analizi", display)

            frame_idx += 1

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("r"):
                baseline, bstd = run_calibration(
                    cap,
                    detector,
                    face_cascade,
                    args.min_face,
                    args.calib_secs,
                )

                for tr in tracks:
                    tr.history.clear()

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()