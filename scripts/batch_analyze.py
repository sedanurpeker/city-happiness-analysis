"""
batch_analyze.py - Tum sehir videolarini sirayla analiz eder.

Kullanim:
    python scripts/batch_analyze.py

Proje kok klasoründen calistir.
Tamamlanan videolar log'a kaydedilir.
Yarida kalirsa COMPLETED_CITIES listesine analiz edilen
şehirleri ekleyip tekrar çalıştırabilirsin.
"""

import subprocess
import sys
import json
import time
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# YAPILANDIRMA
# ---------------------------------------------------------------------------

PROFILE     = "city"
DETECTOR    = "retinaface"
FRAME_STEP  = "0.10"

OUT_DIR     = "data/outputs"
VIDEO_DIR   = "data/videos"

# Yarıda kalan çalışmada tekrar edilmeyecek şehir ve videolar
COMPLETED_CITIES = []

COMPLETED_VIDEOS = []

# ---------------------------------------------------------------------------
# VİDEO LİSTESİ
# ---------------------------------------------------------------------------

VIDEOS = [

    # -------------------------------------------------------------------
    # EGE BÖLGESİ
    # -------------------------------------------------------------------

    ("İzmir_morning.mp4",       "Izmir",      "morning"),
    ("İzmir_afternoon.mp4",     "Izmir",      "afternoon"),
    ("İzmir_evening.mp4",       "Izmir",      "evening"),

    ("Muğla_morning.mp4",       "Mugla",      "morning"),
    ("Muğla_afternoon.mp4",     "Mugla",      "afternoon"),
    ("Muğla_evening.mp4",       "Mugla",      "evening"),

    ("Çanakkale_morning.mp4",   "Canakkale",  "morning"),
    ("Çanakkale_afternoon.mp4", "Canakkale",  "afternoon"),
    ("Çanakkale_evening.mp4",   "Canakkale",  "evening"),

    # -------------------------------------------------------------------
    # MARMARA BÖLGESİ
    # -------------------------------------------------------------------

    ("İstanbul_morning.mp4",    "Istanbul",   "morning"),
    ("İstanbul_afternoon.mp4",  "Istanbul",   "afternoon"),
    ("İstanbul_evening.mp4",    "Istanbul",   "evening"),

    ("Bursa_morning.mp4",       "Bursa",      "morning"),
    ("Bursa_afternoon.mp4",     "Bursa",      "afternoon"),
    ("Bursa_evening.mp4",       "Bursa",      "evening"),

    ("Edirne_morning.mp4",      "Edirne",     "morning"),
    ("Edirne_afternoon.mp4",    "Edirne",     "afternoon"),
    ("Edirne_evening.mp4",      "Edirne",     "evening"),

    # -------------------------------------------------------------------
    # AKDENİZ BÖLGESİ
    # -------------------------------------------------------------------

    ("Antalya_morning.mp4",     "Antalya",    "morning"),

    ("Antlaya_afternoon.mp4",   "Antalya",    "afternoon"),

    ("Antalya_evening.mp4",     "Antalya",    "evening"),

    ("Hatay_morning.mp4",       "Hatay",      "morning"),
    ("Hatay_afternoon.mp4",     "Hatay",      "afternoon"),
    ("Hatay_evening.mp4",       "Hatay",      "evening"),

    ("Adana_morning.mp4",       "Adana",      "morning"),
    ("Adana_afternoon.mp4",     "Adana",      "afternoon"),
    ("Adana_evening.mp4",       "Adana",      "evening"),

    # -------------------------------------------------------------------
    # İÇ ANADOLU BÖLGESİ
    # -------------------------------------------------------------------

    ("Ankara_morning.mp4",      "Ankara",     "morning"),
    ("Ankara_afternoon.mp4",    "Ankara",     "afternoon"),
    ("Ankara_evening.mp4",      "Ankara",     "evening"),

    ("Eskişehir_morning.mp4",   "Eskisehir",  "morning"),
    ("Eskişehir_afternoon.mp4", "Eskisehir",  "afternoon"),
    ("Eskişehir_evening.mp4",   "Eskisehir",  "evening"),

    ("Konya_morning.mp4",       "Konya",      "morning"),
    ("Konya_afternoon.mp4",     "Konya",      "afternoon"),
    ("Konya_evening.mp4",       "Konya",      "evening"),

    # -------------------------------------------------------------------
    # KARADENİZ BÖLGESİ
    # -------------------------------------------------------------------

    ("Samsun_morning.mp4",      "Samsun",     "morning"),
    ("Samsun_afternoon.mp4",    "Samsun",     "afternoon"),
    ("Samsun_evening.mp4",      "Samsun",     "evening"),

    ("Trabzon_morning.mp4",     "Trabzon",    "morning"),
    ("Trabzon_afternoon.mp4",   "Trabzon",    "afternoon"),
    ("Trabzon_evening.mp4",     "Trabzon",    "evening"),

    ("Ordu_morning.mp4",        "Ordu",       "morning"),
    ("Ordu_afternoon.mp4",      "Ordu",       "afternoon"),
    ("Ordu_evening.mp4",        "Ordu",       "evening"),

    # -------------------------------------------------------------------
    # DOĞU ANADOLU BÖLGESİ
    # -------------------------------------------------------------------

    ("Van_morning.mp4",         "Van",        "morning"),
    ("Van_afternoon.mp4",       "Van",        "afternoon"),
    ("Van_evening.mp4",         "Van",        "evening"),

    ("Malatya_morning.mp4",     "Malatya",    "morning"),
    ("Malatya_afternoon.mp4",   "Malatya",    "afternoon"),
    ("Malatya_evening.mp4",     "Malatya",    "evening"),

    ("Erzurum_morning.mp4",     "Erzurum",    "morning"),
    ("Erzurum_afternoon.mp4",   "Erzurum",    "afternoon"),
    ("Erzurum_evening.mp4",     "Erzurum",    "evening"),

    # -------------------------------------------------------------------
    # GÜNEYDOĞU ANADOLU BÖLGESİ
    # -------------------------------------------------------------------

    ("Gaziantep_morning.mp4",   "Gaziantep",  "morning"),
    ("Gaziantep_afternoon.mp4", "Gaziantep",  "afternoon"),
    ("Gaziantep_evening.mp4",   "Gaziantep",  "evening"),

    ("Şanlıurfa_morning.mp4",   "Sanliurfa",  "morning"),
    ("Şanlıurfa_afternoon.mp4", "Sanliurfa",  "afternoon"),
    ("Şanlıurfa_evening.mp4",   "Sanliurfa",  "evening"),

    ("Diyarbakır_morning.mp4",  "Diyarbakir", "morning"),
    ("Diyarbakır_afternoon.mp4","Diyarbakir", "afternoon"),
    ("Diyarbakır_evening.mp4",  "Diyarbakir", "evening"),
]

# ---------------------------------------------------------------------------
# LOG
# ---------------------------------------------------------------------------

LOG_FILE = Path(OUT_DIR) / "batch_log.json"

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

results = []

def log(msg: str):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)

# ---------------------------------------------------------------------------
# ÖN KONTROL
# ---------------------------------------------------------------------------

log("=" * 70)
log("BATCH ANALİZ BAŞLATILIYOR")
log(f"Profil      : {PROFILE}")
log(f"Detector    : {DETECTOR}")
log(f"Frame-step  : {FRAME_STEP}")
log(f"Toplam video: {len(VIDEOS)}")
log("=" * 70)

missing = []

for fname, city, tp in VIDEOS:
    p = Path(VIDEO_DIR) / fname

    if not p.exists():
        missing.append(fname)

if missing:
    log(f"\nUYARI: {len(missing)} dosya bulunamadı:\n")

    for f in missing:
        log(f"  EKSIK: {f}")

    log("")

# ---------------------------------------------------------------------------
# ANA DÖNGÜ
# ---------------------------------------------------------------------------

total = len(VIDEOS)

done = 0
skipped = 0
failed = 0

start_total = time.time()

for idx, (fname, city, time_period) in enumerate(VIDEOS, start=1):

    # ---------------------------------------------------------------
    # ŞEHİR BAZLI SKIP
    # ---------------------------------------------------------------

    if city in COMPLETED_CITIES:
        log(f"[{idx}/{total}] ATLANDI (şehir tamamlandı): {city} — {time_period}")
        skipped += 1
        continue

    # ---------------------------------------------------------------
    # VİDEO BAZLI SKIP
    # ---------------------------------------------------------------

    if fname in COMPLETED_VIDEOS:
        log(f"[{idx}/{total}] ATLANDI (video tamamlandı): {fname}")
        skipped += 1
        continue

    # ---------------------------------------------------------------

    video_path = str(Path(VIDEO_DIR) / fname)

    log(f"\n[{idx}/{total}] {city} — {time_period}")
    log(f"  Dosya: {fname}")

    # ---------------------------------------------------------------

    if not Path(video_path).exists():

        log("  ATLANDI: Dosya bulunamadı.")

        results.append({
            "video": fname,
            "city": city,
            "time_period": time_period,
            "status": "missing"
        })

        skipped += 1
        continue

    # ---------------------------------------------------------------

    cmd = [
        sys.executable,
        "src/video_to_emotions.py",

        "--video",       video_path,
        "--city",        city,
        "--time-period", time_period,

        "--profile",     PROFILE,
        "--detector",    DETECTOR,
        "--frame-step",  FRAME_STEP,

        "--out-dir",     OUT_DIR,
    ]

    t0 = time.time()

    try:

        proc = subprocess.run(cmd, text=True)

        elapsed = time.time() - t0

        # -----------------------------------------------------------

        if proc.returncode == 0:

            log(f"  TAMAMLANDI ({elapsed / 60:.1f} dk)")

            results.append({
                "video": fname,
                "city": city,
                "time_period": time_period,
                "status": "ok",
                "elapsed_s": round(elapsed)
            })

            done += 1

        else:

            log(f"  HATA (returncode={proc.returncode})")

            results.append({
                "video": fname,
                "city": city,
                "time_period": time_period,
                "status": "error",
                "returncode": proc.returncode
            })

            failed += 1

    except Exception as e:

        log(f"  ISTISNA: {e}")

        results.append({
            "video": fname,
            "city": city,
            "time_period": time_period,
            "status": "exception",
            "error": str(e)
        })

        failed += 1

    # ---------------------------------------------------------------
    # ARA LOG KAYDET
    # ---------------------------------------------------------------

    with open(LOG_FILE, "w", encoding="utf-8") as f:

        json.dump({
            "updated_at": datetime.now().isoformat(),
            "profile": PROFILE,
            "detector": DETECTOR,
            "frame_step": FRAME_STEP,
            "results": results
        },
        f,
        ensure_ascii=False,
        indent=2)

# ---------------------------------------------------------------------------
# ÖZET
# ---------------------------------------------------------------------------

total_elapsed = time.time() - start_total

log("\n" + "=" * 70)
log("BATCH ANALİZ TAMAMLANDI")
log(f"  Toplam süre : {total_elapsed / 3600:.1f} saat")
log(f"  Başarılı    : {done}")
log(f"  Atlanan     : {skipped}")
log(f"  Hatalı      : {failed}")
log(f"  Log dosyası : {LOG_FILE}")
log("=" * 70)