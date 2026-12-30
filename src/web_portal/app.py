import sys
import os
import re
import json
import subprocess
import glob
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from flask import Flask, render_template, request, url_for, send_from_directory, jsonify
from werkzeug.utils import secure_filename

from src.db import get_session
from src.models import CityEmotionSummary, GRAResults, TimeEmotionSummary

import requests
import imageio_ffmpeg


app = Flask(__name__, template_folder="templates", static_folder="static")

TURKIYE_API = "https://turkiyeapi.dev/api/v1/provinces"

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "data", "uploaded_videos")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "data", "outputs")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/uploaded_video/<path:filename>")
def uploaded_video(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/output_video/<path:filename>")
def output_video(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)


def is_valid_city(name: str) -> bool:
    """Şehir adı dosya adında kullanıldığı için yalnızca harf ve boşluk kabul edilir."""
    return re.fullmatch(r"[^\W\d_]+(?: [^\W\d_]+)*", name) is not None


def convert_video_to_web_mp4(input_path: str, output_path: str) -> bool:
    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

        ffmpeg_cmd = [
            ffmpeg_exe,
            "-y",
            "-i", input_path,
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            output_path,
        ]

        result = subprocess.run(
            ffmpeg_cmd,
            cwd=BASE_DIR,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            print("FFMPEG dönüşüm hatası:")
            print(result.stderr)
            return False

        return os.path.exists(output_path)

    except Exception as e:
        print("Video web formatına çevrilemedi:", e)
        return False


def norm_tr(s: str):
    s = (s or "").strip()

    city_aliases = {
        "istanbul": "istanbul",
        "ıstanbul": "istanbul",
        "İstanbul": "istanbul",
        "Istanbul": "istanbul",
        "izmir": "izmir",
        "ızmir": "izmir",
        "İzmir": "izmir",
        "Izmir": "izmir",
    }

    if s in city_aliases:
        return city_aliases[s]

    return s.lower() \
        .replace("ı", "i") \
        .replace("İ", "i") \
        .replace("ş", "s") \
        .replace("ğ", "g") \
        .replace("ü", "u") \
        .replace("ö", "o") \
        .replace("ç", "c")


def get_city_info(city_name: str):
    try:
        r = requests.get(TURKIYE_API, timeout=20)
        if r.status_code == 200:
            data = r.json().get("data", [])
            target = norm_tr(city_name)

            for c in data:
                api_name = norm_tr(c.get("name", ""))

                if target == api_name:
                    plate = c.get("plate_number") or c.get("id") or "-"
                    region = c.get("region")

                    if isinstance(region, dict):
                        region = region.get("tr", region.get("en", "-"))

                    return {
                        "name": c.get("name"),
                        "plate_number": plate,
                        "area": c.get("area", "-"),
                        "population": c.get("population", "-"),
                        "region": region or "-",
                        "altitude": c.get("altitude", 0) or 0,
                    }

    except Exception as e:
        print("API Hatası:", e)

    return None


def extract_lat_lon(province_obj: dict):
    for a, b in [("lat", "lng"), ("latitude", "longitude"), ("lat", "lon")]:
        if a in province_obj and b in province_obj:
            try:
                return float(province_obj[a]), float(province_obj[b])
            except Exception:
                pass

    for parent in ["center", "location", "coordinates", "geo"]:
        if isinstance(province_obj.get(parent), dict):
            p = province_obj[parent]

            for a, b in [("lat", "lng"), ("latitude", "longitude"), ("lat", "lon")]:
                if a in p and b in p:
                    try:
                        return float(p[a]), float(p[b])
                    except Exception:
                        pass

    return None, None


def build_coord_map():
    try:
        r = requests.get(TURKIYE_API, timeout=20)
        r.raise_for_status()
        data = r.json().get("data", [])
    except Exception as e:
        print("TURKIYE_API coord hatası:", e)
        return {}

    coord_map = {}

    for c in data:
        name = c.get("name", "")
        lat, lon = extract_lat_lon(c)

        if lat is not None and lon is not None:
            coord_map[norm_tr(name)] = (lat, lon)

    return coord_map


def find_city_rank_from_latest_gra(db, city_name: str | None = None):
    latest_gra = db.query(GRAResults).filter(
        GRAResults.metric == "happiness_city"
    ).order_by(GRAResults.id.desc()).first()

    if not latest_gra:
        return None, []

    try:
        payload = json.loads(latest_gra.results_json)
        ranking = payload.get("ranking", [])

        if not city_name:
            return None, ranking

        for item in ranking:
            if str(item.get("city", "")).lower() == city_name.lower():
                return item, ranking

        return None, ranking

    except Exception as e:
        print("GRA JSON parse hatası:", e)
        return None, []


def make_city_card_from_rank(item: dict):
    return SimpleNamespace(
        city=item.get("city"),
        gra_score=float(item.get("final_score", item.get("grade", 0)) or 0),
        grade=float(item.get("grade", 0) or 0),
        final_score=float(item.get("final_score", item.get("grade", 0)) or 0),
        unique_people=int(item.get("unique_people", 0) or 0),
        total_faces=int(item.get("total_faces", 0) or 0),
        happy=float(item.get("happy", 0) or 0),
        sad=float(item.get("sad", 0) or 0),
        angry=float(item.get("angry", 0) or 0),
        fear=float(item.get("fear", 0) or 0),
        disgust=float(item.get("disgust", 0) or 0),
        surprise=float(item.get("surprise", 0) or 0),
        neutral=float(item.get("neutral", 0) or 0),
        filtered_out=0,
    )


def estimate_dominant_counts_from_rank(city_rank: dict):
    if not city_rank:
        return {}

    total_people = int(city_rank.get("unique_people", 0) or 0)

    if total_people <= 0:
        return {}

    emotion_keys = [
        "happy",
        "sad",
        "angry",
        "fear",
        "disgust",
        "surprise",
        "neutral",
    ]

    raw_counts = {
        key: int(round(float(city_rank.get(key, 0) or 0) * total_people))
        for key in emotion_keys
    }

    diff = total_people - sum(raw_counts.values())

    if diff != 0:
        max_key = max(emotion_keys, key=lambda k: float(city_rank.get(k, 0) or 0))
        raw_counts[max_key] = max(0, raw_counts[max_key] + diff)

    return {k: v for k, v in raw_counts.items() if v > 0}


@app.route("/")
def index():
    with next(get_session()) as db:
        _, ranking = find_city_rank_from_latest_gra(db)

        cities = []
        top_cities = ranking[:5] if ranking else []
        map_data = []

        for item in ranking:
            cities.append(make_city_card_from_rank(item))

    coord_map = build_coord_map()

    for city in cities:
        key = norm_tr(city.city)

        if key in coord_map:
            lat, lon = coord_map[key]

            map_data.append({
                "city": city.city,
                "lat": float(lat),
                "lon": float(lon),
                "score": float(city.gra_score or 0),
            })

    return render_template(
        "index.html",
        cities=cities,
        top_cities=top_cities,
        map_data=map_data
    )


@app.route("/ranking")
def ranking():
    with next(get_session()) as db:
        _, ranking_data = find_city_rank_from_latest_gra(db)

    return render_template(
        "ranking.html",
        ranking=ranking_data
    )


@app.route("/academic-report")
def academic_report_all():
    try:
        json_files = glob.glob(os.path.join(OUTPUT_FOLDER, "persons_*.json"))

        if not json_files:
            return render_template(
                "report_result.html",
                success=False,
                message="Rapor oluşturulamadı. data/outputs klasöründe persons_*.json dosyası bulunamadı.",
                stderr="Önce en az bir video analizi yapmalısın.",
                report_url=None
            )

        report_filename = "accuracy_report_all.txt"
        report_path = os.path.join(OUTPUT_FOLDER, report_filename)

        cmd = [
            sys.executable,
            os.path.join(BASE_DIR, "src", "accuracy_report.py"),
            "--json",
            *json_files,
            "--out-dir",
            OUTPUT_FOLDER
        ]

        result = subprocess.run(
            cmd,
            cwd=BASE_DIR,
            capture_output=True,
            text=True
        )

        default_report = os.path.join(OUTPUT_FOLDER, "accuracy_report.txt")

        if os.path.exists(default_report):
            os.replace(default_report, report_path)

        if result.returncode != 0 or not os.path.exists(report_path):
            return render_template(
                "report_result.html",
                success=False,
                message="Rapor dosyası oluşturulamadı.",
                stderr=result.stderr or result.stdout,
                report_url=None
            )

        return render_template(
            "report_result.html",
            success=True,
            message="Tüm şehirler için akademik rapor oluşturuldu.",
            stderr="",
            report_url=url_for("download_report", filename=report_filename)
        )

    except Exception as e:
        return render_template(
            "report_result.html",
            success=False,
            message=f"Beklenmeyen hata oluştu: {e}",
            stderr=str(e),
            report_url=None
        )


@app.route("/academic-report/<string:city_name>")
def academic_report_city(city_name):
    try:
        safe_city = secure_filename(city_name)

        json_files = glob.glob(os.path.join(OUTPUT_FOLDER, f"persons_{city_name}_*.json"))

        if not json_files:
            json_files = glob.glob(os.path.join(OUTPUT_FOLDER, f"persons_{safe_city}_*.json"))

        if not json_files:
            return render_template(
                "report_result.html",
                success=False,
                message=f"{city_name} için rapor oluşturulamadı. Bu şehre ait persons JSON dosyası bulunamadı.",
                stderr="Önce bu şehir için video analizi yapılmış olmalı.",
                report_url=None
            )

        report_filename = f"accuracy_report_{safe_city}.txt"
        report_path = os.path.join(OUTPUT_FOLDER, report_filename)

        cmd = [
            sys.executable,
            os.path.join(BASE_DIR, "src", "accuracy_report.py"),
            "--json",
            *json_files,
            "--out-dir",
            OUTPUT_FOLDER
        ]

        result = subprocess.run(
            cmd,
            cwd=BASE_DIR,
            capture_output=True,
            text=True
        )

        default_report = os.path.join(OUTPUT_FOLDER, "accuracy_report.txt")

        if os.path.exists(default_report):
            os.replace(default_report, report_path)

        if result.returncode != 0 or not os.path.exists(report_path):
            return render_template(
                "report_result.html",
                success=False,
                message=f"{city_name} için rapor dosyası oluşturulamadı.",
                stderr=result.stderr or result.stdout,
                report_url=None
            )

        return render_template(
            "report_result.html",
            success=True,
            message=f"{city_name} için akademik rapor oluşturuldu.",
            stderr="",
            report_url=url_for("download_report", filename=report_filename)
        )

    except Exception as e:
        return render_template(
            "report_result.html",
            success=False,
            message=f"Beklenmeyen hata oluştu: {e}",
            stderr=str(e),
            report_url=None
        )


@app.route("/download-academic-report/<path:filename>")
def download_report(filename):
    return send_from_directory(
        OUTPUT_FOLDER,
        filename,
        as_attachment=True
    )


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template("upload.html")

    video_file = request.files.get("video")
    city = (request.form.get("city") or "").strip()
    time_period = request.form.get("time_period") or "unknown"

    if not video_file or video_file.filename == "":
        return render_template(
            "upload_result.html",
            success=False,
            message="Video dosyası seçilmedi.",
            city=city,
            is_city_mode=bool(city),
            stdout="",
            stderr="",
            original_video_url=None,
            annotated_video_url=None
        )

    if not allowed_file(video_file.filename):
        return render_template(
            "upload_result.html",
            success=False,
            message="Desteklenmeyen dosya formatı. MP4, AVI, MOV, MKV veya WEBM yükleyebilirsin.",
            city=city,
            is_city_mode=bool(city),
            stdout="",
            stderr="",
            original_video_url=None,
            annotated_video_url=None
        )

    if city and not is_valid_city(city):
        return render_template(
            "upload_result.html",
            success=False,
            message="Geçersiz şehir adı.",
            city="",
            is_city_mode=False,
            stdout="",
            stderr="",
            original_video_url=None,
            annotated_video_url=None
        ), 400

    original_name = secure_filename(video_file.filename)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{original_name}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    video_file.save(filepath)

    city_for_analysis = city if city else "GeneralVideo"
    original_video_url = url_for("uploaded_video", filename=filename)

    analysis_profile = "city_walking" if city else "generic_video"

    cmd = [
        sys.executable,
        os.path.join(BASE_DIR, "src", "video_to_emotions.py"),
        "--video", filepath,
        "--city", city_for_analysis,
        "--time-period", time_period,
        "--frame-step", "0.08" if city else "0.10",
        "--profile", analysis_profile,
    ]

    print("Video analiz komutu:", " ".join(cmd))

    try:
        result = subprocess.run(
            cmd,
            cwd=BASE_DIR,
            capture_output=True,
            text=True
        )

        annotated_filename = f"annotated_{Path(filepath).stem}.mp4"
        annotated_path = os.path.join(OUTPUT_FOLDER, annotated_filename)

        web_annotated_filename = f"web_{annotated_filename}"
        web_annotated_path = os.path.join(OUTPUT_FOLDER, web_annotated_filename)

        annotated_video_url = None

        if os.path.exists(annotated_path):
            converted = convert_video_to_web_mp4(
                input_path=annotated_path,
                output_path=web_annotated_path
            )

            if converted:
                annotated_video_url = url_for(
                    "output_video",
                    filename=web_annotated_filename
                )
            else:
                annotated_video_url = url_for(
                    "output_video",
                    filename=annotated_filename
                )

        if result.returncode != 0:
            return render_template(
                "upload_result.html",
                success=False,
                message="Video analizi sırasında hata oluştu.",
                city=city,
                is_city_mode=bool(city),
                stdout=result.stdout,
                stderr=result.stderr,
                original_video_url=original_video_url,
                annotated_video_url=annotated_video_url
            )

        if city:
            gra_cmd = [sys.executable, "-m", "src.gra"]
            subprocess.run(gra_cmd, cwd=BASE_DIR, capture_output=True, text=True)

            time_gra_cmd = [
                sys.executable,
                "-m",
                "src.gra_analysis",
                "--city",
                city
            ]
            subprocess.run(time_gra_cmd, cwd=BASE_DIR, capture_output=True, text=True)

        return render_template(
            "upload_result.html",
            success=True,
            message="Video analizi başarıyla tamamlandı.",
            city=city,
            is_city_mode=bool(city),
            stdout=result.stdout,
            stderr=result.stderr,
            original_video_url=original_video_url,
            annotated_video_url=annotated_video_url
        )

    except Exception as e:
        return render_template(
            "upload_result.html",
            success=False,
            message=f"Beklenmeyen hata oluştu: {e}",
            city=city,
            is_city_mode=bool(city),
            stdout="",
            stderr=str(e),
            original_video_url=original_video_url,
            annotated_video_url=None
        )


@app.route("/realtime")
def realtime():
    cmd = [
        sys.executable,
        os.path.join(BASE_DIR, "src", "realtime_emotion_webcam.py"),
        "--camera", "0",
        "--analyze-every", "2",
        "--min-face", "80"
    ]

    try:
        subprocess.Popen(cmd, cwd=BASE_DIR)
        return render_template("realtime.html", success=True)
    except Exception as e:
        return render_template("realtime.html", success=False, error=str(e))


@app.route("/city/<string:city_name>")
def city_detail(city_name):
    with next(get_session()) as db:
        city_rank, _ = find_city_rank_from_latest_gra(db, city_name)

        city_data = db.query(CityEmotionSummary).filter(
            CityEmotionSummary.city == city_name
        ).order_by(CityEmotionSummary.id.desc()).first()

        if city_rank:
            if city_data:
                city_data.unique_people = int(city_rank.get("unique_people", 0) or 0)
                city_data.total_faces = int(city_rank.get("total_faces", 0) or 0)

                city_data.happy = float(city_rank.get("happy", 0) or 0)
                city_data.sad = float(city_rank.get("sad", 0) or 0)
                city_data.angry = float(city_rank.get("angry", 0) or 0)
                city_data.fear = float(city_rank.get("fear", 0) or 0)
                city_data.disgust = float(city_rank.get("disgust", 0) or 0)
                city_data.surprise = float(city_rank.get("surprise", 0) or 0)
                city_data.neutral = float(city_rank.get("neutral", 0) or 0)
            else:
                city_data = make_city_card_from_rank(city_rank)

            gra_score = float(city_rank.get("final_score", city_rank.get("grade", 0)) or 0)
            dominant_counts = estimate_dominant_counts_from_rank(city_rank)

        else:
            gra_score = 0
            dominant_counts = {}

            if not city_data:
                return render_template("city.html", error=True, city_name=city_name)

            if city_data.dominant_counts_json:
                try:
                    dominant_counts = json.loads(city_data.dominant_counts_json)
                except Exception as e:
                    print("dominant_counts_json parse hatası:", e)

        segment_rows = db.query(TimeEmotionSummary).filter(
            TimeEmotionSummary.city == city_name
        ).order_by(
            TimeEmotionSummary.time_period.asc(),
            TimeEmotionSummary.segment_index.asc()
        ).all()

        latest_time_gra = db.query(GRAResults).filter_by(
            metric=f"happiness_time_period_{city_name.lower()}"
        ).order_by(GRAResults.id.desc()).first()

        time_gra_ranking = []

        if latest_time_gra:
            try:
                payload = json.loads(latest_time_gra.results_json)
                time_gra_ranking = payload.get("ranking", [])
            except Exception as e:
                print("Time GRA JSON çözümleme hatası:", e)

    total_unique_people = 0

    json_files = glob.glob(os.path.join(OUTPUT_FOLDER, f"persons_{city_name}_*.json"))

    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
                total_unique_people += int(data.get("total_persons", 0) or 0)
        except Exception as e:
            print("persons json okuma hatası:", e)

    valid_emotion_people = sum(int(v or 0) for v in dominant_counts.values())

    if total_unique_people <= 0:
        total_unique_people = int(city_data.unique_people or 0)

    filtered_people_count = max(0, total_unique_people - valid_emotion_people)

    api_info = get_city_info(city_name)

    timeline_data = {}

    for row in segment_rows:
        period = row.time_period or "unknown"

        if period not in timeline_data:
            timeline_data[period] = []

        timeline_data[period].append({
            "segment_index": int(row.segment_index or 0),
            "segment_label": f"{int(row.segment_start_s or 0)}-{int(row.segment_end_s or 0)} sn",
            "happy": float(row.happy or 0),
            "sad": float(row.sad or 0),
            "angry": float(row.angry or 0),
            "fear": float(row.fear or 0),
            "disgust": float(row.disgust or 0),
            "surprise": float(row.surprise or 0),
            "neutral": float(row.neutral or 0),
            "total_faces": int(row.total_faces or 0),
        })

    daypart_summary = []

    for period, rows in timeline_data.items():
        if not rows:
            continue

        total_faces = sum(int(r["total_faces"] or 0) for r in rows)

        if total_faces <= 0:
            avg_happy = sum(r["happy"] for r in rows) / len(rows)
            avg_sad = sum(r["sad"] for r in rows) / len(rows)
            avg_neutral = sum(r["neutral"] for r in rows) / len(rows)
        else:
            avg_happy = sum(r["happy"] * int(r["total_faces"] or 0) for r in rows) / total_faces
            avg_sad = sum(r["sad"] * int(r["total_faces"] or 0) for r in rows) / total_faces
            avg_neutral = sum(r["neutral"] * int(r["total_faces"] or 0) for r in rows) / total_faces

        daypart_summary.append({
            "period": period,
            "happy": avg_happy,
            "sad": avg_sad,
            "neutral": avg_neutral,
        })

    city_chart_data = {
        "city": city_data.city,
        "happy": float(city_data.happy or 0),
        "sad": float(city_data.sad or 0),
        "angry": float(city_data.angry or 0),
        "fear": float(city_data.fear or 0),
        "surprise": float(city_data.surprise or 0),
        "disgust": float(city_data.disgust or 0),
        "neutral": float(city_data.neutral or 0),
        "unique_people": int(city_data.unique_people or 0),
        "filtered_out": int(getattr(city_data, "filtered_out", 0) or 0),
        "gra_score": float(gra_score or 0),
    }

    return render_template(
    "city.html",
    city=city_data,
    city_chart_data=city_chart_data,
    api_info=api_info,
    gra_score=float(gra_score or 0),
    timeline_data=timeline_data,
    daypart_summary=daypart_summary,
    time_gra_ranking=time_gra_ranking,
    dominant_counts=dominant_counts,
    total_unique_people=total_unique_people,
    valid_emotion_people=valid_emotion_people,
    filtered_people_count=filtered_people_count,
)


def analyze_uploaded_video(video_file, city: str, time_period: str, prefix: str = ""):
    original_name = secure_filename(video_file.filename)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}{timestamp}_{original_name}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)

    video_file.save(filepath)

    city_for_analysis = city if city else "GeneralVideo"

    analysis_profile = "city_walking" if city else "generic_video"

    cmd = [
        sys.executable,
        os.path.join(BASE_DIR, "src", "video_to_emotions.py"),
        "--video", filepath,
        "--city", city_for_analysis,
        "--time-period", time_period,
        "--frame-step", "0.08" if city else "0.10",
        "--profile", analysis_profile,
    ]

    print("Video analiz komutu:", " ".join(cmd))

    result = subprocess.run(
        cmd,
        cwd=BASE_DIR,
        capture_output=True,
        text=True
    )

    annotated_filename = f"annotated_{Path(filepath).stem}.mp4"
    annotated_path = os.path.join(OUTPUT_FOLDER, annotated_filename)

    web_annotated_filename = f"web_{annotated_filename}"
    web_annotated_path = os.path.join(OUTPUT_FOLDER, web_annotated_filename)

    annotated_video_name = None

    if os.path.exists(annotated_path):
        converted = convert_video_to_web_mp4(
            input_path=annotated_path,
            output_path=web_annotated_path
        )

        if converted:
            annotated_video_name = web_annotated_filename
        else:
            annotated_video_name = annotated_filename

    if city and result.returncode == 0:
        gra_cmd = [sys.executable, "-m", "src.gra"]
        subprocess.run(gra_cmd, cwd=BASE_DIR, capture_output=True, text=True)

        time_gra_cmd = [
            sys.executable,
            "-m",
            "src.gra_analysis",
            "--city",
            city
        ]
        subprocess.run(time_gra_cmd, cwd=BASE_DIR, capture_output=True, text=True)

    return {
        "success": result.returncode == 0,
        "message": "Video analizi başarıyla tamamlandı." if result.returncode == 0 else "Video analizi sırasında hata oluştu.",
        "city": city,
        "is_city_mode": bool(city),
        "stdout": result.stdout,
        "stderr": result.stderr,
        "original_filename": filename,
        "annotated_video_name": annotated_video_name,
    }


@app.route("/api/analyze-video", methods=["POST"])
def api_analyze_video():
    video_file = request.files.get("video")
    city = (request.form.get("city") or "").strip()
    time_period = request.form.get("time_period") or "unknown"

    if not video_file or video_file.filename == "":
        return jsonify({
            "success": False,
            "message": "Video alınamadı"
        }), 400

    if not allowed_file(video_file.filename) or (city and not is_valid_city(city)):
        return jsonify({
            "success": False,
            "message": "Geçersiz dosya türü veya şehir adı"
        }), 400

    try:
        result = analyze_uploaded_video(
            video_file=video_file,
            city=city,
            time_period=time_period,
            prefix="mobile_"
        )

        annotated_url = None
        if result["annotated_video_name"]:
            annotated_url = url_for(
                "output_video",
                filename=result["annotated_video_name"],
                _external=True
            )

        original_url = url_for(
            "uploaded_video",
            filename=result["original_filename"],
            _external=True
        )

        return jsonify({
            "success": result["success"],
            "message": result["message"],
            "stdout": result["stdout"],
            "stderr": result["stderr"],
            "originalVideoUrl": original_url,
            "annotatedVideoUrl": annotated_url
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "message": str(e),
            "stdout": "",
            "stderr": str(e),
            "originalVideoUrl": None,
            "annotatedVideoUrl": None
        }), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=os.getenv("FLASK_DEBUG") == "1"
    )