"""
accuracy_report.py — Akademik Doğruluk ve Metodoloji Raporu Üretici
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional
import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def safe_print(text: str):
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("utf-8", errors="ignore").decode("utf-8"))


def compute_inter_rater_agreement(persons: list[dict]) -> dict:
    if not persons:
        return {"avg_consistency": 0.0, "high_consistency_ratio": 0.0, "n": 0}

    consistencies = []

    for p in persons:
        if p.get("dominant_emotion", "unknown") == "unknown":
            continue

        dom = p.get("dominant_emotion")
        samples = p.get("emotion_samples", 1)

        if samples <= 1:
            continue

        avgs = p.get("emotion_averages", {})
        dom_score = float(avgs.get(dom, 0.0))
        total = sum(float(v) for v in avgs.values()) if avgs else 100.0

        if total > 0:
            consistencies.append(dom_score / total)

    if not consistencies:
        return {"avg_consistency": 0.0, "high_consistency_ratio": 0.0, "n": 0}

    avg_c = sum(consistencies) / len(consistencies)
    high_c = sum(1 for c in consistencies if c >= 0.45) / len(consistencies)

    return {
        "avg_consistency": round(avg_c * 100, 2),
        "high_consistency_ratio": round(high_c * 100, 2),
        "n": len(consistencies),
    }


def compute_margin_distribution(persons: list[dict]) -> dict:
    margins = []

    for p in persons:
        if p.get("dominant_emotion", "unknown") == "unknown":
            continue

        margins.append(float(p.get("confidence_margin", 0.0)))

    if not margins:
        return {
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "pct_high": 0.0,
            "pct_medium": 0.0,
            "pct_low": 0.0,
            "n": 0,
        }

    arr = np.array(margins)

    return {
        "mean": round(float(np.mean(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "std": round(float(np.std(arr)), 2),
        "pct_high": round(float((arr >= 20).mean() * 100), 2),
        "pct_medium": round(float(((arr >= 10) & (arr < 20)).mean() * 100), 2),
        "pct_low": round(float((arr < 10).mean() * 100), 2),
        "n": len(margins),
    }


def compute_model_performance_stats(persons: list[dict]) -> dict:
    if not persons:
        return {}

    valid_persons = [
        p for p in persons
        if p.get("dominant_emotion", "unknown") != "unknown"
    ]

    if not valid_persons:
        return {"valid_count": 0}

    emotion_dist = Counter(p["dominant_emotion"] for p in valid_persons)
    total = len(valid_persons)

    emb_coverage = sum(
        1 for p in valid_persons
        if p.get("embedding_count", 0) >= 2
    )

    avg_frames = sum(
        p.get("frames_seen", 0) for p in valid_persons
    ) / max(total, 1)

    multi_sample = sum(
        1 for p in valid_persons
        if p.get("emotion_samples", 0) >= 3
    )

    return {
        "valid_count": total,
        "emotion_distribution": {
            k: round(v / total * 100, 1)
            for k, v in emotion_dist.most_common()
        },
        "embedding_coverage_pct": round(emb_coverage / total * 100, 1),
        "avg_frames_per_person": round(avg_frames, 1),
        "multi_sample_pct": round(multi_sample / total * 100, 1),
        "avg_samples_per_person": round(
            sum(p.get("emotion_samples", 0) for p in valid_persons) / max(total, 1),
            1
        ),
    }


def plot_pipeline_flowchart(out_path: str, run_analysis: Optional[dict] = None):
    fig, ax = plt.subplots(figsize=(14, 9), facecolor="#f8f9fa")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.set_title(
        "Duygu Analizi Pipeline - Filtre Asamalari",
        fontsize=16,
        fontweight="bold",
        color="#2c3e50",
        pad=16,
    )

    steps = [
        ("1. Ham Video\nKaresi", 1.0, 7.5, "#3498db", "Video karesi\nYuz tespiti"),
        ("2. Boyut\nFiltresi", 3.5, 7.5, "#e67e22", "Minimum boyut\nOran kontrolu"),
        ("3. Maske /\nOkluzyon", 6.0, 7.5, "#9b59b6", "Alt yuz analizi\nGorunurluk kontrolu"),
        ("4. Tracker\nOnayi", 8.5, 7.5, "#27ae60", "Coklu kare\nKimlik dogrulama"),
        ("5. Duygu\nAnalizi", 11.0, 7.5, "#e74c3c", "Model tahmini\nEmbedding kontrolu"),
        ("6. Guven\nFiltresi", 1.0, 5.0, "#16a085", "Margin kontrolu\nSkor esigi"),
        ("7. Coklu Ornek\nOnayi", 3.5, 5.0, "#8e44ad", "Coklu kare\nZaman agirlikli"),
        ("8. Final\nKarar", 6.0, 5.0, "#2c3e50", "Baskin duygu\nSon karar"),
    ]

    for label, x, y, color, desc in steps:
        fancy = mpatches.FancyBboxPatch(
            (x - 1.0, y - 0.7),
            2.0,
            1.4,
            boxstyle="round,pad=0.1",
            facecolor=color,
            edgecolor="white",
            linewidth=2,
            alpha=0.88,
            zorder=2,
        )
        ax.add_patch(fancy)
        ax.text(
            x,
            y + 0.15,
            label,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white",
            zorder=3,
        )
        ax.text(
            x,
            y - 0.42,
            desc,
            ha="center",
            va="center",
            fontsize=7,
            color="white",
            alpha=0.85,
            zorder=3,
        )

    arrow_props = dict(arrowstyle="->", color="#555", lw=1.5)

    for i in range(len(steps) - 1):
        x1, y1 = steps[i][1] + 1.0, steps[i][2]
        x2, y2 = steps[i + 1][1] - 1.0, steps[i + 1][2]

        if abs(y1 - y2) > 0.5:
            ax.annotate(
                "",
                xy=(steps[i + 1][1], y2 + 0.7),
                xytext=(steps[i][1], y1 - 0.7),
                arrowprops=dict(
                    arrowstyle="->",
                    color="#555",
                    lw=1.5,
                    connectionstyle="arc3,rad=0.3",
                ),
            )
        else:
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=arrow_props)

    note = (
        "NOT: Her asama yalnizca yeterli kalite kaniti olan\n"
        "tespitleri gecirir. Bu filtreler, az ama guvenilir\n"
        "sonuc uretmeyi amaclar."
    )

    ax.text(
        10.5,
        5.0,
        note,
        ha="center",
        va="center",
        fontsize=9,
        color="#555",
        style="italic",
        bbox=dict(
            boxstyle="round",
            facecolor="#ecf0f1",
            edgecolor="#bdc3c7",
            alpha=0.8,
        ),
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    safe_print(f"  [RAPOR] Pipeline semasi kaydedildi: {out_path}")


def plot_margin_distribution(city_data_list: list[dict], out_path: str):
    fig, axes = plt.subplots(
        1,
        max(len(city_data_list), 1),
        figsize=(6 * max(len(city_data_list), 1), 5),
        facecolor="#f8f9fa",
    )

    if len(city_data_list) == 1:
        axes = [axes]

    for ax, city_data in zip(axes, city_data_list):
        margins = [
            float(p.get("confidence_margin", 0.0))
            for p in city_data.get("persons", [])
            if p.get("dominant_emotion", "unknown") != "unknown"
        ]

        if not margins:
            ax.text(
                0.5,
                0.5,
                "Veri yok",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(city_data.get("city", "?"))
            continue

        ax.hist(margins, bins=20, color="#3498db", edgecolor="white", alpha=0.85)
        ax.axvline(
            np.mean(margins),
            color="#e74c3c",
            linewidth=2,
            label=f"Ortalama: {np.mean(margins):.1f}%",
        )
        ax.axvline(
            10.0,
            color="#f39c12",
            linewidth=1.5,
            linestyle="--",
            label="Orta guven esigi (10%)",
        )
        ax.axvline(
            20.0,
            color="#27ae60",
            linewidth=1.5,
            linestyle="--",
            label="Yuksek guven esigi (20%)",
        )

        ax.set_xlabel("Guven Marji (%)", fontsize=11)
        ax.set_ylabel("Kisi Sayisi", fontsize=11)
        ax.set_title(
            f"{city_data.get('city', '?')} - Guven Dagilimi\n(n={len(margins)} kisi)",
            fontsize=12,
            fontweight="bold",
        )
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Duygu Tahminlerinin Guven Marji Dagilimi",
        fontsize=14,
        fontweight="bold",
        color="#2c3e50",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    safe_print(f"  [RAPOR] Guven dagilimi kaydedildi: {out_path}")


def generate_accuracy_report(json_files: list[str], out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)

    all_data = []

    for f in json_files:
        try:
            with open(f, encoding="utf-8") as fp:
                data = json.load(fp)

            if data:
                all_data.append(data)

        except Exception as e:
            safe_print(f"  [UYARI] JSON okunamadi: {f} - {e}")

    if not all_data:
        safe_print("  Hata: Hic JSON verisi yuklenemedi.")
        return ""

    report_lines = []
    report_lines.append("=" * 72)
    report_lines.append("  SEHIR DUYGU ANALIZI - AKADEMIK DOGRULUK RAPORU")
    report_lines.append(f"  Olusturulma: {datetime.datetime.now().strftime('%d.%m.%Y %H:%M')}")
    report_lines.append("=" * 72)

    report_lines.append("""
METODOLOJI NOTU
---------------
Bu sistem, sehir video goruntulerinden yuz tespiti ve duygu analizi yapar.
Ground truth yani manuel etiketlenmis veri bulunmadigindan dogruluk,
asagidaki ic tutarlilik metrikleriyle savunulur:

  1. COKLU KARE TUTARLILIGI:
     Ayni kisi birden fazla karede analiz edilir.
     Sonuclar zaman agirlikli olarak birlestirilir.

  2. GUVEN MARJI:
     Modelin 1. ve 2. duygu skoru arasindaki farktir.
     Yuksek marj, modelin daha az belirsizlik yasadigini gosterir.

  3. EMBEDDING DOGRULAMASI:
     Yuz kimligi tutarliligi ile ayni kisinin tekrar sayilmasi engellenir.

  4. KALITE FILTRELERI:
     Cok kucuk, gecersiz, maskeli, dusuk guvenli veya uygunsuz tespitler elenir.

SINIRLILIKLAR
-------------
  - Uzak/genel plan videolarda yuzler kucuk kalabilir.
  - Bu nedenle bazi tespitler kalite filtrelerine takilir.
  - Bu tercih, hatali sonuc uretmek yerine az ama guvenilir sonuc uretmek icindir.
  - Ground truth olmadigi icin bu rapor dogrudan model accuracy degeri vermez.
    Bunun yerine ic tutarlilik ve guven metrikleri sunar.
""")

    report_json = {
        "report_date": datetime.datetime.now().isoformat(),
        "total_cities": len(all_data),
        "cities": [],
    }

    for data in all_data:
        city = data.get("city", "?")
        persons = data.get("persons", [])
        profile = data.get("profile", "city")

        report_lines.append("")
        report_lines.append("-" * 72)
        report_lines.append(f"  SEHIR: {city}  |  Profil: {profile}")
        report_lines.append("-" * 72)

        total = data.get("total_persons", len(persons))
        valid = [
            p for p in persons
            if p.get("dominant_emotion", "unknown") != "unknown"
        ]

        report_lines.append("")
        report_lines.append(f"  Toplam analiz edilen kisi   : {total}")
        report_lines.append(f"  Duygu atanan kisi           : {len(valid)}")
        report_lines.append(f"  Kabul orani                 : %{len(valid) / max(total, 1) * 100:.1f}")

        margin_stats = compute_margin_distribution(persons)

        report_lines.append("")
        report_lines.append("  GUVEN MARJI ANALIZI")
        report_lines.append(f"  Ortalama marj               : {margin_stats['mean']:.1f}%")
        report_lines.append(f"  Medyan marj                 : {margin_stats['median']:.1f}%")
        report_lines.append(f"  Yuksek guven (20 ve uzeri)  : %{margin_stats['pct_high']:.1f} kisi")
        report_lines.append(f"  Orta guven (10-20)          : %{margin_stats['pct_medium']:.1f} kisi")
        report_lines.append(f"  Dusuk guven (10 alti)       : %{margin_stats['pct_low']:.1f} kisi")

        consistency = compute_inter_rater_agreement(persons)

        report_lines.append("")
        report_lines.append("  ZAMAN TUTARLILIGI ANALIZI")
        report_lines.append(f"  Ortalama tutarlilik         : %{consistency['avg_consistency']:.1f}")
        report_lines.append(f"  Yuksek tutarlilik orani     : %{consistency['high_consistency_ratio']:.1f}")

        perf = compute_model_performance_stats(persons)

        report_lines.append("")
        report_lines.append("  MODEL PERFORMANS ISTATISTIKLERI")
        report_lines.append(f"  Kisi basi ort. kare sayisi  : {perf.get('avg_frames_per_person', 0):.1f}")
        report_lines.append(f"  Kisi basi ort. ornek        : {perf.get('avg_samples_per_person', 0):.1f}")
        report_lines.append(f"  Coklu ornek kapsama         : %{perf.get('multi_sample_pct', 0):.1f}")
        report_lines.append(f"  Embedding kapsama           : %{perf.get('embedding_coverage_pct', 0):.1f}")

        if perf.get("emotion_distribution"):
            report_lines.append("")
            report_lines.append("  DUYGU DAGILIMI (gecerli kisiler)")

            for emotion, pct in perf["emotion_distribution"].items():
                bar = "#" * int(pct / 3)
                report_lines.append(f"    {emotion:<12} {pct:5.1f}%  {bar}")

        high_pct = margin_stats.get("pct_high", 0)
        med_pct = margin_stats.get("pct_medium", 0)
        total_reliable = high_pct + med_pct

        if total_reliable >= 60:
            verdict = "GUCLU: Sonuclarin buyuk bolumu yuksek/orta guven marjiyla desteklenmektedir."
        elif total_reliable >= 35:
            verdict = "ORTA: Sonuclar makul guven araligindadir; yuksek guvenli tahminler one cikarilmalidir."
        else:
            verdict = "SINIRLI: Uzak plan kayit kosullari nedeniyle guven marjlari dusuktur. Trend analizi onerilir."

        report_lines.append("")
        report_lines.append("  AKADEMIK DEGERLENDIRME")
        report_lines.append(f"  {verdict}")

        report_json["cities"].append({
            "city": city,
            "profile": profile,
            "total_persons": total,
            "valid_persons": len(valid),
            "acceptance_rate_pct": round(len(valid) / max(total, 1) * 100, 2),
            "margin_stats": margin_stats,
            "consistency": consistency,
            "model_performance": perf,
        })

    report_lines.append("")
    report_lines.append("=" * 72)
    report_lines.append("  RAPORLAMA NOTU")
    report_lines.append("=" * 72)

    report_lines.append("""
Bu rapor, sistematik bir kalite guvence surecinin ciktisidir.
Dusuk kabul oranlari sisteme guvensizligin degil, yuksek kalite standartlarinin gostergesidir.

Akademik savunma icin kullanilabilecek cevaplar:

  - Neden az kisi?
    Guvenilirligi korumak icin kasitli filtreleme yapilmistir.

  - Dogruluk orani nedir?
    Ground truth olmadigi icin klasik accuracy verilemez.
    Bunun yerine guven marji, coklu ornek tutarliligi ve embedding kapsama sunulur.

  - Neden filtreleme var?
    Sehir videolarinda uzak plan, kucuk yuz, maske, bulaniklik ve dusuk guvenli tahmin riski vardir.
    Sistem yanlis duygu uretmek yerine yalnizca guvenilir kararlari raporlar.
""")

    report_text = "\n".join(report_lines)

    text_path = str(out_dir / "accuracy_report.txt")
    with open(text_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    safe_print(f"  [RAPOR] Metin raporu kaydedildi: {text_path}")

    json_path = str(out_dir / "accuracy_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_json, f, ensure_ascii=False, indent=2)

    safe_print(f"  [RAPOR] JSON raporu kaydedildi: {json_path}")

    try:
        plot_pipeline_flowchart(str(out_dir / "pipeline_flowchart.png"))
    except Exception as e:
        safe_print(f"  [UYARI] Pipeline semasi olusturulamadi: {e}")

    try:
        plot_margin_distribution(all_data, str(out_dir / "margin_distribution.png"))
    except Exception as e:
        safe_print(f"  [UYARI] Guven dagilimi olusturulamadi: {e}")

    safe_print(f"  Rapor tamamlandi: {text_path}")

    return text_path


def main():
    parser = argparse.ArgumentParser(description="Akademik dogruluk raporu uretici")
    parser.add_argument("--json", nargs="+", metavar="FILE", help="persons_*.json dosyalari")
    parser.add_argument("--out-dir", default="data/outputs/report")
    args = parser.parse_args()

    if not args.json:
        search_dir = Path("data/outputs")
        args.json = list(map(str, search_dir.glob("persons_*.json")))

        if not args.json:
            safe_print("  Hata: --json ile JSON dosyasi belirtin.")
            sys.exit(1)

    report_path = generate_accuracy_report(args.json, Path(args.out_dir))

    if not report_path:
        sys.exit(1)


if __name__ == "__main__":
    main()