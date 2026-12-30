from __future__ import annotations
import json
import argparse
import pandas as pd
from sqlalchemy.orm import Session

from src.db import get_session
from src.models import TimeEmotionSummary, GRAResults
from src.gra_core import (
    EMOTION_COLS,
    min_max_normalize,
    prepare_happiness_matrix,
    compute_gra,
    happiness_reference_vector,
    default_happiness_weights,
)


def load_time_period_summaries(
    db: Session,
    city_name: str,
    run_tag: str | None = None
) -> pd.DataFrame:
    """
    Bir şehir için TimeEmotionSummary verilerini alır ve
    morning / afternoon / evening bazında ortalama duygu değerlerini çıkarır.
    """
    q = db.query(TimeEmotionSummary).filter(TimeEmotionSummary.city == city_name)

    if run_tag:
        q = q.filter(TimeEmotionSummary.run_tag == run_tag)

    rows = q.order_by(TimeEmotionSummary.id.desc()).all()

    if not rows:
        raise SystemExit(f"{city_name} için zaman bazlı özet bulunamadı.")

    recs = []
    for r in rows:
        recs.append({
            "time_period": r.time_period or "unknown",
            "segment_index": r.segment_index,
            "angry": float(r.angry or 0),
            "disgust": float(r.disgust or 0),
            "fear": float(r.fear or 0),
            "happy": float(r.happy or 0),
            "sad": float(r.sad or 0),
            "surprise": float(r.surprise or 0),
            "neutral": float(r.neutral or 0),
            "total_faces": int(r.total_faces or 0),
            "run_tag": r.run_tag,
        })

    df = pd.DataFrame.from_records(recs)

    grouped = df.groupby("time_period", as_index=True)[EMOTION_COLS + ["total_faces"]].mean()
    return grouped


def compute_time_period_gra(df: pd.DataFrame, gamma: float = 0.5) -> pd.DataFrame:
    df_pos = prepare_happiness_matrix(df, EMOTION_COLS)
    df_norm = min_max_normalize(df_pos, EMOTION_COLS)
    ref = happiness_reference_vector(EMOTION_COLS)
    weights = default_happiness_weights(EMOTION_COLS)

    grades = compute_gra(df_norm[EMOTION_COLS], ref, gamma=gamma, weights=weights)

    ranking = grades.sort_values(ascending=False).reset_index()
    ranking.columns = ["time_period", "grade"]
    return ranking


def main():
    parser = argparse.ArgumentParser(description="Şehir içi zaman dilimi GRA analizi")
    parser.add_argument("--city", required=True, help="Örn: Antalya")
    parser.add_argument("--metric", default="happiness_time_period")
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--gamma", type=float, default=0.5)
    args = parser.parse_args()

    with next(get_session()) as db:
        df = load_time_period_summaries(db, city_name=args.city, run_tag=args.run_tag)
        ranking = compute_time_period_gra(df, gamma=args.gamma)

        payload = {
            "metric": args.metric,
            "city": args.city,
            "gamma": args.gamma,
            "run_tag": args.run_tag,
            "ranking": ranking.to_dict(orient="records"),
            "averages": df.reset_index().to_dict(orient="records"),
        }

        gr = GRAResults(
            run_tag=args.run_tag or f"latest-time-summary-{args.city}",
            metric=f"{args.metric}_{args.city.lower()}",
            results_json=json.dumps(payload, ensure_ascii=False),
        )
        db.add(gr)
        db.commit()

        print(f"{args.city} için zaman dilimi GRA tamamlandı:")
        print(ranking.to_dict(orient="records"))


if __name__ == "__main__":
    main()