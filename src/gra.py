from __future__ import annotations
import json
import argparse
import pandas as pd
from sqlalchemy.orm import Session

from src.db import get_session
from src.models import CityEmotionSummary, TimeEmotionSummary, GRAResults
from src.gra_core import (
    EMOTION_COLS,
    min_max_normalize,
    prepare_happiness_matrix,
    compute_gra,
    happiness_reference_vector,
    default_happiness_weights,
    reliability_factor,
)


def load_city_summaries(db: Session, run_tag: str | None = None) -> pd.DataFrame:
    q = db.query(TimeEmotionSummary).order_by(TimeEmotionSummary.id.desc())

    if run_tag:
        q = q.filter(TimeEmotionSummary.run_tag == run_tag)

    rows = q.all()

    if not rows:
        raise SystemExit("Zaman bazlı özet bulunamadı. Önce video analizi çalıştırın.")

    latest_by_city_period = {}

    for r in rows:
        if r.city.lower() in ["workshop", "test", "demo"]:
            continue

        period = r.time_period or "unknown"
        key = (r.city, period)

        if key not in latest_by_city_period:
            latest_by_city_period[key] = r

    city_groups = {}

    for r in latest_by_city_period.values():
        city = r.city

        if city not in city_groups:
            city_groups[city] = {
                "city": city,
                "angry_sum": 0.0,
                "disgust_sum": 0.0,
                "fear_sum": 0.0,
                "happy_sum": 0.0,
                "sad_sum": 0.0,
                "surprise_sum": 0.0,
                "neutral_sum": 0.0,
                "total_faces": 0,
                "unique_people": 0,
                "run_tag": r.run_tag,
            }

        people = int(r.total_faces or 0)

        city_groups[city]["unique_people"] += people
        city_groups[city]["total_faces"] += people

        city_groups[city]["angry_sum"] += float(r.angry or 0) * people
        city_groups[city]["disgust_sum"] += float(r.disgust or 0) * people
        city_groups[city]["fear_sum"] += float(r.fear or 0) * people
        city_groups[city]["happy_sum"] += float(r.happy or 0) * people
        city_groups[city]["sad_sum"] += float(r.sad or 0) * people
        city_groups[city]["surprise_sum"] += float(r.surprise or 0) * people
        city_groups[city]["neutral_sum"] += float(r.neutral or 0) * people

    recs = []

    for city, g in city_groups.items():
        people = max(int(g["unique_people"] or 0), 1)

        recs.append({
            "city": city,
            "angry": g["angry_sum"] / people,
            "disgust": g["disgust_sum"] / people,
            "fear": g["fear_sum"] / people,
            "happy": g["happy_sum"] / people,
            "sad": g["sad_sum"] / people,
            "surprise": g["surprise_sum"] / people,
            "neutral": g["neutral_sum"] / people,
            "total_faces": int(g["total_faces"]),
            "unique_people": int(g["unique_people"]),
            "run_tag": g["run_tag"],
        })

    return pd.DataFrame.from_records(recs).set_index("city")


def compute_city_gra(df: pd.DataFrame, gamma: float = 0.5) -> pd.DataFrame:
    df_pos = prepare_happiness_matrix(df, EMOTION_COLS)
    df_norm = min_max_normalize(df_pos, EMOTION_COLS)
    ref = happiness_reference_vector(EMOTION_COLS)
    weights = default_happiness_weights(EMOTION_COLS)

    grades = compute_gra(
        df_norm[EMOTION_COLS],
        ref,
        gamma=gamma,
        weights=weights
    )

    ranking = pd.DataFrame({
    "city": grades.index,
    "grade": grades.values,

    "happy": df.loc[grades.index, "happy"].values,
    "sad": df.loc[grades.index, "sad"].values,
    "angry": df.loc[grades.index, "angry"].values,
    "fear": df.loc[grades.index, "fear"].values,
    "disgust": df.loc[grades.index, "disgust"].values,
    "surprise": df.loc[grades.index, "surprise"].values,
    "neutral": df.loc[grades.index, "neutral"].values,

    "unique_people": df.loc[grades.index, "unique_people"].values,
    "total_faces": df.loc[grades.index, "total_faces"].values,
    "run_tag": df.loc[grades.index, "run_tag"].values,
})

    ranking["reliability"] = ranking["unique_people"].apply(reliability_factor)
    ranking["final_score"] = ranking["grade"] * ranking["reliability"]

    ranking = ranking.sort_values(
        "final_score",
        ascending=False
    ).reset_index(drop=True)

    ranking["rank"] = ranking.index + 1

    def score_level(score):
        if score >= 0.80:
            return "Çok Yüksek Uyum"
        elif score >= 0.65:
            return "Yüksek Uyum"
        elif score >= 0.50:
            return "Orta Uyum"
        else:
            return "Düşük Uyum"

    ranking["level"] = ranking["final_score"].apply(score_level)

    return ranking


def main():
    parser = argparse.ArgumentParser(description="Şehir bazlı GRA analizi")
    parser.add_argument("--metric", default="happiness_city")
    parser.add_argument("--run-tag", default=None)
    parser.add_argument("--gamma", type=float, default=0.5)
    args = parser.parse_args()

    with next(get_session()) as db:
        df = load_city_summaries(db, args.run_tag)
        ranking = compute_city_gra(df, gamma=args.gamma)

        payload = {
            "metric": args.metric,
            "gamma": args.gamma,
            "run_tag": args.run_tag,
            "ranking": ranking.to_dict(orient="records"),
        }

        gr = GRAResults(
            run_tag=args.run_tag or "latest-city-summary",
            metric=args.metric,
            results_json=json.dumps(payload, ensure_ascii=False),
        )
        db.add(gr)
        db.commit()

        print("Şehir bazlı GRA tamamlandı. İlk 5 şehir:")
        print(ranking.head(5).to_dict(orient="records"))


if __name__ == "__main__":
    main()