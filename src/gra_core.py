from __future__ import annotations
import numpy as np
import pandas as pd


EMOTION_COLS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
NEGATIVE_COLS = ["angry", "disgust", "fear", "sad"]


def min_max_normalize(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        mn, mx = out[c].min(), out[c].max()
        out[c] = 0.0 if mn == mx else (out[c] - mn) / (mx - mn)
    return out


def prepare_happiness_matrix(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """
    GRA için tüm kriterleri 'büyük olması iyi' forma çevirir.
    Negatif duygular ters çevrilir: 1 - değer
    """
    cols = cols or EMOTION_COLS
    out = df.copy()

    for neg in NEGATIVE_COLS:
        if neg in out.columns:
            out[neg] = 1 - out[neg]

    return out[cols]


def happiness_reference_vector(cols: list[str] | None = None) -> pd.Series:
    """
    Mutluluk odaklı referans vektör.
    Pozitif forma çevrilmiş veri üzerinde çalışır.
    """
    cols = cols or EMOTION_COLS
    base = pd.Series({
        "angry": 1.0,      # ters çevrildiği için yüksek olması iyi
        "disgust": 1.0,
        "fear": 1.0,
        "happy": 1.0,
        "sad": 1.0,        # ters çevrildiği için yüksek olması iyi
        "surprise": 1.0,
        "neutral": 1.0,
    })
    return base.loc[cols]


def compute_gra(
    df: pd.DataFrame,
    ref_row: pd.Series,
    gamma: float = 0.5,
    weights: pd.Series | None = None
) -> pd.Series:
    diff = (ref_row.values - df.values).astype(float)
    diff = np.abs(diff)

    dmin, dmax = diff.min(), diff.max()

    if dmax == 0:
        scores = np.ones(df.shape[0], dtype=float)
        return pd.Series(scores, index=df.index)

    coeff = (dmin + gamma * dmax) / (diff + gamma * dmax)

    if weights is None:
        return pd.Series(coeff.mean(axis=1), index=df.index)

    weights = weights / weights.sum()
    weighted_scores = coeff @ weights.values
    return pd.Series(weighted_scores, index=df.index)


def default_happiness_weights(cols: list[str] | None = None) -> pd.Series:
    """
    Happy'ye biraz daha fazla ağırlık veriyoruz.
    """
    cols = cols or EMOTION_COLS
    base = pd.Series({
        "angry": 0.12,
        "disgust": 0.12,
        "fear": 0.12,
        "happy": 0.26,
        "sad": 0.16,
        "surprise": 0.10,
        "neutral": 0.12,
    })
    return base.loc[cols]

def reliability_factor(unique_people: float, min_people: float = 10, target_people: float = 40) -> float:
    if unique_people <= min_people:
        return 0.50
    if unique_people >= target_people:
        return 1.00
    return 0.50 + 0.50 * ((unique_people - min_people) / (target_people - min_people))