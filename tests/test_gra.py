import json
from pathlib import Path

import pandas as pd
import pytest

from src.gra_core import (
    EMOTION_COLS,
    compute_gra,
    default_happiness_weights,
    happiness_reference_vector,
    min_max_normalize,
    prepare_happiness_matrix,
    reliability_factor,
)

DEMO_DATA = Path(__file__).parents[1] / "docs" / "demo_data.json"


def score(df: pd.DataFrame) -> pd.Series:
    normalized = min_max_normalize(prepare_happiness_matrix(df), EMOTION_COLS)
    return compute_gra(
        normalized,
        happiness_reference_vector(),
        gamma=0.5,
        weights=default_happiness_weights(),
    )


def test_weights_sum_to_one():
    assert default_happiness_weights().sum() == pytest.approx(1.0)


def test_negative_emotions_are_inverted():
    row = {emotion: 0.25 for emotion in EMOTION_COLS}
    result = prepare_happiness_matrix(pd.DataFrame([row])).iloc[0]

    assert result["sad"] == 0.75
    assert result["happy"] == 0.25


def test_happier_city_scores_higher():
    base = {emotion: 0.1 for emotion in EMOTION_COLS}
    df = pd.DataFrame(
        [{**base, "happy": 0.6, "sad": 0.1}, {**base, "happy": 0.1, "sad": 0.6}],
        index=["happy_city", "sad_city"],
    )
    result = score(df)

    assert result["happy_city"] > result["sad_city"]


@pytest.mark.parametrize("people, expected", [(5, 0.5), (10, 0.5), (25, 0.75), (40, 1.0), (200, 1.0)])
def test_reliability_factor(people, expected):
    assert reliability_factor(people) == pytest.approx(expected)


def test_published_ranking_is_reproducible():
    cities = json.loads(DEMO_DATA.read_text(encoding="utf-8-sig"))["cities"]
    df = pd.DataFrame(
        [{k: v / 100 for k, v in city["emotions"].items()} for city in cities],
        index=[city["city"] for city in cities],
    )
    result = score(df)

    for city in cities:
        expected = city["gra_score"]
        actual = result[city["city"]] * reliability_factor(city["unique_people"])
        assert actual == pytest.approx(expected, abs=0.005)
