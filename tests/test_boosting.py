import numpy as np
import pandas as pd

from tvp.boosting import compare_boosters, overfit_gap, shortlist


def data() -> tuple[pd.DataFrame, pd.DataFrame]:
    values = pd.DataFrame(
        {
            "age": np.arange(20, 38),
            "minutes": np.arange(400, 2200, 100),
            "position": ["FWD", "MID", "DEF"] * 6,
            "market_value_eur": np.arange(1_000_000, 19_000_000, 1_000_000),
        }
    )
    return values.iloc[:12].copy(), values.iloc[12:].copy()


def test_compare_boosters_and_shortlist() -> None:
    train, validation = data()
    results, models, predictions = compare_boosters(
        train, validation, "market_value_eur", ["age", "minutes"], ["position"]
    )
    assert len(results) == 3
    assert set(models) == set(predictions)
    assert len(shortlist(results)) == 2
    assert (
        overfit_gap(
            models[results.iloc[0]["model"]],
            train,
            validation,
            "market_value_eur",
            ["age", "minutes", "position"],
        )
        >= 0
    )
