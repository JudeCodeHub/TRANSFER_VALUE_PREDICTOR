import numpy as np
import pandas as pd

from tvp.train import biggest_errors, run_baselines


def data() -> tuple[pd.DataFrame, pd.DataFrame]:
    values = pd.DataFrame(
        {
            "age": np.arange(20, 32),
            "minutes": np.arange(500, 1700, 100),
            "position": ["FWD", "MID", "DEF"] * 4,
            "market_value_eur": np.arange(1_000_000, 13_000_000, 1_000_000),
        }
    )
    return values.iloc[:8].copy(), values.iloc[8:].copy()


def test_run_baselines_and_error_report() -> None:
    train, validation = data()
    results, models, predictions = run_baselines(
        train, validation, "market_value_eur", ["age", "minutes"], ["position"]
    )
    assert len(results) == 5
    assert set(models) == set(predictions)
    assert results.iloc[0]["mae_eur"] >= 0
    assert (
        len(biggest_errors(validation["market_value_eur"], predictions[results.iloc[0]["model"]]))
        == 4
    )
