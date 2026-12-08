import numpy as np
import pandas as pd
import pytest

from tvp.metrics import inverse_log_target, log_target, record_result, regression_metrics
from tvp.split import assert_temporal_order, chronological_split


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"valuation_date": pd.date_range("2020-01-01", periods=6, freq="YS"), "value": range(6)}
    )


def test_chronological_split_and_order() -> None:
    train, validation, test = chronological_split(frame(), "2021-12-31", "2023-12-31")
    assert [len(train), len(validation), len(test)] == [2, 2, 2]
    assert_temporal_order([train, validation, test])


def test_target_transform_metrics_and_logging(tmp_path) -> None:
    values = np.array([0.0, 10.0, 100.0])
    assert np.allclose(inverse_log_target(log_target(values)), values)
    assert regression_metrics(values, values)["mae_eur"] == 0
    result = record_result({"model": "test", "mae_eur": 0}, tmp_path / "results.csv")
    assert result.exists()


def test_rejects_invalid_split_and_target() -> None:
    with pytest.raises(ValueError):
        chronological_split(frame(), "2023-01-01", "2022-01-01")
    with pytest.raises(ValueError):
        log_target([-1])
