import pandas as pd
import pytest

from tvp.eda import duplicate_count, iqr_outliers, leakage_columns, target_log_view


def test_eda_helpers() -> None:
    frame = pd.DataFrame({"market_value_eur": [10, 20, 30, 1000], "future_value": [1, 2, 3, 4]})
    assert len(target_log_view(frame)) == 4
    assert duplicate_count(pd.concat([frame, frame.iloc[[0]]])) == 1
    assert len(iqr_outliers(frame, "market_value_eur")) == 1
    assert leakage_columns(frame, ["future_value", "transfer_fee"]) == ["future_value"]


def test_log_view_rejects_negative_values() -> None:
    with pytest.raises(ValueError):
        target_log_view(pd.DataFrame({"market_value_eur": [-1]}))
