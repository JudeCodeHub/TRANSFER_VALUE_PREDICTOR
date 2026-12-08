import pandas as pd
import pytest

from tvp.evaluation import (
    evaluate_final_once,
    interval_coverage,
    largest_errors,
    monotonicity_check,
    slice_metrics,
    value_bucket_bias,
)


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "actual": [10, 20, 30, 40, 50],
            "predicted": [11, 18, 28, 45, 50],
            "lower": [5, 15, 25, 30, 45],
            "upper": [15, 25, 35, 50, 55],
            "position": ["FWD", "FWD", "MID", "DEF", "DEF"],
        }
    )


def test_evaluation_helpers(tmp_path) -> None:
    data = frame()
    metrics = evaluate_final_once(
        data["actual"].to_numpy(), data["predicted"].to_numpy(), tmp_path / "marker.json"
    )
    assert metrics["mae_eur"] > 0
    with pytest.raises(RuntimeError):
        evaluate_final_once(
            data["actual"].to_numpy(), data["predicted"].to_numpy(), tmp_path / "marker.json"
        )
    assert len(slice_metrics(data, "actual", "predicted", "position")) == 3
    assert len(value_bucket_bias(data, "actual", "predicted")) > 0
    assert interval_coverage(data, "actual", "lower", "upper") == 1.0
    assert len(largest_errors(data, "actual", "predicted", 2)) == 2


def test_monotonicity_check() -> None:
    assert monotonicity_check(lambda values: values["goals"] * 2, {"goals": 1}, "goals", 1, 2)
