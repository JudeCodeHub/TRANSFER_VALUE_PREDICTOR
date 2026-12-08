"""Final test evaluation and error-analysis helpers."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tvp.metrics import regression_metrics


def evaluate_final_once(
    actual: np.ndarray,
    predicted: np.ndarray,
    marker: str | Path = "reports/final_test_evaluated.json",
) -> dict[str, float]:
    """Evaluate once and write a marker that prevents accidental re-evaluation."""
    marker_path = Path(marker)
    if marker_path.exists():
        raise RuntimeError("The final test set has already been evaluated")
    metrics = regression_metrics(actual, predicted)
    marker_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def slice_metrics(frame: pd.DataFrame, actual: str, predicted: str, group: str) -> pd.DataFrame:
    """Calculate metrics for position, age-band, club-tier or other slices."""
    rows = []
    for name, group_frame in frame.groupby(group, dropna=False):
        rows.append(
            {
                group: name,
                **regression_metrics(
                    group_frame[actual].to_numpy(), group_frame[predicted].to_numpy()
                ),
            }
        )
    return pd.DataFrame(rows)


def value_bucket_bias(
    frame: pd.DataFrame, actual: str, predicted: str, buckets: int = 5
) -> pd.DataFrame:
    """Measure residual bias across actual-value buckets."""
    result = frame.copy()
    result["value_bucket"] = pd.qcut(result[actual], q=buckets, duplicates="drop")
    result["residual"] = result[actual] - result[predicted]
    return (
        result.groupby("value_bucket", observed=True)["residual"]
        .agg(["mean", "count"])
        .reset_index()
    )


def interval_coverage(frame: pd.DataFrame, actual: str, lower: str, upper: str) -> float:
    """Return the share of actual values inside prediction intervals."""
    return float(((frame[actual] >= frame[lower]) & (frame[actual] <= frame[upper])).mean())


def largest_errors(frame: pd.DataFrame, actual: str, predicted: str, n: int = 20) -> pd.DataFrame:
    """Return the largest absolute errors with their original context."""
    result = frame.copy()
    result["absolute_error"] = (result[actual] - result[predicted]).abs()
    return result.sort_values("absolute_error", ascending=False).head(n)


def plot_predicted_vs_actual(
    frame: pd.DataFrame, actual: str, predicted: str, destination: str | Path
) -> Path:
    """Save a log-scale predicted-versus-actual plot."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    values = np.maximum(frame[[actual, predicted]].to_numpy(), 1)
    plt.scatter(values[:, 0], values[:, 1], alpha=0.6)
    limits = [values.min(), values.max()]
    plt.plot(limits, limits, color="black", linestyle="--")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Actual value (EUR)")
    plt.ylabel("Predicted value (EUR)")
    plt.tight_layout()
    plt.savefig(target, dpi=150)
    plt.close()
    return target


def monotonicity_check(
    predict, base: dict[str, float], feature: str, low: float, high: float
) -> bool:
    """Check a domain expectation such as more goals not lowering value."""
    low_input = {**base, feature: low}
    high_input = {**base, feature: high}
    return float(predict(high_input)) >= float(predict(low_input))
