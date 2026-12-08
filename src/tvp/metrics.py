"""Evaluation metrics and experiment-result logging."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit


def log_target(values: pd.Series | np.ndarray) -> np.ndarray:
    """Transform non-negative euro values with log1p."""
    array = np.asarray(values, dtype=float)
    if (array < 0).any():
        raise ValueError("Target values cannot be negative")
    return np.log1p(array)


def inverse_log_target(values: pd.Series | np.ndarray) -> np.ndarray:
    """Convert log1p predictions back to euros."""
    return np.expm1(np.asarray(values, dtype=float))


def regression_metrics(actual_eur: np.ndarray, predicted_eur: np.ndarray) -> dict[str, float]:
    """Return headline euro MAE and log-scale RMSE/R2."""
    actual_log = log_target(actual_eur)
    predicted_log = log_target(np.maximum(predicted_eur, 0))
    return {
        "mae_eur": float(mean_absolute_error(actual_eur, predicted_eur)),
        "rmse_log": float(np.sqrt(mean_squared_error(actual_log, predicted_log))),
        "r2_log": float(r2_score(actual_log, predicted_log)),
        "median_absolute_error_eur": float(np.median(np.abs(actual_eur - predicted_eur))),
    }


def time_cv(n_splits: int = 5) -> TimeSeriesSplit:
    """Return an expanding-window time-aware cross-validator."""
    return TimeSeriesSplit(n_splits=n_splits)


def record_result(
    result: dict[str, object], destination: str | Path = "reports/experiments.csv"
) -> Path:
    """Append one experiment result row to a CSV log."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([result]).to_csv(target, mode="a", header=not target.exists(), index=False)
    return target
