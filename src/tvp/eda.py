"""Reusable exploratory data-analysis helpers."""

from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def profile(frame: pd.DataFrame) -> dict[str, object]:
    """Return basic shape, type and numeric summary information."""
    return {
        "shape": frame.shape,
        "dtypes": frame.dtypes.astype(str).to_dict(),
        "describe": frame.describe(numeric_only=True),
    }


def missing_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return null counts and fractions by column."""
    return pd.DataFrame(
        {"missing_count": frame.isna().sum(), "missing_fraction": frame.isna().mean()}
    )


def target_log_view(frame: pd.DataFrame, target: str = "market_value_eur") -> pd.Series:
    """Return a log1p target series for inspecting a right-skewed value distribution."""
    if (frame[target] < 0).any():
        raise ValueError("Market values cannot be negative")
    return (frame[target].astype(float) + 1).map(__import__("math").log)


def iqr_outliers(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return rows outside the 1.5 IQR range for a numeric column."""
    values = frame[column].dropna()
    lower = values.quantile(0.25) - 1.5 * (values.quantile(0.75) - values.quantile(0.25))
    upper = values.quantile(0.75) + 1.5 * (values.quantile(0.75) - values.quantile(0.25))
    return frame[(frame[column] < lower) | (frame[column] > upper)]


def category_counts(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return normalised category counts for checking inconsistent labels."""
    return frame[column].astype("string").str.strip().value_counts(dropna=False)


def duplicate_count(frame: pd.DataFrame, subset: Iterable[str] | None = None) -> int:
    """Count duplicate rows, optionally using selected key columns."""
    return int(frame.duplicated(subset=list(subset) if subset else None).sum())


def leakage_columns(frame: pd.DataFrame, forbidden: Iterable[str]) -> list[str]:
    """Return forbidden columns present in a frame."""
    return sorted(set(forbidden).intersection(frame.columns))


def save_missing_plot(frame: pd.DataFrame, destination: str | Path) -> Path:
    """Save a labelled missing-value plot."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    missing_summary(frame)["missing_fraction"].sort_values(ascending=False).plot.bar()
    plt.ylabel("Missing fraction")
    plt.tight_layout()
    plt.savefig(target, dpi=150)
    plt.close()
    return target
