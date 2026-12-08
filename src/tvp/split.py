"""Chronological data splitting and preprocessing helpers."""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def chronological_split(
    frame: pd.DataFrame, train_end: str, validation_end: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split rows by valuation date without shuffling across time."""
    result = frame.copy()
    dates = pd.to_datetime(result["valuation_date"])
    train_cut = pd.Timestamp(train_end)
    validation_cut = pd.Timestamp(validation_end)
    if train_cut >= validation_cut:
        raise ValueError("train_end must be earlier than validation_end")
    train = result[dates <= train_cut]
    validation = result[(dates > train_cut) & (dates <= validation_cut)]
    test = result[dates > validation_cut]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Chronological split produced an empty partition")
    return train, validation, test


def assert_temporal_order(splits: Iterable[pd.DataFrame]) -> None:
    """Assert that each split starts after the previous split ends."""
    previous_max = None
    for split in splits:
        dates = pd.to_datetime(split["valuation_date"])
        if previous_max is not None and dates.min() <= previous_max:
            raise AssertionError("Temporal split overlap detected")
        previous_max = dates.max()


def build_preprocessor(
    numeric_columns: list[str], categorical_columns: list[str]
) -> ColumnTransformer:
    """Build train-only preprocessing for numeric and categorical features."""
    return ColumnTransformer(
        [
            ("numeric", Pipeline([("scale", StandardScaler())]), numeric_columns),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ],
        remainder="drop",
    )


def save_splits(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    destination: str | Path = "data/processed",
) -> tuple[Path, Path, Path]:
    """Save train, validation and test frames as Parquet files."""
    directory = Path(destination)
    directory.mkdir(parents=True, exist_ok=True)
    paths = tuple(directory / name for name in ("train.parquet", "val.parquet", "test.parquet"))
    for frame, path in zip(splits, paths, strict=True):
        frame.to_parquet(path, index=False)
    return paths
