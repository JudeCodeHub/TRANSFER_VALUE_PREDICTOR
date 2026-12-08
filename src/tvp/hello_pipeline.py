"""Small pipeline smoke check used to verify the local setup."""

from pathlib import Path

import pandas as pd


def read_shape(path: str | Path) -> tuple[int, int]:
    """Read a CSV file and return its row and column count."""
    frame = pd.read_csv(path)
    return frame.shape


def main(path: str) -> None:
    """Print the shape of a CSV file."""
    rows, columns = read_shape(path)
    print(f"Loaded {rows} rows and {columns} columns from {path}")
