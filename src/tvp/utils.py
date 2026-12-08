"""Shared reproducibility and filesystem utilities."""

import logging
import random
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    """Set the random seeds used by Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str = "tvp") -> logging.Logger:
    """Return a consistently configured project logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def ensure_directory(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
