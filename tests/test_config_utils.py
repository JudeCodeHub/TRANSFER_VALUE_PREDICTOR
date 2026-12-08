from pathlib import Path

import numpy as np

from tvp.config import load_config
from tvp.utils import ensure_directory, set_seed


def test_load_config_contains_project_name() -> None:
    assert load_config()["project"]["name"] == "transfer-value-predictor"


def test_set_seed_is_reproducible() -> None:
    set_seed(42)
    first = np.random.random()
    set_seed(42)
    assert np.random.random() == first


def test_ensure_directory(tmp_path: Path) -> None:
    directory = ensure_directory(tmp_path / "nested")
    assert directory.is_dir()
