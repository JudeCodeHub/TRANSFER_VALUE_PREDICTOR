"""Project configuration loading helpers."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML project configuration from ``params.yaml``."""
    config_path = Path(path) if path else PROJECT_ROOT / "params.yaml"
    with config_path.open("r", encoding="utf-8") as config_file:
        loaded = yaml.safe_load(config_file)
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration must contain a mapping: {config_path}")
    return loaded
