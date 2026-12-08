"""Packaged model loading and inference helpers."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from tvp.explain import explain_prediction
from tvp.uncertainty import ConformalInterval


def load_model(
    model_path: str | Path = "models/champion.joblib",
    metadata_path: str | Path = "models/metadata.json",
    interval_path: str | Path | None = "models/conformal_interval.json",
) -> dict[str, Any]:
    """Load and validate model, metadata and optional interval artifacts."""
    model_file = Path(model_path)
    metadata_file = Path(metadata_path)
    if not model_file.exists() or not metadata_file.exists():
        raise FileNotFoundError("Champion model and metadata are required before inference")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    for field in ("model_version", "training_date", "metrics"):
        if field not in metadata:
            raise ValueError(f"Model metadata is missing {field}")
    interval = None
    if interval_path and Path(interval_path).exists():
        interval_data = json.loads(Path(interval_path).read_text(encoding="utf-8"))
        interval = ConformalInterval(interval_data["coverage"])
        interval.radius = float(interval_data["radius"])
    return {"model": joblib.load(model_file), "metadata": metadata, "interval": interval}


def predict(
    artifacts: dict[str, Any], features: pd.DataFrame, *, include_reasons: bool = True
) -> dict[str, Any]:
    """Return point prediction, interval and optional explanation reasons."""
    model = artifacts["model"]
    point = np.maximum(np.asarray(model.predict(features), dtype=float), 0)
    if len(point) != 1:
        raise ValueError("predict expects one player row")
    result: dict[str, Any] = {"value_eur": float(point[0])}
    interval = artifacts.get("interval")
    if interval is not None:
        bounds = interval.predict_interval(point).iloc[0]
        result.update({"low_eur": float(bounds["lower"]), "high_eur": float(bounds["upper"])})
    if include_reasons:
        result["reasons"] = explain_prediction(model, features)
    return result


def save_metadata(
    metadata: dict[str, Any], destination: str | Path = "models/metadata.json"
) -> Path:
    """Save model metadata as readable JSON."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return target


def benchmark(artifacts: dict[str, Any], features: pd.DataFrame, repeats: int = 10) -> float:
    """Return average single-row prediction time in seconds."""
    import time

    row = features.iloc[[0]]
    started = time.perf_counter()
    for _ in range(repeats):
        artifacts["model"].predict(row)
    return (time.perf_counter() - started) / repeats
