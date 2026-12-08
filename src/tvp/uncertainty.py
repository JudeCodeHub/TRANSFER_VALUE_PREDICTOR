"""Prediction intervals using split conformal calibration."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


class ConformalInterval:
    """Wrap a point predictor with a validation-calibrated absolute-error band."""

    def __init__(self, coverage: float = 0.8) -> None:
        if not 0 < coverage < 1:
            raise ValueError("coverage must be between zero and one")
        self.coverage = coverage
        self.radius: float | None = None

    def calibrate(self, actual: np.ndarray, predicted: np.ndarray) -> "ConformalInterval":
        """Calibrate the interval radius on validation residuals only."""
        residuals = np.abs(np.asarray(actual, dtype=float) - np.asarray(predicted, dtype=float))
        if residuals.size == 0:
            raise ValueError("At least one calibration row is required")
        quantile = min(1.0, np.ceil((residuals.size + 1) * self.coverage) / residuals.size)
        self.radius = float(np.quantile(residuals, quantile, method="higher"))
        return self

    def predict_interval(self, predicted: np.ndarray) -> pd.DataFrame:
        """Return lower, point and upper predictions with ordered bounds."""
        if self.radius is None:
            raise RuntimeError("Calibrate the interval before predicting")
        point = np.maximum(np.asarray(predicted, dtype=float), 0)
        lower = np.maximum(point - self.radius, 0)
        upper = np.maximum(point + self.radius, lower)
        return pd.DataFrame({"lower": lower, "prediction": point, "upper": upper})

    def coverage_score(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """Measure the fraction of actual values inside the interval."""
        intervals = self.predict_interval(predicted)
        values = np.asarray(actual, dtype=float)
        return float(((values >= intervals["lower"]) & (values <= intervals["upper"])).mean())

    def mean_width(self, predicted: np.ndarray) -> float:
        """Return average interval width."""
        intervals = self.predict_interval(predicted)
        return float((intervals["upper"] - intervals["lower"]).mean())

    def save(self, destination: str | Path = "models/conformal_interval.json") -> Path:
        """Save interval calibration metadata."""
        if self.radius is None:
            raise RuntimeError("Calibrate the interval before saving")
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"coverage": self.coverage, "radius": self.radius}, indent=2),
            encoding="utf-8",
        )
        return target
