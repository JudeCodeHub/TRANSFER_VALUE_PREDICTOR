"""Baseline model training and evaluation utilities."""

from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from tvp.metrics import record_result, regression_metrics
from tvp.split import build_preprocessor


def make_baselines(seed: int = 42) -> dict[str, Any]:
    return {
        "dummy_median": DummyRegressor(strategy="median"),
        "linear": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "decision_tree": DecisionTreeRegressor(max_depth=6, random_state=seed),
        "random_forest": RandomForestRegressor(
            n_estimators=100, max_depth=12, random_state=seed, n_jobs=-1
        ),
    }


def make_pipeline(estimator: Any, numeric: list[str], categorical: list[str]) -> Pipeline:
    return Pipeline(
        [("preprocessor", build_preprocessor(numeric, categorical)), ("model", estimator)]
    )


def evaluate_model(
    model: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_valid: pd.DataFrame,
    y_valid: pd.Series,
) -> tuple[dict[str, float], np.ndarray, float]:
    started = perf_counter()
    model.fit(x_train, y_train)
    predictions = np.maximum(model.predict(x_valid), 0)
    return (
        regression_metrics(y_valid.to_numpy(), predictions),
        predictions,
        perf_counter() - started,
    )


def run_baselines(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    target: str,
    numeric: list[str],
    categorical: list[str],
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, np.ndarray]]:
    """Train and compare all baseline pipelines on a chronological validation set."""
    features = numeric + categorical
    rows: list[dict[str, object]] = []
    models: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}
    for name, estimator in make_baselines(seed).items():
        pipeline = make_pipeline(estimator, numeric, categorical)
        metrics, predicted, seconds = evaluate_model(
            pipeline, train[features], train[target], validation[features], validation[target]
        )
        rows.append({"model": name, **metrics, "training_seconds": seconds})
        models[name] = pipeline
        predictions[name] = predicted
    return pd.DataFrame(rows).sort_values("mae_eur").reset_index(drop=True), models, predictions


def residual_plot(actual: pd.Series, predicted: np.ndarray, destination: str | Path) -> Path:
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    plt.scatter(predicted, actual.to_numpy() - predicted, alpha=0.6)
    plt.axhline(0, color="black", linewidth=1)
    plt.xlabel("Predicted value (EUR)")
    plt.ylabel("Residual (actual - predicted)")
    plt.tight_layout()
    plt.savefig(target, dpi=150)
    plt.close()
    return target


def biggest_errors(actual: pd.Series, predicted: np.ndarray, n: int = 10) -> pd.DataFrame:
    result = pd.DataFrame({"actual": actual.to_numpy(), "predicted": predicted})
    result["absolute_error"] = (result["actual"] - result["predicted"]).abs()
    return result.sort_values("absolute_error", ascending=False).head(n)


def save_model(model: Pipeline, destination: str | Path = "models/baseline.joblib") -> Path:
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target)
    return target


def main() -> None:
    processed = Path("data/processed")
    train = pd.read_parquet(processed / "train.parquet")
    validation = pd.read_parquet(processed / "val.parquet")
    target = "market_value_eur"
    ignored = {target, "valuation_date"}
    numeric = [column for column in train.select_dtypes("number") if column not in ignored]
    categorical = [
        column for column in train.select_dtypes(exclude="number") if column not in ignored
    ]
    results, models, predictions = run_baselines(train, validation, target, numeric, categorical)
    results.to_csv("reports/baseline_results.csv", index=False)
    record_result(results.iloc[0].to_dict())
    save_model(models[results.iloc[0]["model"]])
    residual_plot(
        validation[target],
        predictions[results.iloc[0]["model"]],
        "reports/figures/baseline_residuals.png",
    )


if __name__ == "__main__":
    main()
