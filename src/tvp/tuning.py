"""Hyperparameter tuning and champion-selection utilities."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

from tvp.boosting import make_boosters
from tvp.metrics import regression_metrics
from tvp.train import make_pipeline


def search_space(trial: optuna.Trial, model_name: str, seed: int = 42) -> dict[str, Any]:
    """Return a bounded, reproducible search space for one booster."""
    params: dict[str, Any] = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "random_state": seed,
    }
    if model_name == "xgboost":
        params.update(
            {
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1, 10),
            }
        )
    return params


def tune_model(
    model_name: str,
    train: pd.DataFrame,
    target: str,
    numeric: list[str],
    categorical: list[str],
    *,
    n_trials: int = 30,
    n_splits: int = 3,
    seed: int = 42,
    destination: str | Path = "reports/tuning",
) -> optuna.Study:
    """Tune one booster with expanding-window cross-validation."""
    if model_name not in make_boosters(seed):
        raise ValueError(f"Unknown model: {model_name}")
    features = numeric + categorical
    splitter = TimeSeriesSplit(n_splits=n_splits)

    def objective(trial: optuna.Trial) -> float:
        params = search_space(trial, model_name, seed)
        estimator = clone(make_boosters(seed)[model_name]).set_params(**params)
        fold_scores = []
        for train_index, valid_index in splitter.split(train):
            pipeline = make_pipeline(estimator, numeric, categorical)
            pipeline.fit(train.iloc[train_index][features], train.iloc[train_index][target])
            predicted = np.maximum(pipeline.predict(train.iloc[valid_index][features]), 0)
            fold_scores.append(
                regression_metrics(train.iloc[valid_index][target].to_numpy(), predicted)["mae_eur"]
            )
        return float(np.mean(fold_scores))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(output / f"{model_name}_trials.csv", index=False)
    (output / f"{model_name}_best_params.json").write_text(
        json.dumps(study.best_params, indent=2), encoding="utf-8"
    )
    return study


def should_stop(history: list[float], patience: int = 5, min_improvement: float = 0.01) -> bool:
    """Stop when recent trials fail to improve by the required fraction."""
    if len(history) <= patience:
        return False
    best_before = min(history[:-patience])
    recent_best = min(history[-patience:])
    return (best_before - recent_best) / max(abs(best_before), 1e-9) < min_improvement


def average_predictions(predictions: list[np.ndarray]) -> np.ndarray:
    """Average model predictions for a simple ensemble."""
    if not predictions:
        raise ValueError("At least one prediction array is required")
    return np.mean(np.vstack(predictions), axis=0)


def choose_champion(results: pd.DataFrame) -> str:
    """Choose the lowest-validation-MAE model."""
    if results.empty or "mae_eur" not in results or "model" not in results:
        raise ValueError("Results must contain model and mae_eur columns")
    return str(results.loc[results["mae_eur"].idxmin(), "model"])


def freeze_champion(
    model_name: str,
    params: dict[str, Any],
    destination: str | Path = "models/champion_freeze.json",
) -> Path:
    """Write an immutable record of the selected model configuration."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"model": model_name, "params": params, "frozen": True}, indent=2),
        encoding="utf-8",
    )
    return target


Objective = Callable[[optuna.Trial], float]
