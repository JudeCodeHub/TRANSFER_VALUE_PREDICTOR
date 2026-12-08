"""Advanced boosting-model comparison utilities."""

from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from tvp.metrics import record_result, regression_metrics
from tvp.train import make_pipeline


def make_boosters(seed: int = 42) -> dict[str, Any]:
    """Return comparable gradient-boosting regressors."""
    common = {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 5, "random_state": seed}
    return {
        "xgboost": XGBRegressor(
            **common, objective="reg:squarederror", tree_method="hist", n_jobs=1
        ),
        "lightgbm": LGBMRegressor(**common, verbosity=-1, n_jobs=1),
        "catboost": CatBoostRegressor(
            **common, loss_function="RMSE", verbose=False, thread_count=1
        ),
    }


def compare_boosters(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    target: str,
    numeric: list[str],
    categorical: list[str],
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, np.ndarray]]:
    """Train each booster and compare validation quality, fit time and prediction time."""
    features = numeric + categorical
    rows: list[dict[str, object]] = []
    models: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}
    for name, estimator in make_boosters(seed).items():
        model = make_pipeline(estimator, numeric, categorical)
        started = perf_counter()
        model.fit(train[features], train[target])
        training_seconds = perf_counter() - started
        started = perf_counter()
        predicted = np.maximum(model.predict(validation[features]), 0)
        prediction_seconds = perf_counter() - started
        rows.append(
            {
                "model": name,
                **regression_metrics(validation[target].to_numpy(), predicted),
                "training_seconds": training_seconds,
                "prediction_seconds": prediction_seconds,
            }
        )
        models[name] = model
        predictions[name] = predicted
    return pd.DataFrame(rows).sort_values("mae_eur").reset_index(drop=True), models, predictions


def overfit_gap(
    model: Pipeline,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    target: str,
    features: list[str],
) -> float:
    """Return the gap between training and validation MAE."""
    train_prediction = np.maximum(model.predict(train[features]), 0)
    valid_prediction = np.maximum(model.predict(valid[features]), 0)
    train_mae = regression_metrics(train[target].to_numpy(), train_prediction)["mae_eur"]
    valid_mae = regression_metrics(valid[target].to_numpy(), valid_prediction)["mae_eur"]
    return float(valid_mae - train_mae)


def feature_importance(model: Pipeline, x_valid: pd.DataFrame, y_valid: pd.Series) -> pd.DataFrame:
    """Compute model-agnostic permutation importance on validation data."""
    result = permutation_importance(
        model, x_valid, y_valid, n_repeats=3, random_state=42, scoring="neg_mean_absolute_error"
    )
    return pd.DataFrame(
        {"feature": x_valid.columns, "importance": result.importances_mean}
    ).sort_values("importance", ascending=False)


def shortlist(results: pd.DataFrame, count: int = 2) -> list[str]:
    """Return the names of the best models by validation MAE."""
    return results.nsmallest(count, "mae_eur")["model"].tolist()


def record_boosting_results(results: pd.DataFrame) -> None:
    """Append each boosting result to the shared experiment log."""
    for row in results.to_dict(orient="records"):
        record_result(row)
