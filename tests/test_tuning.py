import numpy as np
import optuna
import pandas as pd
import pytest

from tvp.tuning import average_predictions, choose_champion, search_space, should_stop


def test_tuning_helpers() -> None:
    study = optuna.create_study(direction="minimize")
    trial = study.ask()
    params = search_space(trial, "xgboost")
    assert params["n_estimators"] >= 50
    assert np.allclose(average_predictions([np.array([1, 3]), np.array([3, 5])]), [2, 4])
    assert choose_champion(pd.DataFrame({"model": ["a", "b"], "mae_eur": [3, 2]})) == "b"


def test_stopping_rule_and_validation() -> None:
    assert should_stop([100, 100, 100, 100, 100, 100])
    assert not should_stop([100, 90, 80])
    with pytest.raises(ValueError):
        average_predictions([])
    with pytest.raises(ValueError):
        choose_champion(pd.DataFrame())
