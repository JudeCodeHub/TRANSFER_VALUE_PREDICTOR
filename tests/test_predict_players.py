import json

import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from tvp.players import get_player, search_players
from tvp.predict import load_model, save_metadata
from tvp.train import make_pipeline


def test_player_search_and_lookup() -> None:
    frame = pd.DataFrame({"player_id": [1, 2], "player_name": ["Alice", "Bob"]})
    assert len(search_players(frame, "ali")) == 1
    assert get_player(frame, 2)["player_name"] == "Bob"
    with pytest.raises(KeyError):
        get_player(frame, 9)


def test_model_metadata_validation(tmp_path) -> None:
    model = make_pipeline(DummyRegressor(strategy="mean"), ["age"], [])
    model.fit(pd.DataFrame({"age": [20, 21]}), [1, 2])
    model_path = tmp_path / "model.joblib"
    import joblib

    joblib.dump(model, model_path)
    metadata_path = save_metadata(
        {"model_version": "1.0.0", "training_date": "2026-01-01", "metrics": {}},
        tmp_path / "metadata.json",
    )
    artifacts = load_model(model_path, metadata_path, None)
    assert artifacts["metadata"]["model_version"] == "1.0.0"
    (tmp_path / "metadata.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_model(model_path, tmp_path / "metadata.json", None)
