import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from tvp.explain import contribution_sanity, explanation_sentences, friendly_label
from tvp.train import make_pipeline


def test_explanation_helpers_and_tree_model() -> None:
    assert friendly_label("goals_per_90") == "Goals per 90 minutes"
    contributions = [{"label": "Age", "impact": 2.0}, {"label": "Minutes", "impact": -1.0}]
    assert explanation_sentences(contributions)[0].startswith("Age raised")
    assert contribution_sanity(10.0, 11.0, contributions)
    frame = pd.DataFrame({"age": [20, 21, 22, 23], "position": ["FWD", "MID", "DEF", "FWD"]})
    target = pd.Series([1.0, 2.0, 3.0, 4.0])
    model = make_pipeline(
        RandomForestRegressor(n_estimators=5, random_state=42), ["age"], ["position"]
    )
    model.fit(frame, target)
    from tvp.explain import explain_prediction

    assert len(explain_prediction(model, frame.iloc[[0]])) > 0
