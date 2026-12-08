"""Model explanation helpers based on SHAP."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

FRIENDLY_LABELS = {
    "age": "Age",
    "contract_years_left": "Contract years left",
    "goals_per_90": "Goals per 90 minutes",
    "assists_per_90": "Assists per 90 minutes",
    "minutes": "Minutes played",
    "club_average_value_excluding_player": "Club average value",
    "valuation_year": "Valuation year",
}


def friendly_label(name: str) -> str:
    """Convert a technical feature name to a readable label."""
    return FRIENDLY_LABELS.get(name, name.replace("_", " ").capitalize())


def _transformed_features(model, frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Transform input rows and retrieve post-encoding feature names."""
    preprocessor = model.named_steps.get("preprocessor")
    transformed = preprocessor.transform(frame) if preprocessor else frame
    names = list(preprocessor.get_feature_names_out()) if preprocessor else list(frame.columns)
    return transformed, names


def shap_values(model, frame: pd.DataFrame) -> tuple[np.ndarray, float, list[str]]:
    """Return SHAP values, expected value and transformed feature names."""
    transformed, names = _transformed_features(model, frame)
    estimator = model.named_steps.get("model", model)
    explanation = shap.TreeExplainer(estimator)(transformed)
    values = np.asarray(explanation.values)
    expected = float(np.asarray(explanation.base_values).reshape(-1)[0])
    return values, expected, names


def explain_prediction(model, frame: pd.DataFrame, top_n: int = 5) -> list[dict[str, float | str]]:
    """Return top signed SHAP contributions for one input row."""
    if len(frame) != 1:
        raise ValueError("explain_prediction expects exactly one row")
    values, _, names = shap_values(model, frame)
    contributions = values[0]
    order = np.argsort(np.abs(contributions))[::-1][:top_n]
    return [
        {
            "feature": names[index],
            "label": friendly_label(names[index].split("__")[-1]),
            "impact": float(contributions[index]),
        }
        for index in order
    ]


def explanation_sentences(contributions: list[dict[str, float | str]]) -> list[str]:
    """Turn signed contributions into plain-language sentences."""
    sentences = []
    for contribution in contributions:
        impact = float(contribution["impact"])
        direction = "raised" if impact >= 0 else "lowered"
        sentences.append(
            f"{contribution['label']} {direction} the estimate by about "
            f"{abs(impact):,.2f} model units."
        )
    return sentences


def contribution_sanity(
    expected: float, prediction: float, contributions: list[dict[str, float | str]]
) -> bool:
    """Check that displayed contributions approximately reconcile to a prediction."""
    total = expected + sum(float(item["impact"]) for item in contributions)
    return bool(np.isclose(total, prediction, atol=1e-5))


def save_global_summary(model, frame: pd.DataFrame, destination: str | Path) -> Path:
    """Save a global SHAP summary plot."""
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    values, _, names = shap_values(model, frame)
    shap.summary_plot(
        values,
        frame if not hasattr(frame, "toarray") else frame.toarray(),
        feature_names=names,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(target, dpi=150, bbox_inches="tight")
    plt.close()
    return target
