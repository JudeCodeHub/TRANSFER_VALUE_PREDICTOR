import pandas as pd

from tvp.features import build_features


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": ["p1", "p1", "p2"],
            "player_name": ["A", "A", "B"],
            "position": ["FWD", "FWD", "DEF"],
            "date_of_birth": ["2000-01-01"] * 3,
            "club": ["Club", "Club", "Club"],
            "league": ["premier_league"] * 3,
            "valuation_date": ["2024-01-01", "2025-01-01", "2025-01-01"],
            "market_value_eur": [10.0, 20.0, 5.0],
            "contract_end": ["2026-01-01"] * 3,
            "minutes": [900, 1800, 90],
            "goals": [10, 20, 0],
            "assists": [5, 10, 1],
        }
    )


def test_build_features_uses_valuation_date_and_per90_guard() -> None:
    features = build_features(sample_frame())
    assert round(features.loc[0, "age"], 1) == 24.0
    assert round(features.loc[0, "goals_per_90"], 1) == 1.0
    assert features.loc[2, "goals_per_90"] == 0
    assert features.loc[0, "contract_years_left"] > 1


def test_build_features_has_prior_only_rolling_and_experience() -> None:
    features = build_features(sample_frame())
    first = features.iloc[0]
    second = features.iloc[1]
    assert pd.isna(first["recent_minutes"])
    assert second["recent_minutes"] == 900
    assert first["career_minutes_before"] == 0
    assert second["career_minutes_before"] == 900
    assert "club_average_value_excluding_player" in features
    assert "age_x_goals_per_90" in features
