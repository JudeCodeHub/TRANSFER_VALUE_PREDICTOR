import pandas as pd
import pytest

from tvp.data.clean import clean_frame


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": ["1", "1"],
            "player_name": [" A ", " A "],
            "position": ["Striker", "Striker"],
            "date_of_birth": ["2000-01-01", "2000-01-01"],
            "club": ["Club", "Club"],
            "league": ["Premier League", "Premier League"],
            "valuation_date": ["2025-01-01", "2025-01-01"],
            "market_value_eur": [1000000, 1000000],
            "contract_end": [None, None],
            "minutes": [900, 900],
            "goals": [10, 10],
            "assists": [3, 3],
            "transfer_fee": [500000, 500000],
        }
    )


def test_clean_frame_normalises_and_removes_duplicate_and_leakage() -> None:
    cleaned, duplicates = clean_frame(sample_frame())
    assert duplicates == 1
    assert len(cleaned) == 1
    assert cleaned.loc[0, "position"] == "FWD"
    assert cleaned.loc[0, "league"] == "premier_league"
    assert "transfer_fee" not in cleaned
    assert bool(cleaned.loc[0, "contract_end_is_missing"])


def test_clean_frame_rejects_negative_values() -> None:
    frame = sample_frame()
    frame.loc[0, "goals"] = -1
    with pytest.raises(ValueError, match="goals"):
        clean_frame(frame)
