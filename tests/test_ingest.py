import pandas as pd
import pytest

from tvp.data.ingest import filter_leagues, join_tables, prepare_dates


def _tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    players = pd.DataFrame(
        {
            "player_id": [1],
            "player_name": ["A"],
            "position": ["FWD"],
            "date_of_birth": ["2000-01-01"],
            "club": ["Club"],
            "league": ["premier_league"],
        }
    )
    values = pd.DataFrame(
        {
            "player_id": [1],
            "valuation_date": ["2025-01-01"],
            "market_value_eur": [1000000],
            "contract_end": ["2027-01-01"],
        }
    )
    stats = pd.DataFrame({"player_id": [1], "minutes": [900], "goals": [10], "assists": [3]})
    return players, values, stats


def test_join_and_prepare_dates() -> None:
    joined = prepare_dates(join_tables(*_tables()))
    assert joined.shape[0] == 1
    assert joined["valuation_date"].notna().all()


def test_filter_leagues() -> None:
    players, values, stats = _tables()
    frame = prepare_dates(join_tables(players, values, stats))
    assert len(filter_leagues(frame, ["premier_league"])) == 1
    assert len(filter_leagues(frame, ["la_liga"])) == 0


def test_missing_valuation_date_fails() -> None:
    players, values, stats = _tables()
    values.loc[0, "valuation_date"] = None
    with pytest.raises(ValueError, match="valuation_date"):
        prepare_dates(join_tables(players, values, stats))
