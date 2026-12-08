"""Local Premier League player-store access."""

from pathlib import Path

import pandas as pd


def load_players(path: str | Path = "data/processed/players.parquet") -> pd.DataFrame:
    """Load the local serving player store."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Player store not found: {source}")
    return pd.read_parquet(source)


def search_players(frame: pd.DataFrame, query: str, limit: int = 10) -> pd.DataFrame:
    """Search names case-insensitively for autocomplete."""
    if not query.strip():
        return frame.head(0).copy()
    mask = frame["player_name"].astype(str).str.contains(query.strip(), case=False, na=False)
    return frame.loc[mask].head(limit).copy()


def get_player(frame: pd.DataFrame, player_id: str | int) -> pd.Series:
    """Return one player or raise a clear error."""
    matches = frame[frame["player_id"].astype(str) == str(player_id)]
    if matches.empty:
        raise KeyError(f"Unknown player: {player_id}")
    return matches.iloc[0]
