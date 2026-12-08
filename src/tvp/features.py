"""Single source of truth for training and serving features."""

import numpy as np
import pandas as pd


def add_age(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate age on the valuation date, never on today's date."""
    result = frame.copy()
    result["age"] = (
        pd.to_datetime(result["valuation_date"]) - pd.to_datetime(result["date_of_birth"])
    ).dt.days / 365.25
    return result


def add_contract_years(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate non-negative contract years remaining and a missing flag."""
    result = frame.copy()
    contract = pd.to_datetime(result["contract_end"], errors="coerce")
    valuation = pd.to_datetime(result["valuation_date"])
    result["contract_years_left_is_missing"] = contract.isna()
    result["contract_years_left"] = ((contract - valuation).dt.days / 365.25).clip(lower=0)
    return result


def add_per90(frame: pd.DataFrame, minimum_minutes: int = 90) -> pd.DataFrame:
    """Add goals and assists per 90 while guarding tiny samples."""
    result = frame.copy()
    eligible = result["minutes"].fillna(0) >= minimum_minutes
    for column in ("goals", "assists"):
        result[f"{column}_per_90"] = np.where(
            eligible, result[column].fillna(0) / result["minutes"] * 90, 0.0
        )
    return result


def add_rolling_form(frame: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """Add prior-row rolling minutes, goals and assists per player."""
    result = frame.sort_values(["player_id", "valuation_date"]).copy()
    grouped = result.groupby("player_id", sort=False)
    for column in ("minutes", "goals", "assists"):
        result[f"recent_{column}"] = grouped[column].transform(
            lambda values: values.shift(1).rolling(window, min_periods=1).mean()
        )
    return result.sort_index()


def add_position_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add a coarse position group for position-aware models."""
    result = frame.copy()
    result["position_group"] = (
        result["position"]
        .map({"GK": "GK", "DEF": "DEF", "MID": "MID", "FWD": "FWD"})
        .fillna("unknown")
    )
    return result


def add_club_strength(frame: pd.DataFrame) -> pd.DataFrame:
    """Add club average value excluding the current player's target."""
    result = frame.copy()
    grouped = result.groupby(["club", "valuation_date"])["market_value_eur"]
    totals = grouped.transform("sum")
    counts = grouped.transform("count")
    result["club_average_value_excluding_player"] = np.where(
        counts > 1, (totals - result["market_value_eur"]) / (counts - 1), 0.0
    )
    return result


def add_experience(frame: pd.DataFrame) -> pd.DataFrame:
    """Add cumulative prior minutes and appearances per player."""
    result = frame.sort_values(["player_id", "valuation_date"]).copy()
    grouped = result.groupby("player_id", sort=False)
    result["career_minutes_before"] = grouped["minutes"].cumsum() - result["minutes"]
    result["career_appearances_before"] = grouped.cumcount()
    return result.sort_index()


def add_optional_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add optional international and availability features when source columns exist."""
    result = frame.copy()
    if "international_caps" not in result:
        result["international_caps"] = 0
    if "days_injured_last_12m" not in result:
        result["days_injured_last_12m"] = 0
    return result


def add_time_and_interactions(frame: pd.DataFrame) -> pd.DataFrame:
    """Add valuation year and a small set of documented interactions."""
    result = frame.copy()
    result["valuation_year"] = pd.to_datetime(result["valuation_date"]).dt.year
    result["age_x_goals_per_90"] = result["age"] * result["goals_per_90"]
    result["goals_per_90_x_contract_years"] = result["goals_per_90"] * result["contract_years_left"]
    return result


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the complete feature set in a deterministic, reusable chain."""
    result = add_age(frame)
    result = add_contract_years(result)
    result = add_per90(result)
    result = add_rolling_form(result)
    result = add_position_features(result)
    result = add_club_strength(result)
    result = add_experience(result)
    result = add_optional_features(result)
    return add_time_and_interactions(result)


def remove_redundant_features(
    frame: pd.DataFrame,
    *,
    near_constant_threshold: float = 0.995,
    correlation_threshold: float = 0.98,
) -> tuple[pd.DataFrame, list[str]]:
    """Remove near-constant and highly correlated numeric features."""
    result = frame.copy()
    removed: list[str] = []
    for column in result.select_dtypes(include="number"):
        most_common = result[column].value_counts(normalize=True, dropna=False).iloc[0]
        if result[column].nunique(dropna=False) <= 1 or most_common >= near_constant_threshold:
            removed.append(column)
    numeric = result.drop(columns=removed, errors="ignore").select_dtypes(include="number")
    correlation = numeric.corr().abs()
    upper = correlation.where(np.triu(np.ones(correlation.shape), k=1).astype(bool))
    removed.extend(
        [column for column in upper.columns if (upper[column] > correlation_threshold).any()]
    )
    return result.drop(columns=sorted(set(removed)), errors="ignore"), sorted(set(removed))
