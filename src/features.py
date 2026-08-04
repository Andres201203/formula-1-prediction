"""Feature engineering for race-winner prediction.

Every feature here is computed from information available **before** the race
starts. Rolling statistics are shifted by one race inside each group, so a
driver's own result never contributes to the row that predicts it. Getting this
wrong is the difference between a real 70%-ish score and a leaked 95% one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

# Defaults used when a driver or constructor has no history yet (rookie, first
# race of the dataset, new team). They encode "assume midfield/no wins".
_NO_HISTORY_FINISH = 12.0
_NO_HISTORY_POINTS = 0.0
_NO_HISTORY_RATE = 0.0
_NO_QUALI_GAP = 3.0


def _driver_rolling(frame: pd.DataFrame) -> pd.DataFrame:
    """Rolling driver form over the previous races, excluding the current one."""
    grouped = frame.groupby("driver_id", sort=False)
    short, long = config.FORM_WINDOW, config.LONG_FORM_WINDOW

    frame["driver_form_finish"] = grouped["position"].transform(
        lambda s: s.shift(1).rolling(short, min_periods=1).mean()
    )
    frame["driver_form_points"] = grouped["points"].transform(
        lambda s: s.shift(1).rolling(short, min_periods=1).mean()
    )
    frame["driver_win_rate"] = grouped["won"].transform(
        lambda s: s.shift(1).rolling(long, min_periods=1).mean()
    )
    frame["driver_dnf_rate"] = grouped["dnf"].transform(
        lambda s: s.shift(1).rolling(long, min_periods=1).mean()
    )
    frame["driver_experience"] = grouped.cumcount()
    return frame


def _constructor_rolling(frame: pd.DataFrame) -> pd.DataFrame:
    """Rolling constructor form, aggregated per race before rolling.

    A constructor fields two cars per race, so rolling directly over the
    driver-level rows would silently halve the window. Aggregating to one row
    per constructor-race first keeps the window in units of races.
    """
    per_race = (
        frame.groupby(["constructor_id", "season", "round"], sort=False)
        .agg(
            c_position=("position", "mean"),
            c_points=("points", "sum"),
            c_won=("won", "max"),
        )
        .reset_index()
        .sort_values(["season", "round"])
    )

    grouped = per_race.groupby("constructor_id", sort=False)
    short, long = config.FORM_WINDOW, config.LONG_FORM_WINDOW

    per_race["constructor_form_finish"] = grouped["c_position"].transform(
        lambda s: s.shift(1).rolling(short, min_periods=1).mean()
    )
    per_race["constructor_form_points"] = grouped["c_points"].transform(
        lambda s: s.shift(1).rolling(short, min_periods=1).mean()
    )
    per_race["constructor_win_rate"] = grouped["c_won"].transform(
        lambda s: s.shift(1).rolling(long, min_periods=1).mean()
    )

    columns = [
        "constructor_id",
        "season",
        "round",
        "constructor_form_finish",
        "constructor_form_points",
        "constructor_win_rate",
    ]
    return frame.merge(per_race[columns], on=["constructor_id", "season", "round"], how="left")


def _circuit_and_season(frame: pd.DataFrame) -> pd.DataFrame:
    """Driver history at this circuit, plus championship standing so far."""
    frame["driver_circuit_form"] = frame.groupby(
        ["driver_id", "circuit_id"], sort=False
    )["position"].transform(lambda s: s.shift(1).expanding().mean())

    frame["driver_season_points"] = frame.groupby(
        ["driver_id", "season"], sort=False
    )["points"].transform(lambda s: s.shift(1).cumsum())

    frame["constructor_season_points"] = frame.groupby(
        ["constructor_id", "season"], sort=False
    )["points"].transform(lambda s: s.shift(1).cumsum())
    return frame


def _car_pace(frame: pd.DataFrame) -> pd.DataFrame:
    """Current-season car pace and intra-team comparison.

    After a regulation change, a constructor's multi-season history stops
    predicting anything. Average grid slot this season is a fast proxy for how
    good the car is *right now*. The teammate comparison isolates the driver
    from the car: both sides of the garage have the same machinery.
    """
    per_race = (
        frame.groupby(["constructor_id", "season", "round"], sort=False)
        .agg(c_grid=("grid", "mean"))
        .reset_index()
        .sort_values(["season", "round"])
    )
    grouped = per_race.groupby(["constructor_id", "season"], sort=False)
    per_race["constructor_season_grid"] = grouped["c_grid"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    per_race["constructor_recent_grid"] = (
        per_race.groupby("constructor_id", sort=False)["c_grid"].transform(
            lambda s: s.shift(1).rolling(config.FORM_WINDOW, min_periods=1).mean()
        )
    )
    frame = frame.merge(
        per_race[
            [
                "constructor_id",
                "season",
                "round",
                "constructor_season_grid",
                "constructor_recent_grid",
            ]
        ],
        on=["constructor_id", "season", "round"],
        how="left",
    )

    # Teammate comparison uses this race's qualifying, which is known before
    # the race starts — no leakage.
    team_race = frame.groupby(["constructor_id", "season", "round"], sort=False)
    team_gap_sum = team_race["quali_gap_to_pole"].transform("sum")
    team_size = team_race["quali_gap_to_pole"].transform("count")
    # A one-car entry has no teammate: leave the comparison undefined rather
    # than dividing by zero, and let the default-fill step handle it.
    others = (team_size - 1).replace(0, np.nan)
    teammate_gap = (team_gap_sum - frame["quali_gap_to_pole"]) / others
    frame["quali_gap_to_teammate"] = frame["quali_gap_to_pole"] - teammate_gap

    team_grid_sum = frame.groupby(
        ["constructor_id", "season", "round"], sort=False
    )["grid"].transform("sum")
    teammate_grid = (team_grid_sum - frame["grid"]) / others
    frame["ahead_of_teammate_on_grid"] = (
        (frame["grid"] < teammate_grid).where(teammate_grid.notna())
    )
    return frame


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw results frame into the modelling frame."""
    frame = raw.sort_values(["season", "round"]).reset_index(drop=True).copy()

    frame["won"] = (frame["position"] == 1).astype(int)
    frame["dnf"] = (~frame["finished"]).astype(int)
    # A grid value of 0 means a pit-lane start; treat it as the back of the grid.
    frame["grid"] = frame["grid"].replace(0, frame["grid"].max())
    frame["grid_is_pole"] = (frame["grid"] == 1).astype(int)

    frame = _driver_rolling(frame)
    frame = _constructor_rolling(frame)
    frame = _circuit_and_season(frame)
    frame = _car_pace(frame)

    defaults = {
        "constructor_season_grid": _NO_HISTORY_FINISH,
        "constructor_recent_grid": _NO_HISTORY_FINISH,
        "quali_gap_to_teammate": 0.0,
        "ahead_of_teammate_on_grid": 0.0,
        "driver_form_finish": _NO_HISTORY_FINISH,
        "constructor_form_finish": _NO_HISTORY_FINISH,
        "driver_circuit_form": _NO_HISTORY_FINISH,
        "driver_form_points": _NO_HISTORY_POINTS,
        "constructor_form_points": _NO_HISTORY_POINTS,
        "driver_season_points": _NO_HISTORY_POINTS,
        "constructor_season_points": _NO_HISTORY_POINTS,
        "driver_win_rate": _NO_HISTORY_RATE,
        "constructor_win_rate": _NO_HISTORY_RATE,
        "driver_dnf_rate": _NO_HISTORY_RATE,
        "quali_gap_to_pole": _NO_QUALI_GAP,
    }
    for column, value in defaults.items():
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(value)

    missing = [c for c in config.FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise RuntimeError(f"feature columns missing after build: {missing}")

    return frame


def race_id(frame: pd.DataFrame) -> pd.Series:
    """Stable identifier for one Grand Prix, used to group predictions."""
    return frame["season"].astype(str) + "-" + frame["round"].astype(str).str.zfill(2)
