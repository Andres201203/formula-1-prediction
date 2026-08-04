"""Tests for the feature layer.

The important one is ``test_no_future_leakage``. Every reported score depends
on features being computable from past races only; if that breaks, the model
looks excellent and is worthless. The test asserts it directly instead of
trusting that the ``shift(1)`` calls are all correct.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import config  # noqa: E402
import features as features_mod  # noqa: E402


def _make_raw() -> pd.DataFrame:
    """A small synthetic set: 3 seasons x 4 races x 4 drivers on 2 teams."""
    rows = []
    drivers = [("alpha", "red"), ("bravo", "red"), ("charlie", "blue"), ("delta", "blue")]
    for season in (2021, 2022, 2023):
        for rnd in range(1, 5):
            for order, (driver, team) in enumerate(drivers, start=1):
                # Rotate the finishing order so form features actually vary.
                position = ((order + rnd) % 4) + 1
                rows.append(
                    {
                        "season": season,
                        "round": rnd,
                        "race_date": f"{season}-0{rnd}-01",
                        "circuit_id": f"circuit_{rnd}",
                        "race_name": f"Race {rnd}",
                        "driver_id": driver,
                        "constructor_id": team,
                        "grid": position,
                        "position": position,
                        "points": max(0, 26 - position * 5),
                        "finished": True,
                        "quali_position": position,
                        "quali_gap_to_pole": float(position - 1) * 0.2,
                    }
                )
    return pd.DataFrame(rows)


def test_all_feature_columns_present():
    frame = features_mod.build_features(_make_raw())
    missing = [c for c in config.FEATURE_COLUMNS if c not in frame.columns]
    assert missing == []


def test_no_nulls_in_features():
    frame = features_mod.build_features(_make_raw())
    assert frame[config.FEATURE_COLUMNS].isna().sum().sum() == 0


def test_no_future_leakage():
    """Features for early races must not change when later races are removed.

    If any feature peeked at a future result, truncating the data would change
    the value computed for an earlier race.
    """
    raw = _make_raw()
    full = features_mod.build_features(raw)

    cutoff_season, cutoff_round = 2022, 2
    truncated_raw = raw[
        (raw["season"] < cutoff_season)
        | ((raw["season"] == cutoff_season) & (raw["round"] <= cutoff_round))
    ]
    truncated = features_mod.build_features(truncated_raw)

    key = ["season", "round", "driver_id"]
    full_slice = (
        full.merge(truncated[key], on=key)
        .sort_values(key)
        .reset_index(drop=True)
    )
    truncated_slice = truncated.sort_values(key).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        full_slice[config.FEATURE_COLUMNS],
        truncated_slice[config.FEATURE_COLUMNS],
        check_dtype=False,
    )


def test_driver_form_excludes_own_race():
    """A driver's first race has no prior form, so it must use the default."""
    frame = features_mod.build_features(_make_raw())
    first = frame.sort_values(["season", "round"]).groupby("driver_id").head(1)
    assert (first["driver_win_rate"] == 0.0).all()
    assert (first["driver_experience"] == 0).all()


def test_won_target_is_one_per_race():
    frame = features_mod.build_features(_make_raw())
    winners = frame.groupby(["season", "round"])["won"].sum()
    assert (winners == 1).all()


def test_pit_lane_start_is_not_treated_as_pole():
    """Grid 0 means a pit-lane start and must not become the front row."""
    raw = _make_raw()
    raw.loc[0, "grid"] = 0
    frame = features_mod.build_features(raw)
    assert frame.loc[0, "grid"] > 1
    assert frame.loc[0, "grid_is_pole"] == 0


def test_race_id_sorts_chronologically():
    frame = features_mod.build_features(_make_raw())
    ids = features_mod.race_id(frame)
    assert list(ids.sort_values().unique()) == sorted(ids.unique())
    assert ids.iloc[0] == "2021-01"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
