"""
Monaco Grand Prix winner prediction - v2 (two-stage, multi-season).

Unlike the v1 scripts (predict_winer_monaco.py etc.) which regress a single
lap-time feature and call the fastest predicted lap the "winner", this model:

  1. Builds a multi-season driver-race dataset from fastf1 (2022-2025, the
     current ground-effect regulation era so cars are comparable).
  2. Uses car-NEUTRAL, current-form features (gap-to-pole %, teammate delta,
     rolling team/driver form, grid slot, weather, tyre compound) instead of
     absolute cross-season lap times.
  3. Splits the prediction into two stages so DNFs are handled honestly:
        - reliability model     -> P(finish)
        - pace model            -> expected finishing position | finish
     combined as  P(win) ~ P(finish) * softmax_share(-position).
  4. Scores the full 2025 Monaco grid via a left join on the entry list, so
     rookies with no history are still predicted (NaN history is routed
     natively by HistGradientBoosting + explicit *_missing flags).

First run downloads + caches everything (slow). The assembled dataset is
cached to monaco_dataset.parquet so subsequent runs are fast.
"""

import os
import logging
import warnings

import numpy as np
import pandas as pd

import fastf1
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import mean_absolute_error, accuracy_score, log_loss

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
CACHE_DIR = "f1_cache"
DATASET_PATH = "monaco_dataset.pkl"
SEASONS = [2023, 2024, 2025]
TARGET_YEAR = 2025
TARGET_GP = "Monaco"
ROLL_N = 5            # trailing races for rolling form
ROOKIE_THRESHOLD = 5  # < this many prior races == rookie
DNF_POSITION = 25.0   # sentinel finishing position used for DNFs in form stats

COMPOUND_ORDER = {
    "HYPERSOFT": 1, "ULTRASOFT": 1, "SUPERSOFT": 1, "SOFT": 1,
    "MEDIUM": 2, "HARD": 3, "INTERMEDIATE": 4, "WET": 5,
}

os.makedirs(CACHE_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)
fastf1.logger.LoggingManager.set_level(logging.ERROR)


# ----------------------------------------------------------------------------
# Stage 1 - data acquisition helpers
# ----------------------------------------------------------------------------
def load_session_safe(year, rnd, kind):
    """Load a session with telemetry off (faster); return None on failure."""
    try:
        s = fastf1.get_session(year, rnd, kind)
        s.load(telemetry=False, messages=False)
        return s
    except Exception:
        return None


def best_quali_time(row):
    """Best (min) of Q1/Q2/Q3 in seconds, NaN if the driver set no time."""
    vals = []
    for q in ("Q1", "Q2", "Q3"):
        t = row.get(q)
        if pd.notna(t):
            vals.append(t.total_seconds())
    return min(vals) if vals else np.nan


def quali_best_times(quali_session):
    """Map driver abbreviation -> best qualifying lap (s) from the Q session.

    The qualifying times are NOT carried on the Race results object (they come
    back as NaT there), so they must be read from the Qualifying session.
    """
    if quali_session is None or quali_session.results is None:
        return {}
    qr = quali_session.results
    return {
        r["Abbreviation"]: best_quali_time(r)
        for _, r in qr.iterrows()
        if pd.notna(best_quali_time(r))
    }


def summarize_weather(session):
    """Mean conditions + wet flag for a session."""
    out = {"AirTemp": np.nan, "TrackTemp": np.nan, "Humidity": np.nan,
           "WindSpeed": np.nan, "was_wet": np.nan}
    try:
        w = session.weather_data
        if w is None or len(w) == 0:
            return out
        out["AirTemp"] = w["AirTemp"].mean()
        out["TrackTemp"] = w["TrackTemp"].mean()
        out["Humidity"] = w["Humidity"].mean()
        out["WindSpeed"] = w["WindSpeed"].mean()
        out["was_wet"] = float(bool(w["Rainfall"].any()))
    except Exception:
        pass
    return out


def reference_compound(session, abbrev):
    """Compound + tyre age of a driver's fastest lap in a session."""
    if session is None:
        return np.nan, np.nan
    try:
        laps = session.laps.pick_drivers(abbrev)
        laps = laps.dropna(subset=["LapTime"])
        if len(laps) == 0:
            return np.nan, np.nan
        fl = laps.loc[laps["LapTime"].idxmin()]
        comp = COMPOUND_ORDER.get(str(fl.get("Compound", "")).upper(), np.nan)
        return comp, fl.get("TyreLife", np.nan)
    except Exception:
        return np.nan, np.nan


def race_tyre_strategy(session, abbrev):
    """(#stints, most-used compound ordinal) for a driver's race."""
    if session is None:
        return np.nan, np.nan
    try:
        laps = session.laps.pick_drivers(abbrev)
        if len(laps) == 0:
            return np.nan, np.nan
        n_stints = laps["Stint"].nunique()
        comps = laps["Compound"].dropna().map(
            lambda c: COMPOUND_ORDER.get(str(c).upper(), np.nan)
        ).dropna()
        most = comps.mode().iloc[0] if len(comps) else np.nan
        return n_stints, most
    except Exception:
        return np.nan, np.nan


def build_dataset(seasons):
    """One row per driver-race across the given seasons (cached to parquet)."""
    if os.path.exists(DATASET_PATH):
        print(f"Loading cached dataset: {DATASET_PATH}")
        return pd.read_pickle(DATASET_PATH)

    rows = []
    for year in seasons:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for _, ev in schedule.iterrows():
            rnd = ev["RoundNumber"]
            if rnd == 0:
                continue
            gp = ev["EventName"]
            date = ev["EventDate"]
            race = load_session_safe(year, rnd, "R")
            if race is None or race.results is None or len(race.results) == 0:
                continue
            quali = load_session_safe(year, rnd, "Q")

            res = race.results.copy()
            qtimes = quali_best_times(quali)
            res["best_q"] = res["Abbreviation"].map(qtimes)
            pole = res["best_q"].min(skipna=True)

            race_w = summarize_weather(race)
            quali_w = summarize_weather(quali)

            for _, r in res.iterrows():
                abb = r["Abbreviation"]
                team = r["TeamName"]
                status = str(r["Status"])
                finished = status in ("Finished", "Lapped")
                best_q = r["best_q"]

                # teammate best quali in this event
                mates = res[(res["TeamName"] == team) & (res["Abbreviation"] != abb)]
                mate_q = mates["best_q"].min(skipna=True) if len(mates) else np.nan

                q_comp, q_life = reference_compound(quali, abb)
                n_stints, race_comp = race_tyre_strategy(race, abb)

                rows.append({
                    "year": year, "round": rnd, "gp": gp, "date": date,
                    "driver": abb, "team": team,
                    "grid": float(r["GridPosition"]) if pd.notna(r["GridPosition"]) else np.nan,
                    "position": float(r["Position"]) if pd.notna(r["Position"]) else np.nan,
                    "points": float(r["Points"]) if pd.notna(r["Points"]) else 0.0,
                    "status": status,
                    "finished": finished,
                    "best_q": best_q,
                    "gap_to_pole_pct": (best_q - pole) / pole if pd.notna(best_q) and pd.notna(pole) else np.nan,
                    "teammate_delta_pct": (best_q - mate_q) / mate_q if pd.notna(best_q) and pd.notna(mate_q) else np.nan,
                    "quali_compound": q_comp, "quali_tyre_life": q_life,
                    "race_n_stints": n_stints, "race_compound": race_comp,
                    "race_track_temp": race_w["TrackTemp"], "race_air_temp": race_w["AirTemp"],
                    "race_humidity": race_w["Humidity"], "race_wind": race_w["WindSpeed"],
                    "race_was_wet": race_w["was_wet"], "quali_was_wet": quali_w["was_wet"],
                })
            print(f"  {year} R{rnd:>2} {gp:<28} drivers={len(res)}")

    df = pd.DataFrame(rows)
    df.to_pickle(DATASET_PATH)
    print(f"Saved dataset: {DATASET_PATH}  ({len(df)} rows)")
    return df


# ----------------------------------------------------------------------------
# Stage 2 - feature engineering (as-of: rolling stats exclude the current race)
# ----------------------------------------------------------------------------
def add_features(df):
    df = df.sort_values(["date", "round", "position"], na_position="last").reset_index(drop=True)
    df["event_id"] = df["year"].astype(str) + "_" + df["round"].astype(str)

    # finishing position used for form: DNF -> sentinel so a crash isn't "fast"
    df["form_position"] = np.where(df["finished"], df["position"], DNF_POSITION)
    df["wet_mismatch"] = (df["quali_was_wet"] != df["race_was_wet"]).astype(float)

    # order each entity chronologically and shift(1) to stay strictly as-of.
    # transform() guarantees the result aligns back to the original index.
    df = df.sort_values(["driver", "date", "round"]).reset_index(drop=True)
    g = df.groupby("driver", group_keys=False)
    df["driver_form"] = g["form_position"].transform(
        lambda s: s.shift(1).rolling(ROLL_N, min_periods=1).median())
    df["races_experience"] = g.cumcount()
    df["is_rookie"] = (df["races_experience"] < ROOKIE_THRESHOLD).astype(float)
    df["driver_dnf_rate"] = g["finished"].transform(
        lambda s: 1.0 - s.astype(float).shift(1).rolling(10, min_periods=1).mean())

    df = df.sort_values(["team", "date", "round"]).reset_index(drop=True)
    gt = df.groupby("team", group_keys=False)
    df["team_form"] = gt["points"].transform(
        lambda s: s.shift(1).rolling(ROLL_N * 2, min_periods=1).mean())
    df["team_dnf_rate"] = gt["finished"].transform(
        lambda s: 1.0 - s.astype(float).shift(1).rolling(10, min_periods=1).mean())

    # track historical DNF rate (as-of), by circuit name
    df = df.sort_values(["gp", "date", "round"]).reset_index(drop=True)
    df["track_dnf_rate"] = df.groupby("gp", group_keys=False)["finished"].transform(
        lambda s: 1.0 - s.astype(float).shift(1).expanding().mean())

    # explicit missingness flags for cold-start drivers
    for col in ["driver_form", "gap_to_pole_pct", "teammate_delta_pct"]:
        df[col + "_missing"] = df[col].isna().astype(float)

    return df.sort_values(["date", "round"]).reset_index(drop=True)


FEATURES = [
    "grid", "gap_to_pole_pct", "teammate_delta_pct",
    "team_form", "driver_form", "races_experience", "is_rookie",
    "driver_dnf_rate", "team_dnf_rate", "track_dnf_rate",
    "quali_compound", "quali_tyre_life", "race_compound", "race_n_stints",
    "race_track_temp", "race_air_temp", "race_humidity", "race_wind",
    "race_was_wet", "quali_was_wet", "wet_mismatch",
    "driver_form_missing", "gap_to_pole_pct_missing", "teammate_delta_pct_missing",
]
# features the reliability model can know BEFORE the race (no race-day weather/tyre)
RELIABILITY_FEATURES = [
    "grid", "gap_to_pole_pct", "teammate_delta_pct", "team_form", "driver_form",
    "races_experience", "is_rookie", "driver_dnf_rate", "team_dnf_rate",
    "track_dnf_rate", "quali_compound", "quali_tyre_life", "quali_was_wet",
    "driver_form_missing", "gap_to_pole_pct_missing", "teammate_delta_pct_missing",
]


# ----------------------------------------------------------------------------
# Stage 3 - two-stage model
# ----------------------------------------------------------------------------
def softmax(x, k=0.35):
    z = -k * (x - np.nanmin(x))
    e = np.exp(z)
    return e / e.sum()


def fit_models(train):
    rel = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                         random_state=42)
    rel.fit(train[RELIABILITY_FEATURES], train["finished"].astype(int))

    fin = train[train["finished"]].dropna(subset=["position"])
    pace = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                         random_state=42)
    pace.fit(fin[FEATURES], fin["position"])
    return rel, pace


def predict_event(rel, pace, event_df):
    """Return event_df with p_finish, pred_position, p_win."""
    out = event_df.copy()
    out["p_finish"] = rel.predict_proba(out[RELIABILITY_FEATURES])[:, 1]
    out["pred_position"] = pace.predict(out[FEATURES])
    share = softmax(out["pred_position"].values)
    raw = out["p_finish"].values * share
    out["p_win"] = raw / raw.sum()
    return out.sort_values("p_win", ascending=False)


# ----------------------------------------------------------------------------
# Stage 4 - backtest + score Monaco
# ----------------------------------------------------------------------------
def backtest(df, test_year):
    train = df[df["year"] < test_year]
    test = df[df["year"] == test_year]
    if len(train) == 0 or len(test) == 0:
        print(f"Backtest {test_year}: not enough data")
        return
    rel, pace = fit_models(train)

    hits, pole_hits, n, lls = 0, 0, 0, []
    for _, ev in test.groupby("event_id"):
        if not ev["finished"].any() or ev["position"].isna().all():
            continue
        pred = predict_event(rel, pace, ev)
        actual = ev.loc[ev["position"] == 1.0, "driver"]
        if len(actual) == 0:
            continue
        actual = actual.iloc[0]
        n += 1
        hits += int(pred.iloc[0]["driver"] == actual)
        pole = ev.loc[ev["grid"] == 1.0, "driver"]
        pole_hits += int(len(pole) and pole.iloc[0] == actual)
        y = (pred["driver"] == actual).astype(int).values
        if y.sum() == 1:
            lls.append(log_loss(y, pred["p_win"].values, labels=[0, 1]))

    print(f"\nBacktest {test_year}  ({n} races)")
    print(f"  model  top-1 winner accuracy : {hits/n:.0%}")
    print(f"  pole   top-1 winner accuracy : {pole_hits/n:.0%}  (baseline)")
    if lls:
        print(f"  mean log-loss on win prob    : {np.mean(lls):.3f}")


def main():
    print("Building dataset (first run downloads from fastf1; then cached)...")
    df = build_dataset(SEASONS)
    df = add_features(df)

    # ---- time-based backtests ----
    for ty in [2024, 2025]:
        backtest(df, ty)

    # ---- score the target Monaco event ----
    target = df[(df["year"] == TARGET_YEAR) & (df["gp"].str.contains(TARGET_GP, case=False))]
    if len(target) == 0:
        print(f"\nNo {TARGET_YEAR} {TARGET_GP} data found.")
        return

    train = df[df["date"] < target["date"].iloc[0]]
    rel, pace = fit_models(train)
    pred = predict_event(rel, pace, target)

    print(f"\n{'='*60}\nPredicted {TARGET_YEAR} {TARGET_GP} Grand Prix win probabilities\n{'='*60}")
    show = pred[["driver", "team", "grid", "p_finish", "pred_position", "p_win"]].copy()
    show["p_finish"] = (show["p_finish"] * 100).round(1)
    show["p_win"] = (show["p_win"] * 100).round(1)
    show["pred_position"] = show["pred_position"].round(1)
    show.columns = ["Driver", "Team", "Grid", "P(finish)%", "PredPos", "P(win)%"]
    print(show.to_string(index=False))
    print(f"\nPredicted winner: {pred.iloc[0]['driver']} "
          f"({pred.iloc[0]['p_win']*100:.1f}% win probability)")


if __name__ == "__main__":
    main()
