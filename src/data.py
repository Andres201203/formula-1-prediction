"""Fetch and cache raw F1 race and qualifying results.

Data comes from an Ergast-compatible API. Every season is cached to
``data/raw/`` as JSON so the dataset can be rebuilt offline and so a retrain
only needs to fetch the races it does not already have.
"""

from __future__ import annotations

import json
import time
from typing import Any, Iterator

import pandas as pd
import requests

import config


def _get(path: str, params: dict[str, Any] | None = None) -> dict:
    """GET a JSON page from the API with retry and backoff."""
    url = f"{config.API_BASE}/{path}"
    last_error: Exception | None = None

    for attempt in range(config.MAX_RETRIES):
        try:
            response = requests.get(
                url, params=params, timeout=config.REQUEST_TIMEOUT
            )
            if response.status_code == 429:
                # Rate limited: back off exponentially and retry.
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            time.sleep(2**attempt)

    raise RuntimeError(f"failed to fetch {url} after "
                       f"{config.MAX_RETRIES} attempts: {last_error}")


def _paginate(path: str) -> Iterator[dict]:
    """Yield every MRData page for an endpoint, following the total count."""
    offset = 0
    while True:
        payload = _get(
            path, {"limit": config.API_PAGE_SIZE, "offset": offset}
        )["MRData"]
        yield payload

        total = int(payload["total"])
        offset += config.API_PAGE_SIZE
        if offset >= total:
            break
        time.sleep(config.REQUEST_DELAY_SECONDS)


def _fetch_season(season: int, endpoint: str) -> list[dict]:
    """Fetch every race for one season from ``results`` or ``qualifying``."""
    races: list[dict] = []
    for page in _paginate(f"{season}/{endpoint}.json"):
        races.extend(page["RaceTable"]["Races"])

    # Pagination splits a single race across pages, so merge by round.
    merged: dict[str, dict] = {}
    inner_key = "Results" if endpoint == "results" else "QualifyingResults"
    for race in races:
        key = race["round"]
        if key in merged:
            merged[key][inner_key].extend(race.get(inner_key, []))
        else:
            merged[key] = race
    return [merged[k] for k in sorted(merged, key=int)]


def load_season(season: int, endpoint: str, refresh: bool = False) -> list[dict]:
    """Return one season of raw races, using the on-disk cache when possible."""
    cache_path = config.RAW_DIR / f"{season}_{endpoint}.json"

    if cache_path.exists() and not refresh:
        with cache_path.open() as fh:
            return json.load(fh)

    races = _fetch_season(season, endpoint)
    with cache_path.open("w") as fh:
        json.dump(races, fh)
    return races


def _quali_time_to_seconds(value: str | None) -> float | None:
    """Convert an ``m:ss.mmm`` qualifying lap time to seconds."""
    if not value:
        return None
    try:
        if ":" in value:
            minutes, seconds = value.split(":")
            return int(minutes) * 60 + float(seconds)
        return float(value)
    except ValueError:
        return None


def _best_quali_time(entry: dict) -> float | None:
    """Best of a driver's Q1/Q2/Q3 laps, in seconds."""
    times = [
        _quali_time_to_seconds(entry.get(q)) for q in ("Q1", "Q2", "Q3")
    ]
    valid = [t for t in times if t is not None]
    return min(valid) if valid else None


def build_results_frame(seasons: range, refresh: bool = False) -> pd.DataFrame:
    """Flatten raw race results into one row per driver per race."""
    rows: list[dict] = []

    for season in seasons:
        for race in load_season(season, "results", refresh=refresh):
            for entry in race.get("Results", []):
                status = entry.get("status", "")
                classified = status == "Finished" or status.startswith("+")
                rows.append(
                    {
                        "season": int(race["season"]),
                        "round": int(race["round"]),
                        "race_date": race.get("date"),
                        "circuit_id": race["Circuit"]["circuitId"],
                        "race_name": race["raceName"],
                        "driver_id": entry["Driver"]["driverId"],
                        "constructor_id": entry["Constructor"]["constructorId"],
                        "grid": int(entry["grid"]),
                        "position": int(entry["position"]),
                        "points": float(entry["points"]),
                        "finished": classified,
                    }
                )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.sort_values(["season", "round", "position"]).reset_index(drop=True)


def build_qualifying_frame(seasons: range, refresh: bool = False) -> pd.DataFrame:
    """Flatten raw qualifying results, computing each driver's gap to pole."""
    rows: list[dict] = []

    for season in seasons:
        for race in load_season(season, "qualifying", refresh=refresh):
            entries = race.get("QualifyingResults", [])
            times = {
                entry["Driver"]["driverId"]: _best_quali_time(entry)
                for entry in entries
            }
            valid_times = [t for t in times.values() if t is not None]
            pole_time = min(valid_times) if valid_times else None

            for entry in entries:
                driver_id = entry["Driver"]["driverId"]
                best = times[driver_id]
                rows.append(
                    {
                        "season": int(race["season"]),
                        "round": int(race["round"]),
                        "driver_id": driver_id,
                        "quali_position": int(entry["position"]),
                        "quali_gap_to_pole": (
                            best - pole_time
                            if best is not None and pole_time is not None
                            else None
                        ),
                    }
                )

    return pd.DataFrame(rows)


def build_raw_dataset(
    first_season: int = config.FIRST_SEASON,
    last_season: int = config.LAST_SEASON,
    refresh: bool = False,
) -> pd.DataFrame:
    """Join race results with qualifying into the base modelling frame."""
    seasons = range(first_season, last_season + 1)

    results = build_results_frame(seasons, refresh=refresh)
    if results.empty:
        raise RuntimeError("no race results were returned by the API")

    qualifying = build_qualifying_frame(seasons, refresh=refresh)
    if qualifying.empty:
        results["quali_position"] = pd.NA
        results["quali_gap_to_pole"] = pd.NA
        return results

    return results.merge(
        qualifying, on=["season", "round", "driver_id"], how="left"
    )
