"""Model drift tracking.

Every training and retraining run appends a record to
``metrics/drift_history.jsonl``. Comparing the most recent races against the
baseline established at training time is what turns "the model scored X once"
into an ongoing signal that the model is going stale.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

import config

# A drop of more than this many points of top-1 accuracy versus the training
# baseline is reported as drift and is the trigger to retrain from scratch.
DRIFT_ACCURACY_TOLERANCE = 0.10
# Number of most recent races used for the rolling drift check.
DRIFT_WINDOW_RACES = 10


def log_run(
    stage: str,
    trained_through: str,
    n_training_rows: int,
    metrics: dict,
    notes: str = "",
) -> dict:
    """Append one evaluation record to the drift history."""
    record = {
        "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": stage,
        "trained_through": trained_through,
        "n_training_rows": int(n_training_rows),
        "notes": notes,
        **{k: (None if pd.isna(v) else v) for k, v in metrics.items()},
    }
    with config.DRIFT_LOG.open("a") as fh:
        fh.write(json.dumps(record) + "\n")
    return record


def history() -> pd.DataFrame:
    """Full drift history as a frame (empty if nothing has been logged yet)."""
    if not config.DRIFT_LOG.exists():
        return pd.DataFrame()
    with config.DRIFT_LOG.open() as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    return pd.DataFrame(records)


def check(recent_top1: float, baseline_top1: float) -> dict:
    """Compare recent performance against the training baseline."""
    delta = recent_top1 - baseline_top1
    return {
        "baseline_top1_accuracy": baseline_top1,
        "recent_top1_accuracy": recent_top1,
        "delta": delta,
        "drift_detected": bool(delta < -DRIFT_ACCURACY_TOLERANCE),
        "tolerance": DRIFT_ACCURACY_TOLERANCE,
    }


def rolling_recent_accuracy(per_race_correct: pd.Series) -> float:
    """Top-1 accuracy over the most recent races."""
    window = per_race_correct.tail(DRIFT_WINDOW_RACES)
    return float(window.mean()) if len(window) else float("nan")
