"""Evaluation metrics for the race-winner model.

The headline metric is **top-1 accuracy**: for each Grand Prix, rank every
driver by predicted win probability and check whether the highest-ranked driver
actually won. Plain row-level accuracy is meaningless here — only one of ~20
drivers wins, so a model that always predicts "no" scores ~95%.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

import features as features_mod


@dataclass
class Evaluation:
    n_races: int
    n_rows: int
    top1_accuracy: float
    top3_hit_rate: float
    pole_baseline_accuracy: float
    roc_auc: float
    brier: float
    log_loss: float

    def as_dict(self) -> dict:
        return asdict(self)


def _top1_correct(group: pd.DataFrame) -> bool:
    """Did the highest-probability driver in this race actually win?"""
    predicted = group["win_probability"].idxmax()
    return bool(group.loc[predicted, "won"] == 1)


def _top3_correct(group: pd.DataFrame) -> bool:
    """Was the actual winner inside the model's top 3?"""
    top3 = group.nlargest(3, "win_probability")
    return bool((top3["won"] == 1).any())


def _pole_correct(group: pd.DataFrame) -> bool:
    """Baseline: assume whoever starts on pole wins."""
    if (group["grid"] == 1).any():
        return bool((group.loc[group["grid"] == 1, "won"] == 1).any())
    return False


def evaluate(frame: pd.DataFrame, probabilities: pd.Series) -> Evaluation:
    """Score predictions over a set of races."""
    scored = frame.copy()
    scored["win_probability"] = probabilities
    scored["race"] = features_mod.race_id(scored)

    races = scored.groupby("race", sort=True)
    top1 = races.apply(_top1_correct, include_groups=False)
    top3 = races.apply(_top3_correct, include_groups=False)
    pole = races.apply(_pole_correct, include_groups=False)

    truth = scored["won"]
    # A test slice could in principle contain no winner (incomplete race data);
    # guard the probabilistic metrics so evaluation never crashes on it.
    both_classes = truth.nunique() > 1

    return Evaluation(
        n_races=int(races.ngroups),
        n_rows=int(len(scored)),
        top1_accuracy=float(top1.mean()),
        top3_hit_rate=float(top3.mean()),
        pole_baseline_accuracy=float(pole.mean()),
        roc_auc=float(roc_auc_score(truth, probabilities)) if both_classes else float("nan"),
        brier=float(brier_score_loss(truth, probabilities)),
        log_loss=float(log_loss(truth, probabilities, labels=[0, 1])),
    )


def per_season(frame: pd.DataFrame, probabilities: pd.Series) -> pd.DataFrame:
    """Top-1 accuracy broken down by season — the input to drift tracking."""
    scored = frame.copy()
    scored["win_probability"] = probabilities
    scored["race"] = features_mod.race_id(scored)

    rows = []
    for season, season_frame in scored.groupby("season", sort=True):
        races = season_frame.groupby("race", sort=True)
        rows.append(
            {
                "season": int(season),
                "n_races": int(races.ngroups),
                "top1_accuracy": float(races.apply(_top1_correct, include_groups=False).mean()),
                "pole_baseline_accuracy": float(races.apply(_pole_correct, include_groups=False).mean()),
                "brier": float(brier_score_loss(season_frame["won"], season_frame["win_probability"])),
            }
        )
    return pd.DataFrame(rows)
