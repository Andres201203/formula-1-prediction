"""Training, persistence and inference for the race-winner model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

import config


@dataclass
class TrainedModel:
    """A fitted classifier plus the metadata needed to reproduce it."""

    estimator: GradientBoostingClassifier
    feature_columns: list[str]
    trained_through: str
    n_training_rows: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict_win_probability(self, frame: pd.DataFrame) -> pd.Series:
        """P(this driver wins) for every row."""
        features = frame[self.feature_columns]
        probabilities = self.estimator.predict_proba(features)[:, 1]
        return pd.Series(probabilities, index=frame.index, name="win_probability")


def train(frame: pd.DataFrame, trained_through: str = "") -> TrainedModel:
    """Fit the gradient-boosted classifier on the given rows."""
    features = frame[config.FEATURE_COLUMNS]
    target = frame[config.TARGET_COLUMN]

    estimator = GradientBoostingClassifier(**config.MODEL_PARAMS)
    estimator.fit(features, target)

    return TrainedModel(
        estimator=estimator,
        feature_columns=list(config.FEATURE_COLUMNS),
        trained_through=trained_through,
        n_training_rows=len(frame),
        metadata={"model_params": dict(config.MODEL_PARAMS)},
    )


def save(model: TrainedModel, path=None) -> None:
    joblib.dump(model, path or config.MODEL_PATH)


def load(path=None) -> TrainedModel:
    target = path or config.MODEL_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"no trained model at {target} — run scripts/2_train.py first"
        )
    return joblib.load(target)


def feature_importance(model: TrainedModel) -> pd.Series:
    """Gini importance per feature, most important first."""
    return (
        pd.Series(
            model.estimator.feature_importances_, index=model.feature_columns
        )
        .sort_values(ascending=False)
    )
