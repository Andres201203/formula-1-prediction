"""Step 3 — walk-forward backtest: retrain before every Grand Prix.

This is the headline evaluation, because it is the only one that matches how
the system actually runs. For each race in the test window the model is refit
on every race that happened before it, then asked to predict that race and
nothing else. No future information is ever available at prediction time.

A model frozen years in the past looks far worse than it should — Formula 1
changes its technical regulations every few seasons and a stale model has never
seen the current cars. Retraining is not an optimisation here, it is the point.
"""

import argparse

import _bootstrap  # noqa: F401

import pandas as pd

import config
import drift
import evaluate as evaluate_mod
import features as features_mod
import model as model_mod


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-from-season", type=int, default=config.TEST_FROM_SEASON
    )
    args = parser.parse_args()

    frame = pd.read_csv(config.DATASET_PATH)
    frame["race"] = features_mod.race_id(frame)
    frame = frame.sort_values(["season", "round"]).reset_index(drop=True)

    test_races = sorted(frame.loc[frame["season"] >= args.test_from_season, "race"].unique())
    if not test_races:
        raise SystemExit(f"no races at or after season {args.test_from_season}")

    print(f"Walk-forward backtest over {len(test_races)} races "
          f"(retraining before each one) ...")

    predictions: list[pd.DataFrame] = []
    for index, race in enumerate(test_races, start=1):
        history = frame[frame["race"] < race]
        current = frame[frame["race"] == race]
        if history.empty or current.empty:
            continue

        trained = model_mod.train(history, trained_through=race)
        current = current.copy()
        current["win_probability"] = trained.predict_win_probability(current)
        predictions.append(current)

        if index % 10 == 0 or index == len(test_races):
            print(f"  {index}/{len(test_races)} races")

    scored = pd.concat(predictions, ignore_index=True)
    probabilities = scored["win_probability"]
    result = evaluate_mod.evaluate(scored, probabilities)

    print("\n--- Walk-forward performance (retrained before each race) ---")
    print(f"  races evaluated:        {result.n_races}")
    print(f"  top-1 accuracy:         {result.top1_accuracy:.1%}")
    print(f"  winner in top 3:        {result.top3_hit_rate:.1%}")
    print(f"  pole-sitter baseline:   {result.pole_baseline_accuracy:.1%}")
    print(f"  ROC AUC:                {result.roc_auc:.3f}")
    print(f"  Brier score:            {result.brier:.4f}")
    print(f"  log loss:               {result.log_loss:.4f}")

    print("\n--- Per-season breakdown ---")
    print(evaluate_mod.per_season(scored, probabilities).to_string(index=False))

    drift.log_run(
        stage="backtest",
        trained_through=test_races[-1],
        n_training_rows=int(len(frame[frame["race"] < test_races[-1]])),
        metrics=result.as_dict(),
        notes=f"walk-forward over {len(test_races)} races from season "
              f"{args.test_from_season}",
    )
    scored_path = config.METRICS_DIR / "backtest_predictions.csv"
    scored[["race", "season", "round", "driver_id", "grid", "position",
            "won", "win_probability"]].to_csv(scored_path, index=False)
    print(f"\nPer-race predictions written to {scored_path}")


if __name__ == "__main__":
    main()
