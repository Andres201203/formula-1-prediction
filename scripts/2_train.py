"""Step 2 — train the winner model and evaluate it on held-out seasons.

The split is chronological: seasons before ``TEST_FROM_SEASON`` train the model
and everything from that season on is held out. A random split would put later
races of a season in the training set and earlier ones in the test set, leaking
information about car performance and inflating the score.
"""

import argparse

import _bootstrap  # noqa: F401

import pandas as pd

import config
import drift
import evaluate as evaluate_mod
import model as model_mod


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-from-season", type=int, default=config.TEST_FROM_SEASON
    )
    args = parser.parse_args()

    frame = pd.read_csv(config.DATASET_PATH)
    train_frame = frame[frame["season"] < args.test_from_season]
    test_frame = frame[frame["season"] >= args.test_from_season]

    if train_frame.empty or test_frame.empty:
        raise SystemExit(
            f"empty split at season {args.test_from_season}; "
            f"dataset covers {frame['season'].min()}-{frame['season'].max()}"
        )

    print(f"Training on {train_frame['season'].min()}-{train_frame['season'].max()} "
          f"({len(train_frame):,} rows)")
    print(f"Testing on  {test_frame['season'].min()}-{test_frame['season'].max()} "
          f"({len(test_frame):,} rows)")

    trained = model_mod.train(
        train_frame, trained_through=f"{args.test_from_season - 1} season"
    )
    model_mod.save(trained)

    probabilities = trained.predict_win_probability(test_frame)
    result = evaluate_mod.evaluate(test_frame, probabilities)

    print("\n--- Held-out performance ---")
    print(f"  races evaluated:        {result.n_races}")
    print(f"  top-1 accuracy:         {result.top1_accuracy:.1%}")
    print(f"  winner in top 3:        {result.top3_hit_rate:.1%}")
    print(f"  pole-sitter baseline:   {result.pole_baseline_accuracy:.1%}")
    print(f"  ROC AUC:                {result.roc_auc:.3f}")
    print(f"  Brier score:            {result.brier:.4f}")
    print(f"  log loss:               {result.log_loss:.4f}")

    print("\n--- Per-season breakdown ---")
    print(evaluate_mod.per_season(test_frame, probabilities).to_string(index=False))

    print("\n--- Feature importance ---")
    print(model_mod.feature_importance(trained).head(10).to_string())

    drift.log_run(
        stage="train",
        trained_through=trained.trained_through,
        n_training_rows=trained.n_training_rows,
        metrics=result.as_dict(),
        notes=f"baseline established on held-out seasons "
              f"{test_frame['season'].min()}-{test_frame['season'].max()}",
    )
    print(f"\nModel saved to {config.MODEL_PATH}")
    print(f"Baseline logged to {config.DRIFT_LOG}")


if __name__ == "__main__":
    main()
