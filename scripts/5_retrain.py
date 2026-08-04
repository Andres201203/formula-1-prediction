"""Step 5 — retrain after a Grand Prix and check for model drift.

Run this once a race weekend is over. It refreshes the current season from the
API, rebuilds the dataset, refits the model on everything available, then
compares performance on the most recent races against the baseline recorded at
training time. If recent accuracy has fallen more than the configured
tolerance, it says so — that is the signal that the model has gone stale (a
regulation change, a mid-season car upgrade, a driver swap) and needs
attention rather than another silent refit.
"""

import argparse

import _bootstrap  # noqa: F401

import pandas as pd

import config
import data
import drift
import evaluate as evaluate_mod
import features as features_mod
import model as model_mod


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--season", type=int, default=config.LAST_SEASON,
        help="season to refresh from the API before retraining",
    )
    parser.add_argument(
        "--skip-fetch", action="store_true",
        help="retrain from the cached dataset without hitting the API",
    )
    args = parser.parse_args()

    if not args.skip_fetch:
        print(f"Refreshing season {args.season} from the API ...")
        # Only the current season can have new races; re-fetch just that one
        # and read every other season from the cache.
        data.load_season(args.season, "results", refresh=True)
        data.load_season(args.season, "qualifying", refresh=True)
        raw = data.build_raw_dataset(config.FIRST_SEASON, config.LAST_SEASON)
        frame = features_mod.build_features(raw)
        frame.to_csv(config.DATASET_PATH, index=False)
        print(f"  dataset rebuilt: {len(frame):,} rows")
    else:
        frame = pd.read_csv(config.DATASET_PATH)

    frame["race"] = features_mod.race_id(frame)
    frame = frame.sort_values(["season", "round"]).reset_index(drop=True)

    # Evaluate the most recent races walk-forward, so the drift check reflects
    # how the model would actually have performed on them.
    recent_races = sorted(frame["race"].unique())[-drift.DRIFT_WINDOW_RACES:]
    predictions = []
    for race in recent_races:
        history = frame[frame["race"] < race]
        current = frame[frame["race"] == race].copy()
        if history.empty or current.empty:
            continue
        interim = model_mod.train(history, trained_through=race)
        current["win_probability"] = interim.predict_win_probability(current)
        predictions.append(current)

    scored = pd.concat(predictions, ignore_index=True)
    recent = evaluate_mod.evaluate(scored, scored["win_probability"])

    history_frame = drift.history()
    baseline_rows = history_frame[history_frame["stage"] == "backtest"] if not history_frame.empty else pd.DataFrame()
    if baseline_rows.empty:
        raise SystemExit(
            "no backtest baseline recorded yet — run scripts/3_backtest.py first"
        )
    baseline = float(baseline_rows.iloc[-1]["top1_accuracy"])

    status = drift.check(recent.top1_accuracy, baseline)

    print(f"\n--- Drift check over the last {recent.n_races} races ---")
    print(f"  baseline top-1 accuracy: {status['baseline_top1_accuracy']:.1%}")
    print(f"  recent top-1 accuracy:   {status['recent_top1_accuracy']:.1%}")
    print(f"  change:                  {status['delta']:+.1%}")
    print(f"  tolerance:               -{status['tolerance']:.0%}")
    print(f"  drift detected:          {'YES' if status['drift_detected'] else 'no'}")

    # Refit on everything for the model that will serve the next race.
    final = model_mod.train(frame, trained_through=frame["race"].iloc[-1])
    model_mod.save(final)

    drift.log_run(
        stage="retrain",
        trained_through=final.trained_through,
        n_training_rows=final.n_training_rows,
        metrics={**recent.as_dict(), **status},
        notes=f"retrained after {frame['race'].iloc[-1]}",
    )

    print(f"\nModel refit on {final.n_training_rows:,} rows and saved to "
          f"{config.MODEL_PATH}")
    print(f"Drift record appended to {config.DRIFT_LOG}")
    if status["drift_detected"]:
        print("\nACTION: recent accuracy is below tolerance. Investigate before "
              "trusting the next prediction.")


if __name__ == "__main__":
    main()
