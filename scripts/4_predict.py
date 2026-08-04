"""Step 4 — rank the grid for one Grand Prix by predicted win probability.

Trains on every race before the target race, then predicts that race only. If
the result is already known it is shown alongside the prediction so the output
can be checked rather than taken on trust.
"""

import argparse

import _bootstrap  # noqa: F401

import pandas as pd

import config
import features as features_mod
import model as model_mod


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, help="season of the target race")
    parser.add_argument("--round", type=int, help="round number of the target race")
    parser.add_argument("--top", type=int, default=10, help="drivers to display")
    args = parser.parse_args()

    frame = pd.read_csv(config.DATASET_PATH)
    frame["race"] = features_mod.race_id(frame)
    frame = frame.sort_values(["season", "round"]).reset_index(drop=True)

    if args.season and args.round:
        race = f"{args.season}-{str(args.round).zfill(2)}"
    else:
        race = frame["race"].iloc[-1]
        print("No race specified; using the most recent one in the dataset.")

    current = frame[frame["race"] == race]
    if current.empty:
        raise SystemExit(f"race {race} is not in the dataset")

    history = frame[frame["race"] < race]
    if history.empty:
        raise SystemExit(f"no races before {race} to train on")

    trained = model_mod.train(history, trained_through=race)
    current = current.copy()
    current["win_probability"] = trained.predict_win_probability(current)

    ranked = current.sort_values("win_probability", ascending=False).head(args.top)
    name = current["race_name"].iloc[0] if "race_name" in current else race

    print(f"\n{name} ({race})")
    print(f"trained on {len(history):,} prior driver-race rows\n")

    display = ranked[["driver_id", "constructor_id", "grid", "win_probability"]].copy()
    display["win_probability"] = (display["win_probability"] * 100).round(1)
    display.columns = ["driver", "constructor", "grid", "win %"]

    if "position" in ranked and ranked["position"].notna().all():
        display["finished"] = ranked["position"].astype(int).values

    print(display.to_string(index=False))

    predicted = ranked.iloc[0]
    print(f"\nPredicted winner: {predicted['driver_id']} "
          f"({predicted['win_probability']:.1%})")

    if "won" in current:
        actual = current[current["won"] == 1]
        if not actual.empty:
            actual_driver = actual.iloc[0]["driver_id"]
            hit = "correct" if actual_driver == predicted["driver_id"] else "wrong"
            print(f"Actual winner:    {actual_driver}  -> prediction was {hit}")


if __name__ == "__main__":
    main()
