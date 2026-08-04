"""Step 1 — fetch every race since FIRST_SEASON and build the modelling dataset.

Raw API responses are cached per season under ``data/raw/``, so re-running this
is cheap and only new seasons hit the network.
"""

import argparse

import _bootstrap  # noqa: F401  (import for sys.path side effect)

import config
import data
import features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-season", type=int, default=config.FIRST_SEASON)
    parser.add_argument("--last-season", type=int, default=config.LAST_SEASON)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="ignore the on-disk cache and re-fetch every season",
    )
    args = parser.parse_args()

    print(f"Fetching seasons {args.first_season}-{args.last_season} ...")
    raw = data.build_raw_dataset(
        args.first_season, args.last_season, refresh=args.refresh
    )
    print(f"  {len(raw):,} driver-race rows across "
          f"{raw.groupby(['season', 'round']).ngroups:,} races")

    print("Building features ...")
    frame = features.build_features(raw)
    frame.to_csv(config.DATASET_PATH, index=False)

    print(f"  wrote {config.DATASET_PATH} ({len(frame):,} rows, "
          f"{len(config.FEATURE_COLUMNS)} features)")
    print(f"  winners in dataset: {int(frame['won'].sum()):,}")


if __name__ == "__main__":
    main()
