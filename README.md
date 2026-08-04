# F1 Race Winner Prediction

A gradient-boosted classifier that predicts the winner of a Formula 1 Grand
Prix from information available **before the race starts** — grid position,
qualifying gaps, driver and constructor form, and current-season car pace.

Built on **6,911 driver-race records across 329 races (2010–2025)**, validated
with a walk-forward backtest that retrains the model before every Grand Prix,
and instrumented with drift tracking so degradation is detected rather than
discovered.

## Results

Evaluated over **92 held-out races (2022–2025)**, retraining before each one:

| Metric | Model | Baseline |
|---|---|---|
| **Top-1 accuracy** (predicted winner is the actual winner) | **59.8%** | 55.4% (pole-sitter always wins) |
| Winner inside predicted top 3 | 91.3% | — |
| ROC AUC | 0.966 | — |
| Brier score | 0.0292 | — |
| Log loss | 0.0947 | — |

Per season:

| Season | Races | Top-1 accuracy | Pole baseline |
|---|---|---|---|
| 2022 | 22 | 40.9% | 45.5% |
| 2023 | 22 | **77.3%** | 63.6% |
| 2024 | 24 | 50.0% | 45.8% |
| 2025 | 24 | **70.8%** | 66.7% |

**Why top-1 accuracy and not plain accuracy.** Only one of ~20 drivers wins a
race, so a model that always predicts "did not win" scores ~95% row-level
accuracy while being useless. Top-1 accuracy asks the question the model exists
to answer: rank the grid, take the highest-probability driver, was it right?

**Why the pole baseline matters.** Pole position alone predicts the winner
55.4% of the time. Any model that does not clear that bar has learned nothing
worth deploying. An earlier version of this model, trained once on 2010–2021
and frozen, scored **48.9% — below the baseline**. That result is what motivated
the retraining design described below.

## Retraining is the design, not an optimisation

Formula 1 rewrites its technical regulations every few seasons. A model frozen
in the past has never seen the current cars, and the numbers show exactly that:

- Frozen model, trained once on 2010–2021: **48.9%** top-1 (below baseline)
- Same features, retrained before every race: **59.8%** top-1 (above baseline)

The weakest season is 2022 (40.9%) — the year the ground-effect regulations
landed and every car changed at once. The model recovers to 77.3% by 2023 once
it has raced under the new rules. This is the drift signal the pipeline is
built to catch.

Two features were added specifically to address it — `constructor_season_grid`
and `constructor_recent_grid`, which measure how fast a car is *right now*
rather than how fast the team has historically been.

## Pipeline

```
scripts/1_build_dataset.py   # fetch + cache results and qualifying, build features
scripts/2_train.py           # train on a chronological split, report held-out metrics
scripts/3_backtest.py        # walk-forward backtest: retrain before every race
scripts/4_predict.py         # rank the grid for one Grand Prix
scripts/5_retrain.py         # retrain after a race weekend and run the drift check
```

```
src/data.py       # API client, per-season caching, retry/backoff
src/features.py   # feature engineering (all shifted to exclude the current race)
src/model.py      # GradientBoostingClassifier, persistence, feature importance
src/evaluate.py   # top-1 / top-3 accuracy, baseline, AUC, Brier, log loss
src/drift.py      # drift history log and threshold check
tests/            # feature-layer tests, including a leakage test
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# 1. Build the dataset (caches raw API responses under data/raw/)
python scripts/1_build_dataset.py

# 2. Train on 2010-2021, evaluate on 2022-2025
python scripts/2_train.py

# 3. Walk-forward backtest — the headline number
python scripts/3_backtest.py

# 4. Rank the grid for a specific race
python scripts/4_predict.py --season 2025 --round 24

# 5. After a race weekend: refresh, retrain, check drift
python scripts/5_retrain.py
```

Example output from step 4:

```
Abu Dhabi Grand Prix (2025-24)
trained on 6,891 prior driver-race rows

        driver constructor  grid  win %  finished
max_verstappen    red_bull     1   97.9         1
        norris     mclaren     2    5.7         3
       piastri     mclaren     3    3.6         2
       russell    mercedes     4    3.5         5

Predicted winner: max_verstappen (97.9%)
Actual winner:    max_verstappen  -> prediction was correct
```

## Avoiding leakage

Every reported number depends on features being computable from past races
only. Rolling statistics are shifted by one race inside each driver and
constructor group, and the train/test split is chronological — a random split
would put later races of a season in training and earlier ones in test, leaking
car performance and inflating the score.

This is asserted rather than assumed. `tests/test_features.py::test_no_future_leakage`
rebuilds the features on a truncated dataset and requires that every feature
value for the earlier races is bit-identical to the value computed on the full
dataset. If any feature ever peeks forward, that test fails.

```bash
python -m pytest tests/ -q
```

## Drift tracking

Every training, backtest and retrain run appends a record to
`metrics/drift_history.jsonl`:

```json
{"stage": "backtest", "trained_through": "2025-24", "n_training_rows": 6891,
 "top1_accuracy": 0.598, "brier": 0.0292, ...}
```

`scripts/5_retrain.py` evaluates the last 10 races walk-forward and compares
them against the backtest baseline. A drop of more than 10 points of top-1
accuracy is reported as drift, which is the trigger to investigate rather than
silently refit again.

## Features

| Feature | What it captures |
|---|---|
| `grid`, `grid_is_pole` | Starting position; pit-lane starts are treated as back of grid |
| `quali_gap_to_pole` | Raw pace deficit to the fastest qualifier, in seconds |
| `quali_gap_to_teammate`, `ahead_of_teammate_on_grid` | Driver isolated from car — same machinery on both sides of the garage |
| `driver_form_finish`, `driver_form_points` | Rolling 5-race driver form |
| `driver_win_rate`, `driver_dnf_rate` | Rolling 10-race win and retirement rates |
| `constructor_form_finish`, `constructor_form_points`, `constructor_win_rate` | Team form, aggregated per race before rolling |
| `constructor_season_grid`, `constructor_recent_grid` | How fast the car is *this* season |
| `driver_circuit_form` | Driver's history at this specific circuit |
| `driver_season_points`, `constructor_season_points` | Championship standing entering the race |
| `driver_experience` | Career races started |

Grid position and qualifying gap carry most of the signal, which is what you
would expect and a useful sanity check that nothing pathological is happening.

## Limitations

- **No in-race information.** Tyre strategy, safety cars, weather and mechanical
  failures decide many races and none of them are modelled. The 2024 dip to 50%
  is partly attrition the model cannot see.
- **Regulation changes hurt.** 2022 shows the cost directly. The model needs
  roughly a season of racing under new rules before it recovers.
- **Probabilities are uncalibrated.** The Brier score is good, but no explicit
  calibration step is applied; a 97.9% prediction should not be read as a
  literal frequency.
- **Retraining is manual.** `5_retrain.py` has to be run after a race weekend;
  there is no scheduler wired up.

## Next steps

- Calibrate probabilities (isotonic or Platt) and report calibration curves.
- Replace the per-driver classifier with a race-level ranking objective, which
  matches the task more directly than independent per-driver probabilities.
- Add free-practice long-run pace as a proxy for race trim, the single biggest
  missing signal.
- Schedule `5_retrain.py` in CI so drift is checked automatically each weekend.

## Data source

Race and qualifying results come from an Ergast-compatible F1 results API
(`api.jolpi.ca`). The `notebooks/` directory holds the earlier exploration of
this problem using FastF1 lap timing, kept as a record of how the approach
developed.

This project is unofficial and is not associated with Formula 1, the FIA, or
any team.

## License

MIT — see [LICENSE](LICENSE).
