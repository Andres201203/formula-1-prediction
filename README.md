# Formula 1 Race Winner Prediction

Predicts the winner of a Formula 1 Grand Prix by learning the mapping from
**qualifying lap pace** to **race lap pace**, using historical timing data
pulled from the [FastF1](https://docs.fastf1.dev/) API.

The idea: a driver's qualifying time is a clean, low-noise signal of raw pace on
a given circuit. Race pace is what actually decides the result, but it is
confounded by fuel loads, tyre strategy, traffic and safety cars. So instead of
predicting finishing position directly, the model regresses **race lap time on
qualifying lap time**, then ranks drivers by predicted race time.

## How it works

For a target Grand Prix:

1. **Load the previous year's race** (`fastf1.get_session(2024, "china", "R")`)
   and extract per-driver lap times → the training target, `RaceTime (s)`.
2. **Load the current year's qualifying** (`fastf1.get_session(2025, "China", "Q")`)
   and extract per-driver lap times → the feature, `QualifyingTime (s)`.
3. **Join on driver** so each row is one driver's qualifying pace paired with
   their historical race pace at that circuit.
4. **Fit two regressors** — `GradientBoostingRegressor` and
   `RandomForestRegressor` (300 estimators each) — and report held-out MAE in
   seconds.
5. **Rank** every driver by predicted race time; the fastest predicted time is
   the predicted winner.

Both models are reported side by side rather than blended, so their
disagreement is visible — when the two pick different winners, the prediction
is weak by construction.

## Repository layout

```
predict_winner_australia.py       # 2025 Australian GP prediction
predict_winner_china.py           # 2025 Chinese GP prediction
notebooks/
  australia_exploration.ipynb     # exploratory version, Australia
  china_exploration.ipynb         # exploratory version, China
data/
  Formula1_2025Season_QualifyingResults.csv   # reference: 2025 season results
  Formula1_2025Season_RaceResults.csv
```

The `.py` scripts are the cleaned-up versions of the notebooks. The CSVs are
reference data for the 2025 season and are not consumed by the scripts —
all timing data comes live from FastF1.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python predict_winner_china.py
python predict_winner_australia.py
```

Each script prints the held-out MAE for both models, then the predicted winner
from each:

```
<model name> MAE: <seconds> seconds
 Predicted Winners:
<model name> predicts: <driver code> with <seconds>s
```

The first run downloads session data from the FastF1 API and caches it under
`f1_cache/` (gitignored). Subsequent runs are fast and work offline.

## Limitations

This is a deliberately small model, and it is worth being explicit about where
it breaks down:

- **Single feature.** Qualifying pace is the only predictor. Tyre compound,
  stint length, fuel-corrected pace, weather and DNFs are all ignored — and
  those are exactly what decides most races.
- **Tiny sample.** A single session yields roughly 20 driver rows, so the
  `train_test_split` held-out set is only a handful of drivers. The reported MAE
  has very wide error bars and should be read as a sanity check, not a
  performance claim.
- **Prior-year race pace as target.** Car development between seasons means last
  year's race pace is a lagging indicator, especially after a regulation change.
- **No driver/team identity.** The model cannot distinguish a fast lap set by a
  fast car from one set by a fast driver.

## What I would do next

- Aggregate across many circuits and seasons so each driver-race is a row,
  turning ~20 samples into thousands.
- Add fuel-corrected long-run pace from free practice, tyre compound, grid
  position, and team as features.
- Replace point-estimate regression with a ranking objective
  (`XGBRanker` / pairwise loss), since the actual task is ordering drivers, not
  predicting seconds.
- Use time-series cross-validation split by race date rather than a random
  split, to avoid leaking future races into training.
- Report calibrated win probabilities via a Monte Carlo race simulator instead
  of a single deterministic ranking.

## Data source

All timing data comes from [FastF1](https://docs.fastf1.dev/), which wraps the
official F1 live timing API. This project is unofficial and is not associated
with Formula 1, the FIA, or any team.

## License

MIT — see [LICENSE](LICENSE).
