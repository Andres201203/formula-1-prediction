"""Central configuration for the F1 race-winner prediction pipeline."""

from pathlib import Path

# --- paths -----------------------------------------------------------------
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MODEL_DIR = ROOT / "models"
METRICS_DIR = ROOT / "metrics"

for _d in (RAW_DIR, MODEL_DIR, METRICS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATASET_PATH = DATA_DIR / "dataset.csv"
MODEL_PATH = MODEL_DIR / "winner_model.joblib"
DRIFT_LOG = METRICS_DIR / "drift_history.jsonl"

# --- data source -----------------------------------------------------------
# Ergast-compatible F1 results API (Ergast itself is deprecated; jolpi.ca
# mirrors the same schema).
API_BASE = "https://api.jolpi.ca/ergast/f1"
API_PAGE_SIZE = 100
REQUEST_TIMEOUT = 30
# jolpi.ca allows ~4 requests/second in bursts; stay well under it.
REQUEST_DELAY_SECONDS = 0.4
MAX_RETRIES = 4

# --- dataset scope ---------------------------------------------------------
FIRST_SEASON = 2010
LAST_SEASON = 2025

# Seasons used for the held-out evaluation. Everything before TEST_FROM_SEASON
# trains the model. The split is chronological on purpose: a random split would
# leak future races into training and inflate the score.
TEST_FROM_SEASON = 2022

# --- feature engineering ---------------------------------------------------
FORM_WINDOW = 5       # races used for rolling driver/constructor form
LONG_FORM_WINDOW = 10  # races used for rolling win rate

# --- model -----------------------------------------------------------------
MODEL_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "max_depth": 3,
    "subsample": 0.9,
    "random_state": 42,
}

FEATURE_COLUMNS = [
    "grid",
    "grid_is_pole",
    "quali_gap_to_pole",
    "driver_form_finish",
    "driver_form_points",
    "driver_win_rate",
    "driver_dnf_rate",
    "constructor_form_finish",
    "constructor_form_points",
    "constructor_win_rate",
    "driver_circuit_form",
    "driver_season_points",
    "constructor_season_points",
    "driver_experience",
    # Current-car-pace features. These matter most after a regulation change,
    # when multi-season history stops transferring.
    "constructor_season_grid",
    "constructor_recent_grid",
    "quali_gap_to_teammate",
    "ahead_of_teammate_on_grid",
]

TARGET_COLUMN = "won"
