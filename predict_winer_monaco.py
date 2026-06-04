import fastf1
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

# Create cache directory if it doesn't exist
cache_dir = "f1_cache"
if not os.path.exists(cache_dir):
    os.makedirs(cache_dir)

# Enable fastf1 cache
fastf1.Cache.enable_cache(cache_dir)

# Load fastF1 2024 Monaco GP race
session_2024 = fastf1.get_session(2024, "monaco", "R")
session_2024.load()

# Get 2024 Lap times
laps_2024 = session_2024.laps[["Driver", "LapTime"]].copy()
laps_2024.dropna(subset=["LapTime"], inplace=True)
laps_2024["LapTime (s)"] = laps_2024["LapTime"].dt.total_seconds()

# load fastF1 2025 Monaco GP Qualifying
session_2025 = fastf1.get_session(2025, "monaco", "Q")
session_2025.load()

# Get 2025 Lap Times
laps_2025 = session_2025.laps[["Driver", "LapTime"]].copy()
laps_2025.dropna(subset=["LapTime"], inplace=True)
laps_2025["LapTime (s)"] = laps_2025["LapTime"].dt.total_seconds()

# Use the fastest lap per driver for each session
# (qualifying -> best single lap, race -> driver's quickest race lap as pace proxy)
best_qualifying_2025 = (
    laps_2025.groupby("Driver")["LapTime (s)"].min().reset_index()
)
best_race_2024 = (
    laps_2024.groupby("Driver")["LapTime (s)"].min().reset_index()
)

# Rename columns to differentiate between qualifying and race times
best_qualifying_2025.rename(columns={"LapTime (s)": "QualifyingTime (s)"}, inplace=True)
best_race_2024.rename(columns={"LapTime (s)": "RaceTime (s)"}, inplace=True)

# Merge data frames (only drivers present in both seasons can train the model)
merge_data = best_qualifying_2025.merge(best_race_2024, on="Driver")

# Define features and target
X = merge_data[["QualifyingTime (s)"]]
y = merge_data["RaceTime (s)"]

# Check if data is available
if X.shape[0] == 0:
    raise ValueError("No data available for training.")

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=39
)

# use gradient boosting and random forest
models = {
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.1,
        max_depth=3,
        subsample=1.0,
        random_state=42,
    ),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
}

results_list = []

for name, model in models.items():
    # Train
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"{name} MAE: {mae:.2f} seconds")

    # Predict full field
    merge_data[f"{name} Prediction"] = model.predict(X)

    # Sort and get predicted winner (fastest predicted race pace)
    sorted_results = merge_data.sort_values(f"{name} Prediction")
    winner = sorted_results.iloc[0]
    results_list.append((name, winner["Driver"], winner[f"{name} Prediction"]))

# Print full predicted ranking for both models
print("\nFull predicted race pace (2025 Monaco Grand Prix):")
print(
    merge_data.sort_values("Gradient Boosting Prediction")[
        ["Driver", "QualifyingTime (s)", "Gradient Boosting Prediction", "Random Forest Prediction"]
    ].to_string(index=False)
)

# Print predicted winners
print("\nPredicted Winners for the Monaco Grand Prix 2025:")
for model_name, driver, predicted_time in results_list:
    print(f"{model_name} predicts: {driver} with {predicted_time:.3f}s")
