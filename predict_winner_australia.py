import fastf1
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import GradientBoostingRegressor

# Create cache directory if it doesn't exist
cache_dir = "f1_cache"
if not os.path.exists(cache_dir):
    os.makedirs(cache_dir)

# Enable fastf1 cache
fastf1.Cache.enable_cache(cache_dir)

# Load fastF1 2024 Australian GP race
session_2024 = fastf1.get_session(2024, "australia", "R")  # Changed to "R" instead of "Race"
session_2024.load()

# Get 2024 Lap times
laps_2024 = session_2024.laps[["Driver", "LapTime"]].copy()
laps_2024.dropna(subset=["LapTime"], inplace=True)
laps_2024["LapTime (s)"] = laps_2024["LapTime"].dt.total_seconds()

# Load FastF1 2025 Australian GP qualifying
session_2025 = fastf1.get_session(2025, "australia", "Q")  # Changed to "Q" for Qualifying
session_2025.load()

# Get 2025 Lap Times
laps_2025 = session_2025.laps[["Driver", "LapTime"]].copy()
laps_2025.dropna(subset=["LapTime"], inplace=True)
laps_2025["LapTime (s)"] = laps_2025["LapTime"].dt.total_seconds()

# Rename columns to differentiate between qualifying and race times
laps_2025.rename(columns={"LapTime (s)": "QualifyingTime (s)"}, inplace=True)
laps_2024.rename(columns={"LapTime (s)": "RaceTime (s)"}, inplace=True)

# Merge data frames
merge_data = laps_2025.merge(laps_2024, on="Driver")

# Define features and target
X = merge_data[["QualifyingTime (s)"]]
y = merge_data[["RaceTime (s)"]]

# Check if data is available
if X.shape[0] == 0:
    raise ValueError("No data available for training.")
    
# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=39)

# GradientBoostingClassifier is for classification problems, but you're dealing with a regression problem
model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, random_state=39)
model.fit(X_train, y_train)

# Make predictions
predict_lap_times = model.predict(laps_2025[["QualifyingTime (s)"]])
laps_2025["PredictedRaceTime (s)"] = predict_lap_times

# Rank drivers by predicted time
laps_2025 = laps_2025.sort_values(by="PredictedRaceTime (s)")

# Print final prediction
print("The predicted winner for the Australian Grand Prix 2025 is:")
print(laps_2025[["Driver", "PredictedRaceTime (s)"]])

# Evaluate model
y_pred = model.predict(X_test)
print(f"Model error (MAE): {mean_absolute_error(y_test, y_pred):.2f} seconds")