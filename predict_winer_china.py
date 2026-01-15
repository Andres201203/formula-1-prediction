import fastf1
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor 

# Enable fastf1 cache
fastf1.Cache.enable_cache("f1_cache")

# Load fastF1 2024 Australian GP race
session_2024 = fastf1.get_session(2024, "china", "R")  
session_2024.load()

# Get 2024 Lap times
laps_2024 = session_2024.laps[["Driver", "LapTime"]].copy()
laps_2024.dropna(subset=["LapTime"], inplace=True)
laps_2024["LapTime (s)"] = laps_2024["LapTime"].dt.total_seconds()

#load fasrF1 2025 Australian GP Qualifying
session_2025 = fastf1.get_session(2025, "China", "Q")  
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

# use gradient bosting adn random forest 
models = {
    "Gradient Boosting": GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=3,
    subsample=1.0,
    random_state=42
    ),
    "Random Forest": RandomForestRegressor(n_estimators=300,random_state=42)
}

results_list = []

for name, model in models.items():
    # Train
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"{name} MAE: {mae:.2f} seconds")
    
    # Predict full race
    merge_data[f"{name} Prediction"] = model.predict(X)
    
    # Sort and get predicted winner
    sorted_results = merge_data.sort_values(f"{name} Prediction")
    winner = sorted_results.iloc[0]
    results_list.append((name, winner["Driver"], winner[f"{name} Prediction"]))


#  Print predicted winners

print(" Predicted Winners:")
for model_name, driver, predicted_time in results_list:
    print(f"{model_name} predicts: {driver} with {predicted_time:.3f}s")