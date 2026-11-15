import os
import numpy as np

# CONFIG
SEED = 42
np.random.seed(SEED)
MODEL_ID, MODEL_GROUP = "prophet_pm25", "G13"  

# paths
try:
    _BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _BASE_DIR = os.getcwd()

# I FIXED IT HERE
PROJECT_DIR = os.path.abspath(os.path.join(_BASE_DIR, ".."))

OUT_DIR = os.path.join(PROJECT_DIR, "data")
RAW_DIR = os.path.join(OUT_DIR, "raw")
PROCESSED_DIR = os.path.join(OUT_DIR, "processed")

RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

FIG_DIR = os.path.join(PROJECT_DIR, "figures")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

GEE_PM25_PATH = os.path.join(RAW_DIR, "combined_gee_pm25.csv")
GEE_FEATURES_PATH = os.path.join(RAW_DIR, "gee_features_daily.csv")
PM25_PATH = os.path.join(RAW_DIR, "pm25.csv")

# variables
TARGET = "pm25"
IDS = ["id", "sensor_name"]
SPATIAL_VARS = ["latitude", "longitude"]
SENTINEL_VARS = ["NO2", "CO", "O3"]
MET_VARS = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v"]
PREDICTORS = ["AOD"] + SENTINEL_VARS + MET_VARS
EDA_VARS = [TARGET] + PREDICTORS + ["wind_speed"] + SPATIAL_VARS
KEY_VARS = ["pm25", "AOD", "NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_speed"]
LEAD_LAG_VARS = ["AOD", "NO2", "CO", "O3", "wind_speed", "temperature_celsius"]

UNITS = {"pm25": "µg/m³", "AOD": "Dimensionless", "NO2": "mol/m²",
         "CO": "mol/m²", "O3": "mol/m²", "temperature_celsius": "°C",
         "pressure_mb": "hPa", "wind_u": "m/s", "wind_v": "m/s",
         "wind_speed": "m/s", "latitude": "degrees", "longitude": "degrees"}

# family column of Exploratory_Data.csv 
FAMILY = {"pm25": "Target", "AOD": "AOD", "NO2": "NO2", "CO": "CO", "O3": "O3",
          "temperature_celsius": "Meteorological", "pressure_mb": "Meteorological",
          "wind_u": "Meteorological", "wind_v": "Meteorological", "wind_speed": "Meteorological",
          "latitude": "Spatial", "longitude": "Spatial"}

# calendar
SEASON_MAP = {12: "winter", 1: "winter", 2: "winter",
              3: "spring", 4: "spring", 5: "spring",
              6: "summer", 7: "summer", 8: "summer",
              9: "autumn", 10: "autumn", 11: "autumn"}
SEASON_ORDER = ["winter", "spring", "summer", "autumn"]


# for more orginization
PM25_INVALID_LOW, PM25_INVALID_HIGH = 0, 500     # PM2.5 <= 0 or >= 500 is invalid
MIN_OBSERVED_DAYS = 365                          # station retention rule
MIN_COVERAGE_PCT = 30
FINAL_TEST_FRACTION = 0.20                       # last 20 % of dates = final test
HIGH_AOD = 0.4                                   # "high AOD day" for days-since-high feature

FOLDS_DIR = os.path.join(PROJECT_DIR, "folds")
os.makedirs(FOLDS_DIR, exist_ok=True)