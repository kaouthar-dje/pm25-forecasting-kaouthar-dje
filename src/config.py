import os
import numpy as np

SEED = 42  
np.random.seed(SEED)
MODEL_ID, MODEL_GROUP = "prophet_pm25", "G13"  # first two columns of the standard csv files

try:
    _BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _BASE_DIR = os.getcwd()
PROJECT_DIR = os.path.abspath(os.path.join(_BASE_DIR, ".."))

OUT_DIR = os.path.join(PROJECT_DIR, "data")
RAW_DIR = os.path.join(OUT_DIR, "raw")
PROCESSED_DIR = os.path.join(OUT_DIR, "processed")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(PROJECT_DIR, "figures")
FOLDS_DIR = os.path.join(PROJECT_DIR, "folds")
for _d in (RESULTS_DIR, RAW_DIR, PROCESSED_DIR, FIG_DIR, FOLDS_DIR):
    os.makedirs(_d, exist_ok=True)

SHARED_DIR = os.path.join(OUT_DIR, "shared")
SHARED_PATH = os.path.join(SHARED_DIR, "shared_cleaned_dataset.csv")

GEE_PM25_PATH = os.path.join(RAW_DIR, "combined_gee_pm25.csv")
GEE_FEATURES_PATH = os.path.join(RAW_DIR, "gee_features_daily.csv")
PM25_PATH = os.path.join(RAW_DIR, "pm25.csv")

CLEAN_PATH = os.path.join(PROCESSED_DIR, "data_cleaned.csv")  # all rows used, one per (id, date), key row_id
FEATURES_PATH = os.path.join(PROCESSED_DIR, "data_features.csv")  # rows with the engineered features, same row_id

# variables
TARGET = "pm25"
IDS = ["id", "sensor_name"]  # ids are only for splitting and analysis, never inputs
SPATIAL_VARS = ["latitude", "longitude"]
SENTINEL_VARS = ["NO2", "CO", "O3"]
MET_VARS = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v"]
PREDICTORS = ["AOD"] + SENTINEL_VARS + MET_VARS
EDA_VARS = [TARGET] + PREDICTORS + ["wind_speed"] + SPATIAL_VARS
KEY_VARS = ["pm25", "AOD", "NO2", "CO", "O3", "temperature_celsius", "pressure_mb", "wind_speed"]
LEAD_LAG_VARS = ["AOD", "NO2", "CO", "O3", "wind_speed", "temperature_celsius"]

UNITS = {"pm25": "µg/m³", "AOD": "dimensionless", "NO2": "mol/m²",
         "CO": "mol/m²", "O3": "mol/m²", "temperature_celsius": "°C",
         "pressure_mb": "hPa", "wind_u": "m/s", "wind_v": "m/s",
         "wind_speed": "m/s", "latitude": "degrees", "longitude": "degrees"}

# family column of Exploratory_Data.csv
FAMILY = {"pm25": "Target", "AOD": "AOD", "NO2": "NO2", "CO": "CO", "O3": "O3",
          "temperature_celsius": "Meteorological", "pressure_mb": "Meteorological",
          "wind_u": "Meteorological", "wind_v": "Meteorological", "wind_speed": "Meteorological",
          "latitude": "Spatial", "longitude": "Spatial",
          "id": "ID", "sensor_name": "ID", "season": "Calendar"}

# calendar
SEASON_MAP = {12: "winter", 1: "winter", 2: "winter",
              3: "spring", 4: "spring", 5: "spring",
              6: "summer", 7: "summer", 8: "summer",
              9: "autumn", 10: "autumn", 11: "autumn"}
SEASON_ORDER = ["winter", "spring", "summer", "autumn"]

# cleaning rules
PM25_INVALID_LOW, PM25_INVALID_HIGH = 0, 500  # pm2.5 <= 0 or >= 500 is invalid
MIN_OBSERVED_DAYS = 0  # the shared dataset already has the station selection, so no extra filter here
MIN_COVERAGE_PCT = 0
HIGH_AOD = 0.4  # a day with aod above this counts as a high aod day
OUTLIER_BUDGET = 0.01  # share flagged by isolation forest and lof (only to detect, nothing removed)

# split and validation: the test set is every day from 1 january 2025
TEST_START = "2025-01-01"
GAP_DAYS = 1  # one unused day between training and validation in the inner splits
N_SPLITS = 5  # 5 folds per scheme


BINOME_ID = "B13-14"  # results are saved in results/B13-14/
GROUP_RESULTS_DIR = os.path.join(RESULTS_DIR, BINOME_ID)
MODEL_FIG_DIR = os.path.join(FIG_DIR, "modelling")
for _d in (GROUP_RESULTS_DIR, MODEL_FIG_DIR):
    os.makedirs(_d, exist_ok=True)
HORIZON_DAYS = 1  # we forecast the next day
EXPLORATORY_TEMPORAL_PATH = os.path.join(RESULTS_DIR, "Exploratory_temporal.csv")
