# PM2.5 Forecasting Project

## Overview

group: 13 (model group G13: Prophet)
students:
Haddad Sarah
Djedi Kaouthar
Gouaou Nadhira
Gattal Aya

This project focuses on the analysis and day-ahead forecasting of daily PM2.5 concentrations (µg/m³) at monitoring stations of the Mediterranean basin, using air-quality, satellite and meteorological data.

The main objectives are to:

- investigate temporal and spatial patterns in PM2.5 concentrations;
- identify relevant environmental predictors;
- develop forecasting models to predict PM2.5 one day ahead.

The project combines ground-based PM2.5 measurements with satellite-derived variables extracted with Google Earth Engine (GEE) and meteorological reanalysis data.

## Data

We use the cleaned dataset and folds shared (`data/shared/`): 40393 rows, 80 station ids, November 2016 to April 2026.
It comes from the Kaggle dataset "Air Quality - Mediterranean Basin (2016-2026)" (S. Ameziane): https://www.kaggle.com/datasets/sarahameziane/air-quality-mediterranean-basin-20162026/ Licences: OpenAQ CC BY 4.0, Copernicus open access, NASA open data.

The three original files go in `data/raw/`:

- `pm25.csv`: raw ground PM2.5 measurements per station;
- `combined_gee_pm25.csv`: PM2.5 matched with the satellite variables;
- `gee_features_daily.csv`: daily satellite and weather variables per grid cell (used to build the past values).

Variables: PM2.5 (target), AOD, NO2, CO, O3 (Sentinel-5P), temperature, pressure, wind_u, wind_v (+ wind speed).

## Project structure

```
pm25-forecasting-g13/
├── data/
│   ├── raw/                 the 3 Kaggle files (not versioned)
│   ├── shared/              shared cleaned dataset and folds
│   └── processed/           data_cleaned.csv, data_features.csv
├── notebooks/
│   ├── 01_eda.ipynb         exploratory data analysis
│   ├── 02_timeseries.ipynb  time-series analysis, decision gate, features and folds
│   └── 03_test_models.ipynb   model tests and results
├── src/
│   ├── config.py            paths, variables, rules, seed (42)
│   ├── preprocessing.py     data checks, EDA, time-series analysis, feature table
│   ├── features.py          day-ahead features
│   ├── splits.py            saves the shared folds, with checks
│   ├── prep_checks.py       imputation, scaling, feature selection, outliers
│   ├── models.py            Prophet model + persistence baseline
│   ├── test_evaluation.py   metrics, confidence intervals, statistical tests
│   └── train_prophet.py     hyperparameter search, cross-validation, final test
├── scripts/
│   ├── run_eda.py           runs Part 1
│   └── run_training.py      runs Part 2
├── results/                 Exploratory_Data.csv, Exploratory_temporal.csv, B13-14/
├── folds/                   folds_temporal.json, folds_spatial.json, folds_standard.json
├── figures/
├── reports/                 REPORTS.docx
├── presentation/
├── requirements.txt
└── README.md
```

## How to run (Part 1 - data and preprocessing)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_eda.py
```

This runs `preprocessing.py`, `splits.py` and `prep_checks.py`. Then open notebooks 01 and 02.

## How to run (Part 2 - training and evaluation)

```bash
python scripts/run_training.py           # full run
```


- tuning uses only the last 20 % of each temporal training fold (number of regressors and 40 Prophet configurations);
- temporal (main), spatial and random (diagnostic) cross-validation, compared with persistence (tomorrow = today);
- training-set size test and final test on 2025-2026.


Random seed: 42. Python 3.12; library versions are in `requirements.txt`.

## How to run (Part 3 - statistical tests)

```bash
python scripts/run_evaluation.py
```

Writes `results/B13-14/comparisons.csv` from `predictions.csv` (no retraining).
