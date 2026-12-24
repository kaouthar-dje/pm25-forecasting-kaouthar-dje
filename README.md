# PM2.5 Forecasting Project

## Overview

group: 13 (model group G13: Prophet)
students:
Djedi Kaouthar
Gouaou Nadhira
Gattal Aya
Haddad Sarah

This project focuses on the analysis and day-ahead forecasting of daily PM2.5 concentrations (µg/m³) at monitoring stations of the Mediterranean basin, using air-quality, satellite and meteorological data.

The main objectives are to:

- investigate temporal and spatial patterns in PM2.5 concentrations;
- identify relevant environmental predictors;
- develop forecasting models to predict PM2.5 one day ahead.

The project combines ground-based PM2.5 measurements with satellite-derived variables extracted with Google Earth Engine (GEE) and meteorological reanalysis data.

## Data

Dataset: "Air Quality - Mediterranean Basin (2016-2026)", Kaggle (S. Ameziane). Licences: OpenAQ CC BY 4.0, Copernicus open access, NASA open data. Put the three files in `data/raw/`:

- `pm25.csv`: raw ground PM2.5 measurements per station;
- `combined_gee_pm25.csv`: PM2.5 matched with the GEE variables (main modelling file);
- `gee_features_daily.csv`: daily GEE variables per grid cell.

Variables: PM2.5 (target), AOD, NO2, CO, O3 (Sentinel-5P), temperature, pressure, wind_u, wind_v (+ wind speed).

## Project structure

```
pm25-forecasting-g13/
├── data/
│   ├── raw/                 the 3 Kaggle files 
│   └── processed/           data_cleaned.csv, data_features.csv
├── notebooks/
│   ├── 01_eda.ipynb         exploratory data analysis (reads the outputs of run_eda.py)
│   └── 02_timeseries.ipynb  time-series analysis, decision gate, features and folds
├── src/
│   ├── config.py            paths, variables, rules, seed (42)
│   ├── preprocessing.py     audit, cleaning, EDA, time-series diagnostics, feature table
│   ├── features.py          day-ahead feature engineering (module)
│   ├── splits.py            final test partition + temporal / spatial / random folds
│   ├── prep_checks.py       5.3 checks: imputation, scaling, feature selection, outliers (no model training)
│   ├── prophet_model.py     PART 2: Prophet wrapper (scikit-learn style) + persistence baseline
│   ├── evaluation.py        PART 2: metrics, bootstrap confidence intervals
│   └── train_prophet.py     PART 2: regressor count, hyperparameter search, robustness, CV, final test
├── scripts/
│   ├── run_eda.py           runs the three steps of Part 1 in order
│   └── run_training.py      PART 2: runs src/train_prophet.py
├── results/
│   ├── Exploratory_Data.csv, Exploratory_temporal.csv   (Part 1)
│   └── B13-14/              CSV files and summary of the Prophet runs (Part 2)
├── folds/                   folds_temporal.json, folds_spatial.json, folds_standard.json
├── figures/                 figures of Part 1
│   └── modelling/           figures of Part 2
├── reports/                 technical report
├── presentation/            slides (to be added)
├── requirements.txt
└── README.md
```

## How to run (Part 1 - data exploration and preprocessing)

From the project root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_eda.py
```

This runs `preprocessing.py`, `splits.py` and `prep_checks.py` in that order and creates every file in
`data/processed/`, `results/`, `folds/` and `figures/`. All decisions and detailed results are printed in the console.
Part 1 stops here: no model is trained or tuned (that is Part 2).
Then open the notebooks (`jupyter notebook notebooks/`) to explore the same results step by step.

## How to run (Part 2 - model training, validation, test and evaluation)

1. Run Part 1 first (`python scripts/run_eda.py`) so that `data/processed/data_features.csv` and `folds/` exist.
2. Prophet is installed by `pip install -r requirements.txt`.
3. In `src/config.py` (bottom block "THIS IS FOR PART 2"), check `BINOME_ID` (`"B13-14"`).
4. Quick check (4 configurations, a few minutes): `python scripts/run_training.py --quick`
5. Full run (40 configurations of the G13 search space): `python scripts/run_training.py`

What it does (protocol section 6):
- tunes on inner blocks only: the last 20 % of each temporal training fold is used to choose the number of regressors (0, 5, 10, 20, all) and the Prophet settings (40 configurations, budget 50);
- scores each temporal validation fold with the settings chosen from its own training data;
- runs spatial CV also without past PM2.5 (a location with no monitor);
- top-3 configurations + robustness (each key parameter one grid step up and down);
- the selected configuration on temporal, spatial and random (diagnostic) CV, with the persistence baseline (tomorrow = today);
- optimism gaps, training-set size sensitivity (10-100 %), and the final test on 2025-2026 (refit on the whole development period, monthly RMSE).

Outputs: `results/<BINOME_ID>/` (results.csv, hyperparameters.csv, experiments.csv, predictions.csv and detail tables, summary_modelling.md) and `figures/modelling/`.

## Main results (Prophet)

RMSE in µg/m³ (lower is better). Persistence means tomorrow = today.

| Evaluation | Prophet | Persistence |
|---|---|---|
| Temporal CV (main) | 7.07 | 7.36 |
| Spatial CV | 6.75 | 7.48 |
| Random CV (diagnostic only) | 6.87 | 7.59 |
| Future test (2025-2026) | 6.60 | 4.88 |

Selected settings: 5 regressors, `changepoint_prior_scale=0.001`, `seasonality_prior_scale=0.01`, multiplicative seasonality.

Limitations: spatial and random CV reuse a configuration tuned on overlapping data, so they can be optimistic. Spatial CV assumes the unseen station has past PM2.5 (without it, RMSE is 7.82). The sensor-error rule uses following days and was also applied to the test period (one row).

## Not done yet (Part 3, 2 Jan 2027)

Statistical tests, ablation and explainability.

## Reproducibility

Random seed: 42. Library versions are in `requirements.txt`. The Part 2 results were produced with Python 3.12.4; the versions used in each run are recorded in `results/B13-14/experiments.csv`.
