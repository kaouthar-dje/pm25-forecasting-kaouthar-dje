# PM2.5 Forecasting Project

## Overview

group: 13 
students:
Djedi Kaouthar
Gouaou Nadhira
Gattal Aya
Haddad Sarah

this project focuses on the analysis and forecasting of daily PM2.5 concentrations using air-quality and environmental data.

the main objectives are to:

- investigate temporal and spatial patterns in PM2.5 concentrations.
- identify relevant environmental predictors.
- develop forecasting models to predict future PM2.5 levels.

the project combines ground-based air-quality measurements with satellite-derived variables extracted using Google Earth Engine (GEE) and meteorological data.

## Data

the project uses the following data sources:

- **PM2.5 measurements:** ground-based monitoring station observations.
- **GEE data:** satellite-derived environmental variables extracted using Google Earth Engine.
- **Meteorological data:** variables such as temperature, pressure, and wind components.

The main variables include:

- PM2.5
- AOD
- NO2
- CO
- O3
- temperature
- pressure
- wind 


## Project Structure


## Project Structure

```
pm25-forecasting-kaouthar-dje/
├── data/
│   ├── raw/
│   │   ├── pm25.csv
│   │   ├── combined_gee_pm25.csv
│   │   └── gee_features_daily.csv
│   └── processed/
│       └── data_cleaned.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_timeseries.ipynb
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── features.py
│   └── splits.py
├── scripts/
│   └── run_eda.py
├── folds/
│   ├── folds_temporal.json
│   ├── folds_spatial.json
│   └── folds_standard.json
├── results/
│   ├── Exploratory_Data.csv
│   └── Exploratory_temporal.csv
├── figures/
│   ├── fig01_histograms.png
│   ├── fig02_boxplots.png
│   └── ...
├── reports/
│   └── technical_report.pdf
├── presentation/
│   └── EDA_slides_ver0.pdf
├── .gitignore
├── requirements.txt
└── README.md
```