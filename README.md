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


project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_timeseries.ipynb
│   
│
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── splits.py

│
├── scripts/
│   ├── run_eda.py

│
├── results/
│
├── figures/
├── reports/
├── presentation/
│
├── .gitignore
├── requirements.txt
└── README.md