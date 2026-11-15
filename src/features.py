#%% FEATURES (5.3.4)
import numpy as np
import pandas as pd
from config import *


def build_temporal_features(station_daily_regular, use_lags):
    # PART 5.3.4 - temporal feature engineering (gated by the decision gate)
    station_daily_regular = station_daily_regular.sort_values(["id","date"]).reset_index(drop=True)
    if use_lags:
        print("\n Feature engineering enabled (ACF gate satisfied).")
        for v in ("AOD","NO2"):
            for k in (1,2,3):
                station_daily_regular[f"{v}_lag{k}"] = station_daily_regular.groupby("id")[v].shift(k)

        for v in ("AOD","temperature_celsius","NO2"):
            station_daily_regular[f"{v}_diff1"] = station_daily_regular.groupby("id")[v].diff(1)

        for w in (3,7):
            grp = station_daily_regular.groupby("id")["AOD"]
            station_daily_regular[f"AOD_roll{w}_mean"] = grp.transform(lambda s: s.shift(1).rolling(w, min_periods=w).mean())
            station_daily_regular[f"AOD_roll{w}_std"]  = grp.transform(lambda s: s.shift(1).rolling(w, min_periods=w).std())
            station_daily_regular[f"AOD_roll{w}_max"]  = grp.transform(lambda s: s.shift(1).rolling(w, min_periods=w).max())

        doy = station_daily_regular["date"].dt.dayofyear
        station_daily_regular["doy_sin"] = np.sin(2*np.pi*doy/365.25)
        station_daily_regular["doy_cos"] = np.cos(2*np.pi*doy/365.25)

        station_daily_regular["AOD_rate3"] = (station_daily_regular.groupby("id")["AOD"].shift(1)
                            - station_daily_regular.groupby("id")["AOD"].shift(4)) / 3.0

        aod_prev = station_daily_regular.groupby("id")["AOD"].shift(1)
        pos = station_daily_regular.groupby("id").cumcount()
        last_high = pos.where(aod_prev > HIGH_AOD).groupby(station_daily_regular["id"]).ffill()
        station_daily_regular["AOD_days_since_high"] = (pos - last_high + 1).fillna(30).clip(upper=30).where(aod_prev.notna())

        #  past PM2.5 features (shift(1) so today's PM2.5 is never used, day-ahead only)
        pm_grp = station_daily_regular.groupby("id")["pm25"]   
        station_daily_regular["pm25_lag1"] = pm_grp.shift(1)   
        station_daily_regular["pm25_roll7_mean"] = pm_grp.transform(lambda s: s.shift(1).rolling(7, min_periods=7).mean())   
    else:
        print("\n Feature engineering SKIPPED - ACF gate not satisfied.")
    return station_daily_regular