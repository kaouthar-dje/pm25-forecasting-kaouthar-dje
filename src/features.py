# builds the features (used by preprocessing.py)
# we forecast day t with what is known at the end of day t-1, so every input uses the past only

import numpy as np
import pandas as pd
from config import PREDICTORS, HIGH_AOD

LAG1_VARS = PREDICTORS + ["wind_speed"]  # value of every predictor on the previous day
EXTRA_LAGS = {"AOD": (2, 3), "NO2": (2, 3), "wind_speed": (2, 3)}  # aod and no2 still carry signal up to about 3 days
DIFF_VARS = ("AOD", "temperature_celsius", "NO2")


def build_temporal_features(station_daily_regular, use_lags):
    # adds past-only features on a regular daily grid (one row per calendar day per station)

    # because missing days are rows of NaN, shift(k) always means "k calendar days earlier" and a
    # lag across a multi-day gap is NaN instead of an older value (no lags across gaps)
    # all operations are grouped by station id, so stations/ids are never mixed
    
    d = station_daily_regular.sort_values(["id", "date"]).reset_index(drop=True)
    if not use_lags:
        print("\n Feature engineering SKIPPED - the ACF decision gate rejected lag features.")
        return d
    print("\n Feature engineering enabled (ACF gate satisfied).")
    g = d.groupby("id")

    # lags: previous day for all, plus days 2 and 3 for aod, no2 and wind speed
    for v in LAG1_VARS:
        d[f"{v}_lag1"] = g[v].shift(1)
    for v, ks in EXTRA_LAGS.items():
        for k in ks:
            d[f"{v}_lag{k}"] = g[v].shift(k)

    # change between the last two days
    for v in DIFF_VARS:
        d[f"{v}_diff1"] = g[v].shift(1) - g[v].shift(2)

    # rolling statistics over the previous days (day t is never inside).
    # a window is used when at least 2 of 3 or 4 of 7 days are observed.
    MIN_OBS = {3: 2, 7: 4}
    for w in (3, 7):
        for stat in ("mean", "std", "max"):
            d[f"AOD_roll{w}_{stat}"] = g["AOD"].transform(
                lambda s, w=w, stat=stat: getattr(s.shift(1).rolling(w, min_periods=MIN_OBS[w]), stat)())

    # how fast aod changed over 3 days
    d["AOD_rate3"] = (g["AOD"].shift(1) - g["AOD"].shift(4)) / 3.0

    # days since the last high aod day, capped at 30
    aod_prev = g["AOD"].shift(1)
    pos = g.cumcount()
    last_high = pos.where(aod_prev > HIGH_AOD).groupby(d["id"]).ffill()
    d["AOD_days_since_high"] = (pos - last_high + 1).fillna(30).clip(upper=30).where(aod_prev.notna())

    # past pm2.5 (allowed because we forecast the next day)
    d["pm25_lag1"] = g["pm25"].shift(1)
    # mean of the previous 7 days, needs at least 4 observed days
    d["pm25_roll7_mean"] = g["pm25"].transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())

    # day of the year as sine and cosine
    doy = d["date"].dt.dayofyear
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return d


# feature lists
LAG_FEATURES = ([f"{v}_lag1" for v in LAG1_VARS]
                + [f"{v}_lag{k}" for v, ks in EXTRA_LAGS.items() for k in ks])
DERIVED_FEATURES = ([f"{v}_diff1" for v in DIFF_VARS]
                    + [f"AOD_roll{w}_{s}" for w in (3, 7) for s in ("mean", "std", "max")]
                    + ["AOD_rate3", "AOD_days_since_high"])
PM25_HISTORY = ["pm25_lag1", "pm25_roll7_mean"]
CALENDAR_FEATURES = ["doy_sin", "doy_cos"]
ALL_FEATURES = LAG_FEATURES + DERIVED_FEATURES + PM25_HISTORY + CALENDAR_FEATURES
S5P_FEATURES = [f for f in ALL_FEATURES if f.split("_")[0] in ("NO2", "CO", "O3")]  # these get a missing flag
