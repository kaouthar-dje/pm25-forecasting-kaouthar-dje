#%% features (5.3.4) 
# so we do day-ahead forecast. the forecast for day t is made with what is
# known at the end of day t-1, so every input uses days <= t-1 (target leakage impossible).

import numpy as np
import pandas as pd
from config import PREDICTORS, HIGH_AOD

LAG1_VARS = PREDICTORS + ["wind_speed"] # every predictor, value of the previous day
EXTRA_LAGS = {"AOD": (2, 3), "NO2": (2, 3), "wind_speed": (2, 3)}       # from lead-lag analysis AOD and NO2 carry signal up to ~3 days
DIFF_VARS = ("AOD", "temperature_celsius", "NO2")

# this adds past-only features for each station, every day gets its own row, even if it's missing, (missing days are NaN), so shift(k) always
# means "k days earlier" and gaps are never filled with older values
def build_temporal_features(station_daily_regular, use_lags):

    d = station_daily_regular.sort_values(["id", "date"]).reset_index(drop=True)
    if not use_lags:
        print("\n Feature engineering SKIPPED - the ACF decision gate rejected lag features.")
        return d
    print("\n Feature engineering enabled (ACF gate satisfied).")
    g = d.groupby("id")

    # lags: previous day for every predictor, + days 2 and 3 for AOD, NO2 and wind speed
    for v in LAG1_VARS:
        d[f"{v}_lag1"] = g[v].shift(1)
    for v, ks in EXTRA_LAGS.items():
        for k in ks:
            d[f"{v}_lag{k}"] = g[v].shift(k)

    # day-to-day change known at forecast time: x(t-1) - x(t-2)
    for v in DIFF_VARS:
        d[f"{v}_diff1"] = g[v].shift(1) - g[v].shift(2)

    # rolling stats over the previous w days (shift(1) keeps today out).
    # requiring every day left the 7-day features empty on 86% of rows, since
    # aod is missing about half the time. now we only need 2 of 3 days, or 4 of 7.
    MIN_OBS = {3: 2, 7: 4}
    for w in (3, 7):
        for stat in ("mean", "std", "max"):
            d[f"AOD_roll{w}_{stat}"] = g["AOD"].transform(
                lambda s, w=w, stat=stat: getattr(s.shift(1).rolling(w, min_periods=MIN_OBS[w]), stat)())

    # rate of change over 3 days, past-only: (AOD(t-1) - AOD(t-4)) / 3
    d["AOD_rate3"] = (g["AOD"].shift(1) - g["AOD"].shift(4)) / 3.0

    # days since the last high-AOD day (AOD > HIGH_AOD) seen up to t-1, capped at 30
    aod_prev = g["AOD"].shift(1)
    pos = g.cumcount()
    last_high = pos.where(aod_prev > HIGH_AOD).groupby(d["id"]).ffill()
    d["AOD_days_since_high"] = (pos - last_high + 1).fillna(30).clip(upper=30).where(aod_prev.notna())

    # past PM2.5 (allowed only because the horizon is >= 1 day)
    d["pm25_lag1"] = g["pm25"].shift(1)
    # PM2.5 is observed on about half of the days only, so a 7-day window needing 7 values would almost never exist
    # so the mean of the previous 7 days is computed when at least 4 of them are observed
    d["pm25_roll7_mean"] = g["pm25"].transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())

    # day/season as cycles (we know the date ahead, so no leakage)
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
S5P_FEATURES = [f for f in ALL_FEATURES if f.split("_")[0] in ("NO2", "CO", "O3")]   # get a missing flag
