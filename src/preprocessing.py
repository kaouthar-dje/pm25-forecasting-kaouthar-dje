#%% preprocessing + EDA ( 3.1, 5.1, 5.2, 5.3.1, 5.3.4)
# output: data_cleaned.csv, Exploratory_Data.csv, Exploratory_temporal.csv,
#  figures/. folds: splits.py
import os
import json
import warnings
import numpy as np
import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, pacf
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

try:
    import ruptures as rpt
except ImportError:
    rpt = None

from config import *

_fig_counter = {"n": 0}

def save_fig(name, fig=None):
    _fig_counter["n"] += 1

    if fig is None:
        fig = plt.gcf()

    fig.savefig(
        os.path.join(FIG_DIR, f"fig{_fig_counter['n']:02d}_{name}.png"),
        dpi=120,
        bbox_inches="tight"
    )

    plt.close(fig)


# part 3.1 - mandatory dataset audit
gee = pd.read_csv(GEE_PM25_PATH)

print("\n SOURCE")
print("Dataset : Air Quality - Mediterranean Basin (2016-2026), Kaggle (sarahameziane)")
print("License: OpenAQ CC BY 4.0, Copernicus open-access, NASA open data")

print("\n DATASET SHAPE")
print("Combined GEE-pm2.5 :", gee.shape)
if os.path.exists(GEE_FEATURES_PATH):
    # same (rows, cols) as before, but counted in chunks so the big file is never fully in memory
    n_gee_rows = sum(len(c) for c in pd.read_csv(GEE_FEATURES_PATH, usecols=["date"], chunksize=500_000))
    n_gee_cols = pd.read_csv(GEE_FEATURES_PATH, nrows=0).shape[1]
    print("GEE features :", (n_gee_rows, n_gee_cols))
else:
    print("GEE features :")
print("Raw PM2.5 :", pd.read_csv(PM25_PATH).shape)
print("\n COLUMN NAMES :", gee.columns.tolist())
print("\n DATA TYPES :\n", gee.dtypes)

#  early sanity block 
print("\n EARLY SANITY - pm25 raw")
print(gee["pm25"].describe())
_pm_valid_raw = gee[(gee["pm25"] > 0) & (gee["pm25"] < 500)]["pm25"]
print("Share above 25 µg/m³ : %.2f%%" % (100 * (_pm_valid_raw > 25).mean()))
print("Share above 50 µg/m³ : %.2f%%" % (100 * (_pm_valid_raw > 50).mean()))

print("\n UNITS :", UNITS)




def audit_file(name, d):
    # create copy of dataset
    d = d.copy()
    
    # convert date column to datetime
    # invalid one will be replaced with nat
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    # check lat and long column 
    lat = next((c for c in ("latitude", "lat") if c in d.columns), None)
    lon = next((c for c in ("longitude", "lon") if c in d.columns), None)
    
    # identify the station either use id if available otherwise we use sensor_name 
    # if neither return none
    stn = next((c for c in ("id", "sensor_name") if c in d.columns), None)
    
    # list of columns to identify duplicates
    key = [c for c in ("date", lat, lon, stn) if c is not None]
    
    
    print("\n FILE AUDIT:", name)
    print("Rows / cols:", d.shape, "| columns:", d.columns.tolist())
    print("Date range:", d["date"].min().date(), "-", d["date"].max().date(),
          "| missing dates:", int(d["date"].isna().sum()))
    if lat and lon:
        print("Lat range: %.3f – %.3f | Lon range: %.3f – %.3f"
              % (d[lat].min(), d[lat].max(), d[lon].min(), d[lon].max()))
        print("Missing lat/lon:", int(d[lat].isna().sum()), "/",
              int(d[lon].isna().sum()),
              "| invalid lat:", int(((d[lat] < -90) | (d[lat] > 90)).sum()),
              "| invalid lon:", int(((d[lon] < -180) | (d[lon] > 180)).sum()))
    if stn:
        print("Stations:", d[stn].nunique(),
              "| missing IDs:", int(d[stn].isna().sum()))
        if lat and lon:
            n_move = int((d.groupby(stn)[[lat, lon]].nunique().max(axis=1) > 1).sum())
            print("Stations with changing coordinates:", n_move)
    miss = d.isna().sum()
    print("Missing (non-zero):", miss[miss > 0].to_dict() or "none")
    print("Exact duplicate rows:", int(d.duplicated().sum()),
          "| duplicates on", key, ":", int(d.duplicated(key).sum()))
    if "datetime_utc" in d.columns:
        dt = pd.to_datetime(d["datetime_utc"], errors="coerce")
        print("Missing UTC:", int(dt.isna().sum()),
              "| date == UTC date: %.4f" % (d["date"] == dt.dt.normalize()).mean())



audit_file("combined_gee_pm25", gee)
audit_file("raw pm25", pd.read_csv(PM25_PATH))
if os.path.exists(GEE_FEATURES_PATH):
    # full audit of all columns if the file does not fit in memory, fall back to the 4 key columns
    try:
        audit_file("gee_features_daily", pd.read_csv(GEE_FEATURES_PATH))
    except MemoryError:
        print("gee_features_daily too big for a full audit -> auditing date/id/lat/lon only")
        audit_file("gee_features_daily (date/id/lat/lon only)",
                   pd.read_csv(GEE_FEATURES_PATH, usecols=["date", "id", "lat", "lon"]))




#  timestamp checks 
print("\n TIMESTAMP CHECKS")
gee["date"] = pd.to_datetime(gee["date"], errors="coerce")
print("Unparsable dates:", gee["date"].isna().sum())
print("Sorted by date :", gee["date"].is_monotonic_increasing)
print("Distinct dates :", gee["date"].nunique())




#  spatial coverage 
print("\n SPATIAL COVERAGE")
print("Coordinates inside Mediterranean box (lat 30-46, lon -10-40):",
      bool(gee["latitude"].between(30, 46).all()
           and gee["longitude"].between(-10, 40).all()))
print("Distinct GEE ids :", gee["id"].nunique())
print("Distinct sensor IDs:", gee["sensor_name"].nunique())
print("Distinct lat/lon :", gee.groupby(["latitude", "longitude"]).ngroups)
print("Coordinates per id :", 
      gee.groupby("id")[["latitude", "longitude"]].nunique().max().to_dict())
print("Ids per sensor name (counts):",
      gee.groupby("sensor_name")["id"].nunique().value_counts().to_dict())
_multi = gee.groupby("sensor_name")["id"].nunique()
_multi = _multi[_multi > 1].index
print("Sensor names with 2+ GEE ids and the coordinate gap between them (deg):")
for _nm in _multi:
    _c = (gee[gee["sensor_name"] == _nm]
          .drop_duplicates("id")[["latitude", "longitude"]].values)
    print("  %-20s %.4f deg" % (_nm, np.max(np.abs(_c[0] - _c[1]))))
print("GEE id is the station key (sensor_name is not unique per cell)")




#  independent raw GEE matching (≤0.25° rule)
if os.path.exists(GEE_FEATURES_PATH) and os.path.exists(PM25_PATH):
    gee_features = pd.read_csv(GEE_FEATURES_PATH, usecols=["date", "id", "lat", "lon"])  # needed columns only
    gee_features["date"] = pd.to_datetime(gee_features["date"], errors="coerce")
    pm25_raw = pd.read_csv(PM25_PATH)
    pm25_raw["date"] = pd.to_datetime(pm25_raw["date"], errors="coerce")
    pm25_raw["station_key"] = (pm25_raw["sensor_name"].astype(str) + "|" +
                             pm25_raw["latitude"].round(4).astype(str) + "|" +
                             pm25_raw["longitude"].round(4).astype(str))
    
    
    pm_stations = (pm25_raw.dropna(subset=["latitude", "longitude"])
                   .groupby("station_key", as_index=False)
                   .agg(sensor_name=("sensor_name", "first"),
                        pm_lat=("latitude", "median"),
                        pm_lon=("longitude", "median")))
    
    
    gee_stations = (gee_features.dropna(subset=["lat", "lon"])
                    .groupby("id", as_index=False)
                    .agg(gee_lat=("lat", "median"), gee_lon=("lon", "median")))
    
    
    mapping = []
    for _, stn in pm_stations.iterrows():
        dlat = (gee_stations["gee_lat"] - stn["pm_lat"]).abs()
        dlon = (gee_stations["gee_lon"] - stn["pm_lon"]).abs()
        eligible_cells = gee_stations[(dlat <= 0.25) & (dlon <= 0.25)].copy()   
        if eligible_cells.empty:   
            mapping.append({"station_key": stn["station_key"],
                            "sensor_name": stn["sensor_name"],
                            "matched_id": np.nan, "match_status": "no match within 0.25 deg"})
            continue
        eligible_cells["distance_deg"] = np.sqrt(   
            (eligible_cells["gee_lat"] - stn["pm_lat"])**2 + (eligible_cells["gee_lon"] - stn["pm_lon"])**2)   
        best = eligible_cells.sort_values("distance_deg").iloc[0]   
        ties = int(np.isclose(eligible_cells["distance_deg"], best["distance_deg"], atol=1e-8).sum())  
        mapping.append({"station_key": stn["station_key"],
                        "sensor_name": stn["sensor_name"],
                        "matched_id": best["id"],
                        "match_status": "ambiguous nearest match" if ties > 1 else "matched"})
    station_map = pd.DataFrame(mapping)
    mapped = station_map[station_map["matched_id"].notna()]
    
    if len(mapped):
        shared = mapped.loc[mapped["matched_id"].duplicated(keep=False), "matched_id"].unique()
        station_map.loc[station_map["matched_id"].isin(shared), "match_status"] = \
            "ambiguous: multiple raw stations map to same GEE ID"
    print("\n RAW-STATION  GEE MATCHING (≤0.25°)")
    print(station_map["match_status"].value_counts(dropna=False))
    accepted = station_map[station_map["matched_id"].notna()]




    # verify combined file agrees with independent match
    gee_with_key = gee.assign(station_key=(gee["sensor_name"].astype(str) + "|" +   #  (a copy, so station_key does not leak into clean)
                             gee["latitude"].round(4).astype(str) + "|" +
                             gee["longitude"].round(4).astype(str)))
    check = gee_with_key.merge(accepted[["station_key", "matched_id"]],   
                         on="station_key", how="left")
    comparable = check["matched_id"].notna()
    disagree = comparable & (pd.to_numeric(check["id"], errors="coerce") !=
                             pd.to_numeric(check["matched_id"], errors="coerce"))
    print("Combined-file rows verifiable:", int(comparable.sum()),
          "| ID disagreements:", int(disagree.sum()))
else:
    print("\n Raw PM2.5 or GEE file unavailable; independent matching skipped.")




#  raw PM2.5 audit before cleaning 
pm25_raw = pd.read_csv(PM25_PATH)
pm25_raw["date"] = pd.to_datetime(pm25_raw["date"], errors="coerce")
lost = set(pm25_raw["sensor_name"]) - set(gee["sensor_name"])
print("\n RAW PM2.5 vs COMBINED")
print("Stations lost in combined file:", len(lost))
pm_valid   = pm25_raw[(pm25_raw["pm25"] > 0) & (pm25_raw["pm25"] < 500)]
comb_valid = gee[(gee["pm25"] > 0) & (gee["pm25"] < 500)]
print("Valid PM2.5 rows - raw:", len(pm_valid), "| combined:", len(comb_valid),
      "| not in combined: %d (%.1f%%)"
      % (len(pm_valid) - len(comb_valid),
         100 * (len(pm_valid) - len(comb_valid)) / max(len(pm_valid), 1)))




#  missing / duplicates / independence 
print("\n MISSING VALUES (raw)")
print(pd.DataFrame({"Missing": gee.isna().sum(),
                    "Percentage": gee.isna().mean() * 100}).round(2))
n_dup_raw_key       = int(gee.duplicated(["date", "latitude", "longitude", "id"]).sum())
n_dup_raw_exact     = int(gee.duplicated().sum())
n_dup_raw_stationdt = int(gee.duplicated(["date", "id"]).sum())
print("\n DUPLICATES (raw)")
print("Exact:", n_dup_raw_exact,
      "| (date, lat, lon, id):", n_dup_raw_key,
      "| (date, id):", n_dup_raw_stationdt)

print("\n INDEPENDENCE / GROUPING")
per_station = gee.groupby("id").size()
print(per_station.describe().round(1))
print("Stations < 100 records: %d | < 365 records: %d (of %d)"
      % (int((per_station < 100).sum()),
         int((per_station < 365).sum()),
         len(per_station)))




#  leakage guard 
assert "pm25" not in PREDICTORS
assert not any("pm25" in c for c in PREDICTORS)
print("\n LEAKAGE GUARD : pm25 not in predictors - OK")
print("(column-name / provenance check only, not proof of source-level independence)")




# part 5.1 - cleaning before EDA and splitting (invalid PM2.5, bad dates, exact duplicates)
n_raw = len(gee)
mask_missing = gee["pm25"].isna()
mask_low     = gee["pm25"] <= PM25_INVALID_LOW
mask_high    = gee["pm25"] >= PM25_INVALID_HIGH
mask_bad_dt  = gee["date"].isna()

print("\n INVALID PM2.5 ROWS")
print("Missing :", int(mask_missing.sum()),
      "| ≤ 0 :", int(mask_low.sum()),
      "| ≥ 500 :", int(mask_high.sum()),
      "| bad dates :", int(mask_bad_dt.sum()))

n_pm2_5_low  = int(mask_low.sum())
n_pm2_5_high = int(mask_high.sum())
clean = gee[~(mask_missing | mask_low | mask_high | mask_bad_dt)].copy()
n_removed_total = n_raw - len(clean)
print("Rows before:", n_raw, "| removed:", n_removed_total, "| after:", len(clean))

n_dup_exact = int(clean.duplicated().sum())
clean = clean.drop_duplicates().copy()
print("Exact duplicates removed:", n_dup_exact)

n_dup_station_date = int(clean.duplicated(["id", "date"]).sum())
if n_dup_station_date:
    raise ValueError(f"{n_dup_station_date} conflicting (id, date) rows - resolve explicitly.")



#  derived & calendar fields 
clean["wind_speed"] = np.sqrt(clean["wind_u"] ** 2 + clean["wind_v"] ** 2)
clean = clean.drop(columns="datetime_utc", errors="ignore")
clean = clean.sort_values(["id", "date"]).reset_index(drop=True)
clean["year"]      = clean["date"].dt.year
clean["month"]     = clean["date"].dt.month
clean["dayofweek"] = clean["date"].dt.dayofweek
clean["season"]    = clean["month"].map(SEASON_MAP)
clean["row_id"] = np.arange(len(clean))

clean.to_csv(CLEAN_PATH, index=False, encoding="utf-8")
print("\n Saved data_cleaned.csv  (%d rows, %d cols) -> %s" % (clean.shape[0], clean.shape[1], PROCESSED_DIR))    

# part 5.1 - data exploration and preparation
summary = pd.DataFrame(index=EDA_VARS)
summary["adf_p"] = np.nan
summary["n_total"]   = len(clean)
summary["n_missing"] = clean[EDA_VARS].isna().sum()
summary["pct_missing"] = clean[EDA_VARS].isna().mean() * 100
summary["n_unique"]  = clean[EDA_VARS].nunique()
summary["min"] = clean[EDA_VARS].min()
summary["q1"] = clean[EDA_VARS].quantile(0.25)
summary["median"] = clean[EDA_VARS].median()
summary["q3"] = clean[EDA_VARS].quantile(0.75)
summary["max"] = clean[EDA_VARS].max()
summary["mean"] = clean[EDA_VARS].mean()
summary["std"] = clean[EDA_VARS].std()
summary["skewness"] = clean[EDA_VARS].skew()
summary["kurtosis"] = clean[EDA_VARS].kurt()
summary["iqr"] = summary["q3"] - summary["q1"]


print("\n DESCRIPTIVE STATS\n",
      summary[["min","q1","median","q3","max","mean","std","skewness","kurtosis"]].round(4))

print("\n Identifier counts - stations:", clean["id"].nunique(),
      "| sensor names:", clean["sensor_name"].nunique())
print("\n Records per year:\n", clean["year"].value_counts().sort_index())
print("\n Active stations / year:\n", clean.groupby("year")["id"].nunique())
print("\n Top-10 stations:\n",
      clean.groupby(["id","sensor_name"]).size().sort_values(ascending=False).head(10))



#  plots 
fig, ax = plt.subplots(2, 4, figsize=(16, 7))
for a, v in zip(ax.ravel(), KEY_VARS):
    sb.histplot(clean[v].dropna(), bins=50, color="C0", ax=a)
    a.set_title(v + " - histogram")
plt.tight_layout(); 
save_fig("histograms", fig)

fig, ax = plt.subplots(2, 4, figsize=(16, 6))
for a, v in zip(ax.ravel(), KEY_VARS):
    sb.boxplot(x=clean[v].dropna(), color="C0", ax=a)
    a.set_title(v + " - boxplot")
plt.tight_layout(); 
save_fig("boxplots", fig)

# wind_u / wind_v histograms and boxplots  
fig, ax = plt.subplots(2, 2, figsize=(10, 6))   
for j, v in enumerate(["wind_u", "wind_v"]):   
    sb.histplot(clean[v].dropna(), bins=50, color="C0", ax=ax[0, j]); ax[0, j].set_title(v + " - histogram") 
    sb.boxplot(x=clean[v].dropna(), color="C0", ax=ax[1, j]); ax[1, j].set_title(v + " - boxplot")   
plt.tight_layout();
save_fig("wind_components", fig)   

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
sb.countplot(data=clean, x="year", color="C0", ax=ax[0]); ax[0].set_title("Records / year")
sb.countplot(data=clean, x="season", order=SEASON_ORDER,
             color="C0", ax=ax[1]); ax[1].set_title("Records / season")
top15 = clean["sensor_name"].value_counts().head(15)
sb.barplot(x=top15.values, y=top15.index, color="C0", ax=ax[2])
ax[2].set_title("Top-15 stations by records")
plt.tight_layout()
save_fig("categorical", fig)



station_median = clean.groupby("id").agg( lat=("latitude","first"),
lon=("longitude","first"),
 pm=("pm25","median"), 
 n=("pm25","size")
 )



#  missingness detail (S5P by month & station) 
clean["ym"] = clean["date"].dt.to_period("M").astype(str)
missing_by_month = clean[SENTINEL_VARS].isna().groupby(clean["ym"]).mean() * 100
missing_by_station = (clean[SENTINEL_VARS].isna().groupby(clean["id"]).mean() * 100).round(1)
missing_by_station["n"] = clean.groupby("id").size()
print("\n NO2/CO/O3 missing % - first 12 months:\n", missing_by_month.round(1).head(12))
print("\n NO2/CO/O3 missing % - last 12 months:\n",  missing_by_month.round(1).tail(12))
print("\n Top-10 stations by NO2 missing %:\n",
      missing_by_station.sort_values("NO2", ascending=False).head(10))

fig, ax = plt.subplots(figsize=(11, 3.5))

for v in SENTINEL_VARS:
    ax.plot(missing_by_month.index, missing_by_month[v], label=v)

ax.set_xticks(
    range(0, len(missing_by_month), 6),
    missing_by_month.index[::6],
    rotation=90,
    fontsize=7
)

ax.set_ylabel("% missing")
ax.set_title("Sentinel-5P missingness by month")
ax.legend()

plt.tight_layout()
save_fig("missing_s5p", fig)




# outliers (IQR / z)
print("\n OUTLIER DETECTION")

summary["n_out_if"] = np.nan
summary["pct_out_if"] = np.nan
summary["n_out_lof"] = np.nan
summary["pct_out_lof"] = np.nan

for v in EDA_VARS:
    if v in SPATIAL_VARS:
        continue

    values = clean[v].dropna()

    lower = summary.loc[v, "q1"] - 1.5 * summary.loc[v, "iqr"]
    upper = summary.loc[v, "q3"] + 1.5 * summary.loc[v, "iqr"]

    n_iqr = int(((values < lower) | (values > upper)).sum())
    n_z = int((np.abs(stats.zscore(values)) > 3).sum()) if len(values) > 1 else 0

    summary.loc[v, "n_out_iqr"] = n_iqr
    summary.loc[v, "pct_out_iqr"] = 100 * n_iqr / len(values) if len(values) else np.nan
    summary.loc[v, "n_out_z"] = n_z
    summary.loc[v, "pct_out_z"] = 100 * n_z / len(values) if len(values) else np.nan

OUTLIER_BUDGET = 0.01
agreement = {}
for v in EDA_VARS:
    if v in SPATIAL_VARS:
        continue
    col = clean[v].dropna()
    if len(col) < 50:
        continue
    values = col.to_numpy().reshape(-1, 1)
    flag_if = IsolationForest(contamination=OUTLIER_BUDGET, random_state=SEED).fit_predict(values) == -1
    flag_lof = LocalOutlierFactor(n_neighbors=20, contamination=OUTLIER_BUDGET).fit_predict(values) == -1
    lo = summary.loc[v, "q1"] - 1.5 * summary.loc[v, "iqr"]
    hi = summary.loc[v, "q3"] + 1.5 * summary.loc[v, "iqr"]
    flag_iqr = ((col < lo) | (col > hi)).to_numpy()
    summary.loc[v, "n_out_if"] = int(flag_if.sum())
    summary.loc[v, "pct_out_if"] = 100 * flag_if.mean()
    summary.loc[v, "n_out_lof"] = int(flag_lof.sum())
    summary.loc[v, "pct_out_lof"] = 100 * flag_lof.mean()
    agreement[v] = {"IF_also_IQR_%": 100 * (flag_if & flag_iqr).sum() / max(flag_if.sum(), 1),
                    "LOF_also_IQR_%": 100 * (flag_lof & flag_iqr).sum() / max(flag_lof.sum(), 1)}

print(summary[["n_out_iqr", "pct_out_iqr", "n_out_z", "pct_out_z",
               "n_out_if", "pct_out_if", "n_out_lof", "pct_out_lof"]].round(2))
print("\n Agreement of IF / LOF flags with IQR flags:\n", pd.DataFrame(agreement).T.round(1))

# multivariate view (all predictors together) - rows flagged by IF, compared with PM2.5 level
_mv = clean[PREDICTORS + ["wind_speed"]].copy()
_mv = _mv.fillna(_mv.median())
_mv_flag = IsolationForest(contamination=OUTLIER_BUDGET, random_state=SEED).fit_predict(_mv.values) == -1
print("Multivariate Isolation Forest: %d rows flagged (%.2f%%) | median PM2.5 flagged %.2f vs others %.2f"
      % (_mv_flag.sum(), 100 * _mv_flag.mean(),
         clean.loc[_mv_flag, "pm25"].median(), clean.loc[~_mv_flag, "pm25"].median()))

#  VIF 
def compute_vif(frame, cols):
    X = frame[cols].dropna(axis=1, how="all")
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 0]
    X = sm.add_constant((X - X.mean()) / X.std())
    return {c: variance_inflation_factor(X.values, i+1)
            for i, c in enumerate(X.columns[1:])}

vif_vals = compute_vif(clean, PREDICTORS + ["wind_speed"])
for v in EDA_VARS:
    summary.loc[v,"vif"] = vif_vals.get(v, np.nan)
print("\n VIF:\n", pd.Series(vif_vals).round(2))




#  correlations heatmap figure 
pearson_corr = clean[EDA_VARS].corr(method="pearson")
spearman_corr = clean[EDA_VARS].corr(method="spearman")
fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
sb.heatmap(pearson_corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
           ax=ax[0], annot_kws={"size":6}); ax[0].set_title("Pearson")
sb.heatmap(spearman_corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
           ax=ax[1], annot_kws={"size":6}); ax[1].set_title("Spearman")
plt.tight_layout()
save_fig("correlations", fig)

print("\n Correlation with PM2.5:\n",
      pd.DataFrame({"Pearson": pearson_corr[TARGET],
                    "Spearman": spearman_corr[TARGET]}).drop(TARGET).round(3))
high_corr_pairs = pearson_corr.where(np.triu(np.ones(pearson_corr.shape), 1).astype(bool)).stack()
print("\n |r| > 0.9 pairs:\n", high_corr_pairs[high_corr_pairs.abs() > 0.9].round(3))




#  target association + p-values
target_pval = {}
for v in EDA_VARS:
    if v == TARGET: continue
    other = pearson_corr.loc[v].drop(v).drop(TARGET, errors="ignore").dropna()   # constant column -> NaN corr
    summary.loc[v,"max_abs_corr"] = other.abs().max() if len(other) else np.nan
    summary.loc[v,"corr_partner"] = other.abs().idxmax() if len(other) else np.nan
    sub = clean[[v, TARGET]].dropna()
    if len(sub) > 2:
        r, p = stats.pearsonr(sub[v], sub[TARGET])
        target_pval[v] = p
        summary.loc[v,"target_assoc"] = ("pearson_r=%.3f; spearman=%.3f"
                                     % (r, sub[v].corr(sub[TARGET], method="spearman")))
    else:
        target_pval[v] = np.nan
for v in EDA_VARS:
    summary.loc[v,"target_pval"] = target_pval.get(v, np.nan)




#  seasonality & station view 
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
sb.boxplot(data=clean, x="month", y="pm25", showfliers=False, color="C0", ax=ax[0])
ax[0].set_title("PM2.5 by month (no outliers)")
sb.boxplot(data=clean, x="season", y="pm25", order=SEASON_ORDER,
           showfliers=False, color="C0", ax=ax[1])
ax[1].set_title("PM2.5 by season (no outliers)")
sb.histplot(station_median["pm"], bins=25, color="C0", ax=ax[2])
ax[2].set_title("Station median PM2.5")
plt.tight_layout(); 
save_fig("seasonal_station")
plt.close(fig)    



#  PM2.5–AOD by season / met quartile / station 
def safe_quartiles(series, labels):
    bins = pd.qcut(series, q=4, labels=False, duplicates="drop")
    n_bins = int(pd.Series(bins).nunique(dropna=True))
    out = pd.Series(bins, index=series.index).map(
        {i: labels[i] for i in range(min(n_bins, len(labels)))}).astype("category")
    return out.cat.remove_unused_categories()

clean["wind_class"]  = safe_quartiles(clean["wind_speed"], ["low","mid-low","mid-high","high"])
clean["temp_class"]  = safe_quartiles(clean["temperature_celsius"], ["cold","cool","warm","hot"])
clean["press_class"] = safe_quartiles(clean["pressure_mb"], ["low P","mid-low P","mid-high P","high P"])

rho_season = {s: clean.loc[clean["season"]==s,"pm25"].corr(
                    clean.loc[clean["season"]==s,"AOD"], method="spearman")
              for s in SEASON_ORDER}
print("\n Spearman(PM2.5, AOD) by season:\n", pd.Series(rho_season).round(3))

rho_met = {}
for col in ["wind_class","temp_class","press_class"]:
    for lev in clean[col].cat.categories:
        sub = clean[clean[col] == lev]
        rho_met[f"{col}: {lev}"] = sub["pm25"].corr(sub["AOD"], method="spearman")
print("\n Spearman(PM2.5, AOD) by met quartile:\n", pd.Series(rho_met).round(3))

st_rho = pd.Series([g["pm25"].corr(g["AOD"], method="spearman")
                    for _, g in clean.groupby("id") if len(g) >= 100])
if len(st_rho):
    print("\n Station-level ρ: mean %.3f | min %.3f | max %.3f (n=%d)"
          % (st_rho.mean(), st_rho.min(), st_rho.max(), len(st_rho)))


# plot
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].bar(list(rho_season.keys()), list(rho_season.values()))
ax[0].set_title("Spearman PM2.5-AOD by season")
ax[1].barh(list(rho_met.keys()), list(rho_met.values()))
ax[1].tick_params(axis="y", labelsize=7)
ax[1].set_title("Spearman PM2.5-AOD by meteorological quartile")
sb.histplot(st_rho, bins=20, color="C0", ax=ax[2])
ax[2].set_title("Station-level Spearman PM2.5-AOD")
plt.tight_layout();
save_fig("aod_met", fig)




#  target distribution 
above_25 = 100 * (clean["pm25"] > 25).mean()
above_50 = 100 * (clean["pm25"] > 50).mean()
print("\n TARGET DISTRIBUTION - skew %.2f | kurt %.2f | >25: %.2f%% | >50: %.2f%%"
      % (clean["pm25"].skew(), clean["pm25"].kurt(), above_25, above_50))
fig, ax = plt.subplots(figsize=(7, 4))
sb.histplot(clean["pm25"], bins=60, color="C0", ax=ax)
ax.axvline(25, color="orange", label="25 µg/m³")
ax.axvline(50, color="red", label="50 µg/m³")
ax.set_title("PM2.5 distribution"); ax.legend()
plt.tight_layout() 
save_fig("target_distribution", fig)

#  pm25 vs each predictor (scatter)
fig, ax = plt.subplots(2, 4, figsize=(16, 7))
for a, v in zip(ax.ravel(), PREDICTORS):
    sb.scatterplot(data=clean, x=v, y="pm25", alpha=0.3, color="C0", ax=a)
    a.set_title("pm25 vs " + v)
plt.tight_layout()
save_fig("pm25_vs_predictors", fig)  

#  pm25 distribution across the top 10 stations
top_stations = clean["sensor_name"].value_counts().head(10).index  
station_data = clean[clean["sensor_name"].isin(top_stations)]  
fig, ax = plt.subplots(figsize=(14, 6))  
sb.boxplot(data=station_data, x="sensor_name", y="pm25", color="C0", ax=ax)  
ax.set_title("pm25 distribution across the top 10 stations")  
ax.set_xlabel("station"); ax.set_ylabel("pm25")  
ax.tick_params(axis="x", rotation=45)  
plt.tight_layout()  
save_fig("top10_stations_boxplot", fig)  

#  pm25 vs AOD under different wind conditions
wind_group_3 = pd.qcut(clean["wind_speed"], q=3, labels=["low wind", "medium wind", "high wind"])  
fig, ax = plt.subplots(figsize=(9, 6))  
sb.scatterplot(data=clean.assign(wind_group=wind_group_3), x="AOD", y="pm25",
               hue="wind_group", alpha=0.5, ax=ax)  
ax.set_title("pm25 vs aod under different wind conditions")  
plt.tight_layout()  
save_fig("pm25_aod_wind_groups", fig)  

#  average pm25 by month
monthly_pm25 = clean.groupby("month")["pm25"].mean()  
fig, ax = plt.subplots(figsize=(10, 5))  
sb.lineplot(x=monthly_pm25.index, y=monthly_pm25.values, marker="o", ax=ax)  
ax.set_title("average pm25 concentration by month")  
ax.set_xlabel("month"); ax.set_ylabel("average pm25")  
ax.set_xticks(range(1, 13))  
plt.tight_layout()  
save_fig("monthly_mean_pm25", fig)  


# PM2.5 stats by season and by station
season_stats = clean.groupby("season")["pm25"].agg(["count", "mean", "median", "std"]).reindex(SEASON_ORDER)   
station_stats = clean.groupby("sensor_name")["pm25"].agg(["count", "mean", "median", "std"])   
print("\n PM2.5 by season:\n", season_stats.round(2))   
print("\n PM2.5 by station (top 15 by mean):\n", station_stats.sort_values("mean", ascending=False).head(15).round(2))   

# extreme but plausible PM2.5: inspect the 20 highest rows and the days around the maximum
extreme_observations = (clean.sort_values("pm25", ascending=False)
                        [["date", "sensor_name", "latitude", "longitude", "pm25"] + PREDICTORS].head(20))   
print("\n 20 highest valid PM2.5 observations:\n", extreme_observations.to_string(index=False))   
highest_row = clean.loc[clean["pm25"].idxmax()]   
nearby_obsr = clean[(clean["sensor_name"] == highest_row["sensor_name"]) &
                (clean["date"].between(highest_row["date"] - pd.Timedelta(days=3), highest_row["date"] + pd.Timedelta(days=3)))].sort_values("date")   
print("\n Observations +-3 days around the highest PM2.5 (%s):\n" % highest_row["sensor_name"],
      nearby_obsr[["date", "sensor_name", "pm25"] + PREDICTORS].to_string(index=False))   



# part 5.2 - time-series exploration
daily_parts = []
for sid, d in clean.groupby("id"):
    d = d.drop_duplicates("date").set_index("date").sort_index()
    full = pd.date_range(d.index.min(), d.index.max(), freq="D")
    r = d.reindex(full)
    r["id"] = sid
    r["sensor_name"] = d["sensor_name"].iloc[0]
    r["latitude"]   = d["latitude"].iloc[0]
    r["longitude"]  = d["longitude"].iloc[0]
    r.index.name = "date"
    daily_parts.append(r.reset_index())

station_daily_regular = pd.concat(daily_parts, ignore_index=True).sort_values(["id","date"]).reset_index(drop=True)

station_coverage = (station_daily_regular.groupby("id")
           .agg(start=("date","min"), end=("date","max"),
                n_grid_days=("date","size"), n_obs=("pm25","count")))
station_coverage["pct_obs"] = 100 * station_coverage["n_obs"] / station_coverage["n_grid_days"]
print("\n Timestamp regularity summary:\n", station_coverage[["n_grid_days","n_obs","pct_obs"]].describe().round(2))

retained_stations = station_coverage[(station_coverage["n_obs"] >= MIN_OBSERVED_DAYS) & (station_coverage["pct_obs"] >= MIN_COVERAGE_PCT)].index
print(f"Eligible stations: {len(retained_stations)} / {station_daily_regular['id'].nunique()}")
# coverage / missing PM2.5 days / continuity per station (expected = days on the regular grid, actual = observed days)
station_cov_table = station_coverage.copy()   
station_cov_table["missing_pm25_days"] = station_cov_table["n_grid_days"] - station_cov_table["n_obs"]   
print("\n Station coverage (15 lowest pct_obs):\n", station_cov_table.sort_values("pct_obs").head(15).round({"pct_obs": 2}))   
print("Total missing PM2.5 station-days:", int(station_cov_table["missing_pm25_days"].sum()))   
print("Stations with the most missing PM2.5 days:\n", station_cov_table["missing_pm25_days"].sort_values(ascending=False).head(10))   

def longest_contiguous_run(dates):
    d = pd.to_datetime(pd.Series(dates)).dropna().sort_values().values
    if len(d) == 0: return None, None, 0
    gaps = np.diff(d) / np.timedelta64(1, "D")
    breaks = np.concatenate([[0], np.where(gaps > 1)[0]+1, [len(d)]])
    lengths = np.diff(breaks)
    i = int(np.argmax(lengths))
    return (pd.Timestamp(d[breaks[i]]), pd.Timestamp(d[breaks[i+1]-1]), int(lengths[i]))

#  autocorrelation that needs at least min_pairs pairs of observed days
def acorr(s, k, min_pairs=30):
    a, b = s, s.shift(k); m = a.notna() & b.notna()
    return a[m].corr(b[m]) if m.sum() >= min_pairs else np.nan




# stationarity tests: adf + kpss 
# adf p < 0.05 suggests stationary, kpss p < 0.05 suggests not.
# both need data without gaps, so we test the longest run (30+) of:
# daily values, and weekly means (weeks with 3+ days).
# weekly covers more stations, but only shows slow changes, not daily noise.
def stationarity_tests(x):
    x = np.asarray(x, float)
    out = {"n": len(x), "adf_p": np.nan, "kpss_p": np.nan, "kpss_p_note": ""}
    try:
        try:   # statsmodels >= 0.14.5 wants result_object=false to keep the tuple
            res = adfuller(x, maxlag=min(7, len(x) // 4), autolag="AIC", result_object=False)
        except TypeError:   # if older statsmodels, the argument does not exist
            res = adfuller(x, maxlag=min(7, len(x) // 4), autolag="AIC")
        out["adf_p"] = float(res[1])
    except Exception:
        pass
    try:
        with warnings.catch_warnings(record=True) as w_:
            warnings.simplefilter("always", InterpolationWarning)
            out["kpss_p"] = float(kpss(x, regression="c", nlags="auto")[1])
        msg = str(w_[0].message) if w_ else ""
        # statsmodels only tabulates KPSS p-values between 0.01 and 0.10
        out["kpss_p_note"] = ("actual p < 0.01" if "smaller" in msg else
                              "actual p > 0.10" if "greater" in msg else "within [0.01, 0.10]")
    except Exception:
        pass
    a, k = out["adf_p"], out["kpss_p"]
    out["verdict"] = ("stationary" if a < 0.05 and k >= 0.05 else
                      "non-stationary" if a >= 0.05 and k < 0.05 else
                      "trend/difference-stationary (both reject)" if a < 0.05 and k < 0.05 else
                      "inconclusive (neither rejects)" if a >= 0.05 and k >= 0.05 else "n/a")
    return out


def longest_valid_run(series):
    """longest block of consecutive non-NaN values of a regular series."""
    ok = series.notna()
    if not ok.any():
        return series.iloc[0:0]
    run_id = (ok != ok.shift()).cumsum()
    best = ok.groupby(run_id).sum().idxmax()
    return series[run_id == best]


stat_rows = []
for sid in retained_stations:
    s_day = station_daily_regular.loc[station_daily_regular["id"] == sid].set_index("date")["pm25"].sort_index()
    seg = longest_valid_run(s_day)
    if len(seg) >= 30:
        stat_rows.append({"id": sid, "view": "daily", "start": seg.index[0], "end": seg.index[-1], **stationarity_tests(seg.values)})
    wk = s_day.resample("W").agg(["mean", "count"])
    wk_mean = wk["mean"].where(wk["count"] >= 3)
    seg_w = longest_valid_run(wk_mean)
    if len(seg_w) >= 30:
        stat_rows.append({"id": sid, "view": "weekly", "start": seg_w.index[0], "end": seg_w.index[-1], **stationarity_tests(seg_w.values)})
stationarity = pd.DataFrame(stat_rows)
# results printed below and stored per station in Exploratory_temporal.csv: adf_p, kpss_p
station_adf = stationarity[stationarity["view"] == "daily"].rename(columns={"n": "n_run"}) if len(stationarity) else pd.DataFrame()
if len(stationarity):
    print("\n STATIONARITY (ADF + KPSS) - stations tested and verdicts:")
    print(stationarity.groupby(["view", "verdict"]).size().to_string())
    print("Median p-values:\n", stationarity.groupby("view")[["n", "adf_p", "kpss_p"]].median().round(3))

    # figure: (left) ADF p vs KPSS p per station and view, (right) the longest weekly series
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for view, mk in (("daily", "o"), ("weekly", "^")):
        sv = stationarity[stationarity["view"] == view]
        ax[0].scatter(sv["adf_p"], sv["kpss_p"], marker=mk, s=45, alpha=0.75, label=f"{view} (n={len(sv)} stations)")
    ax[0].axvline(0.05, color="red", ls="--", lw=1); ax[0].axhline(0.05, color="red", ls="--", lw=1)
    ax[0].set_xlabel("ADF p-value  (< 0.05: stationary)"); ax[0].set_ylabel("KPSS p-value  (< 0.05: non-stationary)")
    ax[0].set_xlim(-0.02, 1.02); ax[0].set_ylim(0, 0.105)
    ax[0].text(0.01, 0.103, "stationary", fontsize=8, va="top"); ax[0].text(0.55, 0.103, "inconclusive", fontsize=8, va="top")
    ax[0].text(0.01, 0.003, "both reject", fontsize=8); ax[0].text(0.55, 0.003, "non-stationary", fontsize=8)
    ax[0].set_title("ADF vs KPSS per station (KPSS p capped to [0.01, 0.10])"); ax[0].legend(fontsize=8, loc="center right")
    wk_st = stationarity[stationarity["view"] == "weekly"]
    if len(wk_st):
        best = wk_st.loc[wk_st["n"].idxmax()]
        s_day = station_daily_regular.loc[station_daily_regular["id"] == best["id"]].set_index("date")["pm25"].sort_index()
        w = s_day.resample("W").agg(["mean", "count"]); w = w["mean"].where(w["count"] >= 3)
        w = w[(w.index >= best["start"]) & (w.index <= best["end"])]
        ax[1].plot(w.index, w.values, lw=0.8, label="weekly mean PM2.5")
        ax[1].plot(w.index, w.rolling(12, min_periods=6).mean(), lw=2, label="12-week rolling mean")
        ax[1].plot(w.index, w.rolling(12, min_periods=6).std(), lw=1.5, label="12-week rolling std")
        ax[1].set_title("Station %s, %d weeks - ADF p = %.3f, KPSS p = %.3f" % (best["id"], best["n"], best["adf_p"], best["kpss_p"]))
        ax[1].set_ylabel("PM2.5 (µg/m³)"); ax[1].legend(fontsize=8)
    plt.tight_layout()
    save_fig("adf_kpss_stationarity", fig)




#  ACF / PACF demo on the longest contiguous series 
ac_sig_rows = []
acf_station = None
if len(retained_stations):
    acf_station = (station_adf.loc[station_adf["n_run"].idxmax(), "id"]     # longest gap-free daily series
                   if len(station_adf) else station_coverage.loc[retained_stations,"n_obs"].idxmax())
    sub = station_daily_regular.loc[(station_daily_regular["id"]==acf_station) & station_daily_regular["pm25"].notna(), ["date","pm25"]]
    start, end, n_run = longest_contiguous_run(sub["date"])
    s = (sub[(sub["date"] >= start) & (sub["date"] <= end)]
            .set_index("date")["pm25"].sort_index())
    lag = int(min(40, max(1, len(s)//2 - 1)))


    fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
    plot_acf(s, lags=lag, ax=ax[0]);  ax[0].set_title(f"ACF - station {acf_station}")
    plot_pacf(s, lags=lag, ax=ax[1], method="ywm"); ax[1].set_title(f"PACF - station {acf_station}")
    plt.tight_layout(); 
    save_fig("acf_pacf_demo", fig)


    lb_lags = [l for l in (7,14,28) if 2*l <= len(s)]
    if lb_lags:
        lb_df = acorr_ljungbox(s, lags=lb_lags, return_df=True)
        print(f"\n Ljung-Box (station {acf_station}, n={n_run}):\n", lb_df.round(3))

for sid in retained_stations:
    sub = station_daily_regular.loc[(station_daily_regular["id"]==sid) & station_daily_regular["pm25"].notna(), ["date","pm25"]]
    if len(sub) < 40: continue
    s = station_daily_regular.loc[station_daily_regular["id"]==sid].set_index("date")["pm25"].sort_index()
    for k in (1, 7, 24, 30):  
        ac_sig_rows.append({"id": sid, "lag": k,
                            "autocorr": float(acorr(s, k))})    
station_acf = pd.DataFrame(ac_sig_rows)
if len(station_acf):
    print("\n Mean autocorrelation across eligible stations:\n",
          station_acf.groupby("lag")["autocorr"].agg(["mean","std"]).round(3))




#  target drift by month 
#  keep only the retained stations before drift / seasonality so they describe the stations that are modelled
station_daily_regular = station_daily_regular[station_daily_regular["id"].isin(retained_stations)].copy()  
station_daily_regular["ym"] = (
     station_daily_regular["date"].dt.to_period("M").astype(str)
)

monthly_drift = (station_daily_regular.groupby("ym")["pm25"]
            .agg(median="median",
                 q1=lambda s: s.quantile(0.25),
                 q3=lambda s: s.quantile(0.75),
                 n_obs="count",
                 pct_gt25=lambda s: 100 * (s > 25).mean(),
                 pct_gt50=lambda s: 100 * (s > 50).mean()
                 )
            )
monthly_drift["iqr"] = monthly_drift["q3"] - monthly_drift["q1"]

# yearly drift 
station_daily_regular["year"] = (
     station_daily_regular["date"].dt.year
)

yearly_drift = (station_daily_regular.groupby ("year")["pm25"]
                .agg(median="median",
                     q1=lambda s: s.quantile(0.25),
                     q3=lambda s: s.quantile(0.75),
                     n_obs="count",
                     pct_gt25=lambda s: 100 * (s > 25).mean(),
                     pct_gt50=lambda s: 100 * (s > 50).mean()
                     )
)

yearly_drift["iqr"] = yearly_drift["q3"] - yearly_drift["q1"]


print("\n Monthly drift - first 6:\n", monthly_drift.head(6).round(2))
print("\n Monthly drift - last 6:\n",  monthly_drift.tail(6).round(2))
print("\n Yearly PM2.5 drift:", yearly_drift.round(2))

#  monthly and yearly median pm25 (target drift plots)
fig, ax = plt.subplots(figsize=(14, 5))  
ax.plot(monthly_drift.index.astype(str), monthly_drift["median"], marker="o")  
ax.set_title("Monthly Median PM2.5")  
ax.set_xlabel("Month"); ax.set_ylabel("Median PM2.5 (µg/m³)")  
ax.tick_params(axis="x", rotation=90, labelsize=7)  
ax.grid(True)  
plt.tight_layout()  
save_fig("monthly_median_pm25", fig)  

fig, ax = plt.subplots(figsize=(10, 5))  
ax.plot(yearly_drift.index, yearly_drift["median"], marker="o")  
ax.set_title("Yearly Median PM2.5")  
ax.set_xlabel("Year"); ax.set_ylabel("Median PM2.5 (µg/m³)")  
ax.grid(True)  
plt.tight_layout()  
save_fig("yearly_median_pm25", fig)  


#  weekday / month seasonality 
if "dayofweek" not in station_daily_regular.columns:
    station_daily_regular["dayofweek"] = station_daily_regular["date"].dt.dayofweek
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
station_daily_regular.groupby("dayofweek")["pm25"].median().plot(kind="bar", color="C0", ax=ax[0])
ax[0].set_title("Median PM2.5 by weekday")
station_daily_regular.groupby(station_daily_regular["date"].dt.month)["pm25"].median().plot(kind="bar", color="C0", ax=ax[1])
ax[1].set_title("Median PM2.5 by month")
plt.tight_layout()
save_fig("seasonality_overview", fig)

#  daily / monthly variation of the key variables (the average across stations)
daily_patterns = station_daily_regular.groupby("date")[KEY_VARS].mean().reset_index()  

fig, axes = plt.subplots(4, 2, figsize=(16, 14))  
for ax, var in zip(axes.flatten(), KEY_VARS):  
    ax.plot(daily_patterns["date"], daily_patterns[var])  
    ax.set_title(f"daily {var} variation")  
    ax.set_xlabel("date")  
    ax.set_ylabel(var)  
    ax.tick_params(axis="x", rotation=45)  
plt.tight_layout()  
save_fig("daily_variation", fig)  

daily_patterns["month"] = daily_patterns["date"].dt.month  
monthly_patterns = daily_patterns.groupby("month")[KEY_VARS].mean()  
fig, axes = plt.subplots(4, 2, figsize=(14, 14))  
for ax, var in zip(axes.flatten(), KEY_VARS):  
    ax.plot(monthly_patterns.index, monthly_patterns[var], marker="o")  
    ax.set_title(f"monthly {var} variation")  
    ax.set_xlabel("month")  
    ax.set_ylabel(var)  
    ax.set_xticks(range(1, 13))  
plt.tight_layout()  
save_fig("monthly_variation", fig)  


# var to analyze
daily_var = [
    "pm25", "AOD", "NO2", "CO", "O3",
    "wind_speed", "temperature_celsius"
]

# identify seasonal patterns
station_daily_regular["season"] = (
    station_daily_regular["date"].dt.month.map(SEASON_MAP)
)

# calculate seasonal medians
seasonal_patterns = (
    station_daily_regular.groupby("season")[daily_var]
    .median()
    .reindex(SEASON_ORDER)
)

print(seasonal_patterns.round(2))

# plot
fig, axes = plt.subplots(4, 2, figsize=(14, 14))

for ax, var in zip(axes.flatten(), daily_var):
    ax.bar(seasonal_patterns.index, seasonal_patterns[var])
    ax.set_title(f"Seasonal {var} variation")
    ax.set_xlabel("Season")
    ax.set_ylabel(var)
for ax in axes.flatten()[len(daily_var):]:   
    ax.set_visible(False)
plt.tight_layout()
save_fig("seasonal_patterns", fig)

#  lead–lag correlations 
lead_lag_rows = []
refs = {sid: station_daily_regular.loc[station_daily_regular["id"]==sid].set_index("date").sort_index() for sid in retained_stations}
for v in LEAD_LAG_VARS:
    for k in range(-7, 8):
        rs = []
        for sid in retained_stations:
            x = refs[sid][v].shift(k)
            pair = pd.concat([refs[sid]["pm25"].rename("y"), x.rename("x")], axis=1).dropna()
            if len(pair) < 30 or pair["x"].std() == 0: continue
            rs.append(float(np.corrcoef(pair["x"].values, pair["y"].values)[0,1]))
        if rs:
            lead_lag_rows.append({"variable": v, "lag_days": k,
                                  "pearson_r": float(np.median(rs)),
                                  "n_stations": len(rs)})
lead_lag = pd.DataFrame(lead_lag_rows)
if len(lead_lag):
    print("\n Lead–lag Pearson r (median):\n",
          lead_lag.pivot(index="variable", columns="lag_days",
                            values="pearson_r").round(2))

#  lead-lag heatmap
if len(lead_lag):  
    lag_matrix = lead_lag.pivot(index="variable", columns="lag_days", values="pearson_r")  
    fig, ax = plt.subplots(figsize=(14, 6))  
    sb.heatmap(lag_matrix, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)  
    ax.set_title("lead-lag correlations between pm25 and atmospheric predictors")  
    ax.set_xlabel("lag (days)"); ax.set_ylabel("atmospheric predictors")  
    plt.tight_layout()  
    save_fig("lead_lag_heatmap", fig)  




#  decision gate 
gate_sorted   = clean.sort_values(["id","date"])
gate_step    = gate_sorted.groupby("id")["date"].diff().dt.days
share_daily = float((gate_step.groupby(gate_sorted["id"]).median() <= 1).mean())
# the gate uses development data only, so the test period cannot influence the decision
dev_cut = pd.Timestamp(TEST_START) - pd.Timedelta(days=GAP_DAYS)
def dev_acf(k):
    values = []
    for sid in retained_stations:
        s = station_daily_regular.loc[station_daily_regular["id"] == sid].set_index("date")["pm25"].sort_index()
        values.append(acorr(s[s.index < dev_cut], k))
    return float(np.nanmedian(values))
acf1_med, acf7_med = dev_acf(1), dev_acf(7)
use_temporal_cv = bool(gate_step.median() <= 1 and share_daily >= 0.8)
use_lags        = bool(acf1_med >= 0.3)
use_weekly      = bool(acf7_med >= 0.3)
print("\n DECISION GATE")
print("Daily timestamps:", use_temporal_cv, "| stations daily: %.0f%%" % (100*share_daily))
print("ACF lag-1 median: %.3f -> lags %s" % (acf1_med, "justified" if use_lags else "not justified"))
print("ACF lag-7 median: %.3f -> weekly seasonality %s" % (acf7_med, "supported" if use_weekly else "not supported"))
print("Temporal CV appropriate:", use_temporal_cv)
_n_multi_id = int((clean.groupby("sensor_name")["id"].nunique() > 1).sum())    
print("GEE ids: %d | sensor names: %d | sensor names with 2+ GEE ids: %d"
      % (clean["id"].nunique(), clean["sensor_name"].nunique(), _n_multi_id))    
use_spatial_cv = bool(clean[["latitude", "longitude"]].notna().all().all()
                      and (clean.groupby("id")[["latitude", "longitude"]].nunique().max() <= 1).all())  
print("Spatial CV appropriate:", use_spatial_cv,
      "-> group the spatial folds by sensor_name, NOT by id (one physical station can have 2 ids)")    
print("Forecast scenario: day-ahead (h >= 1); same-day PM2.5 never an input")




# acf, pacf and adf values for the pm25 row in Exploratory_Data.csv
# acf_lag1 and adf_p are medians across stations.
# pacf needs no gaps, so it uses one station with a long daily run.
# acf_lag24 is for hourly data, so it stays empty
n_lags_recommended_pm = np.nan
if acf_station is not None:
    s = longest_valid_run(station_daily_regular.loc[station_daily_regular["id"] == acf_station]
                          .set_index("date")["pm25"].sort_index())
    pacf_vals = pacf(s.values, nlags=min(40, len(s)//2 - 1))
    conf = 1.96 / np.sqrt(len(s))
    below = np.where(np.abs(pacf_vals[1:]) < conf)[0]
    # count the significant lags before the first non-significant one
    n_lags_recommended_pm = int(below[0]) if len(below) else len(pacf_vals) - 1
    summary.loc[TARGET, "acf_lag1"]  = float(station_acf.loc[station_acf["lag"]==1, "autocorr"].median()) if len(station_acf) else np.nan
    summary.loc[TARGET, "acf_lag24"] = np.nan
    # pacf at lag 1
    summary.loc[TARGET, "pacf_lag1"] = float(pacf_vals[1])
    summary.loc[TARGET, "adf_p"] = float(station_adf["adf_p"].median()) if len(station_adf) else np.nan
    summary.loc[TARGET, "n_lags_recommended"] = n_lags_recommended_pm
    print("PACF cut-off on station %s (n=%d): %d significant lag(s)" % (acf_station, len(s), n_lags_recommended_pm))




# part 5.3.1 - missing values 
categorical_vars = [c for c in clean.columns
                    if pd.api.types.is_object_dtype(clean[c].dtype)
                    or pd.api.types.is_string_dtype(clean[c].dtype)]
print("\n Categorical variables:", categorical_vars)
if categorical_vars:
    cat_missing = pd.DataFrame({"missing_count": clean[categorical_vars].isna().sum(),
                                "missing_percentage": clean[categorical_vars].isna().mean() * 100})
    print("\n Categorical missingness:\n", cat_missing.round(2))
print("\n Missing values per variable (retained stations):\n",
      (clean.loc[clean["id"].isin(retained_stations), EDA_VARS].isna().mean() * 100).round(2))




# part 5.3.4  - station retention and final test split, decided before anything is fitted
print("\n Stations retained: %d of %d | records: %d of %d" % (
    len(retained_stations), clean["id"].nunique(), int(clean["id"].isin(retained_stations).sum()), len(clean)))
model_data = clean[clean["id"].isin(retained_stations)].copy()
station_daily_regular = station_daily_regular[station_daily_regular["id"].isin(retained_stations)].copy()

# measurement error vs pollution episode
# extremes are kept unless all four are true:
#   1. pm2.5 > 100
#   2. over 5x the station's median of the surrounding 7 days each side
#   3. no station within 0.5° is above 50 that day
#   4. the station isn't above 50 the day before or after
# real episodes (dust, fire) usually last days or show up at nearby stations.
SPIKE_MIN, SPIKE_RATIO, REGION_DEG, REGION_HIGH = 100, 5, 0.5, 50
by_station = {sid: g.set_index("date")["pm25"] for sid, g in clean.groupby("id")}
ext_rows = []
for _, r in clean[clean["pm25"] > SPIKE_MIN].iterrows():
    st = by_station[r["id"]]
    win = st[(st.index >= r["date"] - pd.Timedelta(days=7)) & (st.index <= r["date"] + pd.Timedelta(days=7))].drop(r["date"])
    same_day = clean[(clean["date"] == r["date"]) & (clean["id"] != r["id"])
                     & ((clean["latitude"] - r["latitude"]).abs() <= REGION_DEG)
                     & ((clean["longitude"] - r["longitude"]).abs() <= REGION_DEG)]
    ratio = r["pm25"] / win.median() if len(win) else np.nan
    regional = float(same_day["pm25"].max()) if len(same_day) else np.nan
    isolated = len(win) > 0 and ratio > SPIKE_RATIO
    no_region = not (regional > REGION_HIGH)
    prev_day, next_day = st.get(r["date"] - pd.Timedelta(days=1), np.nan), st.get(r["date"] + pd.Timedelta(days=1), np.nan)
    single_day = not (prev_day > REGION_HIGH or next_day > REGION_HIGH)
    ext_rows.append({"row_id": r["row_id"], "date": r["date"].date(), "id": r["id"], "sensor_name": r["sensor_name"],
                     "pm25": round(r["pm25"], 1), "n_neighbour_days": len(win),
                     "station_median_pm7d": round(win.median(), 1) if len(win) else np.nan,
                     "ratio": round(ratio, 1) if len(win) else np.nan, "nearby_stations": len(same_day),
                     "nearby_max_same_day": round(regional, 1) if len(same_day) else np.nan,
                     "day_before": round(prev_day, 1), "day_after": round(next_day, 1),
                     "verdict": "probable measurement error" if (isolated and no_region and single_day) else "plausible episode (kept)"})
extremes = pd.DataFrame(ext_rows).sort_values("pm25", ascending=False)
print("\n EXTREME VALUES (> %d µg/m³): %d rows -> %s" % (SPIKE_MIN, len(extremes), extremes["verdict"].value_counts().to_dict()))
print(extremes.to_string(index=False))
suspect_ids = set(extremes.loc[extremes["verdict"] == "probable measurement error", "row_id"])
# drop suspect values from the model data only
# the day becomes a gap, so lags and rolling features don't use it.
n_susp_ret = int(model_data["row_id"].isin(suspect_ids).sum())
model_data = model_data[~model_data["row_id"].isin(suspect_ids)].copy()
station_daily_regular.loc[station_daily_regular["row_id"].isin(suspect_ids), "pm25"] = np.nan
print("Probable measurement errors removed from the retained stations: %d" % n_susp_ret)

# fixed calendar boundary from config
test_start = pd.Timestamp(TEST_START)
model_dev  = model_data[model_data["date"] <  test_start - pd.Timedelta(days=GAP_DAYS)].copy()   # gap day(s) unused
model_test = model_data[model_data["date"] >= test_start].copy()
print("\n Split boundaries")
print("Development:", model_dev["date"].min().date(), "–", model_dev["date"].max().date(),
      "| %d rows (%.1f %%)" % (len(model_dev), 100 * len(model_dev) / len(model_data)))
print("Test       :", model_test["date"].min().date(), "–", model_test["date"].max().date(),
      "| %d rows (%.1f %%) | %d stations" % (len(model_test), 100 * len(model_test) / len(model_data),
                                             model_test["id"].nunique()))

# part 5.3.4 - temporal feature engineering
from features import build_temporal_features, ALL_FEATURES

# take predictor history from the full gee daily file.
# the combined file only has aod, sentinel-5p and weather on pm2.5 days,
# which left many lags and rolling features empty.
# pm2.5 history still comes from observed days only.
# the gee file has gaps too, so rolling windows allow missing days.
if os.path.exists(GEE_FEATURES_PATH):
    gee_daily = pd.read_csv(GEE_FEATURES_PATH, usecols=["date", "id"] + PREDICTORS)
    gee_daily["date"] = pd.to_datetime(gee_daily["date"], errors="coerce")
    gee_daily = (gee_daily[gee_daily["id"].isin(retained_stations)].dropna(subset=["date"])
                 .drop_duplicates(["id", "date"]))
    gee_daily["wind_speed"] = np.sqrt(gee_daily["wind_u"] ** 2 + gee_daily["wind_v"] ** 2)

    # consistency check: same (id, date) must give the same values in both files
    chk = model_data[["id", "date"] + PREDICTORS].merge(gee_daily, on=["id", "date"], suffixes=("", "_gee"))
    print("\n GEE daily file: %d station-days for %d retained ids | model rows found in it: %.1f %%"
          % (len(gee_daily), gee_daily["id"].nunique(), 100 * len(chk) / len(model_data)))
    agree = {v: float(np.mean(np.isclose(chk[v], chk[f"{v}_gee"], rtol=1e-4, atol=1e-9, equal_nan=True))) for v in PREDICTORS}
    print(" Share of identical values combined vs GEE daily file:", {k: round(v, 4) for k, v in agree.items()})

    # regular daily grid per station = GEE days (+ any PM2.5 day missing from the GEE file)
    obs_cols = ["row_id", "id", "date", "sensor_name", "latitude", "longitude", TARGET, "year", "month", "dayofweek", "season"]
    parts = []
    for sid, gd in gee_daily.groupby("id"):
        obs = model_data[model_data["id"] == sid]
        days = pd.date_range(min(gd["date"].min(), obs["date"].min()), max(gd["date"].max(), obs["date"].max()), freq="D")
        grid = pd.DataFrame({"id": sid, "date": days}).merge(gd, on=["id", "date"], how="left")
        parts.append(grid.merge(obs[obs_cols], on=["id", "date"], how="left"))
    feature_grid = pd.concat(parts, ignore_index=True)
    # on observed days keep the combined-file values
    comb = feature_grid[["id", "date"]].merge(model_data[["id", "date"] + PREDICTORS + ["wind_speed"]],
                                              on=["id", "date"], how="left")
    for v in PREDICTORS + ["wind_speed"]:
        feature_grid[v] = comb[v].fillna(feature_grid[v]).to_numpy()
else:
    print("\n gee_features_daily.csv not found -> predictor history from the combined file only")
    feature_grid = station_daily_regular

feature_grid = build_temporal_features(feature_grid, use_lags)

# save one row per observed (id, date) of the retained stations, with row_id, so folds_*.json can
# index it directly. lags were computed on the full daily grid first, so gap days give NaN lags.
# the PM2.5 target is never imputed: grid days without PM2.5 are dropped here.
feature_cols = [c for c in ALL_FEATURES if c in feature_grid.columns]
base_cols = ["row_id", "id", "sensor_name", "date", "latitude", "longitude", TARGET] + PREDICTORS + ["wind_speed",
             "year", "month", "dayofweek", "season"]
data_features = (feature_grid.loc[feature_grid[TARGET].notna() & feature_grid["row_id"].notna(), base_cols + feature_cols]
                 .assign(row_id=lambda d: d["row_id"].astype(int))
                 .sort_values("row_id").reset_index(drop=True))
assert data_features["row_id"].is_unique
assert len(data_features) == len(model_data), "feature table must have one row per retained cleaned row"
data_features.to_csv(FEATURES_PATH, index=False, encoding="utf-8")
print(" Saved data_features.csv (%d rows, %d engineered features) -> %s"
      % (len(data_features), len(feature_cols), PROCESSED_DIR))
print(" Share of rows with a missing value per engineered feature (gaps in the daily series):\n",
      (data_features[feature_cols].isna().mean() * 100).round(1).sort_values(ascending=False).head(12))


# deliverables - Exploratory_Data.csv and Exploratory_temporal.csv
Exploratory_Data = summary.reset_index().rename(columns={"index": "variable"})
Exploratory_Data.insert(0, "model_group", MODEL_GROUP)
Exploratory_Data.insert(0, "model_id", MODEL_ID)
Exploratory_Data["unit"] = Exploratory_Data["variable"].map(UNITS)
Exploratory_Data["family"] = Exploratory_Data["variable"].map(FAMILY)
Exploratory_Data["type"]   = "numeric"
Exploratory_Data["modalities"] = np.nan # schema column (numeric vars)
Exploratory_Data["is_leakage_suspect"] = False
Exploratory_Data["n_duplicates_key"]   = n_dup_raw_key   # counted on the raw table
# schema column names: n_sentinel_low / n_sentinel_high
Exploratory_Data["n_sentinel_low"]  = np.where(Exploratory_Data["variable"] == TARGET, n_pm2_5_low,  np.nan)
Exploratory_Data["n_sentinel_high"] = np.where(Exploratory_Data["variable"] == TARGET, n_pm2_5_high, np.nan)
Exploratory_Data["n_removed_total"] = n_removed_total

# notes
notes = []
for i, v in enumerate(Exploratory_Data["variable"]):
    t = []
    if abs(Exploratory_Data.loc[i,"skewness"]) > 1: t.append("skewed")
    if Exploratory_Data.loc[i,"pct_missing"] > 5:
        t.append("median imputation + missingness indicator")
    if v == TARGET:
        t.append("extreme but plausible kept; invalid removed (missing %d, ≤0 %d, ≥500 %d, bad dates %d, exact dups %d)"
                 % (int(mask_missing.sum()), n_pm2_5_low, n_pm2_5_high,
                    int(mask_bad_dt.sum()), n_dup_exact))
        t.append("share >25 = %.2f%%, >50 = %.2f%%" % (above_25, above_50))
        t.append("acf_lag24 empty: daily data, no diurnal cycle")
    notes.append("; ".join(t) if t else "")
Exploratory_Data["notes"] = notes
# identifier / categorical rows 
cat_rows = []
for v, typ in (("id", "id"), ("sensor_name", "id"), ("season", "categorical")):
    cat_rows.append({"model_id": MODEL_ID, "model_group": MODEL_GROUP, "variable": v, "family": FAMILY.get(v, "ID"),
                     "type": typ, "unit": np.nan, "n_total": len(clean), "n_missing": int(clean[v].isna().sum()),
                     "pct_missing": 100 * clean[v].isna().mean(), "n_unique": int(clean[v].nunique()),
                     "modalities": int(clean[v].nunique()), "n_duplicates_key": n_dup_raw_key,
                     "n_removed_total": n_removed_total, "is_leakage_suspect": False,
                     "notes": ("grouping key only, never a predictor" if typ == "id" else
                               "descriptive only; the model uses doy_sin/doy_cos instead")})
Exploratory_Data = pd.concat([Exploratory_Data, pd.DataFrame(cat_rows)], ignore_index=True)

#  column order = the schema in Allfiles_CSV.pdf
EXPLORATORY_DATA_COLUMNS = ["model_id","model_group","variable","family","type","unit",
            "n_total","n_missing","pct_missing","n_unique","n_duplicates_key",
            "min","q1","median","q3","max","mean","std","skewness","kurtosis","iqr",
            "n_out_iqr","pct_out_iqr","n_out_z","pct_out_z",
            "n_out_if","pct_out_if","n_out_lof","pct_out_lof",
            "n_sentinel_low","n_sentinel_high","n_removed_total","max_abs_corr","corr_partner","vif","modalities",
            "target_assoc","target_pval","acf_lag1","acf_lag24","pacf_lag1","n_lags_recommended",
            "adf_p","is_leakage_suspect","notes"]
Exploratory_Data[EXPLORATORY_DATA_COLUMNS].to_csv(os.path.join(RESULTS_DIR, "Exploratory_Data.csv"),   
                         index=False, encoding="utf-8")
print("\n Saved Exploratory_Data.csv  (%d rows)" % len(Exploratory_Data))


#  Exploratory_temporal.csv
temporal_rows = []
for sid, g in station_daily_regular.groupby("id"):
    g_obs = g[g["pm25"].notna()]
    n_rec = len(g_obs)
    s = g["pm25"]
    obs = s.notna()
    iv = g_obs["date"].diff().dt.total_seconds().dropna()
    stat_view = "n/a"
    srow = {"model_id": MODEL_ID, "model_group": MODEL_GROUP, "variable": "pm25",
            "node_id": sid, "n_records": n_rec,
            "t_min": g_obs["date"].min(), "t_max": g_obs["date"].max(),
            "sampling_interval_median_sec": iv.median() if len(iv) else np.nan,
            "sampling_interval_std_sec":    iv.std() if len(iv) > 1 else np.nan,
            "pct_missing_intervals": 100 * (1 - n_rec/len(g))}
    for c_ in ["acf_lag1","acf_lag7","acf_lag24","pacf_lag1","ljung_box_p",
               "adf_p","kpss_p","kpss_p_note","trend_slope_per_day","trend_pval",
               "diurnal_amplitude","seasonal_amplitude","target_drift_stat",
               "target_drift_pval","regime_breaks"]:
        srow[c_] = np.nan
    if n_rec >= 30:
        srow["acf_lag1"]  = acorr(s, 1)    
        srow["acf_lag7"]  = acorr(s, 7)    
        srow["acf_lag24"] = np.nan          # diurnal lag of hourly data in the schema; n/a for daily data
        seg = longest_valid_run(s).values
        if len(seg) >= 30:
            try:
                srow["pacf_lag1"] = pacf(seg, nlags=min(10, len(seg)//2 - 1))[1]
            except Exception:
                pass
            if len(seg) >= 14:
                srow["ljung_box_p"] = acorr_ljungbox(seg, lags=[7], return_df=True)["lb_pvalue"].iloc[0]
        # ADF / KPSS: same results as the stationarity figure
        st_ = stationarity[stationarity["id"] == sid] if len(stationarity) else pd.DataFrame()
        if len(st_):
            pick = st_[st_["view"] == "daily"] if (st_["view"] == "daily").any() else st_
            pick = pick.iloc[0]
            srow["adf_p"], srow["kpss_p"] = pick["adf_p"], pick["kpss_p"]
            srow["kpss_p_note"] = pick["kpss_p_note"]; stat_view = pick["view"]
        else:
            stat_view = "not tested (no 30-long gap-free run)"
        lr = stats.linregress(g_obs["date"].map(pd.Timestamp.toordinal), g_obs["pm25"])
        srow["trend_slope_per_day"] = lr.slope
        srow["trend_pval"]          = lr.pvalue
        mm = g_obs.groupby(g_obs["date"].dt.month)["pm25"].median()
        if len(mm) == 12:
            srow["seasonal_amplitude"] = mm.max() - mm.min()
        half = n_rec // 2
        ks = stats.ks_2samp(g_obs["pm25"].values[:half], g_obs["pm25"].values[half:])
        srow["target_drift_stat"] = ks.statistic
        srow["target_drift_pval"] = ks.pvalue
        if rpt is not None and n_rec >= 60:
            sig_ = g_obs["pm25"].values.reshape(-1,1)
            srow["regime_breaks"] = len(
                rpt.Pelt(model="l2", min_size=30, jump=1).fit(sig_)
                   .predict(pen=2*np.log(len(sig_))*np.var(sig_))) - 1
    srow["n_days_above_25"] = int((g_obs["pm25"] > 25).sum())
    srow["n_days_above_50"] = int((g_obs["pm25"] > 50).sum())
    srow["pct_days_above_25"] = 100 * srow["n_days_above_25"] / max(n_rec, 1)
    srow["pct_days_above_50"] = 100 * srow["n_days_above_50"] / max(n_rec, 1)
    srow["cv_strategy_recommended"] = "temporal" if use_temporal_cv else "spatial"
    srow["gap_between_train_test_sec"] = 86400.0
    # n_cycles_observed = years covered
    srow["n_cycles_observed"] = int(round((g["date"].max() - g["date"].min()).days / 365.25))
    for v, col in [("NO2","no2_pct_missing_by_month"),
                   ("CO","co_pct_missing_by_month"),
                   ("O3","o3_pct_missing_by_month")]:
        mmiss = g_obs[v].isna().groupby(g_obs["date"].dt.to_period("M").astype(str)).mean() * 100
        srow[col] = json.dumps(mmiss.round(1).to_dict())
    srow["notes"] = ("daily series; %.0f%% days missing; ADF/KPSS on %s; KPSS p %s; "
                     "acf_lag24 and diurnal_amplitude N/A (no sub-daily data)"
                     % (srow["pct_missing_intervals"], stat_view if n_rec >= 30 else "n/a", srow["kpss_p_note"]))
    temporal_rows.append(srow)

EXPLORATORY_TEMPORAL_COLUMNS = ["model_id","model_group","variable","node_id","n_records","t_min","t_max",
             "sampling_interval_median_sec","sampling_interval_std_sec",
             "pct_missing_intervals","acf_lag1","acf_lag7","acf_lag24","pacf_lag1",
             "ljung_box_p","adf_p","kpss_p","trend_slope_per_day",
             "trend_pval","diurnal_amplitude","seasonal_amplitude",
             "target_drift_stat","target_drift_pval","n_days_above_25","n_days_above_50",
             "pct_days_above_25","pct_days_above_50","regime_breaks",
             "cv_strategy_recommended","gap_between_train_test_sec","n_cycles_observed",
             "no2_pct_missing_by_month","co_pct_missing_by_month","o3_pct_missing_by_month","notes"]
pd.DataFrame(temporal_rows)[EXPLORATORY_TEMPORAL_COLUMNS].to_csv(
    os.path.join(RESULTS_DIR, "Exploratory_temporal.csv"),   
    index=False, encoding="utf-8")
print(" Saved Exploratory_temporal.csv (%d rows)" % len(temporal_rows))