#%% SPLITS (5.4)
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit, GroupKFold, KFold
from config import *

N_SPLITS = 5
GAP_DAYS = 1

clean = pd.read_csv(os.path.join(PROCESSED_DIR, "data_cleaned.csv"), parse_dates=["date"])
clean["row_id"] = np.arange(len(clean))

#  regular daily timeline per station (same construction as preprocessing)
daily_parts = []
for sid, d in clean.groupby("id"):
    d = d.drop_duplicates("date").set_index("date").sort_index()
    full = pd.date_range(d.index.min(), d.index.max(), freq="D")
    r = d.reindex(full)
    r["id"] = sid
    r["sensor_name"] = d["sensor_name"].iloc[0]
    r.index.name = "date"
    daily_parts.append(r.reset_index())
station_daily_regular = pd.concat(daily_parts, ignore_index=True).sort_values(["id","date"]).reset_index(drop=True)

#  station retention (same rule as preprocessing)
station_coverage = (station_daily_regular.groupby("id")
           .agg(start=("date","min"), end=("date","max"),
                n_grid_days=("date","size"), n_obs=("pm25","count")))
station_coverage["pct_obs"] = 100 * station_coverage["n_obs"] / station_coverage["n_grid_days"]
retained_stations = station_coverage[(station_coverage["n_obs"] >= MIN_OBSERVED_DAYS) & (station_coverage["pct_obs"] >= MIN_COVERAGE_PCT)].index

# PART 5.3.4 (first step) - station retention and final test split
model_data = clean[clean["id"].isin(retained_stations)].copy()

unique_dates = np.sort(model_data["date"].unique())
final_test_start = pd.Timestamp(unique_dates[-int(np.ceil(len(unique_dates) * FINAL_TEST_FRACTION))])
model_dev  = model_data[model_data["date"] <  final_test_start - pd.Timedelta(days=1)].copy()   # 1-day gap
model_test = model_data[model_data["date"] >= final_test_start].copy()
print("Development:", model_dev["date"].min().date(), "–", model_dev["date"].max().date(),
      "|", len(model_dev), "rows")
print("Test       :", model_test["date"].min().date(), "–", model_test["date"].max().date(),
      "|", len(model_test), "rows")

# PART 5.4 - validation schemes

#  temporal CV: TimeSeriesSplit(5) on the development dates, 1-day gap
dev_dates = np.sort(model_dev["date"].unique())
temporal = []
for k, (tr, va) in enumerate(TimeSeriesSplit(n_splits=N_SPLITS, gap=GAP_DAYS).split(dev_dates), start=1):
    tr_ids = model_dev.loc[model_dev["date"].isin(dev_dates[tr]), "row_id"].tolist()
    va_ids = model_dev.loc[model_dev["date"].isin(dev_dates[va]), "row_id"].tolist()
    temporal.append({"fold": k, "train": tr_ids, "val": va_ids})

#  spatial CV: GroupKFold(5), groups = sensor_name (4 stations have 2 GEE ids)
spatial = []
for k, (tr, va) in enumerate(GroupKFold(n_splits=N_SPLITS).split(model_dev, groups=model_dev["sensor_name"]), start=1):
    spatial.append({"fold": k, "train": model_dev.iloc[tr]["row_id"].tolist(), "val": model_dev.iloc[va]["row_id"].tolist()})

#  random CV: shuffled KFold(5), fixed seed (diagnostic only)
standard = []
for k, (tr, va) in enumerate(KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(model_dev), start=1):
    standard.append({"fold": k, "train": model_dev.iloc[tr]["row_id"].tolist(), "val": model_dev.iloc[va]["row_id"].tolist()})

#  checks
by_id = clean.set_index("row_id")
test_ids = set(model_test["row_id"])
dev_ids = set(model_dev["row_id"])
for name, folds in [("temporal", temporal), ("spatial", spatial), ("standard", standard)]:
    for f in folds:
        tr, va = set(f["train"]), set(f["val"])
        assert not (tr & va), f"{name} fold {f['fold']}: train and validation overlap"
        assert not ((tr | va) & test_ids), f"{name} fold {f['fold']}: test rows inside a fold"
    print(name, "- train/val disjoint, test period in no fold: OK")
for f in temporal:
    assert by_id.loc[f["val"], "date"].min() > by_id.loc[f["train"], "date"].max()
print("temporal - validation strictly after training: OK")
for f in spatial:
    assert not (set(by_id.loc[f["train"], "sensor_name"]) & set(by_id.loc[f["val"], "sensor_name"]))
print("spatial  - no station in both train and validation: OK")
assert sorted(i for f in spatial for i in f["val"]) == sorted(dev_ids)
assert sorted(i for f in standard for i in f["val"]) == sorted(dev_ids)
print("spatial and standard - every development row validated once: OK")


meta = {"index": "row_id of data/processed/data_cleaned.csv", "n_splits": N_SPLITS, "gap_days": GAP_DAYS,
        "seed": SEED, "dev_start": str(model_dev["date"].min().date()), "dev_end": str(model_dev["date"].max().date()),
        "test_start": str(model_test["date"].min().date()), "test_end": str(model_test["date"].max().date())}
schemes = {"temporal": {"splitter": "TimeSeriesSplit", "grouping": None, "folds": temporal},
           "spatial":  {"splitter": "GroupKFold", "grouping": "sensor_name", "folds": spatial},
           "standard": {"splitter": "KFold(shuffle=True)", "folds": standard}}
for name, body in schemes.items():
    with open(os.path.join(FOLDS_DIR, f"folds_{name}.json"), "w", encoding="utf-8") as fh:
        json.dump({"scheme": name, **meta, **body}, fh)
    print(" Saved folds_%s.json" % name)
