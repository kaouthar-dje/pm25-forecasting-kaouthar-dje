#%% splits 
# builds the final test partition and the 3 validation schemes once, saves them, and every model
# reuses them.

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from config import *

data = pd.read_csv(FEATURES_PATH, parse_dates=["date"], usecols=["row_id", "id", "sensor_name", "date"])
data = data.sort_values(["date", "id"]).reset_index(drop=True)

#  final test partition (future period) 
test_start = pd.Timestamp(TEST_START)
dev = data[data["date"] < test_start - pd.Timedelta(days=GAP_DAYS)].reset_index(drop=True)
test = data[data["date"] >= test_start].reset_index(drop=True)
print("Development: %s – %s | %d rows" % (dev["date"].min().date(), dev["date"].max().date(), len(dev)))
print("Test       : %s – %s | %d rows" % (test["date"].min().date(), test["date"].max().date(), len(test)))

# temporal cv, training window grows each fold, with a 1-day gap.
# folds are split by row count (not number of days), like TimeSeriesSplit.
rows_per_date = dev.groupby("date").size()
cum = rows_per_date.cumsum()
block = len(dev) // (N_SPLITS + 1)
starts = [cum.index[np.searchsorted(cum.values, len(dev) - (N_SPLITS - k + 1) * block, side="right")]
          for k in range(1, N_SPLITS + 1)]
ends = starts[1:] + [dev["date"].max() + pd.Timedelta(days=1)]
temporal = []
for k, (v0, v1) in enumerate(zip(starts, ends), start=1):
    train_mask = dev["date"] < v0 - pd.Timedelta(days=GAP_DAYS)     # gap day(s) between train and validation
    val_mask = (dev["date"] >= v0) & (dev["date"] < v1)
    temporal.append({"fold": k, "train": dev.loc[train_mask, "row_id"].tolist(), "val": dev.loc[val_mask, "row_id"].tolist()})

# spatial cv: groupkfold by sensor_name, not gee id.
# 4 stations have 2 ids, so grouping by id could leak one into both train and validation.
spatial = []
for k, (tr, va) in enumerate(GroupKFold(n_splits=N_SPLITS).split(dev, groups=dev["sensor_name"]), start=1):
    spatial.append({"fold": k, "train": dev.loc[tr, "row_id"].tolist(), "val": dev.loc[va, "row_id"].tolist()})

#  random CV for diagnostic only (shows how optimistic random splitting is but is never for selection)
standard = []
for k, (tr, va) in enumerate(KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(dev), start=1):
    standard.append({"fold": k, "train": dev.loc[tr, "row_id"].tolist(), "val": dev.loc[va, "row_id"].tolist()})

#  checks 
by_id = data.set_index("row_id")
test_ids, dev_ids = set(test["row_id"]), set(dev["row_id"])
SCHEMES = [("temporal", temporal), ("spatial", spatial), ("standard", standard)]
for name, folds in SCHEMES:
    for f in folds:
        tr, va = set(f["train"]), set(f["val"])
        assert tr and va, f"{name} fold {f['fold']}: empty partition"
        assert not (tr & va), f"{name} fold {f['fold']}: train and validation overlap"
        assert not ((tr | va) & test_ids), f"{name} fold {f['fold']}: test rows inside a fold"
    print(name, "- train/val disjoint, no test row in any fold: OK")
for f in temporal:
    gap = (by_id.loc[f["val"], "date"].min() - by_id.loc[f["train"], "date"].max()).days
    assert gap >= GAP_DAYS + 1, f"temporal fold {f['fold']}: gap of {gap - 1} day(s) only"
print("temporal - validation starts after training + %d gap day: OK" % GAP_DAYS)
assert sorted(i for f in temporal for i in f["val"]) == sorted(set(i for f in temporal for i in f["val"])), "temporal blocks overlap"
for f in spatial:
    assert not (set(by_id.loc[f["train"], "sensor_name"]) & set(by_id.loc[f["val"], "sensor_name"]))
print("spatial  - no physical station in both train and validation: OK")
assert sorted(i for f in spatial for i in f["val"]) == sorted(dev_ids)
assert sorted(i for f in standard for i in f["val"]) == sorted(dev_ids)
print("spatial and standard - every development row validated exactly once: OK")
assert (test["date"].min() - dev["date"].max()).days >= GAP_DAYS + 1
print("final test - starts after the %d-day gap: OK" % GAP_DAYS)


#  traceability
def describe(ids):
    part = by_id.loc[ids]
    return {"n_rows": int(len(part)),
            "date_start": str(part["date"].min().date()), "date_end": str(part["date"].max().date()),
            "n_gee_ids": int(part["id"].nunique()),                 # station key in the data
            "n_sensor_names": int(part["sensor_name"].nunique()),   # physical stations (spatial groups)
            "stations": sorted(part["sensor_name"].astype(str).unique().tolist())}

for _, folds in SCHEMES:
    for f in folds:
        f["train_info"], f["val_info"] = describe(f["train"]), describe(f["val"])

test_row_ids = sorted(test["row_id"].tolist())
meta = {"index": "row_id of data/processed/data_cleaned.csv (same row_id in data_features.csv)",
        "n_splits": N_SPLITS, "gap_days": GAP_DAYS, "seed": SEED,
        "dev_start": str(dev["date"].min().date()), "dev_end": str(dev["date"].max().date()),
        "test_start": str(test["date"].min().date()), "test_end": str(test["date"].max().date()),
        "n_dev_rows": int(len(dev)), "n_test_rows": int(len(test)),
        "test": test_row_ids, "test_info": describe(test_row_ids)}
schemes = {"temporal": {"splitter": "expanding window, row-balanced blocks (TimeSeriesSplit logic), cut on whole dates",
                        "grouping": None, "purpose": "selection", "folds": temporal},
           "spatial":  {"splitter": "GroupKFold", "grouping": "sensor_name", "purpose": "generalization", "folds": spatial},
           "standard": {"splitter": "KFold(shuffle=True)", "grouping": None,
                        "purpose": "diagnostic only - never used to select a model", "folds": standard}}
for name, body in schemes.items():
    with open(os.path.join(FOLDS_DIR, f"folds_{name}.json"), "w", encoding="utf-8") as fh:
        json.dump({"scheme": name, **meta, **body}, fh)
    print(" Saved folds_%s.json" % name)

# traceability tables(the JSON files already contain, for every fold, the row ids, date range and stations of each part, and the test row ids)
assign = data[["row_id", "date", "id", "sensor_name"]].copy()
assign["partition"] = np.where(assign["row_id"].isin(test_ids), "test",
                               np.where(assign["row_id"].isin(dev_ids), "development", "gap"))
for name, folds in SCHEMES:
    m = {i: f["fold"] for f in folds for i in f["val"]}
    assign[f"{name}_fold"] = assign["row_id"].map(m).fillna(-1).astype(int)

summary_rows = [{"scheme": name, "fold": f["fold"], "part": part,
                 **{k: v for k, v in f[f"{part}_info"].items() if k != "stations"}}
                for name, folds in SCHEMES for f in folds for part in ("train", "val")]
summary_rows.append({"scheme": "final_test", "fold": -1, "part": "test",
                     **{k: v for k, v in meta["test_info"].items() if k != "stations"}})
fold_summary = pd.DataFrame(summary_rows)
print("\n Fold summary:\n", fold_summary.to_string(index=False))
