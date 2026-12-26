# uses the folds shared by the teacher 
# saves them in folds/ in the format the training script reads after some checks
import os
import json
import pandas as pd
from config import *

data = pd.read_csv(SHARED_PATH, parse_dates=["date"]).set_index("row_id", drop=False)
test_rows = data.loc[data["set"] == "test"]
dev = data.loc[data["set"] != "test"]
test_ids = test_rows["row_id"].tolist()
print("Development: %s - %s | %d rows" % (dev["date"].min().date(), dev["date"].max().date(), len(dev)))
print("Test       : %s - %s | %d rows" % (test_rows["date"].min().date(), test_rows["date"].max().date(), len(test_rows)))


# rows, dates and stations of one part of a fold
def describe(ids):
    part = data.loc[ids]
    return {"n_rows": int(len(part)),
            "date_start": str(part["date"].min().date()), "date_end": str(part["date"].max().date()),
            "n_gee_ids": int(part["id"].nunique()),
            "n_sensor_names": int(part["sensor_name"].nunique()),
            "stations": sorted(part["sensor_name"].astype(str).unique().tolist())}


meta = {"source": "shared folds", "dev_start": str(dev["date"].min().date()), "dev_end": str(dev["date"].max().date()),
        "test_start": str(test_rows["date"].min().date()), "test_end": str(test_rows["date"].max().date()),
        "n_dev_rows": int(len(dev)), "n_test_rows": int(len(test_rows)), "test": test_ids,
        "test_info": describe(test_ids)}

for scheme in ("temporal", "spatial", "standard"):
    with open(os.path.join(SHARED_DIR, f"folds_{scheme}.json"), encoding="utf-8") as fh:
        shared = json.load(fh)
    folds = []
    for f in shared:
        train, val = f["train_indices"], f["validation_indices"]
        # train and validation never overlap and test rows are never inside a fold
        assert not set(train) & set(val)
        assert not set(train + val) & set(test_ids)
        folds.append({"fold": f["fold"] + 1, "train": train, "val": val,
                      "train_info": describe(train), "val_info": describe(val)})
    with open(os.path.join(FOLDS_DIR, f"folds_{scheme}.json"), "w", encoding="utf-8") as fh:
        json.dump({"scheme": scheme, **meta, "folds": folds}, fh)
    print("Saved folds_%s.json" % scheme)
    for f in folds:
        print("  fold %d | train %6d rows | validation %5d rows (%s - %s)"
              % (f["fold"], len(f["train"]), len(f["val"]), f["val_info"]["date_start"], f["val_info"]["date_end"]))
