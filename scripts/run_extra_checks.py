import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from config import FEATURES_PATH, GEE_PM25_PATH, PM25_PATH, SHARED_DIR  

raw = pd.read_csv(PM25_PATH)
combined = pd.read_csv(GEE_PM25_PATH, parse_dates=["date"])
valid = combined[(combined.pm25 > 0) & (combined.pm25 < 500)]
data = pd.read_csv(FEATURES_PATH, parse_dates=["date"])  # the 40393 shared rows

# from raw stations to the shared dataset
print("\nStation counts")
print("Station names in pm25.csv:", raw.sensor_name.nunique())
print("Station names in the combined file:", combined.sensor_name.nunique())
print("GEE ids in the combined file:", combined.id.nunique())
print("After removing invalid PM2.5: %d ids (%d names), %d rows"
      % (valid.id.nunique(), valid.sensor_name.nunique(), len(valid)))
print("In the shared dataset: %d ids (%d names), %d rows"
      % (data.id.nunique(), data.sensor_name.nunique(), len(data)))


#  PM2.5 by year and by month (measured days only)
def drift(key):
    g = data.groupby(key).pm25
    return pd.DataFrame({"days": g.size(), "median": g.median(),
                         "iqr": g.quantile(.75) - g.quantile(.25),
                         "pct_above_25": g.apply(lambda s: 100 * (s > 25).mean())}).round(2)


print("\nPM2.5 by year\n", drift(data.date.dt.year.rename("year")).to_string())
print("\nPM2.5 by month\n", drift(data.date.dt.month.rename("month")).to_string())


# temporal consistency
def consistency(d):
    d = d.sort_values(["id", "date"])
    gap = d.groupby("id").date.diff().dt.days.dropna()
    span = d.groupby("id").date.agg(["min", "max", "size"])
    calendar = (span["max"] - span["min"]).dt.days + 1
    missing = (calendar - span["size"]).sum()
    return {"Valid rows": len(d),
            "Missing days inside station periods": "%d (%.0f %%)" % (missing, 100 * missing / calendar.sum()),
            "Intervals of exactly 1 day": "%d (%.0f %%)" % ((gap == 1).sum(), 100 * (gap == 1).mean()),
            "Intervals of 2 to 7 days": gap.between(2, 7).sum(),
            "Intervals of 8 to 30 days": gap.between(8, 30).sum(),
            "Intervals longer than 30 days": (gap > 30).sum(),
            "Longest gap (days)": int(gap.max()),
            "Duplicate (id, date) pairs": d.duplicated(["id", "date"]).sum()}


print("\nTemporal consistency")
print(pd.DataFrame({"All %d ids" % valid.id.nunique(): consistency(valid),
                    "%d shared ids" % data.id.nunique(): consistency(data)}).to_string())

# missing gas values and station medians
missing = data[["NO2", "CO", "O3"]].isna().groupby(data.id).mean()
print("\nIds with no missing gas value: %d of %d" % ((missing.sum(axis=1) == 0).sum(), len(missing)))
print("Median share of missing NO2 over ids: %.1f %%" % (100 * missing.NO2.median()))
medians = data.groupby("id").pm25.median()
print("Stations with median PM2.5 between 5 and 12: %d of %d" % (medians.between(5, 12).sum(), len(medians)))

# spatial folds are grouped by id: how many station names are on both sides
with open(os.path.join(SHARED_DIR, "folds_spatial.json")) as f:
    folds = json.load(f)
names = data.set_index("row_id").sensor_name
val_key = next(k for k in folds[0] if k != "train_indices" and k.endswith("indices"))
print()
for f in folds:
    both = set(names.loc[f["train_indices"]]) & set(names.loc[f[val_key]])
    print("Spatial fold %d: %d station names in both training and validation" % (f["fold"] + 1, len(both)))
