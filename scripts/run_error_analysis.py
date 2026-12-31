# error analysis on the final test set 


import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from config import GROUP_RESULTS_DIR, MODEL_FIG_DIR  

pred = pd.read_csv(os.path.join(GROUP_RESULTS_DIR, "predictions.csv"), parse_dates=["date"])
test = pred[pred.dataset_split == "test"].copy()
test["error"] = test.pred - test.pm25  # predicted minus observed
prophet = test[test.model_id == "prophet_pm25"]
base = test[test.model_id == "persistence_baseline"]


def rmse(e):
    return np.sqrt((e ** 2).mean())


def by_group(column):
    out = pd.DataFrame({"n": prophet.groupby(column).size()})
    for name, part in (("prophet", prophet), ("persistence", base)):
        g = part.groupby(column).error
        out[name + "_rmse"] = g.apply(rmse)
        out[name + "_mae"] = g.apply(lambda e: e.abs().mean())
    out["prophet_bias"] = prophet.groupby(column).error.mean()
    return out


# errors by season
season = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
for part in (prophet, base):
    part.insert(0, "season", part.date.dt.month.map(season))
print("\nErrors by season (test)")
print(by_group("season").loc[["Winter", "Spring", "Summer", "Autumn"]].round(2).to_string())

# errors by PM2.5 level
for part in (prophet, base):
    part.insert(0, "level", pd.cut(part.pm25, [0, 10, 25, 50, np.inf],
                                   labels=["<10", "10-25", "25-50", ">50"]).astype(str))
print("\nErrors by PM2.5 level (test)")
print(by_group("level").reindex(["<10", "10-25", "25-50", ">50"]).round(2).to_string())

# how much the predictions vary compared with the real values
print("\nStd of observed PM2.5: %.2f, std of Prophet predictions: %.2f"
      % (prophet.pm25.std(), prophet.pred.std()))

# clean days only
for name, part in (("Prophet", prophet), ("Persistence", base)):
    print("%s MAE on days below 10 µg/m³: %.2f" % (name, part[part.pm25 < 10].error.abs().mean()))

# in how many stations and months is Prophet better than persistence (RMSE)
for column, label in (("id", "stations"), ("month", "months")):
    for part in (prophet, base):
        if column == "month":
            part.insert(0, "month", part.date.dt.to_period("M").astype(str))
    table = by_group(column)
    print("Prophet beats persistence in %d of %d %s"
          % ((table.prophet_rmse < table.persistence_rmse).sum(), len(table), label))

# effect of the single largest observed value (looks like a sensor error)
worst = prophet.loc[prophet.pm25.idxmax()]
print("\nHighest observed value: %.0f on %s at %s" % (worst.pm25, worst.date.date(), worst.sensor_name))
for name, part in (("Prophet", prophet), ("Persistence", base)):
    print("%s test RMSE with / without this row: %.2f / %.2f"
          % (name, rmse(part.error), rmse(part[part.row_id != worst.row_id].error)))

# residual plot
fig, ax = plt.subplots(1, 2, figsize=(9, 2.7))
ax[0].scatter(prophet.pred, prophet.error, s=3, alpha=.25)
ax[0].set(xlabel="predicted PM2.5 (µg/m³)", ylabel="residual (pred − obs)")
ax[1].scatter(prophet.pm25, prophet.error, s=3, alpha=.25)
ax[1].set(xlabel="observed PM2.5 (µg/m³)", xscale="log")
for a in ax:
    a.axhline(0, color="k", lw=.8)
plt.tight_layout()
path = os.path.join(MODEL_FIG_DIR, "test_residuals.png")
plt.savefig(path, dpi=160)
print("\nSaved", path)
