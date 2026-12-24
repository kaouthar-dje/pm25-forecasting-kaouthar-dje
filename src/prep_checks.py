#%% preprocessing checks

import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from config import *
from features import ALL_FEATURES, S5P_FEATURES

df = pd.read_csv(FEATURES_PATH, parse_dates=["date"]).set_index("row_id", drop=False)
with open(os.path.join(FOLDS_DIR, "folds_temporal.json"), encoding="utf-8") as fh:
    FOLDS = json.load(fh)["folds"]
FEATURES = [c for c in ALL_FEATURES if c in df.columns]
S5P = [c for c in S5P_FEATURES if c in FEATURES]
assert TARGET not in FEATURES, "target can never be an input"
print("Candidate features: %d (all past-only, day-ahead) | S5P columns with a missing flag: %d"
      % (len(FEATURES), len(S5P)))

K_SELECT = 10   # number of features kept by the F-test in this check 


def preprocessing_pipeline():
    """the preprocessing of section 5.3 as one scikit-learn pipeline (fit on training data only):
    median imputation + missing flag for NO2/CO/O3 (5.3.1), RobustScaler (5.3.2, robust to the
    PM2.5-related extremes), F-test selection of the K_SELECT best features (5.3.2)."""
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                          ("scale", RobustScaler())]), FEATURES),
        ("s5p_missing", MissingIndicator(features="all"), S5P)])
    return Pipeline([("prep", prep), ("select", SelectKBest(f_regression, k=K_SELECT))])


def scores(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    hi = y > 25                                        # high-pollution days
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p)),
            "rmse_gt25": float(np.sqrt(mean_squared_error(y[hi], p[hi]))) if hi.any() else np.nan}


#%% 5.3.1 + 5.3.2: the preprocessing pipeline fitted on each training fold
print("\n[5.3.1 / 5.3.2] preprocessing pipeline fitted on each TRAINING fold")
sel_rows = []
for f in FOLDS:
    tr, va = df.loc[f["train"]], df.loc[f["val"]]
    pipe = preprocessing_pipeline().fit(tr[FEATURES], tr[TARGET])
    Xva = pipe.transform(va[FEATURES])                         # validation is only transformed and never fitted on
    imp = pipe.named_steps["prep"].named_transformers_["num"].named_steps["impute"]
    medians = dict(zip(FEATURES, imp.statistics_))
    names = [n.split("__")[-1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    chosen = [names[i] for i in pipe.named_steps["select"].get_support(indices=True)]
    print("  fold %d | train %6d rows -> val %5d rows | imputation medians from train: NO2_lag1=%.2e, AOD_lag1=%.3f"
          " | %d features selected: %s" % (f["fold"], len(tr), Xva.shape[0], medians["NO2_lag1"],
                                           medians["AOD_lag1"], len(chosen), ", ".join(chosen)))
    sel_rows.append({"fold": f["fold"], "n_train": len(tr), "n_val": len(va), "n_selected": len(chosen),
                     "selected": chosen})

sets = [set(r["selected"]) for r in sel_rows]
freq = pd.Series([c for s in sets for c in s]).value_counts()
jac = np.mean([len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]])
print("\nHow often each feature is selected (out of %d folds):\n%s" % (len(FOLDS), freq.to_string()))
print("Stability of the selection (mean Jaccard between folds): %.2f" % jac)

#%% 5.3.3 : compare with vs without outlier treatment on the same validation data
# to compare mae/rmse/r², we use an untuned HistGradientBoosting (seed 42) as a measuring tool
# thresholds are learned on each training fold and only the training target is changed.
# validation data is never changed
def iqr_bounds(y):
    q1, q3 = np.percentile(y, [25, 75]); return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)

def trim(tr):
    lo, hi = iqr_bounds(tr[TARGET]); return tr[(tr[TARGET] >= lo) & (tr[TARGET] <= hi)]

def winsorize(tr):
    lo, hi = iqr_bounds(tr[TARGET]); return tr.assign(**{TARGET: tr[TARGET].clip(lo, hi)})

def reference_model():
    return Pipeline([("prep", ColumnTransformer([("num", "passthrough", FEATURES),      # native NaN handling
                                                 ("s5p_missing", MissingIndicator(features="all"), S5P)])),
                     ("model", HistGradientBoostingRegressor(random_state=SEED))])

print("\n[5.3.3] outlier treatment of the training target (same validation data for every variant)")
rows = []
for f in FOLDS:   # # baseline: predict each day with the previous day's pm2.5, no training
    tr, va = df.loc[f["train"]], df.loc[f["val"]]
    rows.append({"variant": "persistence (context)", "fold": f["fold"],
                 **scores(va[TARGET], va["pm25_lag1"].fillna(tr[TARGET].median()))})
for name, tf in (("no_treatment", None), ("iqr_trimming", trim), ("iqr_winsorizing", winsorize)):
    for f in FOLDS:
        tr, va = df.loc[f["train"]], df.loc[f["val"]]
        tr = tf(tr) if tf else tr
        pred = reference_model().fit(tr[FEATURES], tr[TARGET]).predict(va[FEATURES])
        rows.append({"variant": name, "fold": f["fold"], **scores(va[TARGET], pred)})
out = (pd.DataFrame(rows).groupby("variant", sort=False)
         .agg(rmse=("rmse", "mean"), rmse_std=("rmse", "std"), mae=("mae", "mean"), r2=("r2", "mean"),
              rmse_gt25=("rmse_gt25", "mean")))
print(out.round(3).to_string())

#%% figure
fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.2, 1]})
ax[0].barh(freq.index, freq.values, color="C0")
ax[0].invert_yaxis(); ax[0].set_xlim(0, len(FOLDS)); ax[0].set_xlabel("number of training folds where it is selected")
ax[0].set_title("5.3.2 - F-test selection (k=%d) on each training fold" % K_SELECT); ax[0].tick_params(axis="y", labelsize=8)
x = np.arange(len(out)); w = 0.38
ax[1].bar(x - w / 2, out["rmse"], w, yerr=out["rmse_std"], label="RMSE, all days")
ax[1].bar(x + w / 2, out["rmse_gt25"], w, label="RMSE, days > 25 µg/m³")
ax[1].set_xticks(x); ax[1].set_xticklabels(out.index, rotation=15, fontsize=8)
ax[1].set_ylabel("µg/m³ (mean over 5 temporal folds)"); ax[1].set_title("5.3.3 - outlier treatment (same validation data)")
ax[1].legend()
plt.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "prep_checks_selection_outliers.png"), dpi=120, bbox_inches="tight")
plt.close(fig)

#%% decisions
# keep a treatment only if it cuts rmse by more than 1% and doesn't hurt
# high-pollution days (> 25 µg/m³). if not, leave the real extremes in.
decision = "no_treatment"
for name in ("iqr_trimming", "iqr_winsorizing"):
    if (out.loc[name, "rmse"] < 0.99 * out.loc["no_treatment", "rmse"]
            and out.loc[name, "rmse_gt25"] <= out.loc["no_treatment", "rmse_gt25"]
            and out.loc[name, "rmse"] < out.loc[decision, "rmse"]):
        decision = name
print("\nDECISIONS (development period only):")
print(" - imputation: median of the training fold + missing flag for NO2/CO/O3 (no forward fill)")
print(" - scaling: RobustScaler inside the pipeline, fitted on the training fold")
print(" - features always selected (%d/%d folds): %s"
      % (len(FOLDS), len(FOLDS), ", ".join(freq[freq == len(FOLDS)].index)))
print(" - outliers: RMSE no_treatment %.3f | trimming %.3f | winsorizing %.3f"
      % tuple(out.loc[n, "rmse"] for n in ("no_treatment", "iqr_trimming", "iqr_winsorizing")))
print("   RMSE on days > 25 µg/m³: no_treatment %.3f | trimming %.3f | winsorizing %.3f"
      % tuple(out.loc[n, "rmse_gt25"] for n in ("no_treatment", "iqr_trimming", "iqr_winsorizing")))
print("   -> decision: %s" % decision)
