# this is for part 2 
#%% model training, validation, test and evaluation for the prophet model
# protocol sections covered: reproducibility, CV protocols, fair comparison + cost,
# partition robustness, training-set size, spatial / future generalization,
# hyperparameter optimisation, final test evaluation.

import argparse
import hashlib
import itertools
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

from config import *
from evaluation import METRICS, compute_metrics, bootstrap_ci, bootstrap_metric_ci, summarize_folds
from features import ALL_FEATURES, CALENDAR_FEATURES, PM25_HISTORY, S5P_FEATURES
from prophet_model import ProphetRegressor, PersistenceBaseline

parser = argparse.ArgumentParser()
parser.add_argument("--quick", action="store_true", help="4 configurations only (pipeline check)")
parser.add_argument("--n-jobs", type=int, default=1, help="folds fitted in parallel")
parser.add_argument("--max-trials", type=int, default=50, help="HP budget (6.5)")
args = parser.parse_args()
np.random.seed(SEED)
RUN_START = datetime.now()


# 1. data, folds, features
df = pd.read_csv(FEATURES_PATH, parse_dates=["date"])
df = df.set_index("row_id", drop=False)
folds = {}
for scheme in ("temporal", "spatial", "standard"):
    with open(os.path.join(FOLDS_DIR, f"folds_{scheme}.json"), encoding="utf-8") as fh:
        folds[scheme] = json.load(fh)
meta = folds["temporal"]
DEV_END = pd.Timestamp(meta["dev_end"])
TEST_IDS = list(meta["test"])                          # final test partition saved by splits.py
for scheme, body in folds.items():                     # folds index row_id of data_features.csv
    missing = {i for f in body["folds"] for i in f["train"] + f["val"]} - set(df.index)
    assert not missing, f"{scheme}: {len(missing)} fold row_ids absent from data_features.csv - rerun Part 1"
assert not set(TEST_IDS) - set(df.index), "test row_ids absent from data_features.csv - rerun Part 1"

# candidate regressors: the day-ahead features from part 1 (all known by day t-1).
# excluded: ids and coordinates, same-day aod/sentinel-5p/weather,
# and doy_sin/cos (prophet already models yearly seasonality).
# preprocessing matches part 1 and is learned on training folds only:
# median imputation, sentinel-5p missing flags, then f-test selection.
# prophet scales the regressors itself. the number to keep (k) is chosen in section 3b.
REGRESSORS = [c for c in ALL_FEATURES if c in df.columns and c not in CALENDAR_FEATURES]
S5P_COLS = [c for c in S5P_FEATURES if c in REGRESSORS]
K_REGRESSORS = None      # set in section 3b
assert TARGET not in REGRESSORS and all(("pm25" not in c) or ("lag" in c or "roll" in c) for c in REGRESSORS)
assert not set(PREDICTORS) & set(REGRESSORS), "same-day predictors must not be inputs (day-ahead)"
has_lag = "pm25_lag1" in df.columns
assert has_lag, "pm25_lag1 missing: the ACF gate disabled lag features - persistence baseline needs it"
print("Rows: %d | candidate regressors: %d (+%d missing flags)" % (len(df), len(REGRESSORS), len(S5P_COLS)))

# weekly seasonality only if the decision gate supported it (median station ACF at lag 7 >= 0.3)
WEEKLY = False # part 1 decision gate: lag-7 ACF 0.19 < 0.3 -> no weekly cycle
dev_rows = df[df["date"] <= DEV_END]
acf7 = float(np.nanmedian([g.set_index("date")[TARGET].asfreq("D").pipe(lambda x: x.corr(x.shift(7)))
                           for _, g in dev_rows.groupby("id")]))
WEEKLY = bool(acf7 >= 0.3)
print("Median station ACF lag-7 (development only) = %.3f -> weekly seasonality %s" % (acf7, "ON" if WEEKLY else "OFF"))


# tuning data: the last 20 % of each temporal training fold is the inner validation block
inner = []
for f in folds["temporal"]["folds"]:
    d = df.loc[f["train"], "date"]
    cut = d.quantile(0.8)
    inner.append({"fold": f["fold"], "train": d.index[d < cut - pd.Timedelta(days=GAP_DAYS)].tolist(),
                  "val": d.index[d >= cut].tolist()})
folds["inner"] = {"folds": inner}

# 2. search space: predefined, never data-dependent
SEARCH_SPACE = {"changepoint_prior_scale": [0.001, 0.01, 0.1, 0.5, 1.0],
                "seasonality_prior_scale": [0.01, 0.1, 1.0, 10.0],
                "seasonality_mode": ["additive", "multiplicative"]}
KEY_PARAMS = ["changepoint_prior_scale", "seasonality_prior_scale"]   # varied +-1 step for robustness
GRID = [dict(zip(SEARCH_SPACE, v)) for v in itertools.product(*SEARCH_SPACE.values())]
if args.quick:
    CONFIGS = GRID[:4]
elif len(GRID) <= args.max_trials:
    CONFIGS = GRID     # 40 combinations <= budget of 50: random search covers the whole grid
else:
    rng = np.random.default_rng(SEED)
    CONFIGS = [GRID[i] for i in sorted(rng.choice(len(GRID), args.max_trials, replace=False))]
SEARCH_STRATEGY = "random (budget >= grid size -> exhaustive)" if len(CONFIGS) == len(GRID) else "random"
print("Search: %d configurations x %d temporal folds" % (len(CONFIGS), len(folds["temporal"]["folds"])))


def prophet_factory(params, k="selected"):
    """k = number of regressors kept by the F-test in each training fold (0 = no regressor,
    none = all candidates, "selected" = the value chosen in section 3b)."""
    k = K_REGRESSORS if k == "selected" else k
    regs = [] if k == 0 else REGRESSORS
    return lambda: ProphetRegressor(regressors=list(regs), s5p_cols=[c for c in S5P_COLS if c in regs],
                                    k_regressors=None if k == 0 else k, weekly_seasonality=WEEKLY, **params)


def baseline_factory():
    return PersistenceBaseline("pm25_lag1")


# 3. fold runner
def fit_one(factory, train_ids, val_ids):
    tr, va = df.loc[train_ids], df.loc[val_ids]
    model = factory()
    t0 = time.perf_counter(); model.fit(tr, tr[TARGET].to_numpy()); fit_t = time.perf_counter() - t0
    t0 = time.perf_counter(); pred = model.predict(va); inf_t = time.perf_counter() - t0
    return {"scores": compute_metrics(va[TARGET], pred), "pred": pred, "val_ids": list(val_ids),
            "fit_time": fit_t, "inference_time": inf_t, "n_pred": len(va), "n_train": len(tr),
            "n_parameters": model.n_parameters(), "model_size_mb": model.model_size_mb(),
            "n_features": len(getattr(model, "used_regressors_", [])),
            "regressors_used": ";".join(getattr(model, "used_regressors_", []))}


_cache = {}
def run_cv(key, factory, scheme):
    """fits one model on every fold of `scheme` (in parallel). cached by (key, scheme)."""
    if (key, scheme) not in _cache:
        fl = folds[scheme]["folds"]
        t0 = time.perf_counter()
        res = Parallel(n_jobs=args.n_jobs)(delayed(fit_one)(factory, f["train"], f["val"]) for f in fl)
        for f, r in zip(fl, res):
            r["fold"] = f["fold"] - 1          # schema: folds numbered 0-4
        _cache[(key, scheme)] = {"folds": res, "wall_time": time.perf_counter() - t0}
    return _cache[(key, scheme)]


def mean_rmse(run):
    return float(np.mean([r["scores"]["rmse"] for r in run["folds"]]))


def cfg_key(p, k="selected"):
    k = K_REGRESSORS if k == "selected" else k
    return f"prophet|k={k}|" + "|".join(f"{n}={p[n]}" for n in SEARCH_SPACE)


# 3b. choose how many regressors to keep 
# try k = 0 (trend + yearly only), 5, 10, 20 and all, with default prophet settings,
# on the inner folds and before tuning.
# pick the lowest rmse, or the fewest regressors within 1% of it.
K_START = datetime.now()
PROPHET_DEFAULT = {"changepoint_prior_scale": 0.05, "seasonality_prior_scale": 10.0, "seasonality_mode": "additive"}
K_OPTIONS = [0, 5, 10, 20, None]
print("\nNumber of regressors (Prophet default settings, temporal CV):")
k_rows, k_runs = [], {}
for k in K_OPTIONS:
    run = run_cv(cfg_key(PROPHET_DEFAULT, k), prophet_factory(PROPHET_DEFAULT, k), "inner")
    k_runs[k] = run
    k_rows.append({"k_regressors": "all" if k is None else k, "n_used": run["folds"][0]["n_features"],
                   "mean_rmse": mean_rmse(run), "std_rmse": float(np.std([r["scores"]["rmse"] for r in run["folds"]], ddof=1)),
                   "mean_mae": float(np.mean([r["scores"]["mae"] for r in run["folds"]]))})
    print("  k = %-4s -> RMSE %.3f" % (k_rows[-1]["k_regressors"], k_rows[-1]["mean_rmse"]), flush=True)
k_df = pd.DataFrame(k_rows)
best_k_rmse = k_df["mean_rmse"].min()
ok = k_df[k_df["mean_rmse"] <= 1.01 * best_k_rmse].sort_values("n_used")
K_REGRESSORS = K_OPTIONS[int(ok.index[0])]
k_df["selected"] = k_df.index == ok.index[0]
k_df.to_csv(os.path.join(GROUP_RESULTS_DIR, "regressor_count_check.csv"), index=False, encoding="utf-8")
K_END = datetime.now()
print("Number of regressors kept per fold: %s (exogenous predictors %s)"
      % ("all" if K_REGRESSORS is None else K_REGRESSORS, "NOT supported" if K_REGRESSORS == 0 else "supported"))


# 4. hyperparameter search on the inner blocks of the training folds only
experiments = []
def log_experiment(model_id, description, fold_file, start, params, notes="", n_trials=1, regressors=None):
    experiments.append({"model_id": model_id, "description": description, "params": params,
                        "regressors": REGRESSORS if regressors is None else regressors,
                        "fold_file": fold_file, "start_time": start, "end_time": datetime.now(),
                        "n_trials": n_trials, "notes": notes})

experiments.append({"model_id": MODEL_ID, "description": "number of regressors check (k = 0/5/10/20/all), Prophet default settings, temporal CV",
                    "params": PROPHET_DEFAULT, "regressors": REGRESSORS, "fold_file": "folds_temporal.json",
                    "start_time": K_START, "end_time": K_END, "n_trials": len(K_OPTIONS),
                    "notes": "selected k = %s" % ("all" if K_REGRESSORS is None else K_REGRESSORS)})
t_search, start = time.perf_counter(), datetime.now()
search = []
for i, p in enumerate(CONFIGS, 1):
    run = run_cv(cfg_key(p), prophet_factory(p), "inner")
    search.append({**p, "mean_rmse": mean_rmse(run),
                   "std_rmse": float(np.std([r["scores"]["rmse"] for r in run["folds"]], ddof=1))})
    print("  [%2d/%d] %s -> RMSE %.3f" % (i, len(CONFIGS), p, search[-1]["mean_rmse"]), flush=True)
SEARCH_TIME = time.perf_counter() - t_search
search_df = pd.DataFrame(search).sort_values("mean_rmse").reset_index(drop=True)
search_df["rank"] = np.arange(1, len(search_df) + 1)
search_df.to_csv(os.path.join(GROUP_RESULTS_DIR, "hp_search_prophet.csv"), index=False, encoding="utf-8")
TOP3 = [{k: r[k] for k in SEARCH_SPACE} for _, r in search_df.head(3).iterrows()]
log_experiment(MODEL_ID, "Prophet HP search (G13 space), temporal CV", "folds_temporal.json", start,
               {"search_space": SEARCH_SPACE}, n_trials=len(CONFIGS))
print("\nSearch done in %.0f s. Top-3:\n%s" % (SEARCH_TIME, search_df.head(3).to_string(index=False)))

# 5. robustness of the top-3: each key parameter one grid step up / down
ROBUST_TOL = 0.05     # "stable" if every neighbour changes mean RMSE by <= 5 %
robustness = []
for rank, p in enumerate(TOP3, 1):
    ref = mean_rmse(run_cv(cfg_key(p), prophet_factory(p), "inner"))
    for k in KEY_PARAMS:
        grid_vals = SEARCH_SPACE[k]; j = grid_vals.index(p[k])
        for direction, jj in (("hp_down", j - 1), ("hp_up", j + 1)):
            if not 0 <= jj < len(grid_vals):
                continue
            q = {**p, k: grid_vals[jj]}
            r = mean_rmse(run_cv(cfg_key(q), prophet_factory(q), "inner"))
            robustness.append({"config_rank": rank, "param": k, "variant": direction, "value": grid_vals[jj],
                               "ref_rmse": ref, "rmse": r, "delta": r - ref, "rel_delta": (r - ref) / ref})
rob_df = pd.DataFrame(robustness)
verdict = {}
for rank in (1, 2, 3)[:len(TOP3)]:
    sub = rob_df[rob_df["config_rank"] == rank]
    worst = float(sub["rel_delta"].abs().max()) if len(sub) else 0.0
    verdict[rank] = ("stable" if worst <= ROBUST_TOL else "sensitive") + " (max |dRMSE| = %.1f%%)" % (100 * worst)
print("\nRobustness verdicts:", verdict)

# selected = rank 1 (lowest mean inner RMSE)
BEST = TOP3[0]
best_key = cfg_key(BEST)

# 6. evaluation of the selected config on all schemes + references
evals = {}   # (model_id, scheme) -> run

# nested temporal evaluation: each outer fold uses only its own inner block to choose k and the settings
nested, nested_choice = [], []
for i, f in enumerate(folds["temporal"]["folds"]):
    scores_k = [k_runs[k]["folds"][i]["scores"]["rmse"] for k in K_OPTIONS]
    ok_k = [j for j, v in enumerate(scores_k) if v <= 1.01 * min(scores_k)]
    k_i = K_OPTIONS[min(ok_k, key=lambda j: k_runs[K_OPTIONS[j]]["folds"][i]["n_features"])]
    best_i = min(CONFIGS, key=lambda p: run_cv(cfg_key(p, k_i), prophet_factory(p, k_i), "inner")["folds"][i]["scores"]["rmse"])
    r = fit_one(prophet_factory(best_i, k_i), f["train"], f["val"]); r["fold"] = i
    nested.append(r); nested_choice.append({"k_regressors": "all" if k_i is None else k_i, **best_i})
    print("  outer fold %d: k=%s %s -> RMSE %.3f" % (i, k_i, best_i, r["scores"]["rmse"]), flush=True)
for scheme in ("temporal", "spatial", "standard"):
    start = datetime.now()
    evals[(MODEL_ID, scheme)] = {"folds": nested} if scheme == "temporal" else run_cv(best_key, prophet_factory(BEST), scheme)
    log_experiment(MODEL_ID, f"Prophet selected config, {scheme} CV", f"folds_{scheme}.json", start, BEST)
    evals[("persistence_baseline", scheme)] = run_cv("baseline", baseline_factory, scheme)

for (mid, scheme), run in evals.items():
    s = summarize_folds([r["scores"] for r in run["folds"]])
    print("%-22s %-9s RMSE %.3f ± %.3f  MAE %.3f  R2 %.3f" % (mid, scheme, s["rmse"][0], s["rmse"][1], s["mae"][0], s["r2"][0]))

# 7. effect of training set size
# validation is always fold 5's block. we train on the latest x% of dates before it (1-day gap)
# so only the amount of training data changes
FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]
dev = df[df["date"] <= DEV_END]
last_fold = folds["temporal"]["folds"][-1]
val_ids = list(last_fold["val"])
val_start = df.loc[val_ids, "date"].min()
pool_dates = np.sort(dev.loc[dev["date"] < val_start - pd.Timedelta(days=GAP_DAYS), "date"].unique())
trainsize = []
start = datetime.now()
ts_jobs = []
for frac in FRACTIONS:
    keep = pool_dates[-int(np.ceil(len(pool_dates) * frac)):]
    tr_ids = dev.index[dev["date"].isin(keep)].tolist()
    ts_jobs.append((frac, tr_ids, keep))
for mid, fac in ((MODEL_ID, prophet_factory(BEST)), ("persistence_baseline", baseline_factory)):
    res = Parallel(n_jobs=args.n_jobs)(delayed(fit_one)(fac, tr, val_ids) for _, tr, _ in ts_jobs)
    for (frac, tr, keep), r in zip(ts_jobs, res):
        r["fold"] = len(folds["temporal"]["folds"]) - 1
        trainsize.append({"model_id": mid, "train_size": frac, "n_train": len(tr),
                          "train_start": pd.Timestamp(keep[0]).date(), "run": r, **r["scores"]})
ts_df = pd.DataFrame([{k: v for k, v in t.items() if k != "run"} for t in trainsize])
p_ts = ts_df[ts_df["model_id"] == MODEL_ID].sort_values("train_size").reset_index(drop=True)
# plateau: first size after which the next increase improves RMSE by < 5 %
plateau = None
for i in range(len(p_ts) - 1):
    best_later = p_ts.loc[i + 1:, "rmse"].min()
    if (p_ts.loc[i, "rmse"] - best_later) / p_ts.loc[i, "rmse"] < 0.05:
        plateau = float(p_ts.loc[i, "train_size"]); break
log_experiment(MODEL_ID, "training-set size sensitivity (10-100 %)", "folds_temporal.json (fold 5 validation block)", start, BEST,
               notes=f"validation from {val_start.date()}; plateau at {plateau}")
print("\nTraining-size sensitivity:\n", ts_df.round(3).to_string(index=False), "\nPlateau at:", plateau)

# 8. final test (untouched): refit on the whole development period
start = datetime.now()
dev_ids, test_ids = df.index[df["date"] <= DEV_END].tolist(), TEST_IDS
final = {}
for mid, fac in ((MODEL_ID, prophet_factory(BEST)), ("persistence_baseline", baseline_factory)):
    r = fit_one(fac, dev_ids, test_ids); r["fold"] = -1
    final[mid] = r
log_experiment(MODEL_ID, "final test: refit on development period, predict future test period",
               "folds_temporal.json (test row ids)", start, BEST)
test = df.loc[test_ids, ["row_id", "date", "id", "sensor_name", "latitude", "longitude", TARGET]].copy()
test["pred"] = final[MODEL_ID]["pred"]
test["pred_baseline"] = final["persistence_baseline"]["pred"]
test["error"] = test["pred"] - test[TARGET]
test["sq"], test["abs"] = test["error"] ** 2, test["error"].abs()
test["sq_baseline"] = (test["pred_baseline"] - test[TARGET]) ** 2
test["month"] = test["date"].dt.to_period("M").astype(str)
monthly = test.groupby("month").agg(n=("sq", "size"), mse=("sq", "mean"), mse_baseline=("sq_baseline", "mean"),
                                    mean_pm25=(TARGET, "mean"))
monthly["rmse"], monthly["rmse_baseline"] = np.sqrt(monthly.pop("mse")), np.sqrt(monthly.pop("mse_baseline"))
station_test = test.groupby(["id", "sensor_name"]).agg(n=("sq", "size"), mse=("sq", "mean"), mae=("abs", "mean"),
                                                        bias=("error", "mean"), latitude=("latitude", "first"),
                                                        longitude=("longitude", "first")).reset_index()
station_test["rmse"] = np.sqrt(station_test.pop("mse"))
# error by PM2.5 level checks how badly extreme episodes are predicted
test["pm25_level"] = pd.cut(test[TARGET], [0, 10, 25, 50, np.inf], labels=["<10", "10-25", "25-50", ">50"])
by_level = test.groupby("pm25_level", observed=False).agg(n=("sq", "size"), mse=("sq", "mean"), bias=("error", "mean"))
by_level["rmse"] = np.sqrt(by_level.pop("mse"))
monthly.to_csv(os.path.join(GROUP_RESULTS_DIR, "test_monthly_rmse.csv"), encoding="utf-8")
station_test.to_csv(os.path.join(GROUP_RESULTS_DIR, "test_station_errors.csv"), index=False, encoding="utf-8")
by_level.to_csv(os.path.join(GROUP_RESULTS_DIR, "test_errors_by_pm25_level.csv"), encoding="utf-8")
print("\nFINAL TEST:", {k: round(v, 3) for k, v in final[MODEL_ID]["scores"].items()},
      "| baseline:", {k: round(v, 3) for k, v in final["persistence_baseline"]["scores"].items()})
print("Monthly test RMSE:\n", monthly.round(2))

# spatial CV: station-level errors
sp_rows = []
for r in evals[(MODEL_ID, "spatial")]["folds"]:
    v = df.loc[r["val_ids"]]
    sp_rows.append(pd.DataFrame({"fold": r["fold"], "id": v["id"].to_numpy(), "sensor_name": v["sensor_name"].to_numpy(),
                                 "latitude": v["latitude"].to_numpy(), "longitude": v["longitude"].to_numpy(),
                                 "err": r["pred"] - v[TARGET].to_numpy()}))
sp = pd.concat(sp_rows)
sp["sq"] = sp["err"] ** 2
station_spatial = (sp.groupby(["fold", "id", "sensor_name", "latitude", "longitude"])
                     .agg(n=("sq", "size"), mse=("sq", "mean"), bias=("err", "mean")).reset_index())
station_spatial["rmse"] = np.sqrt(station_spatial.pop("mse"))
station_spatial.to_csv(os.path.join(GROUP_RESULTS_DIR, "spatial_station_errors.csv"), index=False, encoding="utf-8")


# spatial CV without past PM2.5: places that has no monitor
NO_HIST = [c for c in REGRESSORS if c not in PM25_HISTORY]
def no_history_factory():
    return ProphetRegressor(regressors=[] if K_REGRESSORS == 0 else list(NO_HIST),
                            s5p_cols=[] if K_REGRESSORS == 0 else [c for c in S5P_COLS if c in NO_HIST],
                            k_regressors=K_REGRESSORS or None, weekly_seasonality=WEEKLY, **BEST)
no_hist = run_cv("no_history", no_history_factory, "spatial")
print("Spatial CV without past PM2.5: RMSE %.3f" % mean_rmse(no_hist))


# 9. CSV deliverables
HARDWARE = "%s; %d CPU" % (platform.processor() or platform.machine(), os.cpu_count() or 0)
try:
    HARDWARE += "; %.0f GB RAM" % (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9)
except (AttributeError, ValueError, OSError):
    pass
SCHEME_NAME = {"temporal": "temporal", "spatial": "spatial", "standard": "random_diagnostic"}
PURPOSE = {"temporal": "selection", "spatial": "generalization", "standard": "diagnostic"}
FAMILY_OF = {MODEL_ID: "time_series", "persistence_baseline": "baseline"}
FOLD_FILE = {"temporal": "folds_temporal.json", "spatial": "folds_spatial.json", "standard": "folds_standard.json"}

rows = []
def add_rows(model_id, scheme, run_folds, split="validation", train_size=1.0, config_rank=np.nan,
             variant="reference", delta=np.nan, search_time=np.nan, notes="", fold_file=None, add_global=True):
    base = {"model_id": model_id, "model_group": MODEL_GROUP, "model_family": FAMILY_OF.get(model_id, "time_series"),
            "dataset_split": split, "cv_scheme": SCHEME_NAME.get(scheme, scheme), "cv_purpose": PURPOSE.get(scheme, "selection"),
            "cv_repetition": 0, "train_size": train_size, "horizon_step": HORIZON_DAYS, "config_rank": config_rank,
            "robustness_variant": variant, "delta_vs_reference": delta, "random_state": SEED, "seed_group": "",
            "search_time_sec": search_time, "hardware": HARDWARE, "fold_file": fold_file or FOLD_FILE.get(scheme, ""),
            "notes": notes}
    for r in run_folds:
        origin = df.loc[r["val_ids"], "date"].min()
        for m in METRICS:
            rows.append({**base, "cv_fold": r["fold"], "niveau": "fold", "metric": m, "is_primary": m == "rmse",
                         "value": r["scores"][m], "std": np.nan, "ci_lower": np.nan, "ci_upper": np.nan,
                         "n_samples": r["n_pred"], "forecast_origin": origin.date(),
                         "fit_time_sec": r["fit_time"], "inference_time_sec": r["inference_time"],
                         "model_size_mb": r["model_size_mb"], "n_parameters": r["n_parameters"],
                         "n_trees": np.nan, "n_features": r["n_features"]})
    if add_global and len(run_folds) > 1:
        summ = summarize_folds([r["scores"] for r in run_folds])
        for m in METRICS:
            mean, std, lo, hi, _ = summ[m]
            rows.append({**base, "cv_fold": -1, "niveau": "global", "metric": m, "is_primary": m == "rmse",
                         "value": mean, "std": std, "ci_lower": lo, "ci_upper": hi,
                         "n_samples": int(sum(r["n_pred"] for r in run_folds)), "forecast_origin": "",
                         "fit_time_sec": float(np.mean([r["fit_time"] for r in run_folds])),
                         "inference_time_sec": float(np.mean([r["inference_time"] for r in run_folds])),
                         "model_size_mb": float(np.mean([r["model_size_mb"] for r in run_folds])),
                         "n_parameters": run_folds[0]["n_parameters"], "n_trees": np.nan,
                         "n_features": run_folds[0]["n_features"]})

params_note = lambda p: "; ".join(f"{k}={v}" for k, v in p.items())
# selected config on the three schemes and references
for (mid, scheme), run in evals.items():
    note = params_note(BEST) if mid != "persistence_baseline" else "pm25(t+1) = pm25(t)"
    if mid == MODEL_ID:
        note += "; mean fit time per fold, inference on n_samples rows"
    add_rows(mid, scheme, run["folds"], config_rank=1 if mid == MODEL_ID else np.nan,
             search_time=SEARCH_TIME if (mid == MODEL_ID and scheme == "temporal") else np.nan, notes=note)
# bootstrap ci of each spatial fold (resampling the validation rows of that fold)
for r in evals[(MODEL_ID, "spatial")]["folds"]:
    y_true = df.loc[r["val_ids"], TARGET]
    for m in METRICS:
        lo, hi = bootstrap_metric_ci(y_true, r["pred"], m)
        for row in rows:
            if (row["model_id"] == MODEL_ID and row["cv_scheme"] == "spatial" and row["niveau"] == "fold"
                    and row["cv_fold"] == r["fold"] and row["metric"] == m):
                row.update(ci_lower=lo, ci_upper=hi)
# top-2 and top-3 (temporal) + robustness neighbours
for rank, p in enumerate(TOP3[1:], 2):
    add_rows(MODEL_ID, "temporal", run_cv(cfg_key(p), prophet_factory(p), "temporal")["folds"],
             config_rank=rank, notes=params_note(p))
for _, rb in rob_df.iterrows():
    p = {**TOP3[int(rb["config_rank"]) - 1], rb["param"]: rb["value"]}
    add_rows(MODEL_ID, "temporal", run_cv(cfg_key(p), prophet_factory(p), "temporal")["folds"],
             config_rank=int(rb["config_rank"]), variant=rb["variant"], delta=rb["delta"],
             notes="%s -> %s; %s" % (rb["param"], rb["value"], params_note(p)))
# 3b: number-of-regressors check
for k, run in k_runs.items():
    add_rows(MODEL_ID, "inner", run["folds"], variant="regressor_count",
             notes="k_regressors=%s; Prophet default settings %s" % ("all" if k is None else k, params_note(PROPHET_DEFAULT)))
add_rows(MODEL_ID, "spatial", no_hist["folds"], variant="no_pm25_history",
         notes="past PM2.5 removed; " + params_note(BEST))
# training-size sensitivity
for t in trainsize:
    add_rows(t["model_id"], "temporal", [t["run"]], train_size=t["train_size"], add_global=False,
             fold_file="folds_temporal.json (fold 5 validation block)",
             notes="train from %s; plateau(prophet)=%s" % (t["train_start"], plateau))
# final test (bootstrap ci over test rows)
for mid, r in final.items():
    add_rows(mid, "temporal", [r], split="test", add_global=False, fold_file="folds_temporal.json (test row ids)",
             notes="refit on full development period")
    for m in METRICS:
        lo, hi = bootstrap_metric_ci(df.loc[r["val_ids"], TARGET], r["pred"], m)
        for row in rows[-len(METRICS):]:
            if row["metric"] == m:
                row.update(ci_lower=lo, ci_upper=hi, cv_purpose="generalization", niveau="global")

results = pd.DataFrame(rows)
# baseline value + MASE (MAE / persistence MAE on the same rows)
key = ["dataset_split", "cv_scheme", "cv_fold", "niveau", "metric", "train_size"]
bl = (results[(results["model_id"] == "persistence_baseline") & (results["robustness_variant"] == "reference")]
      [key + ["value"]].rename(columns={"value": "baseline_metric_value"}).drop_duplicates(key))
results = results.merge(bl, on=key, how="left")
mase = results[results["metric"] == "mae"].copy()
mase["metric"], mase["is_primary"] = "mase", False
mase["value"] = mase["value"] / mase["baseline_metric_value"]
mase[["std", "ci_lower", "ci_upper"]] = np.nan
mase["baseline_metric_value"] = 1.0
results = pd.concat([results, mase], ignore_index=True)

RESULTS_COLUMNS = ["model_id", "model_group", "model_family", "dataset_split", "cv_scheme", "cv_purpose",
                   "cv_repetition", "cv_fold", "niveau", "metric", "is_primary", "value", "std", "ci_lower",
                   "ci_upper", "n_samples", "train_size", "horizon_step", "forecast_origin",
                   "baseline_metric_value", "config_rank", "robustness_variant", "delta_vs_reference",
                   "random_state", "seed_group", "fit_time_sec", "search_time_sec", "inference_time_sec",
                   "model_size_mb", "n_parameters", "n_trees", "hardware", "n_features", "fold_file", "notes"]
results[RESULTS_COLUMNS].to_csv(os.path.join(GROUP_RESULTS_DIR, "results.csv"), index=False, encoding="utf-8")

# random K-fold RMSE. temporal / spatial RMSE (negative = random is optimistic)
g = {s: mean_rmse(evals[(MODEL_ID, s)]) for s in ("temporal", "spatial", "standard")}
optimism = {"random_minus_temporal": g["standard"] - g["temporal"], "random_minus_spatial": g["standard"] - g["spatial"]}
print("\nOptimism gaps (RMSE):", {k: round(v, 3) for k, v in optimism.items()})

# hyperparameters.csv
hp_rows = []
for rank, p in enumerate(TOP3, 1):
    extra = {"inner_rmse_mean": "%.4f" % search_df.loc[rank - 1, "mean_rmse"],
             "inner_rmse_std": "%.4f" % search_df.loc[rank - 1, "std_rmse"],
             "robustness_verdict": verdict.get(rank, ""), "search_strategy": SEARCH_STRATEGY,
             "n_trials": str(len(CONFIGS)), "yearly_seasonality": "True",
             "weekly_seasonality": str(WEEKLY), "daily_seasonality": "False",
             "n_candidate_regressors": str(len(REGRESSORS)),
             "regressor_selection": "none (no regressor)" if K_REGRESSORS == 0 else
                                    f"f_test_k{'all' if K_REGRESSORS is None else K_REGRESSORS} (per training fold, section 3b)",
             "horizon": str(HORIZON_DAYS)}
    for name, val in {**p, **extra}.items():
        hp_rows.append({"model_id": MODEL_ID, "model_group": MODEL_GROUP, "cv_repetition": 0, "cv_fold": -1,
                        "config_rank": rank, "is_selected": rank == 1, "hyperparameter": name, "value": str(val)})
for i, choice in enumerate(nested_choice):
    for name, val in choice.items():
        hp_rows.append({"model_id": MODEL_ID, "model_group": MODEL_GROUP, "cv_repetition": 0, "cv_fold": i,
                        "config_rank": 1, "is_selected": True, "hyperparameter": name, "value": str(val)})
pd.DataFrame(hp_rows).to_csv(os.path.join(GROUP_RESULTS_DIR, "hyperparameters.csv"), index=False, encoding="utf-8")

# experiments.csv
def _version(mod):
    try:
        return __import__(mod).__version__
    except Exception:
        return "n/a"
LIBS = json.dumps({m: _version(m) for m in ("numpy", "pandas", "sklearn", "scipy", "statsmodels", "prophet", "cmdstanpy", "joblib")})
try:
    GIT = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=PROJECT_DIR).stdout.strip() or "n/a"
except Exception:
    GIT = "n/a"
exp_rows = []
for e in experiments:
    cfg = json.dumps({"model": e["model_id"], "params": e["params"], "regressors": e["regressors"], "weekly": WEEKLY}, sort_keys=True, default=str)
    exp_rows.append({"model_id": e["model_id"], "model_group": MODEL_GROUP, "description": e["description"],
                     "pipeline_hash": hashlib.sha1(cfg.encode()).hexdigest()[:12], "library_versions": LIBS,
                     "python_version": platform.python_version(), "hardware": HARDWARE,
                     "search_strategy": SEARCH_STRATEGY, "n_trials": e["n_trials"], "search_space_id": "G13_v1",
                     "fold_file": e["fold_file"], "start_time": e["start_time"].isoformat(timespec="seconds"),
                     "end_time": e["end_time"].isoformat(timespec="seconds"), "git_commit": GIT,
                     "notes": (e["notes"] + "; seed=%d; regressors=%d" % (SEED, len(e["regressors"]))).strip("; ")})
pd.DataFrame(exp_rows).to_csv(os.path.join(GROUP_RESULTS_DIR, "experiments.csv"), index=False, encoding="utf-8")

# regressors kept in each fold
reg_rows = [{"model_id": mid, "cv_scheme": SCHEME_NAME[scheme], "cv_fold": r["fold"], "regressors": r["regressors_used"]}
            for (mid, scheme), run in evals.items() if mid == MODEL_ID for r in run["folds"]]
reg_rows.append({"model_id": MODEL_ID, "cv_scheme": "final_test", "cv_fold": -1, "regressors": final[MODEL_ID]["regressors_used"]})
pd.DataFrame(reg_rows).to_csv(os.path.join(GROUP_RESULTS_DIR, "prophet_regressors_by_fold.csv"), index=False, encoding="utf-8")

# predictions.csv: every validation/test prediction
pred_rows = []
for (mid, scheme), run in evals.items():
    for r in run["folds"]:
        pred_rows.append(pd.DataFrame({"model_id": mid, "cv_scheme": SCHEME_NAME[scheme], "dataset_split": "validation",
                                       "cv_fold": r["fold"], "row_id": r["val_ids"], "pred": r["pred"]}))
for mid, r in final.items():
    pred_rows.append(pd.DataFrame({"model_id": mid, "cv_scheme": "temporal", "dataset_split": "test",
                                   "cv_fold": -1, "row_id": r["val_ids"], "pred": r["pred"]}))
preds = pd.concat(pred_rows, ignore_index=True)
preds = preds.merge(df[["row_id", "date", "id", "sensor_name", TARGET]].reset_index(drop=True), on="row_id", how="left")
preds.to_csv(os.path.join(GROUP_RESULTS_DIR, "predictions.csv"), index=False, encoding="utf-8")


# 10. figures
def savefig(fig, name):
    fig.savefig(os.path.join(MODEL_FIG_DIR, name + ".png"), dpi=120, bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
for mid, lab in ((MODEL_ID, "Prophet (selected)"), ("persistence_baseline", "Persistence")):
    s = ts_df[ts_df["model_id"] == mid].sort_values("train_size")
    ax.plot(100 * s["train_size"], s["rmse"], marker="o", label=lab)
if plateau is not None:
    ax.axvline(100 * plateau, ls="--", color="grey", label="plateau (<5 % gain)")
ax.set_xlabel("training data used (% of development, most recent)"); ax.set_ylabel("RMSE (µg/m³)")
ax.set_title("RMSE vs training-set size"); ax.legend(); savefig(fig, "rmse_vs_train_size")

fig, ax = plt.subplots(figsize=(11, 4))
x = np.arange(len(monthly))
ax.bar(x - 0.2, monthly["rmse"], 0.4, label="Prophet"); ax.bar(x + 0.2, monthly["rmse_baseline"], 0.4, label="Persistence")
ax.set_xticks(x, monthly.index, rotation=90, fontsize=8); ax.set_ylabel("RMSE (µg/m³)")
ax.set_title("Final test - monthly RMSE"); ax.legend(); savefig(fig, "test_monthly_rmse")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
lim = float(np.nanquantile(test[TARGET], 0.995))
ax[0].scatter(test[TARGET], test["pred"], s=4, alpha=0.3); ax[0].plot([0, lim], [0, lim], "r--")
ax[0].set_xlim(0, lim); ax[0].set_ylim(0, lim); ax[0].set_xlabel("observed"); ax[0].set_ylabel("predicted")
ax[0].set_title("Final test - observed vs predicted")
daily = test.groupby("date")[[TARGET, "pred"]].mean()
ax[1].plot(daily.index, daily[TARGET], lw=0.8, label="observed (station mean)")
ax[1].plot(daily.index, daily["pred"], lw=0.8, label="predicted (station mean)")
ax[1].set_title("Final test - daily mean over stations"); ax[1].legend(); ax[1].tick_params(axis="x", rotation=45)
savefig(fig, "test_obs_vs_pred")

fig, ax = plt.subplots(figsize=(7, 6))
st = station_spatial.groupby(["id", "latitude", "longitude"])["rmse"].mean().reset_index()
sc = ax.scatter(st["longitude"], st["latitude"], c=st["rmse"], cmap="viridis", s=40, edgecolor="k")
plt.colorbar(sc, ax=ax, label="RMSE (µg/m³) when the station is unseen")
ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_title("Spatial CV - station-level error")
savefig(fig, "spatial_station_rmse_map")

fig, ax = plt.subplots(figsize=(7, 4))
labels, data = [], []
for (mid, scheme), run in evals.items():
    labels.append(f"{mid.replace('_pm25', '')}\n{SCHEME_NAME[scheme]}"); data.append([r["scores"]["rmse"] for r in run["folds"]])
ax.boxplot(data); ax.set_xticks(range(1, len(labels) + 1), labels, rotation=45, fontsize=7)
ax.set_ylabel("fold RMSE (µg/m³)"); ax.set_title("Fold-level RMSE by model and scheme"); savefig(fig, "fold_rmse_by_scheme")


# 11. short summary for the report
def fmt(mid, scheme):
    s = summarize_folds([r["scores"] for r in evals[(mid, scheme)]["folds"]])
    return "%.2f ± %.2f [%.2f, %.2f] | MAE %.2f | R² %.3f" % (s["rmse"][0], s["rmse"][1], s["rmse"][2], s["rmse"][3], s["mae"][0], s["r2"][0])
lines = [f"# {MODEL_ID} ({MODEL_GROUP}) - modelling summary", "",
         f"Run: {RUN_START:%Y-%m-%d %H:%M} | {HARDWARE} | candidate regressors: {len(REGRESSORS)}, kept per fold: {'all' if K_REGRESSORS is None else K_REGRESSORS} | weekly seasonality: {WEEKLY}", "",
         f"Regressors kept on the final fit: {final[MODEL_ID]['regressors_used']}", "",
         "Number of regressors (section 3b): " + "; ".join("k=%s RMSE %.3f" % (r.k_regressors, r.mean_rmse) for r in k_df.itertuples()),
         f"Selected config: {params_note(BEST)} (search: {SEARCH_STRATEGY}, {len(CONFIGS)} configs, {SEARCH_TIME:.0f} s)",
         f"Robustness: " + "; ".join(f"rank {k}: {v}" for k, v in verdict.items()), "",
         "## CV RMSE (mean ± std [95% bootstrap CI over 5 folds])"]
for (mid, scheme) in evals:
    lines.append(f"- {mid} / {SCHEME_NAME[scheme]}: {fmt(mid, scheme)}")
fs, fb = final[MODEL_ID]["scores"], final["persistence_baseline"]["scores"]
has = df.loc[TEST_IDS, "pm25_lag1"].notna().to_numpy()
y_test = df.loc[TEST_IDS, TARGET].to_numpy()
rmse_lag = {m: compute_metrics(y_test[has], final[m]["pred"][has])["rmse"] for m in final}
lines += ["", f"Spatial CV without past PM2.5: RMSE {mean_rmse(no_hist):.2f}",
          f"Test rows with yesterday's PM2.5 ({has.sum()} of {len(has)}): Prophet RMSE {rmse_lag[MODEL_ID]:.2f}, "
          f"persistence {rmse_lag['persistence_baseline']:.2f}"]
lines += ["", f"Optimism gaps: random - temporal = {optimism['random_minus_temporal']:.2f}; "
              f"random - spatial = {optimism['random_minus_spatial']:.2f} µg/m³",
          f"Training-size plateau: {plateau}", "",
          "## Final test (future period, refit on all development data)",
          f"- Prophet: RMSE {fs['rmse']:.2f} | MAE {fs['mae']:.2f} | R² {fs['r2']:.3f} | MAPE {fs['mape']:.1f}%",
          f"- Persistence: RMSE {fb['rmse']:.2f} | MAE {fb['mae']:.2f} | R² {fb['r2']:.3f}",
          f"- Errors by PM2.5 level:\n{by_level.round(2).to_string()}"]
with open(os.path.join(GROUP_RESULTS_DIR, "summary_modelling.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n" + "\n".join(lines))
print("\nAll outputs in", GROUP_RESULTS_DIR, "and", MODEL_FIG_DIR)
