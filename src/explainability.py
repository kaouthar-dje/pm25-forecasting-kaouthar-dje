# Part 3, step 2: permutation importance, ranking stability and local explanations (section 6.7)
# the models are not saved by the training, so they are fitted again with the settings of hyperparameters.csv
import itertools
import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from config import *
from features import ALL_FEATURES, CALENDAR_FEATURES, S5P_FEATURES
from models import ProphetRegressor
from test_evaluation import compute_metrics

MODEL = "prophet_pm25"
N_REPEATS = 10
SCHEMES = {"temporal": "temporal", "spatial": "spatial", "standard": "random_diagnostic"}
REGRESSORS = [c for c in ALL_FEATURES if c not in CALENDAR_FEATURES]
# "date" drives the trend and the yearly season together, so it is permuted as one feature
FEATURES = REGRESSORS + ["date"]


def load_settings():
    hp = pd.read_csv(os.path.join(GROUP_RESULTS_DIR, "hyperparameters.csv"), dtype={"value": str})
    names = ["changepoint_prior_scale", "seasonality_prior_scale", "seasonality_mode", "k_regressors"]

    def pick(fold, rank):
        s = hp[(hp.cv_fold == fold) & (hp.config_rank == rank) & hp.hyperparameter.isin(names)]
        d = dict(zip(s.hyperparameter, s.value))
        for n in names[:2]:
            d[n] = float(d[n])
        return d

    configs = {rank: pick(-1, rank) for rank in (1, 2, 3)}
    nested = {fold: pick(fold, 1) for fold in range(5)}  # temporal CV: settings of each fold
    return configs, nested


def fit_model(df, train_ids, params, k):
    k = 5 if k is None else (None if k == "all" else int(k))
    regs = [] if k == 0 else REGRESSORS
    params = {n: v for n, v in params.items() if n != "k_regressors"}
    model = ProphetRegressor(regressors=list(regs), s5p_cols=[c for c in S5P_FEATURES if c in regs],
                             k_regressors=None if k == 0 else k, **params)
    train = df.loc[train_ids]
    model.fit(train, train[TARGET].to_numpy())
    model.model_.uncertainty_samples = 0  # same predictions, much faster
    return model


def permutation_importance(model, X):
    # increase of the error when one feature is shuffled inside the validation rows
    y = X[TARGET].to_numpy()
    base = compute_metrics(y, model.predict(X))
    rng = np.random.default_rng(SEED)
    rows = []
    for f in FEATURES:
        used = f == "date" or f in model.used_regressors_
        d_rmse, d_mae = np.zeros(N_REPEATS), np.zeros(N_REPEATS)  # unused feature: exactly 0
        if used:
            for i in range(N_REPEATS):
                Xp = X.copy()
                Xp[f] = X[f].to_numpy()[rng.permutation(len(X))]
                s = compute_metrics(y, model.predict(Xp))
                d_rmse[i], d_mae[i] = s["rmse"] - base["rmse"], s["mae"] - base["mae"]
        rows.append({"feature": f, "used_by_model": used, "base_rmse": base["rmse"],
                     "importance_rmse": d_rmse.mean(), "importance_rmse_std": d_rmse.std(ddof=1),
                     "importance_mae": d_mae.mean()})
    out = pd.DataFrame(rows)
    out["rank"] = out.importance_rmse.rank(ascending=False, method="min").astype(int)
    return out


def compare(a, b):
    # a, b: importance indexed by feature
    a, b = a.reindex(FEATURES), b.reindex(FEATURES)
    res = {"spearman_rho": spearmanr(a, b).statistic}
    for k in (3, 5):
        # only features with a positive importance can be in the top k
        ta, tb = (set(s[s > 1e-9].nlargest(k).index) for s in (a, b))
        res[f"jaccard_top{k}"] = len(ta & tb) / len(ta | tb) if ta | tb else np.nan
    res["rho_above_0.8"] = bool(res["spearman_rho"] > 0.8)
    res["top5_above_60pct"] = bool(res["jaccard_top5"] > 0.6)
    return res


def stability(imp):
    ref = imp[imp.analysis == "cv"]
    rows = []

    def add(comparison, scheme, x, y, a, b):
        rows.append({"model_id": MODEL, "comparison": comparison, "cv_scheme": scheme, "item_a": x, "item_b": y,
                     **compare(a, b)})

    for scheme, g in ref.groupby("cv_scheme"):  # across folds
        folds = {i: s.set_index("feature").importance_rmse for i, s in g.groupby("cv_fold")}
        for i, j in itertools.combinations(folds, 2):
            add("folds", scheme, f"fold{i}", f"fold{j}", folds[i], folds[j])
    mean = ref.groupby(["cv_scheme", "feature"]).importance_rmse.mean()  # across schemes
    for a, b in itertools.combinations(SCHEMES.values(), 2):
        add("schemes", "all", a, b, mean[a], mean[b])
    # across the top-3 configurations (the only "models" of group G13), all with k=5 on temporal folds
    top = imp[imp.analysis == "config"].groupby(["config_rank", "feature"]).importance_rmse.mean()
    for a, b in itertools.combinations((1, 2, 3), 2):
        add("top3_configs", "temporal", f"rank{a}", f"rank{b}", top[a], top[b])
    return pd.DataFrame(rows)


def importance_to_spec(imp):
    # column names of the shared CSV specification, extra columns kept at the end
    s = pd.DataFrame({"model_id": imp.model_id, "model_group": imp.model_group, "cv_repetition": 0,
                      "cv_fold": imp.cv_fold, "method": "permutation", "is_mandatory": True, "feature": imp.feature,
                      "importance": imp.importance_rmse, "rank": imp["rank"]})
    extra = ["analysis", "cv_scheme", "config_rank", "used_by_model", "base_rmse", "importance_rmse_std", "importance_mae"]
    return pd.concat([s, imp[extra]], axis=1)


def stability_to_spec(stab):
    config = stab.comparison == "top3_configs"
    note = stab.cv_scheme + ": " + stab.item_a + " vs " + stab.item_b
    s = pd.DataFrame({"model_group": "G13",
                      "model_a": np.where(config, stab.model_id + " " + stab.item_a, stab.model_id),
                      "model_b": np.where(config, stab.model_id + " " + stab.item_b, stab.model_id),
                      "comparison_axis": stab.comparison.map({"folds": "across_folds", "schemes": "across_schemes",
                                                              "top3_configs": "across_models"}),
                      "spearman_rho": stab.spearman_rho, "jaccard_top5": stab.jaccard_top5,
                      "rho_threshold_met": stab["rho_above_0.8"], "jaccard_threshold_met": stab.top5_above_60pct,
                      "notes": note})
    return pd.concat([s, stab[["cv_scheme", "item_a", "item_b", "jaccard_top3"]]], axis=1)


def local_cases(df, meta, configs):
    test = df.loc[meta["test"]]
    dev_ids = df.index[df["date"] <= pd.Timestamp(meta["dev_end"])]
    models = {r: fit_model(df, dev_ids, configs[r], 5) for r in (1, 2, 3)}
    preds = {r: pd.Series(m.predict(test), index=test.index) for r, m in models.items()}
    err = (preds[1] - test[TARGET]).abs()
    y = test[TARGET]
    cases = {}
    for name, mask in (("low (<10)", y < 10), ("medium (10-25)", (y >= 10) & (y < 25)),
                       ("high (25-50)", (y >= 25) & (y <= 50)), ("extreme (>50)", y > 50)):
        e = err[mask]
        cases[name] = (e - e.median()).abs().idxmin()  # a typical case: median error of its level
    cases["largest error"] = err.idxmax()

    best = models[1]
    X = test.loc[list(cases.values())]
    comp = best.model_.predict(best._design(X).reset_index(drop=True))
    order = np.argsort(X["date"].to_numpy(), kind="stable")  # prophet returns rows sorted by date
    comp.index = X.index[order]
    rows = []
    for name, i in cases.items():
        row = {"case": name, "row_id": i, "date": test.at[i, "date"].date(), "station": test.at[i, "sensor_name"],
               "observed": y[i], **{f"pred_rank{r}": preds[r][i] for r in (1, 2, 3)},
               "error_rank1": preds[1][i] - y[i], "trend": comp.at[i, "trend"]}
        # multiplicative mode: a component is a fraction of the trend, converted here to µg/m3
        row["contrib_yearly"] = comp.at[i, "trend"] * comp.at[i, "yearly"]
        for f in best.used_regressors_:
            if f in comp.columns:
                row[f"value_{f}"] = test.at[i, f]
                row[f"contrib_{f}"] = comp.at[i, "trend"] * comp.at[i, f]
        rows.append(row)
    return pd.DataFrame(rows)


def run_explainability():
    t0 = time.perf_counter()
    df = pd.read_csv(FEATURES_PATH, parse_dates=["date"]).set_index("row_id", drop=False)
    folds = {}
    for s in SCHEMES:
        with open(os.path.join(FOLDS_DIR, f"folds_{s}.json"), encoding="utf-8") as fh:
            folds[s] = json.load(fh)
    configs, nested = load_settings()
    tables = []

    def one(analysis, scheme, f, params, k, rank):
        i = f["fold"] - 1
        model = fit_model(df, f["train"], params, k)
        t = permutation_importance(model, df.loc[f["val"]])
        tables.append(t.assign(model_id=MODEL, model_group="G13", analysis=analysis, cv_scheme=SCHEMES[scheme],
                               cv_fold=i, config_rank=rank))
        print("  %-6s %-8s fold %d config %d: RMSE %.3f" % (analysis, scheme, i, rank, t.base_rmse[0]), flush=True)

    for s in SCHEMES:
        for f in folds[s]["folds"]:
            p = nested[f["fold"] - 1] if s == "temporal" else configs[1]
            one("cv", s, f, p, p.get("k_regressors"), 1)
    for rank in (1, 2, 3):
        for f in folds["temporal"]["folds"]:
            one("config", "temporal", f, configs[rank], 5, rank)

    imp = pd.concat(tables, ignore_index=True)
    importance_to_spec(imp).to_csv(os.path.join(GROUP_RESULTS_DIR, "feature_importance.csv"), index=False, encoding="utf-8")
    stab = stability(imp)
    stability_to_spec(stab).to_csv(os.path.join(GROUP_RESULTS_DIR, "ranking_stability.csv"), index=False, encoding="utf-8")
    cases = local_cases(df, folds["temporal"], configs)
    cases.to_csv(os.path.join(GROUP_RESULTS_DIR, "local_cases.csv"), index=False, encoding="utf-8")

    mean = imp[imp.analysis == "cv"].groupby(["feature", "cv_scheme"]).importance_rmse.mean().unstack()
    top = mean.loc[mean.max(axis=1).sort_values(ascending=False).head(8).index]
    ax = top.iloc[::-1].plot.barh(figsize=(8, 5))
    ax.set_xlabel("increase of RMSE when shuffled (µg/m³)")
    ax.set_title("Permutation importance (mean over 5 folds)")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_FIG_DIR, "permutation_importance.png"), dpi=120)
    plt.close()

    print("\nMEAN IMPORTANCE\n", top.round(3).to_string())
    print("\nSTABILITY (mean)\n", stab.groupby(["comparison", "cv_scheme"])[
        ["spearman_rho", "jaccard_top3", "jaccard_top5"]].mean().round(2).to_string())
    print("\nLOCAL CASES\n", cases.T.to_string())
    print("\nRuntime: %.0f s" % (time.perf_counter() - t0))