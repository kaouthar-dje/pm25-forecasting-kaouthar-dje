# Part 3 evaluation code: metrics (RMSE, MAE, R2, MAPE), confidence intervals
# and statistical tests (Wilcoxon, permutation, Holm) for Prophet vs persistence
import itertools
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, rankdata
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from config import SEED, GROUP_RESULTS_DIR, BINOME_ID

PRACTICAL = 0.05  # a difference matters if it is at least 5 % of the mean PM2.5

A, B = "prophet_pm25", "persistence_baseline"
N_BOOT, N_PERM = 10000, 10000

METRICS = ["rmse", "mae", "r2", "mape"]
MAPE_MIN_Y = 1.0  # mape only on days with pm2.5 >= 1, near zero values make it explode


def compute_metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    m = y >= MAPE_MIN_Y
    return {"rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred)) if len(y) > 1 else np.nan,
            "mape": float(100 * np.mean(np.abs((y[m] - pred[m]) / y[m]))) if m.any() else np.nan}


def bootstrap_ci(values, n_boot=N_BOOT, seed=SEED, alpha=0.05):
    # 95 % percentile bootstrap ci of the mean of `values` (fold scores, or per-row errors)
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def bootstrap_metric_ci(y, pred, metric="rmse", n_boot=N_BOOT, seed=SEED):
    # ci of a metric on one held-out set (e.g. the final test), resampling rows
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    vals = [compute_metrics(y[i], pred[i])[metric] for i in idx]
    return float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))


def summarize_folds(fold_scores):
    # fold_scores: list of dicts {metric: value}. returns {metric: (mean, std, ci_lo, ci_hi, cv)}
    out = {}
    for m in METRICS:
        v = np.array([f[m] for f in fold_scores], float)
        mean, std = float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if len(v) > 1 else np.nan
        lo, hi = bootstrap_ci(v)
        out[m] = (mean, std, lo, hi, std / mean if mean else np.nan)
    return out


# ---------- statistical tests ----------
def score(y, p, metric):
    e = p - y
    return np.sqrt(np.mean(e ** 2)) if metric == "rmse" else np.mean(np.abs(e))


def paired_table(part):
    # one row per observation, one prediction column per model (checks the pairing)
    t = part.pivot(index=["cv_fold", "row_id"], columns="model_id", values="pred")
    assert not t.isna().any().any(), "models were not scored on the same rows"
    info = part[part["model_id"] == A].set_index(["cv_fold", "row_id"])[["pm25", "date", "id"]]
    return t.join(info).reset_index()


def effect_sizes(d):
    d = d[d != 0]
    n = len(d)
    ranks = rankdata(np.abs(d))
    w_plus = ranks[d > 0].sum()
    z = (w_plus - n * (n + 1) / 4) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    rank_biserial = (2 * w_plus - ranks.sum()) / ranks.sum()
    return abs(z) / np.sqrt(n), rank_biserial


def boot_ci(d, rng):
    m = rng.choice(d, (N_BOOT, len(d))).mean(axis=1)
    return np.quantile(m, [0.025, 0.975])


def optimism_gaps(pred):
    # section 6.4.1: random K-fold score minus temporal / spatial score (mean of the fold scores)
    rows = []
    val = pred[pred.dataset_split == "validation"]
    for model in (A, B):
        for metric in ("rmse", "mae"):
            folds = {s: g.groupby("cv_fold").apply(lambda f: score(f.pm25, f.pred, metric), include_groups=False).to_numpy()
                     for s, g in val[val.model_id == model].groupby("cv_scheme")}
            r = folds["random_diagnostic"]
            for other in ("temporal", "spatial"):
                o = folds[other]
                rng = np.random.default_rng(SEED)  # folds differ between schemes, so resampled independently
                boot = rng.choice(r, (N_BOOT, len(r))).mean(axis=1) - rng.choice(o, (N_BOOT, len(o))).mean(axis=1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append({"analysis": "optimism_gap_" + other, "cv_scheme": "random_minus_" + other, "metric": metric,
                             "unit": "fold", "n_pairs": len(r), "model_a": model, "model_b": model,
                             "score_a": r.mean(), "score_b": o.mean(), "mean_diff": r.mean() - o.mean(),
                             "ci_lower": lo, "ci_upper": hi, "rel_diff_pct": 100 * (r.mean() - o.mean()) / o.mean()})
    return rows


def to_spec(out, mean_pm25):
    # column names of the shared CSV specification, extra columns kept at the end
    cv, gap = out.analysis == "cv_folds", out.analysis.str.startswith("optimism")
    block, station = out.analysis.str.endswith("_blocks"), out.analysis == "test_stations_exploratory"
    s = pd.DataFrame({"model_id": out.model_a, "model_group": "G13",
                      "comparison_id": ["G13.%02d" % i for i in range(1, len(out) + 1)], "binome_id": BINOME_ID,
                      "model_a": out.model_a, "model_b": out.model_b, "metric": out.metric,
                      "is_primary_metric": out.metric == "rmse"})
    s["comparison_type"] = np.select([cv | station, block, gap], ["paired_wilcoxon", "permutation", out.analysis], "")
    s["horizon_step"], s["train_size"] = 1, 1.0
    s["mean_a"], s["mean_b"], s["delta"] = out.score_a, out.score_b, out.mean_diff
    s["delta_ci_lower"], s["delta_ci_upper"] = out.ci_lower, out.ci_upper
    s["effect_size_type"] = np.where(out.effect_r.notna(), "wilcoxon_r", "")
    s["effect_size"] = out.effect_r
    s["p_value"] = out.p_wilcoxon.where(~block, out.p_permutation)
    s["p_value_corrected"] = out.p_holm
    s["correction_method"] = np.where(cv, "holm", np.where(gap, "", "none"))
    s["test_used"] = np.where(cv | station, "wilcoxon", np.where(block, "permutation", ""))
    s["n_permutations"] = pd.array([32 if c else (N_PERM if b else None) for c, b in zip(cv, block)], dtype="Int64")
    s["bootstrap_n"] = N_BOOT
    s["significant"] = pd.array([bool(p < 0.05) if c else None for c, p in zip(cv, out.p_holm)], dtype="boolean")
    s["practically_relevant"] = out.mean_diff.abs() >= PRACTICAL * mean_pm25
    s["practically_relevant_threshold"] = PRACTICAL
    s["is_baseline_comparison"] = out.model_a != out.model_b
    s["plateau_reached"] = pd.array([None] * len(out), dtype="boolean")
    s["notes"] = np.select([cv, block, station, gap],
                           ["5 folds: smallest possible two-sided p is 0.0625",
                            "resampled by blocks, p not corrected", "exploratory, p not corrected",
                            "random K-fold minus the other scheme, no test"], "")
    extra = ["analysis", "cv_scheme", "unit", "n_pairs", "rel_diff_pct", "wins_a", "p_permutation", "rank_biserial"]
    return pd.concat([s, out[extra]], axis=1)


def run_statistical_tests():
    """reads predictions.csv (no retraining) and writes comparisons.csv"""
    pred = pd.read_csv(os.path.join(GROUP_RESULTS_DIR, "predictions.csv"), parse_dates=["date"])
    rows = []
    # 1) cross-validation: 5 paired fold scores per scheme. difference < 0 means Prophet is better
    for metric in ("rmse", "mae"):
        for scheme in ("temporal", "spatial", "random_diagnostic"):
            t = paired_table(pred[(pred.cv_scheme == scheme) & (pred.dataset_split == "validation")])
            folds = [g for _, g in t.groupby("cv_fold")]
            a = np.array([score(g.pm25, g[A], metric) for g in folds])
            b = np.array([score(g.pm25, g[B], metric) for g in folds])
            d = a - b
            signs = np.array(list(itertools.product([-1, 1], repeat=len(d))))  # exact: all 32 sign flips
            p_perm = np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12)
            lo, hi = boot_ci(d, np.random.default_rng(SEED))
            r, rb = effect_sizes(d)
            rows.append({"analysis": "cv_folds", "cv_scheme": scheme, "metric": metric, "unit": "fold", "n_pairs": len(d),
                         "model_a": A, "model_b": B, "score_a": a.mean(), "score_b": b.mean(), "mean_diff": d.mean(),
                         "ci_lower": lo, "ci_upper": hi, "rel_diff_pct": 100 * d.mean() / b.mean(),
                         "wins_a": int((d < 0).sum()), "p_wilcoxon": wilcoxon(a, b).pvalue,
                         "p_permutation": p_perm, "effect_r": r, "rank_biserial": rb})

    # 2) final test: one split, so rows are resampled in whole blocks (dependence within a day / month)
    t = paired_table(pred[pred.dataset_split == "test"])
    t["day"], t["month"] = t.date, t.date.dt.to_period("M")
    for block in ("day", "month"):
        for metric in ("rmse", "mae"):
            err = lambda m: (t[m] - t.pm25) ** 2 if metric == "rmse" else (t[m] - t.pm25).abs()
            g = pd.DataFrame({"a": err(A), "b": err(B), "k": t[block]}).groupby("k")
            sa, sb, n = g.a.sum().to_numpy(), g.b.sum().to_numpy(), g.size().to_numpy()
            fin = (lambda x: np.sqrt(x)) if metric == "rmse" else (lambda x: x)
            diff = lambda x, y, c: fin(x / c) - fin(y / c)
            rng = np.random.default_rng(SEED)
            obs = diff(sa.sum(), sb.sum(), n.sum())
            i = rng.integers(0, len(n), (N_BOOT, len(n)))
            lo, hi = np.quantile(diff(sa[i].sum(1), sb[i].sum(1), n[i].sum(1)), [0.025, 0.975])
            swap = rng.random((N_PERM, len(n))) < 0.5  # swap the two models inside a block
            perm = diff(np.where(swap, sb, sa).sum(1), np.where(swap, sa, sb).sum(1), n.sum())
            p = (1 + np.sum(np.abs(perm) >= abs(obs))) / (N_PERM + 1)
            sc_a, sc_b = score(t.pm25, t[A], metric), score(t.pm25, t[B], metric)
            rows.append({"analysis": f"test_{block}_blocks", "cv_scheme": "temporal_test", "metric": metric, "unit": block,
                         "n_pairs": len(n), "model_a": A, "model_b": B, "score_a": sc_a, "score_b": sc_b,
                         "mean_diff": obs, "ci_lower": lo, "ci_upper": hi, "rel_diff_pct": 100 * obs / sc_b,
                         "p_permutation": p})

    # 3) exploratory: per-station scores on the test period
    for metric in ("rmse", "mae"):
        st = [g for _, g in t.groupby("id") if len(g) >= 30]
        a = np.array([score(g.pm25, g[A], metric) for g in st])
        b = np.array([score(g.pm25, g[B], metric) for g in st])
        d = a - b
        lo, hi = boot_ci(d, np.random.default_rng(SEED))
        r, rb = effect_sizes(d)
        rows.append({"analysis": "test_stations_exploratory", "cv_scheme": "temporal_test", "metric": metric,
                     "unit": "station", "n_pairs": len(d), "model_a": A, "model_b": B, "score_a": a.mean(),
                     "score_b": b.mean(), "mean_diff": d.mean(), "ci_lower": lo, "ci_upper": hi,
                     "rel_diff_pct": 100 * d.mean() / b.mean(), "wins_a": int((d < 0).sum()),
                     "p_wilcoxon": wilcoxon(a, b).pvalue, "effect_r": r, "rank_biserial": rb})

    rows += optimism_gaps(pred)
    out = pd.DataFrame(rows)
    # Holm-Bonferroni over the three CV schemes, separately for RMSE (primary) and MAE (secondary)
    out["p_holm"] = np.nan
    for metric in ("rmse", "mae"):
        s = out[(out.analysis == "cv_folds") & (out.metric == metric)].p_wilcoxon.sort_values()
        adj = np.minimum(1, np.maximum.accumulate(s.to_numpy() * np.arange(len(s), 0, -1)))
        out.loc[s.index, "p_holm"] = adj
    once = pred[(pred.model_id == A) & pred.dataset_split.isin(["validation", "test"])]
    out = to_spec(out, once.drop_duplicates("row_id").pm25.mean())
    out.to_csv(os.path.join(GROUP_RESULTS_DIR, "comparisons.csv"), index=False, encoding="utf-8")
    pd.set_option("display.width", 250)
    return out
