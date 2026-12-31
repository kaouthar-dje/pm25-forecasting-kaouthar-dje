#%% evaluation helpers (6.3, 6.4, 7.2)
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from config import SEED

METRICS = ["rmse", "mae", "r2", "mape"]
MAPE_MIN_Y = 1.0   # MAPE only on days with PM2.5 >= 1 µg/m³ because near zero values make it explode


def compute_metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    m = y >= MAPE_MIN_Y
    return {"rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "mae": float(mean_absolute_error(y, pred)),
            "r2": float(r2_score(y, pred)) if len(y) > 1 else np.nan,
            "mape": float(100 * np.mean(np.abs((y[m] - pred[m]) / y[m]))) if m.any() else np.nan}


def bootstrap_ci(values, n_boot=2000, seed=SEED, alpha=0.05):
    """95 % percentile bootstrap ci of the mean of `values` (fold scores, or per-row errors)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def bootstrap_metric_ci(y, pred, metric="rmse", n_boot=2000, seed=SEED):
    """ci of a metric on one held-out set (e.g. the final test), resampling rows."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    vals = [compute_metrics(y[i], pred[i])[metric] for i in idx]
    return float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))


def summarize_folds(fold_scores):
    """fold_scores: list of dicts {metric: value}. returns {metric: (mean, std, ci_lo, ci_hi, cv)}."""
    out = {}
    for m in METRICS:
        v = np.array([f[m] for f in fold_scores], float)
        mean, std = float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if len(v) > 1 else np.nan
        lo, hi = bootstrap_ci(v)
        out[m] = (mean, std, lo, hi, std / mean if mean else np.nan)
    return out
