
# Part 3, step 3: ablation study (section 8) applied to our model, Prophet
# delta_rmse = RMSE(variant) - RMSE(full), same folds, seeds and settings.
# positive = the removed part helped

import json
import os
import time

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import *
from features import S5P_FEATURES, PM25_HISTORY
from explainability import load_settings, REGRESSORS, SCHEMES
from models import ProphetRegressor
from test_evaluation import compute_metrics


# ---------------------------------------------------------
# Feature families: columns removed from candidate regressors
# ---------------------------------------------------------

MET = [
    c for c in REGRESSORS
    if c.startswith(("temperature", "pressure", "wind"))
]

AOD = [
    c for c in REGRESSORS
    if c.startswith("AOD")
]

# Lag and rolling features
LAG_ROLL = [
    c for c in REGRESSORS
    if c in PM25_HISTORY
    or c.endswith(("_lag2", "_lag3"))
    or any(x in c for x in ("roll", "diff", "rate", "since"))
]


# ---------------------------------------------------------
# Ablation variants
# ---------------------------------------------------------

FEATURE_VARIANTS = {
    "full": {},
    "no_AOD": {"drop": AOD},
    "no_gases": {"drop": S5P_FEATURES},
    "no_meteorology": {"drop": MET},
    "no_calendar": {"yearly": False},
    "no_lag_rolling": {"drop": LAG_ROLL},
    "no_pm25_history": {"drop": PM25_HISTORY},
}


PREPROCESSING_VARIANTS = {
    "no_missing_indicators": {"flags": False},

    # log1p on the target AND on the PM2.5 history. logging the target only
    # is unstable here (raw PM2.5 inputs in an exponentiated model, RMSE explodes)
    "log1p_target_and_history": {
        "log": True,
        "log_history": True
    }
}



# ---------------------------------------------------------
# Select variants according to validation scheme
# ---------------------------------------------------------

def plan(scheme):

    # Temporal: all variants
    # Spatial: feature families
    # Random: full model only

    if scheme == "temporal":
        return {
            **FEATURE_VARIANTS,
            **PREPROCESSING_VARIANTS
        }

    return FEATURE_VARIANTS if scheme == "spatial" else {"full": {}}


# ---------------------------------------------------------
# Run one fold
# ---------------------------------------------------------

def run_fold(
    df,
    fold,
    params,
    drop=(),
    yearly=True,
    flags=True,
    log=False,
    log_history=False
):

    k = params.get("k_regressors")

    k = (
        5 if k is None
        else (None if k == "all" else int(k))
    )

    regs = (
        []
        if k == 0
        else [c for c in REGRESSORS if c not in drop]
    )

    model = ProphetRegressor(
        regressors=regs,
        s5p_cols=[
            c for c in S5P_FEATURES if c in regs
        ] if flags else [],
        k_regressors=None if k == 0 else k,
        yearly_seasonality=yearly,
        **{
            n: v for n, v in params.items()
            if n != "k_regressors"
        }
    )

    train = df.loc[fold["train"]]
    val = df.loc[fold["val"]]

    y = train[TARGET].to_numpy()

    # Apply log transformation to PM2.5 history if requested
    if log_history:

        train = train.copy()
        val = val.copy()

        for c in PM25_HISTORY:
            train[c] = np.log1p(train[c])
            val[c] = np.log1p(val[c])

    # Fit model
    model.fit(
        train,
        np.log1p(y) if log else y
    )

    model.model_.uncertainty_samples = 0

    # Predict
    pred = model.predict(val)

    # Return predictions to the original PM2.5 scale
    if log:
        pred = np.expm1(pred)

    # Evaluate predictions in µg/m³
    return (
        compute_metrics(val[TARGET].to_numpy(), pred),
        model.used_regressors_
    )


# ---------------------------------------------------------
# Run all folds for one validation scheme
# ---------------------------------------------------------

def fold_rows(scheme):

    df = pd.read_csv(
        FEATURES_PATH,
        parse_dates=["date"]
    ).set_index("row_id", drop=False)

    with open(
        os.path.join(FOLDS_DIR, f"folds_{scheme}.json"),
        encoding="utf-8"
    ) as fh:

        folds = json.load(fh)["folds"]

    configs, nested = load_settings()

    rows = []

    for variant, options in plan(scheme).items():

        for f in folds:

            i = f["fold"] - 1

            params = (
                nested[i]
                if scheme == "temporal"
                else configs[1]
            )

            scores, used = run_fold(
                df,
                f,
                params,
                **options
            )

            rows.append({
                "cv_scheme": SCHEMES[scheme],
                "variant": variant,
                "cv_fold": i,
                "rmse": scores["rmse"],
                "mae": scores["mae"],
                "r2": scores["r2"],
                "regressors_used": ";".join(used)
            })

        print(
            "  %-8s %-22s done" % (scheme, variant),
            flush=True
        )

    return rows


def to_spec(out):
    # long format of the shared CSV specification: one row per variant, fold and metric
    names = {"no_AOD": "remove_AOD", "no_gases": "remove_NO2_CO_O3", "no_meteorology": "remove_meteo",
             "no_calendar": "remove_calendar", "no_lag_rolling": "remove_lags_rolling",
             "no_pm25_history": "remove_pm25_history", "no_missing_indicators": "without_missing_indicator",
             "log1p_target_and_history": "log1p_target"}
    notes = {"log1p_target_and_history": "log1p on the target and on the PM2.5 history"}
    full = out[(out.variant == "full") & (out.level == "fold")]
    schemes = full.assign(axis="validation_scheme", variant=full.cv_scheme, delta_rmse=np.nan)
    rows = []
    for r in pd.concat([out, schemes], ignore_index=True).to_dict("records"):
        summary = r["level"] == "summary"
        for metric in ("rmse", "mae", "r2"):
            rows.append({"model_id": r["model_id"], "model_group": "G13", "ablation_axis": r["axis"],
                         "variant": names.get(r["variant"], r["variant"]), "cv_scheme": r["cv_scheme"],
                         "cv_fold": -1 if summary else int(r["cv_fold"]), "metric": metric, "value": r[metric],
                         "delta_vs_full": r["delta_rmse"] if metric == "rmse" else np.nan,
                         "delta_ci_lower": r.get("delta_ci_lower") if metric == "rmse" else np.nan,
                         "delta_ci_upper": r.get("delta_ci_upper") if metric == "rmse" else np.nan,
                         "random_state": SEED,
                         "notes": notes.get(r["variant"], "mean of 5 folds" if summary else ""),
                         "regressors_used": "" if summary else r["regressors_used"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Summarize results and generate ablation plot
# ---------------------------------------------------------

def summarize(rows):

    d = pd.DataFrame(rows)

    # Get full-model RMSE for each fold and validation scheme
    full = (
        d[d.variant == "full"]
        .set_index(["cv_scheme", "cv_fold"])
        .rmse
    )

    # Calculate delta RMSE
    # Positive = removing the feature group worsened performance
    d["delta_rmse"] = (
        d.rmse
        - full.loc[
            list(zip(d.cv_scheme, d.cv_fold))
        ].to_numpy()
    )

    rng = np.random.default_rng(SEED)

    summary = []

    # Calculate summary statistics and confidence intervals
    for (scheme, variant), g in d.groupby(
        ["cv_scheme", "variant"],
        sort=False
    ):

        delta = g.delta_rmse.to_numpy()

        lo, hi = np.quantile(
            rng.choice(
                delta,
                (10000, len(delta))
            ).mean(axis=1),
            [0.025, 0.975]
        )

        summary.append({
            "cv_scheme": scheme,
            "variant": variant,
            "cv_fold": "all",
            "rmse": g.rmse.mean(),
            "rmse_std": g.rmse.std(),
            "mae": g.mae.mean(),
            "r2": g.r2.mean(),
            "delta_rmse": delta.mean(),
            "delta_ci_lower": lo,
            "delta_ci_upper": hi
        })

    # Combine fold-level and summary-level results
    out = pd.concat(
        [
            d.assign(level="fold"),
            pd.DataFrame(summary).assign(level="summary")
        ],
        ignore_index=True
    )

    out.insert(0, "model_id", "prophet_pm25")

    out.insert(
        1,
        "axis",
        np.where(
            out.variant.isin(list(PREPROCESSING_VARIANTS)),
            "preprocessing",
            np.where(
                out.variant == "full",
                "reference",
                "feature_group"
            )
        )
    )

    # Save ablation results
    to_spec(out).to_csv(
        os.path.join(GROUP_RESULTS_DIR, "ablation.csv"),
        index=False,
        encoding="utf-8"
    )

    # -----------------------------------------------------
    # Print summary results
    # -----------------------------------------------------

    s = pd.DataFrame(summary)

    cols = [
        "variant",
        "rmse",
        "rmse_std",
        "delta_rmse",
        "delta_ci_lower",
        "delta_ci_upper"
    ]

    for scheme, g in s.groupby(
        "cv_scheme",
        sort=False
    ):

        print(
            f"\n{scheme.upper()}\n"
            + g[cols].to_string(
                index=False,
                float_format="%.3f"
            )
        )

    # Compare validation schemes using the full model
    means = (
        s[s.variant == "full"]
        .set_index("cv_scheme")
        .rmse
    )

    print("\nVALIDATION SCHEMES (full model)")

    print(
        "random - temporal = %.3f"
        % (
            means["random_diagnostic"]
            - means["temporal"]
        )
    )

    print(
        "random - spatial  = %.3f"
        % (
            means["random_diagnostic"]
            - means["spatial"]
        )
    )

   
    # Generate ablation bar plot

    # Select only feature-group summary results
    plot = s.loc[
        ~s["variant"].isin(["full", *PREPROCESSING_VARIANTS]),
        ["variant", "cv_scheme", "delta_rmse"]
    ].copy()

    # Create one column per validation scheme
    plot = plot.pivot(
        index="variant",
        columns="cv_scheme",
        values="delta_rmse"
    )

    # Plot only Delta RMSE
    ax = plot.plot(
        kind="barh",
        figsize=(10, 6),
        width=0.75
    )

    ax.axvline(0, color="black", linewidth=1)

    ax.set_xlabel("ΔRMSE = RMSE(variant) - RMSE(full) (µg/m³)")
    ax.set_ylabel("Removed feature group")
    ax.set_title("Prophet Ablation Study")

    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(title="Validation Scheme")

    plt.tight_layout()

    plt.savefig(
        os.path.join(MODEL_FIG_DIR, "ablation_barplot.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    return out


# ---------------------------------------------------------
# Main ablation function
# ---------------------------------------------------------

def run_ablation():

    t0 = time.perf_counter()

    summarize([
        row
        for scheme in SCHEMES
        for row in fold_rows(scheme)
    ])

    print(
        "\nRuntime: %.0f s"
        % (time.perf_counter() - t0)
    )
