# one prophet model for all stations together: trend + yearly season + regressors
# one global model (not one per station) so it can also predict stations it never saw
# the regressors (past aod, gases, weather, pm2.5) carry what is special about each station
# everything learned from data is fitted on the training fold only
import logging
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.feature_selection import f_regression
from sklearn.impute import SimpleImputer

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


class ProphetRegressor(BaseEstimator, RegressorMixin):
    # prophet with exogenous regressors, usable like any sklearn regressor.

    # x: DataFrame with `date_col` and the regressor columns (all known at the end of day t-1).
    # s5p_cols: sentinel-5p inputs that also get a 0/1 missingness flag.
    # k_regressors: keep the k best regressors by anova F-test on the training fold (none = all).
    

    def __init__(self, regressors=(), s5p_cols=(), k_regressors=None, changepoint_prior_scale=0.05,
                 seasonality_prior_scale=10.0, seasonality_mode="additive",
                 yearly_seasonality=True, weekly_seasonality=False,
                 date_col="date", clip_min=0.0):
        self.regressors = regressors
        self.s5p_cols = s5p_cols
        self.k_regressors = k_regressors
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.seasonality_mode = seasonality_mode
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.date_col = date_col
        self.clip_min = clip_min

    # preprocessing, fitted on the training fold only
    def _design(self, X, fit=False):
        regs = list(self.regressors)
        frame = pd.DataFrame({"ds": pd.to_datetime(X[self.date_col]).to_numpy()}, index=X.index)
        if regs:
            if fit:
                self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(X[regs])
            frame[regs] = self.imputer_.transform(X[regs])
        for c in self.s5p_cols:  # flag for missing values, we never forward fill
            frame[f"{c}_missing"] = X[c].isna().astype(float).to_numpy()
        return frame

    def fit(self, X, y):
        from prophet import Prophet  # imported here so the file loads even without prophet
        y = np.asarray(y, dtype=float)
        frame = self._design(X, fit=True)
        candidates = [c for c in frame.columns if c != "ds" and frame[c].std() > 0]  # constant column, cannot be used
        if self.k_regressors is not None and candidates and self.k_regressors < len(candidates):
            F, _ = f_regression(frame[candidates].to_numpy(), y)
            order = np.argsort(-np.nan_to_num(F, nan=-1.0))
            candidates = [candidates[i] for i in order[: self.k_regressors]]
        self.used_regressors_ = candidates
        frame["y"] = y

        self.model_ = Prophet(changepoint_prior_scale=self.changepoint_prior_scale,
                              seasonality_prior_scale=self.seasonality_prior_scale,
                              seasonality_mode=self.seasonality_mode,
                              yearly_seasonality=self.yearly_seasonality,
                              weekly_seasonality=self.weekly_seasonality,
                              daily_seasonality=False)  # daily data, so no daily cycle
        for c in self.used_regressors_:
            self.model_.add_regressor(c)
        self.model_.fit(frame[["ds", "y"] + self.used_regressors_])
        return self

    def predict(self, X):
        frame = self._design(X, fit=False)
        # prophet returns the rows sorted by date: sort first, then put them back in the input order
        order = np.argsort(frame["ds"].to_numpy(), kind="stable")
        pred = np.empty(len(frame))
        pred[order] = self.model_.predict(frame.iloc[order][["ds"] + self.used_regressors_])["yhat"].to_numpy()
        # pm2.5 cannot be negative
        return np.clip(pred, self.clip_min, None) if self.clip_min is not None else pred

    # cost of the model
    def n_parameters(self):
        # fitted stan parameters: trend k, m, changepoint deltas, betas (seasonality + regressors), sigma
        try:
            return int(sum(np.size(v) for k, v in self.model_.params.items() if k != "trend"))
        except Exception:
            return np.nan

    def model_size_mb(self):
        try:
            from prophet.serialize import model_to_json
            return len(model_to_json(self.model_).encode("utf-8")) / 1e6
        except Exception:
            import pickle
            return len(pickle.dumps(self.model_)) / 1e6


class PersistenceBaseline(BaseEstimator, RegressorMixin):
    # naive day-ahead reference: PM2.5 tomorrow = PM2.5 today (pm25_lag1)
    # a missing lag (gap) is replaced by the training-fold median. also the MASE denominator

    def __init__(self, lag_col="pm25_lag1"):
        self.lag_col = lag_col

    def fit(self, X, y):
        self.fill_ = float(np.median(y))
        self.used_regressors_ = [self.lag_col]
        return self

    def predict(self, X):
        return X[self.lag_col].fillna(self.fill_).to_numpy()

    def n_parameters(self):
        return 1

    def model_size_mb(self):
        return 0.0
