# this is for part 2 
# one global prophet model trained on the pooled stations of a training fold:
#   y(t) = trend(t) + yearly seasonality (+ weekly if supported) + sum_j beta_j * regressor_j(t)
# we use global and not one model per station because spatial CV predicts stations never seen in training, a per-station model cannot do that
# it also keeps the comparison with other groups fair (same folds, same rows).
# the regressors (aod, sentinel-5p, weather, past pm2.5) are what tell stations apart.
# imputation, missing flags, feature selection and scaling are learned in fit()
# on training data only, then reused in predict()


import logging
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.feature_selection import f_regression
from sklearn.impute import SimpleImputer

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

    # prophet with regressors, works like an sklearn model.
    # x: date + regressors, known by day t-1.
    # s5p_cols: get a missing flag 
    # k_regressors: keep the top k (and none = all)
class ProphetRegressor(BaseEstimator, RegressorMixin):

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

    #  preprocessing (fitted on the training fold only) 
    def _design(self, X, fit=False):
        regs = list(self.regressors)
        frame = pd.DataFrame({"ds": pd.to_datetime(X[self.date_col]).to_numpy()}, index=X.index)
        if regs:
            if fit:
                self.imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(X[regs])
            frame[regs] = self.imputer_.transform(X[regs])
        for c in self.s5p_cols: # missingness flag, never forward-filled
            frame[f"{c}_missing"] = X[c].isna().astype(float).to_numpy()
        return frame

    def fit(self, X, y):
        from prophet import Prophet # imported here so the module loads without prophet
        y = np.asarray(y, dtype=float)
        frame = self._design(X, fit=True)
        candidates = [c for c in frame.columns if c != "ds" and frame[c].std() > 0]   # constant -> unusable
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
                              daily_seasonality=False)              # daily data so no intra-day cycle
        for c in self.used_regressors_:
            self.model_.add_regressor(c)
        self.model_.fit(frame[["ds", "y"] + self.used_regressors_])
        return self

    def predict(self, X):
        frame = self._design(X, fit=False)
        pred = self.model_.predict(frame[["ds"] + self.used_regressors_])["yhat"].to_numpy()
        # PM2.5 cannot be negative; clipping is a fixed rule, not learned from data
        return np.clip(pred, self.clip_min, None) if self.clip_min is not None else pred

    #  cost reporting  
    def n_parameters(self):
        """fitted stan parameters: trend k, m, changepoint deltas, betas (seasonality + regressors), sigma."""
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

    # naive baseline: tomorrow's pm2.5 = today's (pm25_lag1).
    # gaps use the training median
    # also used as the MASE denominator.
class PersistenceBaseline(BaseEstimator, RegressorMixin):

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
