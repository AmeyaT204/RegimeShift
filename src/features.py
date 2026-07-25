"""
features.py
Feature engineering: momentum, volatility, and leakage-safe z-scoring.
"""

import numpy as np
import pandas as pd

MOMENTUM_WINDOWS = {"1w": 5, "1m": 21, "1q": 63}
VOL_WINDOWS = {"1w": 5, "1m": 21, "1q": 63}


def momentum_features(returns: pd.Series, windows=None) -> pd.DataFrame:
    """Rolling cumulative return over each window."""
    if windows is None:
        windows = MOMENTUM_WINDOWS
    out = {}
    for label, w in windows.items():
        out[f"mom_{label}"] = (1 + returns).rolling(w).apply(np.prod, raw=True) - 1
    return pd.DataFrame(out, index=returns.index)


def volatility_features(returns: pd.Series, windows=None, annualize=True) -> pd.DataFrame:
    """Rolling std of returns, optionally annualized (sqrt(252))."""
    if windows is None:
        windows = VOL_WINDOWS
    out = {}
    for label, w in windows.items():
        vol = returns.rolling(w).std()
        if annualize:
            vol = vol * np.sqrt(252)
        out[f"vol_{label}"] = vol
    return pd.DataFrame(out, index=returns.index)


def build_feature_matrix(returns: pd.Series, vix: pd.Series = None) -> pd.DataFrame:
    """
    Combine momentum + volatility features (built off one representative
    return series, typically the equity index) with an optional VIX level.
    Drops NaN rows from the rolling-window warm-up period.
    """
    mom = momentum_features(returns)
    vol = volatility_features(returns)
    feats = pd.concat([mom, vol], axis=1)
    if vix is not None:
        feats["vix"] = vix.reindex(feats.index)
    feats = feats.dropna()
    return feats


class TrainOnlyScaler:
    """
    Z-score scaler explicitly fit on a training slice only, then applied to
    any other slice (test/validation). This is the guard against lookahead
    bias from using full-dataset mean/std to describe "normal" - never call
    .fit() on anything but the current training window.
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, train_df: pd.DataFrame):
        self.mean_ = train_df.mean()
        self.std_ = train_df.std().replace(0, 1e-8)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.mean_ is None:
            raise RuntimeError("Scaler not fit yet - call .fit(train_df) first.")
        return (df - self.mean_) / self.std_

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        self.fit(train_df)
        return self.transform(train_df)
