"""
backtest.py
Walk-forward validation harness + transaction-cost-aware backtest.
"""

import numpy as np
import pandas as pd

from features import build_feature_matrix, TrainOnlyScaler
from regime_model import fit_hmm, get_regime_series
from optimizer import get_weights_for_regime


def walk_forward_windows(dates: pd.DatetimeIndex, train_years: int = 3, test_months: int = 6):
    """
    Yields (train_start, train_end, test_start, test_end) timestamps for an
    expanding-window walk-forward split (train window always starts at the
    first available date). Swap to a fixed-length rolling window if you'd
    rather cap how much history the HMM sees.
    """
    start = dates[0]
    train_end = start + pd.DateOffset(years=train_years)
    while True:
        test_start = train_end
        test_end = test_start + pd.DateOffset(months=test_months)
        if test_start >= dates[-1]:
            break
        yield start, train_end, test_start, min(test_end, dates[-1])
        train_end = test_end


def run_walk_forward(
    returns: pd.DataFrame,
    equity_returns: pd.Series,
    vix: pd.Series = None,
    train_years: int = 3,
    test_months: int = 6,
    rebalance_bps: float = 0.0007,
):
    """
    Full walk-forward loop:
      - re-fit the scaler + HMM on the training window only
      - label regimes on the test window using the train-fit model/scaler
      - solve regime-conditioned portfolio weights each month using only
        returns available up to that point
      - simulate test-window PnL with transaction costs applied on rebalances

    Returns:
        regimes         : pd.Series of regime labels over all test windows
        portfolio_returns: pd.Series of daily net strategy returns
        weights_history  : pd.DataFrame of monthly weights (index = rebal date)
    """
    all_regimes = []
    all_port_returns = []
    all_weights = []
    prev_weights = None

    for train_start, train_end, test_start, test_end in walk_forward_windows(
        returns.index, train_years, test_months
    ):
        train_eq_ret = equity_returns.loc[train_start:train_end]
        test_eq_ret = equity_returns.loc[test_start:test_end]
        if len(train_eq_ret) < 50 or len(test_eq_ret) == 0:
            continue

        train_vix = vix.loc[train_start:train_end] if vix is not None else None
        test_vix = vix.loc[test_start:test_end] if vix is not None else None

        train_feats_raw = build_feature_matrix(train_eq_ret, train_vix)
        test_feats_raw = build_feature_matrix(test_eq_ret, test_vix)
        if train_feats_raw.empty or test_feats_raw.empty:
            continue

        # Scaler and HMM are fit ONLY on the training window - this is the
        # no-leakage guarantee the project statement asks you to verify.
        scaler = TrainOnlyScaler().fit(train_feats_raw)
        train_feats = scaler.transform(train_feats_raw)
        test_feats = scaler.transform(test_feats_raw)

        model = fit_hmm(train_feats, n_states=3)
        test_regimes = get_regime_series(model, test_feats)
        all_regimes.append(test_regimes)

        # Rebalance monthly: use the dominant regime of the month to pick the
        # objective, solve weights off a trailing 1y lookback of past returns
        # (never including data from after the rebalance date).
        asset_returns_full = returns.loc[:test_end]
        month_groups = test_regimes.resample("ME").agg(lambda s: s.mode().iloc[0] if len(s) else None)

        for month_end, regime in month_groups.items():
            if regime is None:
                continue
            month_start = month_end - pd.offsets.MonthBegin(1)
            lookback = asset_returns_full.loc[:month_start].tail(252)
            if len(lookback) < 60:
                continue
            w = get_weights_for_regime(regime, lookback)

            month_rets = returns.loc[month_start:month_end]
            if month_rets.empty:
                continue

            gross_return = month_rets.values @ w
            turnover = 0.0
            if prev_weights is not None:
                turnover = np.abs(w - prev_weights).sum()
            cost = turnover * rebalance_bps

            net_returns = gross_return.copy()
            if len(net_returns) > 0:
                net_returns[0] -= cost  # apply cost on the rebalance day

            port_rets = pd.Series(net_returns, index=month_rets.index)
            all_port_returns.append(port_rets)
            all_weights.append(pd.Series(w, index=returns.columns, name=month_end))
            prev_weights = w

    regimes = pd.concat(all_regimes) if all_regimes else pd.Series(dtype=object)
    port_returns = pd.concat(all_port_returns) if all_port_returns else pd.Series(dtype=float)
    weights_history = pd.DataFrame(all_weights) if all_weights else pd.DataFrame()

    return regimes, port_returns, weights_history
