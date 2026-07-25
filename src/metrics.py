"""
metrics.py
Performance metrics: Sharpe, Sortino, max drawdown, Calmar, turnover.
"""

import numpy as np
import pandas as pd


def annualize_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    growth = (1 + returns).prod()
    n_years = len(returns) / periods_per_year
    if n_years <= 0:
        return np.nan
    return growth ** (1 / n_years) - 1


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = 252) -> float:
    excess = returns - risk_free / periods_per_year
    if excess.std() == 0:
        return np.nan
    return (excess.mean() / excess.std()) * np.sqrt(periods_per_year)


def sortino_ratio(returns: pd.Series, risk_free: float = 0.0, periods_per_year: int = 252) -> float:
    excess = returns - risk_free / periods_per_year
    downside = excess[excess < 0]
    downside_std = downside.std()
    if downside_std == 0 or np.isnan(downside_std):
        return np.nan
    return (excess.mean() / downside_std) * np.sqrt(periods_per_year)


def max_drawdown(returns: pd.Series) -> float:
    equity = (1 + returns).cumprod()
    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    return drawdown.min()


def calmar_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    mdd = max_drawdown(returns)
    if mdd == 0 or pd.isna(mdd):
        return np.nan
    ann_ret = annualize_return(returns, periods_per_year)
    return ann_ret / abs(mdd)


def turnover(weights_history: pd.DataFrame) -> float:
    """Average absolute weight change per rebalance."""
    if weights_history.empty or len(weights_history) < 2:
        return 0.0
    diffs = weights_history.diff().abs().sum(axis=1)
    return diffs.mean()


def summary_table(strategy_returns: pd.Series, benchmarks: dict, weights_history: pd.DataFrame = None) -> pd.DataFrame:
    """
    benchmarks: dict of {name: returns_series}, e.g. static 60/40, equal-weight.
    Returns a DataFrame with one row per strategy/benchmark.
    """
    rows = {}
    all_series = {"Strategy": strategy_returns, **benchmarks}
    for name, rets in all_series.items():
        rets = rets.dropna()
        row = {
            "Sharpe": sharpe_ratio(rets),
            "Sortino": sortino_ratio(rets),
            "MaxDrawdown": max_drawdown(rets),
            "Calmar": calmar_ratio(rets),
            "AnnReturn": annualize_return(rets),
        }
        if name == "Strategy" and weights_history is not None:
            row["Turnover"] = turnover(weights_history)
        rows[name] = row
    return pd.DataFrame(rows).T
