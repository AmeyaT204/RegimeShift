"""
optimizer.py
Convex portfolio optimization per regime using cvxpy.
"""

import numpy as np
import cvxpy as cp
import pandas as pd

# Objective per regime - tweak to match your own reasoning, and explain the
# choice in your README (the doc explicitly asks for this).
REGIME_OBJECTIVES = {
    "Bull": "max_sharpe",
    "Bear": "min_vol",
    "Crisis": "min_vol",
}


def _mean_cov(returns_window: pd.DataFrame):
    mu = returns_window.mean().values * 252   # annualized mean
    cov = returns_window.cov().values * 252    # annualized covariance
    return mu, cov


def min_variance_weights(returns_window: pd.DataFrame) -> np.ndarray:
    n = returns_window.shape[1]
    _, cov = _mean_cov(returns_window)
    w = cp.Variable(n)
    risk = cp.quad_form(w, cov)
    constraints = [cp.sum(w) == 1, w >= 0]
    prob = cp.Problem(cp.Minimize(risk), constraints)
    prob.solve()
    if w.value is None:
        return np.ones(n) / n
    return np.array(w.value).flatten()


def max_sharpe_weights(returns_window: pd.DataFrame, risk_free: float = 0.0) -> np.ndarray:
    """
    Max-Sharpe via the standard convex reformulation: minimize w'*cov*w
    subject to mu'w - rf = 1, w >= 0, then renormalize by kappa = sum(w).
    This turns the (non-convex) Sharpe ratio maximization into a solvable QP.
    """
    n = returns_window.shape[1]
    mu, cov = _mean_cov(returns_window)
    y = cp.Variable(n)
    kappa = cp.Variable(nonneg=True)
    constraints = [
        (mu - risk_free) @ y == 1,
        cp.sum(y) == kappa,
        y >= 0,
    ]
    risk = cp.quad_form(y, cov)
    prob = cp.Problem(cp.Minimize(risk), constraints)
    prob.solve()

    if y.value is None or kappa.value is None or kappa.value == 0:
        return np.ones(n) / n  # fallback for a degenerate/infeasible window

    w = np.array(y.value).flatten() / kappa.value
    w = np.clip(w, 0, None)
    if w.sum() == 0:
        return np.ones(n) / n
    return w / w.sum()


def get_weights_for_regime(regime: str, returns_window: pd.DataFrame) -> np.ndarray:
    """Dispatch to the correct optimizer based on the regime's objective."""
    objective = REGIME_OBJECTIVES.get(regime, "min_vol")
    if objective == "max_sharpe":
        return max_sharpe_weights(returns_window)
    return min_variance_weights(returns_window)
