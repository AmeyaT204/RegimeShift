"""
main.py
Runs the full pipeline: data -> features -> regime detection -> optimization
-> walk-forward backtest -> results.

Usage:
    python main.py
"""

import os
import matplotlib.pyplot as plt
import pandas as pd

from data_loader import fetch_prices, fetch_vix, align_data, to_returns
from features import build_feature_matrix, TrainOnlyScaler
from regime_model import fit_hmm, get_regime_series, transition_matrix
from backtest import run_walk_forward
from metrics import summary_table

RESULTS_DIR = "results"


def static_weight_returns(returns: pd.DataFrame, weights: dict) -> pd.Series:
    w = pd.Series(weights).reindex(returns.columns).fillna(0).values
    return pd.Series(returns.values @ w, index=returns.index)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Fetching data...")
    prices = fetch_prices()
    vix = fetch_vix()
    aligned = align_data(prices, vix)
    returns = to_returns(prices).loc[aligned.index[0]:]

    equity_returns = returns["equity"]
    vix_series = aligned["vix"] if "vix" in aligned.columns else None

    print("Building full-sample regime chart (illustrative only - the real,")
    print("leakage-safe result is the walk-forward backtest further below)...")
    full_feats_raw = build_feature_matrix(equity_returns, vix_series)
    scaler = TrainOnlyScaler().fit(full_feats_raw)
    full_feats = scaler.transform(full_feats_raw)
    full_model = fit_hmm(full_feats, n_states=3)
    full_regimes = get_regime_series(full_model, full_feats)

    plt.figure(figsize=(14, 5))
    plt.plot(prices.index, prices["equity"], color="black", linewidth=1)
    colors = {"Bull": "green", "Bear": "orange", "Crisis": "red"}
    for regime, color in colors.items():
        mask = full_regimes == regime
        plt.fill_between(
            prices.index,
            prices["equity"].min(),
            prices["equity"].max(),
            where=mask.reindex(prices.index, fill_value=False),
            color=color,
            alpha=0.15,
            label=regime,
        )
    plt.legend()
    plt.title("Equity Price with Inferred Regimes (full-sample fit, illustrative)")
    plt.savefig(f"{RESULTS_DIR}/regime_chart.png", dpi=150)
    plt.close()

    transition_matrix(full_model).to_csv(f"{RESULTS_DIR}/transition_matrix.csv")

    print("Running walk-forward backtest (leakage-safe)...")
    wf_regimes, strategy_returns, weights_history = run_walk_forward(
        returns=returns,
        equity_returns=equity_returns,
        vix=vix_series,
    )

    if strategy_returns.empty:
        print("[warn] walk-forward produced no returns - check your date range")
        print("(train_years + test_months needs to fit inside your data span).")
        return

    n_assets = returns.shape[1]
    equal_weight = {col: 1 / n_assets for col in returns.columns}
    # Adjust these keys/weights to match your actual asset columns.
    static_60_40 = {"equity": 0.6, "bond": 0.4, "gold": 0.0}

    benchmarks = {
        "Equal-Weight": static_weight_returns(returns.loc[strategy_returns.index], equal_weight),
        "Static 60/40": static_weight_returns(returns.loc[strategy_returns.index], static_60_40),
    }

    print("Computing performance summary...")
    summary = summary_table(strategy_returns, benchmarks, weights_history)
    summary.to_csv(f"{RESULTS_DIR}/performance_summary.csv")
    print(summary)

    plt.figure(figsize=(14, 5))
    (1 + strategy_returns).cumprod().plot(label="Dynamic Strategy")
    for name, rets in benchmarks.items():
        (1 + rets).cumprod().plot(label=name)
    plt.legend()
    plt.title("Equity Curves: Dynamic Strategy vs Benchmarks")
    plt.savefig(f"{RESULTS_DIR}/equity_curve.png", dpi=150)
    plt.close()

    wf_regimes.to_csv(f"{RESULTS_DIR}/walk_forward_regimes.csv")
    weights_history.to_csv(f"{RESULTS_DIR}/weights_history.csv")

    print(f"Done. Results saved to ./{RESULTS_DIR}/")


if __name__ == "__main__":
    main()
