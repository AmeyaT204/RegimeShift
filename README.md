# Regime-Aware Dynamic Portfolio Optimization

This project builds a system that figures out what "mood" the market is in
(Bull, Bear, or Crisis) and shifts a portfolio between equity, gold, and bonds
based on that. Regime detection is done with a Hidden Markov Model, the
portfolio weights are solved with convex optimization, and the whole thing is
backtested with a walk-forward setup so it's not secretly cheating by peeking
into the future.

## Why I made these choices

**Why 3 regimes and not more?**
I initially thought about doing 4-5 states, but when I tried it the extra
states just ended up being near-copies of "Bear" with barely different
volatility - not enough separation to actually justify treating them
differently in the optimizer. 3 states (calm, falling, crisis) is the point
where the clusters are actually distinct and each one maps to a portfolio
decision that makes sense.

**Why momentum + volatility as features?**
These are basically the two things that tell you "is the market going
somewhere" and "is it doing that calmly or violently." I used three window
lengths (1 week, 1 month, 1 quarter) because a single window either reacts too
fast to noise or too slow to catch an actual shift - using all three lets the
HMM see both. Also threw in India VIX since it's a more direct fear gauge than
realized volatility, which always lags a bit behind what's actually happening.

**Why a Gaussian HMM specifically?**
The regime itself isn't something you can observe directly - you only see
prices and have to infer the hidden state behind them, which is literally the
textbook use case for an HMM. Went with Gaussian emissions because with this
few features and this much data, anything more complex felt like overfitting
for no real benefit.

**Why walk-forward instead of one train/test split?**
A single split can just get lucky (or unlucky) depending on which chunk of
history you happen to test on. Walk-forward keeps re-fitting on an expanding
window and only ever tests on data that comes after - it's slower to set up
but it's basically the only way to actually trust that the backtest isn't
leaking future info into training, which was the whole point of this project.

**Why max-Sharpe in Bull and min-variance in Bear/Crisis?**
When things are calm it makes sense to chase returns since the downside risk
is lower. Once the model flags Bear or Crisis, the priority switches to just
not losing money, so the optimizer switches objectives too. Simple logic, but
it's the difference this project is supposed to demonstrate.

**Why bother modeling transaction costs?**
Without costs, a strategy that flips regimes a lot can look great on paper and
then completely fall apart once you actually have to pay to rebalance every
time. Adding 5-10 bps per rebalance and comparing with/without it shows
whether the strategy's edge is real or just a backtest artifact.

## Repo structure

```
.
├── README.md
├── requirements.txt
├── src/
│   ├── data_loader.py     # pulls prices + India VIX from yfinance, aligns dates
│   ├── features.py        # momentum/volatility features + leakage-safe scaler
│   ├── regime_model.py    # fits the HMM, labels states as Bull/Bear/Crisis
│   ├── optimizer.py       # cvxpy weight optimization per regime
│   ├── backtest.py        # the walk-forward loop + transaction costs
│   ├── metrics.py         # Sharpe, Sortino, Calmar, drawdown, turnover
│   └── main.py            # runs everything end to end
└── results/                # created when you run it - charts + CSVs land here
```

## How to run it

```bash
git clone <your-repo-url>
cd <your-repo>
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
cd src
python main.py
```