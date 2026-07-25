"""
data_loader.py
Pulls daily price data for multiple asset classes + India VIX using yfinance.
"""

import pandas as pd
import yfinance as yf

# Default tickers representing different asset classes.
# Swap "bond" for whatever gilt fund / bond ETF ticker you actually want to use -
# ^TNX here is a placeholder (US 10Y yield, not a price series) so replace it
# before treating this as a real backtest input.
DEFAULT_TICKERS = {
    "equity": "^NSEI",   # NIFTY 50
    "gold": "GC=F",      # Gold futures (alt: "GLD")
    "bond": "^TNX",      # PLACEHOLDER - replace with a real bond/gilt price series
}

VIX_TICKER = "^INDIAVIX"


def fetch_prices(tickers=None, start="2010-01-01", end=None):
    """
    Fetch adjusted close prices for a dict of {name: ticker}.
    Returns a single DataFrame indexed by date, columns = asset names.
    """
    if tickers is None:
        tickers = DEFAULT_TICKERS

    frames = {}
    for name, tk in tickers.items():
        df = yf.download(tk, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            raise ValueError(f"No data returned for {name} ({tk}). Check ticker/date range.")
        # yfinance sometimes returns a MultiIndex column even for a single ticker
        close = df["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        frames[name] = close

    prices = pd.DataFrame(frames)
    prices = prices.dropna(how="all")
    return prices


def fetch_vix(start="2010-01-01", end=None, ticker=VIX_TICKER):
    """
    Fetch India VIX. Returns None (with a warning) if unavailable - some
    yfinance/date ranges don't carry ^INDIAVIX reliably, so the rest of the
    pipeline is written to tolerate vix=None.
    """
    try:
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            print(f"[warn] no VIX data for {ticker}; continuing without it.")
            return None
        close = df["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        return close.rename("vix")
    except Exception as e:
        print(f"[warn] VIX fetch failed: {e}")
        return None


def align_data(prices: pd.DataFrame, vix: pd.Series = None) -> pd.DataFrame:
    """
    Align prices (and optional vix) on a common date index, forward-fill small
    gaps (e.g. holiday mismatches between exchanges), then drop any remaining
    NaNs (leading rows before all series have data).
    """
    df = prices.copy()
    if vix is not None:
        df = df.join(vix, how="left")
    df = df.ffill(limit=3)
    df = df.dropna()
    return df


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily percentage returns."""
    return prices.pct_change().dropna()


if __name__ == "__main__":
    prices = fetch_prices()
    vix = fetch_vix()
    data = align_data(prices, vix)
    returns = to_returns(prices)
    print(data.tail())
    print(returns.tail())
