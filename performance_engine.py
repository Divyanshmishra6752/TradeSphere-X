"""Price validation and performance formulas. No UI code here."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def clean_prices(df: pd.DataFrame) -> pd.Series:
    """Validate a table with 'date' and 'close' columns; return prices by date."""
    df = df.rename(columns=lambda c: str(c).strip().lower())
    if not {"date", "close"} <= set(df.columns):
        raise ValueError("The file needs 'date' and 'close' columns.")
    dates = pd.to_datetime(df["date"], errors="coerce", format="ISO8601")
    close = pd.to_numeric(df["close"], errors="coerce")
    if dates.isna().any() or close.isna().any():
        raise ValueError("Some dates or prices are missing or unreadable. Use YYYY-MM-DD dates.")
    if dates.duplicated().any():
        raise ValueError("The file contains duplicate dates.")
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Prices must be positive numbers.")
    if len(close) < 3:
        raise ValueError("At least 3 price rows are needed.")
    return pd.Series(close.values, index=pd.DatetimeIndex(dates), name="close").sort_index()


def daily_returns(prices: pd.Series) -> pd.Series:
    """r_t = P_t / P_(t-1) - 1"""
    return prices.pct_change().dropna()


def total_return(prices: pd.Series) -> float:
    return float(prices.iloc[-1] / prices.iloc[0] - 1)


def annualised_volatility(prices: pd.Series) -> float:
    """Sample standard deviation of daily returns x sqrt(252)."""
    return float(daily_returns(prices).std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe_ratio(prices: pd.Series, risk_free: float) -> float:
    """(mean daily return x 252 - annual risk-free rate) / annualised volatility."""
    vol = annualised_volatility(prices)
    if vol < 1e-12:
        return float("nan")
    return float((daily_returns(prices).mean() * TRADING_DAYS - risk_free) / vol)


def drawdown(prices: pd.Series) -> pd.Series:
    """Fall from the running peak: P_t / max(P up to t) - 1"""
    return prices / prices.cummax() - 1
