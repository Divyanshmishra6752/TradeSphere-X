
import numpy as np
import pandas as pd

from core.market_data import get_stock_history

from core.portfolio_monte_carlo_engine import (
    generate_portfolio_monte_carlo_report
)


# ==========================================================
# 1. PORTFOLIO CONFIGURATION
# ==========================================================

portfolio_weights = {
    "RELIANCE": 0.40,
    "TCS": 0.30,
    "INFY": 0.20,
    "HDFCBANK": 0.10
}

initial_capital = 100000


# ==========================================================
# 2. FETCH REAL NSE HISTORICAL DATA
# ==========================================================

print("\nFetching real NSE stock data...")

price_data = {}

for symbol in portfolio_weights:

    print(f"Downloading {symbol}...")

    history = get_stock_history(
        symbol,
        period="2y",
        interval="1d"
    )

    if history is None or history.empty:
        raise ValueError(
            f"No historical data available for {symbol}"
        )

    if "Close" not in history.columns:
        raise ValueError(
            f"Close price column missing for {symbol}"
        )

    close_prices = pd.to_numeric(
        history["Close"],
        errors="coerce"
    )

    close_prices = close_prices.dropna()

    price_data[symbol] = close_prices


# ==========================================================
# 3. ALIGN HISTORICAL PRICE DATA
# ==========================================================

prices = pd.concat(
    price_data,
    axis=1,
    join="inner"
)

prices = prices.dropna()

if len(prices) < 31:
    raise ValueError(
        "Insufficient overlapping historical data."
    )

print("\nHistorical data downloaded successfully.")

print("\nAvailable observations:")
print(len(prices))

print("\nPrice data:")
print(prices.tail())


# ==========================================================
# 4. RUN PORTFOLIO MONTE CARLO
# ==========================================================

print("\nRunning Portfolio Monte Carlo...")

report = generate_portfolio_monte_carlo_report(

    price_data=prices,

    weights=portfolio_weights,

    initial_capital=initial_capital,

    simulations=5000,

    trading_days=252,

    random_seed=42
)


# ==========================================================
# 5. DISPLAY PORTFOLIO RESULTS
# ==========================================================

print("\n========================================")
print("LIVE PORTFOLIO MONTE CARLO RESULTS")
print("========================================")

print("\nPORTFOLIO ALLOCATION")

print(report["allocation_summary"].to_string(index=False))


print("\nPORTFOLIO STATISTICS")

for key, value in report["statistics"].items():

    print(f"{key}: {value:,.2f}")


print("\nDRAWDOWN STATISTICS")

for key, value in report["drawdown_statistics"].items():

    print(f"{key}: {value:,.2f}")


print("\nSIMULATION DIMENSIONS")

print("Equity paths:", report["equity_paths"].shape)

print("Drawdowns:", report["drawdowns"].shape)


# ==========================================================
# 6. VALIDATE RESULTS
# ==========================================================

assert report["equity_paths"].shape == (5000, 253)

assert np.isfinite(report["equity_paths"]).all()

assert np.all(report["equity_paths"] > 0)

assert np.isfinite(
    report["maximum_drawdowns"]
).all()

assert len(report["historical_returns"]) > 0

print("\n========================================")
print("LIVE PORTFOLIO MONTE CARLO TEST PASSED")
print("========================================")
