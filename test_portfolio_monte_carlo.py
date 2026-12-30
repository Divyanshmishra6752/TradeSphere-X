
import numpy as np
import pandas as pd

from core.portfolio_monte_carlo_engine import (
    generate_portfolio_monte_carlo_report
)


# ==========================================================
# 1. GENERATE SAMPLE HISTORICAL STOCK PRICES
# ==========================================================

np.random.seed(42)

trading_days = 750

dates = pd.bdate_range(
    start="2023-01-01",
    periods=trading_days
)

assets = [
    "RELIANCE",
    "TCS",
    "INFY",
    "HDFCBANK"
]

daily_returns = np.random.multivariate_normal(
    mean=[0.0005, 0.0004, 0.00045, 0.00035],
    cov=[
        [0.0004, 0.00012, 0.00010, 0.00008],
        [0.00012, 0.0003, 0.00015, 0.00009],
        [0.00010, 0.00015, 0.00035, 0.00008],
        [0.00008, 0.00009, 0.00008, 0.00025]
    ],
    size=trading_days - 1
)

prices = pd.DataFrame(
    index=dates,
    columns=assets,
    dtype=float
)

prices.iloc[0] = [2500, 3500, 1500, 1600]

for i in range(1, trading_days):

    prices.iloc[i] = (
        prices.iloc[i - 1] *
        (1 + daily_returns[i - 1])
    )


# ==========================================================
# 2. DEFINE PORTFOLIO ALLOCATION
# ==========================================================

weights = {
    "RELIANCE": 0.40,
    "TCS": 0.30,
    "INFY": 0.20,
    "HDFCBANK": 0.10
}


# ==========================================================
# 3. RUN PORTFOLIO MONTE CARLO
# ==========================================================

report = generate_portfolio_monte_carlo_report(

    price_data=prices,

    weights=weights,

    initial_capital=100000,

    simulations=5000,

    trading_days=252,

    random_seed=42
)


# ==========================================================
# 4. DISPLAY RESULTS
# ==========================================================

print("\n======================================")
print("PORTFOLIO MONTE CARLO TEST")
print("======================================")

print("\nPORTFOLIO ALLOCATION")
print(report["allocation_summary"])

print("\nPORTFOLIO STATISTICS")

for key, value in report["statistics"].items():

    print(f"{key}: {value:,.2f}")

print("\nDRAWDOWN STATISTICS")

for key, value in report["drawdown_statistics"].items():

    print(f"{key}: {value:,.2f}")

print("\nSIMULATION SUMMARY")
print(report["simulation_summary"].head())

print("\nPATH PERCENTILES")
print(report["path_percentiles"].head())

print("\nEQUITY PATH DIMENSIONS")
print(report["equity_paths"].shape)

print("\nDRAWDOWN DIMENSIONS")
print(report["drawdowns"].shape)

print("\nASSUMPTIONS")
print(report["assumptions"])


# ==========================================================
# 5. AUTOMATED VALIDATION
# ==========================================================

assert report["equity_paths"].shape == (5000, 253)

assert report["drawdowns"].shape == (5000, 253)

assert len(report["simulation_summary"]) == 5000

assert len(report["allocation_summary"]) == 4

assert np.all(report["equity_paths"] > 0)

assert np.isfinite(report["equity_paths"]).all()

assert np.isfinite(
    report["maximum_drawdowns"]
).all()

assert np.isclose(
    report["allocation_summary"]["Weight (%)"].sum(),
    100
)

assert report["statistics"]["Initial Capital"] == 100000

print("\n======================================")
print("ALL PORTFOLIO MONTE CARLO TESTS PASSED")
print("======================================")
