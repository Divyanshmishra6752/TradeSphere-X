
import numpy as np
import pandas as pd

from core.market_monte_carlo_engine import (
    generate_market_monte_carlo_report
)


# ==========================================================
# 1. GENERATE SAMPLE HISTORICAL PRICE DATA
# ==========================================================

np.random.seed(42)

dates = pd.bdate_range(
    start="2024-01-01",
    periods=500
)

daily_returns = np.random.normal(
    loc=0.0005,
    scale=0.015,
    size=500
)

prices = 1000 * np.cumprod(
    1 + daily_returns
)

historical_data = pd.DataFrame({

    "Close": prices

}, index=dates)


# ==========================================================
# 2. RUN MONTE CARLO SIMULATION
# ==========================================================

report = generate_market_monte_carlo_report(

    price_data=historical_data,

    initial_capital=100000,

    simulations=5000,

    trading_days=252,

    seed=42

)


# ==========================================================
# 3. DISPLAY RESULTS
# ==========================================================

print("\n========== MARKET MONTE CARLO REPORT ==========")

print("\nInitial Investment:")
print(f"₹{report['initial_capital']:,.2f}")

print("\nSimulations:")
print(report["simulations"])

print("\nHistorical Return Observations:")
print(report["historical_observations"])


print("\n========== TERMINAL CAPITAL STATISTICS ==========")

for key, value in report["statistics"].items():

    if key == "final_capital_percentiles":

        print("\nFinal Capital Percentiles:")

        for percentile, amount in value.items():

            print(
                f"{percentile}: ₹{amount:,.2f}"
            )

    elif "probability" in key or "pct" in key:

        print(
            f"{key}: {value:.2f}%"
        )

    else:

        print(
            f"{key}: ₹{value:,.2f}"
        )


print("\n========== DRAWDOWN STATISTICS ==========")

for key, value in report["drawdown_statistics"].items():

    print(f"{key}: {value:.2f}%")


print("\n========== SIMULATION SUMMARY ==========")

print(
    report["simulation_summary"].head()
)


print("\n========== EQUITY PATH PERCENTILES ==========")

print(
    report["path_percentiles"].head()
)


print("\n========== VALIDATION ==========")

assert report["equity_paths"].shape == (5000, 253)

assert report["simulated_returns"].shape == (5000, 252)

assert len(report["simulation_summary"]) == 5000

assert len(report["path_percentiles"]) == 253

assert np.isfinite(report["equity_paths"]).all()

assert (report["equity_paths"] > 0).all()

print("All Monte Carlo tests passed successfully.")

print("\n===============================================")
