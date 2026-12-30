
import pandas as pd

from core.market_data import get_stock_history

from core.market_monte_carlo_engine import (
    generate_market_monte_carlo_report
)


# ==========================================================
# 1. SELECT NSE STOCK
# ==========================================================

symbol = "RELIANCE"

print("\nFetching historical NSE market data...")

historical_data = get_stock_history(
    symbol,
    period="2y",
    interval="1d"
)

if historical_data is None or historical_data.empty:
    raise ValueError("No historical market data received.")

if "Close" not in historical_data.columns:
    raise ValueError("Close price column is missing.")

print("\nStock:", symbol)
print("Historical records:", len(historical_data))

print("\nLatest market data:")
print(historical_data.tail())


# ==========================================================
# 2. RUN MARKET MONTE CARLO SIMULATION
# ==========================================================

print("\nRunning Market Monte Carlo Simulation...")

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

statistics = report["statistics"]

drawdowns = report["drawdown_statistics"]

print("\n========== MONTE CARLO RESULTS ==========")

print(f"Stock: {symbol}")

print(
    f"Initial Investment: ₹{report['initial_capital']:,.2f}"
)

print(
    f"Historical Return Observations: "
    f"{report['historical_observations']}"
)

print(
    f"Simulations: {report['simulations']:,}"
)

print(
    f"Forecast Horizon: {report['trading_days']} trading days"
)


print("\n========== FINAL CAPITAL ==========")

print(
    f"Average Final Capital: "
    f"₹{statistics['mean_final_capital']:,.2f}"
)

print(
    f"Median Final Capital: "
    f"₹{statistics['median_final_capital']:,.2f}"
)

print(
    f"Best Simulated Capital: "
    f"₹{statistics['best_final_capital']:,.2f}"
)

print(
    f"Worst Simulated Capital: "
    f"₹{statistics['worst_final_capital']:,.2f}"
)


print("\n========== PROFIT / LOSS PROBABILITIES ==========")

print(
    f"Probability of Profit: "
    f"{statistics['probability_of_profit_pct']:.2f}%"
)

print(
    f"Probability of Loss: "
    f"{statistics['probability_of_loss_pct']:.2f}%"
)

print(
    f"Capital Preservation Probability: "
    f"{statistics['probability_of_capital_preservation_pct']:.2f}%"
)


print("\n========== CAPITAL PERCENTILES ==========")

for percentile, value in statistics[
    "final_capital_percentiles"
].items():

    print(
        f"{percentile} Percentile: ₹{value:,.2f}"
    )


print("\n========== DRAWDOWN ANALYSIS ==========")

for key, value in drawdowns.items():

    print(
        f"{key}: {value:.2f}%"
    )


# ==========================================================
# 4. VALIDATE OUTPUTS
# ==========================================================

assert report["equity_paths"].shape == (5000, 253)

assert report["simulated_returns"].shape == (5000, 252)

assert len(report["simulation_summary"]) == 5000

assert len(report["path_percentiles"]) == 253

assert report["historical_observations"] > 30

assert report["equity_paths"].min() > 0

print("\nSUCCESS: Actual NSE data Monte Carlo test passed.")

print("\n==========================================")

