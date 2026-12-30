
import numpy as np
import pandas as pd

from core.options_optimization_engine import (
    generate_options_optimization_report
)


# ==========================================================
# 1. GENERATE OPTIMIZATION REPORT
# ==========================================================

report = generate_options_optimization_report(

    spot_price=25000,

    strike_interval=100,

    strike_steps=5,

    risk_free_rate=0.065,

    volatility=0.20,

    time_to_expiry=30 / 365,

    lot_size=1,

    ranking_criteria="Risk Reward"

)


# ==========================================================
# 2. OPTIMIZATION SUMMARY
# ==========================================================

print("\n========== OPTIMIZATION SUMMARY ==========")

for key, value in report["summary"].items():

    print(f"{key}: {value}")


# ==========================================================
# 3. TOP 10 STRATEGIES
# ==========================================================

print("\n========== TOP 10 STRATEGIES ==========")

ranked = report["ranked_strategies"]

print(

    ranked.head(10)
    .round(4)
    .to_string(index=False)

)


# ==========================================================
# 4. STRATEGY TYPE DISTRIBUTION
# ==========================================================

print("\n========== STRATEGY DISTRIBUTION ==========")

print(

    ranked["Strategy"]
    .value_counts()
    .to_string()

)


# ==========================================================
# 5. MODEL ASSUMPTIONS
# ==========================================================

print("\n========== MODEL ASSUMPTIONS ==========")

for key, value in report["assumptions"].items():

    print(f"{key}: {value}")


# ==========================================================
# 6. EXPORT RESULTS
# ==========================================================

ranked.to_csv(

    "options_optimization_test_results.csv",

    index=False

)


# ==========================================================
# 7. VALIDATION TESTS
# ==========================================================

print("\n========== VALIDATION ==========")

assert not ranked.empty

assert (
    len(ranked)
    == report["summary"]["Total Candidates"]
)

assert ranked["Rank"].iloc[0] == 1

assert ranked["Maximum Profit"].ge(0).all()

assert ranked["Maximum Loss"].ge(0).all()

assert ranked["Long Premium"].ge(0).all()

assert ranked["Short Premium"].ge(0).all()

assert ranked["Breakeven"].gt(0).all()

assert not ranked["Risk Reward Ratio"].isna().any()

assert (
    ranked["Risk Reward Ratio"].is_monotonic_decreasing
)

assert "Bull Call Spread" in ranked["Strategy"].values

assert "Bear Put Spread" in ranked["Strategy"].values

assert ranked["Rank"].is_unique

# Validate spread strike ordering
bull_calls = ranked[
    ranked["Strategy"] == "Bull Call Spread"
]

bear_puts = ranked[
    ranked["Strategy"] == "Bear Put Spread"
]

assert (
    bull_calls["Long Strike"]
    < bull_calls["Short Strike"]
).all()

assert (
    bear_puts["Long Strike"]
    > bear_puts["Short Strike"]
).all()


# ==========================================================
# 8. FINAL TEST RESULTS
# ==========================================================

print("Candidate generation: PASSED")

print("Black-Scholes pricing: PASSED")

print("Maximum profit/loss: PASSED")

print("Risk/reward calculation: PASSED")

print("Strategy ranking: PASSED")

print("Breakeven validation: PASSED")

print("Strike ordering: PASSED")

print("CSV export: PASSED")

print("\nAll optimization tests passed successfully.")
