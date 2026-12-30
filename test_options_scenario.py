
from core.options_scenario_engine import (
    generate_options_scenario_report
)


# ==========================================================
# 1. DEFINE TEST STRATEGY
# ==========================================================

legs = [
    {
        "strike": 24500,
        "premium": 300,
        "option_type": "call",
        "position": "long",
        "quantity": 1
    },
    {
        "strike": 25500,
        "premium": 150,
        "option_type": "call",
        "position": "short",
        "quantity": 1
    }
]


# ==========================================================
# 2. GENERATE SCENARIO REPORT
# ==========================================================

report = generate_options_scenario_report(

    legs=legs,

    spot_price=25000,

    time_to_expiry=30 / 365,

    risk_free_rate=0.06,

    volatility=0.20

)


# ==========================================================
# 3. DISPLAY SUMMARY
# ==========================================================

print("\n========== OPTIONS SCENARIO SUMMARY ==========\n")

for key, value in report["summary"].items():

    print(f"{key}: {value}")


# ==========================================================
# 4. DISPLAY BEST AND WORST SCENARIOS
# ==========================================================

print("\n========== BEST SCENARIO ==========\n")

print(report["best_scenario"])


print("\n========== WORST SCENARIO ==========\n")

print(report["worst_scenario"])


# ==========================================================
# 5. DISPLAY SCENARIO DATA
# ==========================================================

print("\n========== SCENARIO DATA ==========\n")

print(report["scenarios"].head(15))


# ==========================================================
# 6. EXPORT RESULTS
# ==========================================================

report["scenarios"].to_csv(
    "options_scenario_test_results.csv",
    index=False
)

print("\nScenario results exported successfully.")

