from core.dcf_sensitivity_engine import (
    generate_dcf_sensitivity_matrix,
    generate_dcf_sensitivity_report
)

inputs = {
    "base_revenue": 10000,
    "revenue_growth_rates": [0.10, 0.12, 0.10, 0.08, 0.06],
    "ebit_margin": 0.20,
    "tax_rate": 0.25,
    "da_percentage": 0.04,
    "capex_percentage": 0.05,
    "nwc_percentage": 0.10,
    "wacc": 0.12,
    "terminal_growth_rate": 0.04,
    "net_debt": 1000,
    "shares_outstanding": 100
}

report = generate_dcf_sensitivity_report(
    inputs,
    current_market_price=150
)

print(report["sensitivity_matrix"])
print(report["summary"])