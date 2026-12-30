
from core.dcf_engine import (
    calculate_dcf_valuation,
    generate_dcf_summary
)

inputs = {
    "base_revenue": 1000,
    "revenue_growth_rates": [0.12, 0.11, 0.10, 0.09, 0.08],
    "ebit_margin": 0.20,
    "tax_rate": 0.25,
    "da_percentage": 0.04,
    "capex_percentage": 0.06,
    "nwc_percentage": 0.10,
    "wacc": 0.12,
    "terminal_growth_rate": 0.04,
    "net_debt": 200,
    "shares_outstanding": 100
}

report = calculate_dcf_valuation(inputs)
summary = generate_dcf_summary(report)

print("\nDCF ENGINE TEST")
print("-----------------------------")

print("Intrinsic Value Per Share:",
      summary["Intrinsic Value Per Share"])

print("Enterprise Value:",
      summary["Enterprise Value"])

print("Equity Value:",
      summary["Equity Value"])

print("PV Forecast FCFF:",
      report["pv_forecast_fcff"])

print("PV Terminal Value:",
      report["pv_terminal_value"])

print("\nProjection columns:")
print(report["projections"].columns.tolist())

print("\nDCF TEST PASSED")

