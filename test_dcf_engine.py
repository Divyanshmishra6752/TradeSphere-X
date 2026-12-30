from core.dcf_engine import (
    project_fcff,
    calculate_dcf_valuation,
    generate_dcf_summary
)


# ==================================================
# SAMPLE DCF INPUTS
# ==================================================

dcf_inputs = {

    "base_revenue": 10000,

    "revenue_growth_rates": [
        0.12,
        0.10,
        0.09,
        0.08,
        0.07
    ],

    "ebit_margin": 0.20,

    "tax_rate": 0.25,

    "da_percentage": 0.04,

    "capex_percentage": 0.06,

    "nwc_percentage": 0.10,

    "wacc": 0.12,

    "terminal_growth_rate": 0.04,

    "net_debt": 2000,

    "shares_outstanding": 100

}


# ==================================================
# FCFF PROJECTION TEST
# ==================================================

print("\nFCFF PROJECTIONS")

projections = project_fcff(dcf_inputs)

print(projections.to_string(index=False))


# ==================================================
# DCF VALUATION TEST
# ==================================================

print("\nDCF VALUATION")

report = calculate_dcf_valuation(dcf_inputs)

for key, value in report.items():

    if key != "projections":

        print(f"{key}: {value}")


# ==================================================
# DCF SUMMARY
# ==================================================

print("\nDCF SUMMARY")

summary = generate_dcf_summary(report)

for key, value in summary.items():

    print(f"{key}: {value}")


print("\nDCF ENGINE TEST COMPLETED SUCCESSFULLY")