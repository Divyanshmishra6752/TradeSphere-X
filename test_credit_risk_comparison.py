
from core.credit_risk_engine import (
    generate_credit_risk_comparison_report
)


companies_data = {

    "RELIANCE": {
        "total_debt": 100000,
        "total_assets": 500000,
        "total_equity": 250000,
        "current_assets": 120000,
        "current_liabilities": 60000,
        "ebit": 50000,
        "interest_expense": 5000,
        "operating_cash_flow": 60000
    },

    "TCS": {
        "total_debt": 10000,
        "total_assets": 300000,
        "total_equity": 200000,
        "current_assets": 100000,
        "current_liabilities": 40000,
        "ebit": 60000,
        "interest_expense": 5000,
        "operating_cash_flow": 50000
    },

    "INFOSYS": {
        "total_debt": 20000,
        "total_assets": 250000,
        "total_equity": 150000,
        "current_assets": 80000,
        "current_liabilities": 50000,
        "ebit": 30000,
        "interest_expense": 6000,
        "operating_cash_flow": 25000
    }
}


report = generate_credit_risk_comparison_report(
    companies_data
)


print("\nFINANCIAL QUALITY COMPARISON")
print("=" * 60)

print(report["comparison_table"].to_string(index=False))


print("\nCOMPARISON SUMMARY")
print("=" * 60)

for key, value in report["summary"].items():
    print(f"{key}: {value}")


print("\nCOMPONENT SCORE COMPARISON")
print("=" * 60)

print(report["component_scores_table"].to_string(index=False))


print("\nTEST STATUS")

assert len(report["comparison_table"]) == 3

assert report["comparison_table"].iloc[0]["Rank"] == 1

assert report["comparison_table"][
    "Financial Quality Score"
].between(0, 100).all()

assert report["comparison_table"][
    "Company"
].is_unique

assert len(report["metric_comparison_table"]) == 15

assert len(report["component_scores_table"]) == 15

print("FINANCIAL QUALITY COMPARISON TEST PASSED")
