
from core.credit_risk_engine import (
    generate_historical_credit_risk_report
)


historical_data = {

    "FY2022": {
        "total_debt": 50000,
        "total_assets": 150000,
        "total_equity": 100000,
        "current_assets": 45000,
        "current_liabilities": 30000,
        "ebit": 18000,
        "interest_expense": 3000,
        "operating_cash_flow": 15000
    },

    "FY2023": {
        "total_debt": 45000,
        "total_assets": 165000,
        "total_equity": 120000,
        "current_assets": 52000,
        "current_liabilities": 30000,
        "ebit": 22000,
        "interest_expense": 2800,
        "operating_cash_flow": 19000
    },

    "FY2024": {
        "total_debt": 40000,
        "total_assets": 180000,
        "total_equity": 140000,
        "current_assets": 60000,
        "current_liabilities": 30000,
        "ebit": 26000,
        "interest_expense": 2500,
        "operating_cash_flow": 24000
    }
}


report = generate_historical_credit_risk_report(
    historical_data
)


print("\nHISTORICAL CREDIT RISK SUMMARY")
print(report["summary"])

print("\nHISTORICAL FINANCIAL DATA")
print(report["historical_data"].to_string(index=False))

print("\nFINANCIAL QUALITY SCORE TREND")
print(report["score_trend"].to_string(index=False))

print("\nFINANCIAL METRIC TRENDS")
print(report["metric_trends"].to_string(index=False))

print("\nCOMPONENT SCORE TREND")
print(report["component_score_trend"].to_string(index=False))

print("\nCLASSIFICATION HISTORY")
print(report["classification_history"].to_string(index=False))

print("\nTEST COMPLETED SUCCESSFULLY")
