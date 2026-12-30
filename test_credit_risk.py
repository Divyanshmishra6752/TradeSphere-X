
from core.credit_risk_engine import generate_credit_risk_report


financial_data = {
    "total_debt": 500000,
    "total_assets": 1500000,
    "total_equity": 800000,
    "current_assets": 600000,
    "current_liabilities": 300000,
    "ebit": 200000,
    "interest_expense": 30000,
    "operating_cash_flow": 150000
}

report = generate_credit_risk_report(financial_data)

print("\nCREDIT RISK REPORT")
print(report["metrics_table"])

print("\nFINANCIAL QUALITY SCORE")
print(report["score"])

print("\nCLASSIFICATION")
print(report["classification"])

print("\nWARNINGS")
print(report["warnings"])
