
from core.valuation_engine import generate_comparable_company_report

report = generate_comparable_company_report(
    target_symbol="RELIANCE",
    peer_symbols=[
        "ONGC",
        "IOC",
        "BPCL"
    ]
)

print("\nCOMPARABLE COMPANY SUMMARY")
print(report["summary"])

print("\nVALUATION MULTIPLES")
print(report["median_table"])

print("\nIMPLIED VALUATION")
print(report["valuation_table"])

print("\nCOMPANY COMPARISON")
print(report["comparison_table"])

print("\nFAILED PEERS")
print(report["failed_peers"])
