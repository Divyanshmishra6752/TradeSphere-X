import streamlit as st

PLANS = {
    "Portfolio management": "Portfolios, buy and sell records, profit and loss, allocation (Phase 2).",
    "Risk intelligence": "Beta, Sortino, VaR, CVaR, correlation (Phase 3) and stress tests (Phase 5).",
    "Quantitative research": "Optimisation (Phase 4), Monte Carlo and backtesting (Phase 8).",
    "Equity research": "Company financials, ratios and valuation (Phase 6).",
}


def planned(name):
    def page():
        st.title(name)
        st.info(f"Not built yet. Planned: {PLANS[name]}")
    return page
