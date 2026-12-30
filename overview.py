import numpy as np
import pandas as pd
import streamlit as st

from components.charts import line_chart
from core import performance_engine as pe


def sample_prices() -> pd.Series:
    """Seeded, simulated series. Not market data."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2025-01-01", periods=252)
    return pd.Series(100 * np.cumprod(1 + rng.normal(0.0004, 0.011, 252)), index=dates)


def render():
    st.title("Price performance overview")
    file = st.file_uploader("Upload price history (CSV with date and close columns)", type="csv")
    rf = st.number_input("Annual risk-free rate (%)", 0.0, 20.0, 6.0, 0.25,
                         help="An assumption you choose, used in the Sharpe ratio.") / 100
    if file is None:
        prices = sample_prices()
        source = "Simulated sample data (random seed 42), not real market prices"
        st.warning(source)
    else:
        try:
            prices = pe.clean_prices(pd.read_csv(file))
        except (ValueError, pd.errors.ParserError) as err:
            st.error(f"Could not read the file. {err}")
            return
        source = f"Your upload: {file.name} (adjust for splits and dividends before upload)"

    st.caption(f"Source: {source}. Data from {prices.index[0]:%d %b %Y} "
               f"to {prices.index[-1]:%d %b %Y}.")
    dd = pe.drawdown(prices)
    sharpe = pe.sharpe_ratio(prices, rf)
    cols = st.columns(4)
    cols[0].metric("Total return", f"{pe.total_return(prices):.2%}")
    cols[1].metric("Annualised volatility", f"{pe.annualised_volatility(prices):.2%}")
    cols[2].metric("Sharpe ratio", "n/a" if np.isnan(sharpe) else f"{sharpe:.2f}")
    cols[3].metric("Maximum drawdown", f"{dd.min():.2%}")

    st.plotly_chart(line_chart(prices, "Closing price"))
    st.plotly_chart(line_chart(dd, "Drawdown from peak", "#FF7B7B", ".0%", "tozeroy"))

    with st.expander("How these are calculated, and their limits"):
        st.markdown(
            "- **Total return:** last price ÷ first price − 1.\n"
            "- **Annualised volatility:** standard deviation of daily returns × √252. "
            "Assumes daily rows and returns that don't depend on each other.\n"
            "- **Sharpe ratio:** (average daily return × 252 − risk-free rate) ÷ volatility. "
            "It treats upward and downward swings as equal risk.\n"
            "- **Maximum drawdown:** the largest fall from an earlier peak. "
            "It depends on the period you choose.\n\n"
            "Past performance does not predict future results.")
