
import streamlit as st
import pandas as pd
import numpy as np

from pathlib import Path

from components.charts import (
    render_chart_header,
    render_line_chart,
    render_area_chart,
    render_bar_chart,
    render_donut_chart,
    render_histogram,
    render_performance_chart,
    render_candlestick_chart,
    render_empty_chart
)


# Load TradeSphere X styling
BASE_DIR = Path(__file__).resolve().parent
CSS_PATH = BASE_DIR / "assets" / "styles.css"

st.set_page_config(
    page_title="TradeSphere X | Chart Test",
    page_icon="📊",
    layout="wide"
)

if CSS_PATH.exists():
    with open(CSS_PATH, "r", encoding="utf-8") as file:
        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )


st.title("TradeSphere X | Chart Component Test")
st.caption("Testing reusable financial chart components.")

# Sample data
np.random.seed(42)

dates = pd.date_range(
    start="2026-01-01",
    periods=100,
    freq="B"
)

returns = np.random.normal(0.001, 0.015, 100)

prices = 1000 * np.cumprod(1 + returns)

chart_data = pd.DataFrame({
    "Date": dates,
    "Price": prices,
    "Portfolio": 100000 * np.cumprod(1 + returns),
    "Benchmark": 100000 * np.cumprod(
        1 + np.random.normal(0.0008, 0.012, 100)
    ),
    "Volume": np.random.randint(100000, 1000000, 100),
    "Category": np.random.choice(
        ["Equity", "Debt", "Gold", "Cash"],
        100
    )
})

chart_data["Open"] = chart_data["Price"] * np.random.uniform(
    0.99, 1.01, 100
)

chart_data["High"] = chart_data[
    ["Open", "Price"]
].max(axis=1) * 1.01

chart_data["Low"] = chart_data[
    ["Open", "Price"]
].min(axis=1) * 0.99

chart_data["Close"] = chart_data["Price"]


# 1. Line chart
render_chart_header("Price Trend", "Sample market price movement")
render_line_chart(
    chart_data,
    "Date",
    "Price",
    title="Price Trend",
    color="blue"
)

# 2. Area chart
render_chart_header("Portfolio Growth")
render_area_chart(
    chart_data,
    "Date",
    "Portfolio",
    title="Portfolio Growth",
    color="cyan"
)

# 3. Bar chart
render_chart_header("Volume Analysis")
render_bar_chart(
    chart_data,
    "Date",
    "Volume",
    title="Trading Volume",
    color="purple"
)

# 4. Donut chart
allocation = pd.DataFrame({
    "Asset": ["Equity", "Debt", "Gold", "Cash"],
    "Value": [50000, 25000, 15000, 10000]
})

render_chart_header("Portfolio Allocation")
render_donut_chart(
    allocation,
    "Asset",
    "Value",
    title="Asset Allocation"
)

# 5. Histogram
render_chart_header("Return Distribution")
render_histogram(
    chart_data.assign(
        Returns=chart_data["Price"].pct_change() * 100
    ),
    "Returns",
    title="Daily Return Distribution"
)

# 6. Portfolio performance
render_chart_header("Portfolio vs Benchmark")
render_performance_chart(
    chart_data,
    "Date",
    "Portfolio",
    "Benchmark",
    title="Portfolio Performance"
)

# 7. Candlestick chart
render_chart_header("Candlestick Chart")
render_candlestick_chart(
    chart_data,
    title="Sample NSE Candlestick Chart"
)

# 8. Empty chart
render_chart_header("Empty State")
render_empty_chart(
    "This is a sample empty chart state.",
    "No Data Available"
)

st.success("All chart component tests completed.")

