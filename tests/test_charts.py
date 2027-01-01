import pandas as pd
import pytest
from unittest.mock import patch

from components.charts import (
    render_line_chart,
    render_area_chart,
    render_bar_chart,
    render_donut_chart,
    render_histogram,
    render_performance_chart,
    render_candlestick_chart,
    render_empty_chart,
)


@pytest.fixture
def chart_data():
    dates = pd.date_range("2026-01-01", periods=5, freq="B")

    return pd.DataFrame({
        "Date": dates,
        "Price": [100, 102, 101, 105, 108],
        "Portfolio": [10000, 10200, 10100, 10500, 10800],
        "Benchmark": [10000, 10100, 10200, 10300, 10400],
        "Volume": [1000, 1200, 900, 1500, 1800],
        "Open": [99, 101, 102, 103, 106],
        "High": [102, 104, 105, 107, 110],
        "Low": [98, 100, 100, 102, 105],
        "Close": [101, 103, 104, 106, 109],
    })


def test_line_chart_renders(chart_data):
    with patch("components.charts.st.plotly_chart") as mock_chart:
        render_line_chart(chart_data, "Date", "Price")
        mock_chart.assert_called_once()


def test_area_chart_renders(chart_data):
    with patch("components.charts.st.plotly_chart") as mock_chart:
        render_area_chart(chart_data, "Date", "Portfolio")
        mock_chart.assert_called_once()


def test_bar_chart_renders(chart_data):
    with patch("components.charts.st.plotly_chart") as mock_chart:
        render_bar_chart(chart_data, "Date", "Volume")
        mock_chart.assert_called_once()


def test_donut_chart_renders():
    allocation = pd.DataFrame({
        "Asset": ["Equity", "Debt", "Gold"],
        "Value": [50000, 30000, 20000],
    })

    with patch("components.charts.st.plotly_chart") as mock_chart:
        render_donut_chart(allocation, "Asset", "Value")
        mock_chart.assert_called_once()


def test_histogram_renders(chart_data):
    with patch("components.charts.st.plotly_chart") as mock_chart:
        render_histogram(chart_data, "Price")
        mock_chart.assert_called_once()


def test_performance_chart_renders(chart_data):
    with patch("components.charts.st.plotly_chart") as mock_chart:
        render_performance_chart(
            chart_data, "Date", "Portfolio", "Benchmark"
        )
        mock_chart.assert_called_once()


def test_candlestick_chart_renders(chart_data):
    with patch("components.charts.st.plotly_chart") as mock_chart:
        render_candlestick_chart(chart_data)
        mock_chart.assert_called_once()


def test_empty_chart_renders():
    with patch("components.charts.st.markdown") as mock_markdown:
        render_empty_chart()
        mock_markdown.assert_called_once()


def test_line_chart_rejects_empty_dataframe():
    with pytest.raises(ValueError, match="cannot be empty"):
        render_line_chart(pd.DataFrame(), "Date", "Price")


def test_line_chart_rejects_missing_column(chart_data):
    with pytest.raises(ValueError, match="was not found"):
        render_line_chart(chart_data, "Date", "Missing")


def test_line_chart_rejects_non_numeric_data():
    data = pd.DataFrame({
        "Date": pd.date_range("2026-01-01", periods=3),
        "Price": ["invalid", "unknown", "unavailable"],
    })

    with pytest.raises(ValueError, match="No valid numeric"):
        render_line_chart(data, "Date", "Price")


def test_bar_chart_rejects_invalid_orientation(chart_data):
    with pytest.raises(ValueError, match="Orientation must be"):
        render_bar_chart(
            chart_data, "Date", "Volume", orientation="diagonal"
        )


def test_donut_chart_rejects_non_positive_values():
    data = pd.DataFrame({
        "Asset": ["Equity", "Debt"],
        "Value": [0, -100],
    })

    with pytest.raises(ValueError, match="positive numeric values"):
        render_donut_chart(data, "Asset", "Value")


def test_histogram_rejects_invalid_data():
    data = pd.DataFrame({
        "Returns": ["invalid", "unknown"],
    })

    with pytest.raises(ValueError, match="valid numeric observations"):
        render_histogram(data, "Returns")


def test_candlestick_rejects_invalid_high_low(chart_data):
    invalid_data = chart_data.copy()
    invalid_data.loc[0, "High"] = 90
    invalid_data.loc[0, "Low"] = 95

    with pytest.raises(ValueError, match="High cannot be below Low"):
        render_candlestick_chart(invalid_data)
