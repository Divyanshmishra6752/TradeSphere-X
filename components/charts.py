
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from plotly.subplots import make_subplots


# ==========================================================
# 1. CENTRAL CHART CONFIGURATION
# ==========================================================

CHART_COLORS = {
    "blue": "#3788F5",
    "cyan": "#06B6D4",
    "green": "#16A879",
    "red": "#E05260",
    "orange": "#F59E0B",
    "purple": "#8B5CF6",
    "pink": "#EC4899",
    "yellow": "#EAB308",
    "grey": "#94A3B8"
}

CHART_TEMPLATE = "plotly_white"

DEFAULT_LAYOUT = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {
        "family": "Arial, sans-serif",
        "color": "#334155",
        "size": 12
    },
    "margin": {
        "l": 20,
        "r": 20,
        "t": 55,
        "b": 20
    },
    "hovermode": "x unified",
    "legend": {
        "orientation": "h",
        "yanchor": "bottom",
        "y": 1.02,
        "xanchor": "left",
        "x": 0
    }
}


# ==========================================================
# 2. DATA VALIDATION
# ==========================================================

def _validate_dataframe(data):

    if not isinstance(data, pd.DataFrame):
        raise ValueError("Chart data must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Chart data cannot be empty.")

    return data.copy()


def _validate_column(data, column):

    if column not in data.columns:
        raise ValueError(
            f"Column '{column}' was not found in chart data."
        )


def _get_color(color):

    if color in CHART_COLORS:
        return CHART_COLORS[color]

    if isinstance(color, str) and color.strip():
        return color

    return CHART_COLORS["blue"]


def _clean_numeric_data(data, x_column, y_column):

    _validate_column(data, x_column)
    _validate_column(data, y_column)

    cleaned = data[[x_column, y_column]].copy()

    cleaned[y_column] = pd.to_numeric(
        cleaned[y_column],
        errors="coerce"
    )

    cleaned = cleaned.dropna(
        subset=[x_column, y_column]
    )

    if cleaned.empty:
        raise ValueError("No valid numeric chart observations found.")

    return cleaned


# ==========================================================
# 3. CHART HEADER
# ==========================================================

def render_chart_header(
    title,
    subtitle=None,
    icon=None
):

    icon_html = (
        f'<span style="margin-right:8px;">{icon}</span>'
        if icon else ""
    )

    subtitle_html = (
        f'<div style="font-size:12px;color:#718096;'
        f'margin-top:4px;">{subtitle}</div>'
        if subtitle else ""
    )

    st.markdown(
        f"""
        <div style="
            margin: 8px 0 16px 0;
            padding: 4px 0 10px 0;
            border-bottom: 1px solid #E2EAF3;
        ">
            <div style="
                color:#172B4D;
                font-size:18px;
                font-weight:700;
            ">
                {icon_html}{title}
            </div>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================================
# 4. COMMON CHART RENDERER
# ==========================================================

def _render_chart(
    fig,
    height=400,
    key=None,
    show_legend=True
):

    fig.update_layout(
        template=CHART_TEMPLATE,
        height=height,
        showlegend=show_legend,
        **DEFAULT_LAYOUT
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#EDF2F7",
        zeroline=False,
        showline=False
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EDF2F7",
        zeroline=False,
        showline=False
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key=key,
        config={
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": True,
            "modeBarButtonsToRemove": [
                "lasso2d",
                "select2d"
            ]
        }
    )


# ==========================================================
# 5. LINE CHART
# ==========================================================

def render_line_chart(
    data,
    x_column,
    y_column,
    title="Line Chart",
    color="blue",
    y_title=None,
    x_title=None,
    height=400,
    show_markers=False,
    key=None
):

    data = _validate_dataframe(data)

    cleaned = _clean_numeric_data(
        data,
        x_column,
        y_column
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=cleaned[x_column],
            y=cleaned[y_column],
            mode=(
                "lines+markers"
                if show_markers
                else "lines"
            ),
            name=y_column,
            line=dict(
                color=_get_color(color),
                width=2.5
            ),
            marker=dict(size=5),
            hovertemplate=(
                "%{x}<br>"
                "%{y:,.2f}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title=x_title or x_column,
        yaxis_title=y_title or y_column
    )

    _render_chart(
        fig,
        height=height,
        key=key
    )


# ==========================================================
# 6. AREA CHART
# ==========================================================

def render_area_chart(
    data,
    x_column,
    y_column,
    title="Area Chart",
    color="blue",
    y_title=None,
    height=400,
    key=None
):

    data = _validate_dataframe(data)

    cleaned = _clean_numeric_data(
        data,
        x_column,
        y_column
    )

    chart_color = _get_color(color)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=cleaned[x_column],
            y=cleaned[y_column],
            mode="lines",
            name=y_column,
            line=dict(
                color=chart_color,
                width=2
            ),
            fill="tozeroy",
            fillcolor="rgba(55,136,245,0.12)",
            hovertemplate=(
                "%{x}<br>"
                "%{y:,.2f}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title=title,
        yaxis_title=y_title or y_column,
        xaxis_title=x_column
    )

    _render_chart(
        fig,
        height=height,
        key=key
    )


# ==========================================================
# 7. BAR CHART
# ==========================================================

def render_bar_chart(
    data,
    x_column,
    y_column,
    title="Bar Chart",
    color="blue",
    orientation="v",
    height=400,
    key=None
):

    data = _validate_dataframe(data)

    cleaned = _clean_numeric_data(
        data,
        x_column,
        y_column
    )

    if orientation not in ["v", "h"]:
        raise ValueError(
            "Orientation must be 'v' or 'h'."
        )

    fig = go.Figure()

    if orientation == "v":

        fig.add_trace(
            go.Bar(
                x=cleaned[x_column],
                y=cleaned[y_column],
                marker_color=_get_color(color),
                name=y_column,
                hovertemplate=(
                    "%{x}<br>"
                    "%{y:,.2f}"
                    "<extra></extra>"
                )
            )
        )

    else:

        fig.add_trace(
            go.Bar(
                x=cleaned[y_column],
                y=cleaned[x_column],
                orientation="h",
                marker_color=_get_color(color),
                name=y_column,
                hovertemplate=(
                    "%{y}<br>"
                    "%{x:,.2f}"
                    "<extra></extra>"
                )
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title=(
            y_column if orientation == "h"
            else x_column
        ),
        yaxis_title=(
            x_column if orientation == "h"
            else y_column
        )
    )

    _render_chart(
        fig,
        height=height,
        key=key
    )


# ==========================================================
# 8. DONUT CHART
# ==========================================================

def render_donut_chart(
    data,
    label_column,
    value_column,
    title="Asset Allocation",
    height=400,
    hole=0.60,
    key=None
):

    data = _validate_dataframe(data)

    _validate_column(data, label_column)
    _validate_column(data, value_column)

    cleaned = data[
        [label_column, value_column]
    ].copy()

    cleaned[value_column] = pd.to_numeric(
        cleaned[value_column],
        errors="coerce"
    )

    cleaned = cleaned.dropna()

    cleaned = cleaned[
        cleaned[value_column] > 0
    ]

    if cleaned.empty:
        raise ValueError(
            "Donut chart requires positive numeric values."
        )

    fig = go.Figure()

    fig.add_trace(
        go.Pie(
            labels=cleaned[label_column],
            values=cleaned[value_column],
            hole=hole,
            textinfo="label+percent",
            hovertemplate=(
                "%{label}<br>"
                "Value: %{value:,.2f}<br>"
                "Share: %{percent}"
                "<extra></extra>"
            ),
            marker=dict(
                line=dict(
                    color="#FFFFFF",
                    width=2
                )
            )
        )
    )

    fig.update_layout(
        title=title,
        showlegend=True
    )

    _render_chart(
        fig,
        height=height,
        key=key
    )


# ==========================================================
# 9. HISTOGRAM
# ==========================================================

def render_histogram(
    data,
    column,
    title="Distribution Analysis",
    bins=30,
    color="blue",
    height=400,
    key=None
):

    data = _validate_dataframe(data)

    _validate_column(data, column)

    values = pd.to_numeric(
        data[column],
        errors="coerce"
    ).dropna()

    if values.empty:
        raise ValueError(
            "Histogram requires valid numeric observations."
        )

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=values,
            nbinsx=bins,
            marker_color=_get_color(color),
            opacity=0.85,
            name=column,
            hovertemplate=(
                "Range: %{x}<br>"
                "Frequency: %{y}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title=column,
        yaxis_title="Frequency",
        bargap=0.08
    )

    _render_chart(
        fig,
        height=height,
        key=key
    )


# ==========================================================
# 10. PORTFOLIO PERFORMANCE CHART
# ==========================================================

def render_performance_chart(
    data,
    date_column,
    portfolio_column,
    benchmark_column=None,
    title="Portfolio Performance",
    height=450,
    key=None
):

    data = _validate_dataframe(data)

    _validate_column(data, date_column)
    _validate_column(data, portfolio_column)

    cleaned = data.copy()

    cleaned[date_column] = pd.to_datetime(
        cleaned[date_column],
        errors="coerce"
    )

    cleaned[portfolio_column] = pd.to_numeric(
        cleaned[portfolio_column],
        errors="coerce"
    )

    cleaned = cleaned.dropna(
        subset=[
            date_column,
            portfolio_column
        ]
    )

    if cleaned.empty:
        raise ValueError(
            "No valid portfolio performance data found."
        )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=cleaned[date_column],
            y=cleaned[portfolio_column],
            name="Portfolio",
            mode="lines",
            line=dict(
                color=CHART_COLORS["blue"],
                width=2.8
            )
        )
    )

    if benchmark_column is not None:

        _validate_column(
            cleaned,
            benchmark_column
        )

        cleaned[benchmark_column] = pd.to_numeric(
            cleaned[benchmark_column],
            errors="coerce"
        )

        benchmark_data = cleaned.dropna(
            subset=[benchmark_column]
        )

        if not benchmark_data.empty:

            fig.add_trace(
                go.Scatter(
                    x=benchmark_data[date_column],
                    y=benchmark_data[benchmark_column],
                    name="Benchmark",
                    mode="lines",
                    line=dict(
                        color=CHART_COLORS["orange"],
                        width=2,
                        dash="dash"
                    )
                )
            )

    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Portfolio Value (₹)"
    )

    fig.update_yaxes(
        tickprefix="₹",
        separatethousands=True
    )

    _render_chart(
        fig,
        height=height,
        key=key
    )


# ==========================================================
# 11. CANDLESTICK CHART
# ==========================================================

def render_candlestick_chart(
    data,
    date_column="Date",
    open_column="Open",
    high_column="High",
    low_column="Low",
    close_column="Close",
    title="Price Action",
    show_volume=True,
    height=650,
    key=None
):

    data = _validate_dataframe(data)

    required_columns = [
        date_column,
        open_column,
        high_column,
        low_column,
        close_column
    ]

    for column in required_columns:
        _validate_column(data, column)

    cleaned = data.copy()

    cleaned[date_column] = pd.to_datetime(
        cleaned[date_column],
        errors="coerce"
    )

    for column in [
        open_column,
        high_column,
        low_column,
        close_column
    ]:

        cleaned[column] = pd.to_numeric(
            cleaned[column],
            errors="coerce"
        )

    cleaned = cleaned.dropna(
        subset=required_columns
    ).sort_values(date_column)

    if cleaned.empty:
        raise ValueError(
            "No valid OHLC records found."
        )

    if (
        cleaned[high_column] < cleaned[low_column]
    ).any():

        raise ValueError(
            "Invalid OHLC data: High cannot be below Low."
        )

    if show_volume and "Volume" in cleaned.columns:

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.75, 0.25]
        )

    else:

        fig = make_subplots(
            rows=1,
            cols=1
        )

    fig.add_trace(
        go.Candlestick(
            x=cleaned[date_column],
            open=cleaned[open_column],
            high=cleaned[high_column],
            low=cleaned[low_column],
            close=cleaned[close_column],
            name="Price",
            increasing_line_color=CHART_COLORS["green"],
            decreasing_line_color=CHART_COLORS["red"]
        ),
        row=1,
        col=1
    )

    if show_volume and "Volume" in cleaned.columns:

        volume_colors = np.where(
            cleaned[close_column] >= cleaned[open_column],
            CHART_COLORS["green"],
            CHART_COLORS["red"]
        )

        fig.add_trace(
            go.Bar(
                x=cleaned[date_column],
                y=cleaned["Volume"],
                marker_color=volume_colors,
                name="Volume"
            ),
            row=2,
            col=1
        )

    fig.update_layout(
        title=title,
        xaxis_rangeslider_visible=False,
        dragmode="pan",
        hovermode="x unified"
    )

    fig.update_yaxes(
        title_text="Price (₹)",
        tickprefix="₹",
        row=1,
        col=1
    )

    _render_chart(
        fig,
        height=height,
        key=key
    )


# ==========================================================
# 12. EMPTY CHART STATE
# ==========================================================

def render_empty_chart(
    message="No chart data available.",
    title="Chart"
):

    st.markdown(
        f"""
        <div style="
            background:linear-gradient(
                135deg,
                #F7FBFF,
                #EAF4FF
            );
            border:1px solid #D8E8F8;
            border-radius:14px;
            padding:35px 20px;
            text-align:center;
            margin:10px 0 20px 0;
        ">
            <div style="
                font-size:28px;
                margin-bottom:10px;
            ">
                ◈
            </div>

            <div style="
                font-size:16px;
                font-weight:700;
                color:#24466B;
            ">
                {title}
            </div>

            <div style="
                font-size:13px;
                color:#718096;
                margin-top:8px;
            ">
                {message}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
