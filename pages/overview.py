
"""
TradeSphere X - Unified Financial Intelligence Dashboard

Provides a consolidated overview of:
1. Portfolio performance
2. Portfolio allocation
3. Risk intelligence
4. Portfolio holdings

IMPORTANT:
All figures in this initial dashboard are simulated demonstration data.
They are not live market prices or actual portfolio calculations.
"""

import textwrap

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go


# ============================================================
# 1. DASHBOARD CONFIGURATION
# ============================================================

INITIAL_PORTFOLIO_VALUE = 1_250_000
INITIAL_INVESTED_VALUE = 1_152_800


# ============================================================
# 2. HTML RENDERING AND FORMATTING HELPERS
# ============================================================

def render_html(markup):
    """
    Render custom HTML directly using Streamlit's HTML component.
    """

    cleaned_markup = textwrap.dedent(markup).strip()

    st.html(cleaned_markup)


def format_inr(value):
    """Format a number using Indian currency grouping."""

    return f"₹{float(value):,.2f}"


def render_section_heading(title, subtitle=None, tag=None):

    heading_column, tag_column = st.columns([4, 1])

    with heading_column:

        render_html(
            f"""
            <div style="
                margin-top:12px;
                margin-bottom:14px;
            ">
                <div style="
                    font-size:11px;
                    font-weight:700;
                    letter-spacing:1.5px;
                    color:#52718C;
                ">
                    {title.upper()}
                </div>

                <div style="
                    font-size:12px;
                    color:#8195A8;
                    margin-top:4px;
                ">
                    {subtitle or ""}
                </div>
            </div>
            """
        )

    with tag_column:

        if tag:

            render_html(
                f"""
                <div style="
                    text-align:right;
                    font-size:10px;
                    font-weight:700;
                    color:#3978B8;
                    background:#EAF4FC;
                    padding:6px 9px;
                    border-radius:6px;
                    display:inline-block;
                    float:right;
                ">
                    {tag}
                </div>
                """
            )


def render_metric_card(
    label,
    value,
    description,
    value_color="#17324D"
):

    render_html(
        f"""
        <div class="metric-card">

            <div class="metric-label">
                {label}
            </div>

            <div class="metric-value" style="color:{value_color};">
                {value}
            </div>

            <div class="metric-foot neutral">
                {description}
            </div>

        </div>
        """
    )


# ============================================================
# 3. SIMULATED DASHBOARD DATA
# ============================================================

def generate_performance_data(days=90):

    """
    Generate reproducible illustrative portfolio performance data.
    """

    rng = np.random.default_rng(42)

    dates = pd.bdate_range(
        end=pd.Timestamp.today().normalize(),
        periods=days
    )

    daily_returns = rng.normal(
        loc=0.00055,
        scale=0.009,
        size=len(dates)
    )

    values = INITIAL_INVESTED_VALUE * np.cumprod(
        1 + daily_returns
    )

    values = (
        values / values[-1]
    ) * INITIAL_PORTFOLIO_VALUE

    return pd.DataFrame(
        {
            "Date": dates,
            "Portfolio Value": values
        }
    )


def generate_holdings_data():

    """
    Generate illustrative portfolio holdings.
    """

    holdings = [
        {
            "Company": "Reliance Industries",
            "Symbol": "RELIANCE",
            "Sector": "Energy",
            "Quantity": 20,
            "Average Price": 1250.00,
            "Current Price": 1420.00
        },
        {
            "Company": "Tata Consultancy Services",
            "Symbol": "TCS",
            "Sector": "Information Technology",
            "Quantity": 15,
            "Average Price": 3450.00,
            "Current Price": 3720.00
        },
        {
            "Company": "HDFC Bank",
            "Symbol": "HDFCBANK",
            "Sector": "Banking",
            "Quantity": 40,
            "Average Price": 1520.00,
            "Current Price": 1680.00
        },
        {
            "Company": "Infosys",
            "Symbol": "INFY",
            "Sector": "Information Technology",
            "Quantity": 25,
            "Average Price": 1420.00,
            "Current Price": 1510.00
        },
        {
            "Company": "ICICI Bank",
            "Symbol": "ICICIBANK",
            "Sector": "Banking",
            "Quantity": 30,
            "Average Price": 1050.00,
            "Current Price": 1180.00
        }
    ]

    df = pd.DataFrame(holdings)

    df["Invested Value"] = (
        df["Quantity"] * df["Average Price"]
    )

    df["Current Value"] = (
        df["Quantity"] * df["Current Price"]
    )

    df["P&L"] = (
        df["Current Value"] - df["Invested Value"]
    )

    df["Return (%)"] = (
        df["P&L"] / df["Invested Value"] * 100
    )

    return df


# ============================================================
# 4. PORTFOLIO PERFORMANCE CHART
# ============================================================

def render_performance_chart():

    period_options = {
        "1 Month": 22,
        "3 Months": 66,
        "6 Months": 132,
        "1 Year": 252
    }

    selected_period = st.selectbox(
        "Performance period",
        options=list(period_options.keys()),
        index=1,
        key="overview_performance_period"
    )

    performance_df = generate_performance_data(
        period_options[selected_period]
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=performance_df["Date"],
            y=performance_df["Portfolio Value"],
            mode="lines",
            name="Portfolio Value",
            line=dict(
                color="#1976D2",
                width=2.5
            ),
            fill="tozeroy",
            fillcolor="rgba(112,191,255,0.13)",
            hovertemplate=(
                "Date: %{x|%d %b %Y}<br>"
                "Value: ₹%{y:,.2f}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        height=330,
        margin=dict(
            l=5,
            r=5,
            t=15,
            b=5
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            color="#526D86",
            family="Arial"
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#E7F0F7",
            zeroline=False,
            tickprefix="₹",
            tickformat=",.0f"
        ),
        showlegend=False,
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={
            "displayModeBar": False
        }
    )


# ============================================================
# 5. ASSET ALLOCATION
# ============================================================

def render_asset_allocation():

    allocation = {
        "Large Cap": 45,
        "Mid Cap": 25,
        "Small Cap": 18,
        "Other": 12
    }

    fig = go.Figure(
        data=[
            go.Pie(
                labels=list(allocation.keys()),
                values=list(allocation.values()),
                hole=0.70,
                marker=dict(
                    colors=[
                        "#1976D2",
                        "#70BFFF",
                        "#9ACFF3",
                        "#DCEAF5"
                    ],
                    line=dict(
                        color="#FFFFFF",
                        width=3
                    )
                ),
                textinfo="none",
                hovertemplate=(
                    "%{label}: %{value}%"
                    "<extra></extra>"
                )
            )
        ]
    )

    fig.update_layout(
        height=270,
        margin=dict(
            l=0,
            r=0,
            t=5,
            b=5
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        showlegend=False,
        annotations=[
            dict(
                text=(
                    "<b>100%</b><br>"
                    "<span style='font-size:10px'>"
                    "ALLOCATED</span>"
                ),
                x=0.5,
                y=0.5,
                font=dict(
                    size=19,
                    color="#17324D"
                ),
                showarrow=False
            )
        ]
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={
            "displayModeBar": False
        }
    )

    for label, percentage in allocation.items():

        render_html(
            f"""
            <div class="allocation-row">
                <span>{label}</span>
                <strong>{percentage}%</strong>
            </div>
            """
        )


# ============================================================
# 6. RISK INTELLIGENCE
# ============================================================

def render_risk_overview():

    risk_metrics = [
        (
            "SHARPE RATIO",
            "1.42",
            "Risk-adjusted return"
        ),
        (
            "MAX DRAWDOWN",
            "-8.65%",
            "Peak-to-trough decline"
        ),
        (
            "BETA",
            "0.92",
            "Market sensitivity"
        ),
        (
            "VALUE AT RISK",
            "₹18,500",
            "95% confidence · 1 day"
        )
    ]

    columns = st.columns(4)

    for column, metric in zip(columns, risk_metrics):

        with column:

            render_html(
                f"""
                <div class="risk-card">

                    <div class="risk-label">
                        {metric[0]}
                    </div>

                    <div class="risk-value">
                        {metric[1]}
                    </div>

                    <div class="risk-description">
                        {metric[2]}
                    </div>

                </div>
                """
            )


# ============================================================
# 7. HOLDINGS TABLE
# ============================================================

def render_holdings_overview():

    holdings_df = generate_holdings_data()

    display_df = holdings_df[
        [
            "Company",
            "Symbol",
            "Sector",
            "Quantity",
            "Current Price",
            "Current Value",
            "P&L",
            "Return (%)"
        ]
    ].copy()

    display_df["Current Price"] = (
        display_df["Current Price"].map(format_inr)
    )

    display_df["Current Value"] = (
        display_df["Current Value"].map(format_inr)
    )

    display_df["P&L"] = (
        display_df["P&L"].map(format_inr)
    )

    display_df["Return (%)"] = (
        display_df["Return (%)"].map(
            lambda value: f"{value:+.2f}%"
        )
    )

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True
    )


# ============================================================
# 8. MAIN OVERVIEW PAGE
# ============================================================

def render_overview_page():

    # --------------------------------------------------------
    # TOP SECTION
    # --------------------------------------------------------

    render_html(
        """
        <div class="section-topline">
            <span class="section-label">
                UNIFIED FINANCIAL INTELLIGENCE
            </span>

            <span class="demo-tag">
                SIMULATED DATA
            </span>
        </div>
        """
    )

    # --------------------------------------------------------
    # PORTFOLIO SUMMARY
    # --------------------------------------------------------

    render_section_heading(
        "Portfolio Overview",
        "Consolidated portfolio performance and capital allocation",
        "DEMO PORTFOLIO"
    )

    total_returns = (
        INITIAL_PORTFOLIO_VALUE - INITIAL_INVESTED_VALUE
    )

    return_percentage = (
        total_returns / INITIAL_INVESTED_VALUE * 100
    )

    metrics = [
        (
            "TOTAL PORTFOLIO VALUE",
            format_inr(INITIAL_PORTFOLIO_VALUE),
            "Current illustrative value",
            "#17324D"
        ),
        (
            "TOTAL INVESTED",
            format_inr(INITIAL_INVESTED_VALUE),
            "Capital deployed",
            "#17324D"
        ),
        (
            "TOTAL RETURNS",
            f"+{format_inr(total_returns)}",
            f"+{return_percentage:.2f}% overall return",
            "#16865C"
        ),
        (
            "PORTFOLIO VOLATILITY",
            "14.28%",
            "Annualised estimate",
            "#17324D"
        )
    ]

    metric_columns = st.columns(4)

    for column, metric in zip(metric_columns, metrics):

        with column:

            render_metric_card(
                metric[0],
                metric[1],
                metric[2],
                metric[3]
            )

    # --------------------------------------------------------
    # PERFORMANCE AND ALLOCATION
    # --------------------------------------------------------

    render_html(
        "<div style='height:20px;'></div>"
    )

    performance_column, allocation_column = st.columns(
        [1.8, 1]
    )

    with performance_column:

        render_html(
            """
            <div class="panel-heading">
                <div>
                    <div class="panel-title">
                        Portfolio Performance
                    </div>

                    <div class="panel-subtitle">
                        Illustrative historical portfolio growth
                    </div>
                </div>

                <span class="panel-tag">SIMULATED</span>
            </div>
            """
        )

        render_performance_chart()

    with allocation_column:

        render_html(
            """
            <div class="panel-heading">
                <div>
                    <div class="panel-title">
                        Asset Allocation
                    </div>

                    <div class="panel-subtitle">
                        Illustrative portfolio distribution
                    </div>
                </div>

                <span class="panel-tag">DEMO</span>
            </div>
            """
        )

        render_asset_allocation()

    # --------------------------------------------------------
    # RISK INTELLIGENCE
    # --------------------------------------------------------

    render_html(
        "<div style='height:20px;'></div>"
    )

    render_section_heading(
        "Risk Intelligence",
        "Portfolio-level risk and risk-adjusted performance indicators",
        "ILLUSTRATIVE"
    )

    render_risk_overview()

    # --------------------------------------------------------
    # HOLDINGS
    # --------------------------------------------------------

    render_html(
        "<div style='height:20px;'></div>"
    )

    render_section_heading(
        "Portfolio Holdings",
        "Illustrative equity positions and unrealised performance",
        "DEMO HOLDINGS"
    )

    render_holdings_overview()

    # --------------------------------------------------------
    # DEVELOPMENT NOTICE
    # --------------------------------------------------------

    render_html(
        """
        <div class="notice-card">

            <div class="notice-icon">
                ⓘ
            </div>

            <div>
                <div class="notice-title">
                    DEMONSTRATION DASHBOARD
                </div>

                <div class="notice-text">
                    The portfolio values, holdings, performance chart,
                    allocation percentages and risk metrics on this page
                    are simulated demonstration data. They are not live
                    market values or calculated from your saved portfolio.
                    Actual portfolio and risk calculations are available
                    through their dedicated TradeSphere X modules.
                </div>
            </div>

        </div>
        """
    )
