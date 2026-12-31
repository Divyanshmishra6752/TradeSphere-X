
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

from components.sidebar import render_sidebar


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="TradeSphere X | Financial Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
CSS_PATH = BASE_DIR / "assets" / "styles.css"


# ==================================================
# 2. HTML RENDERING HELPER
# ==================================================

def render_html(markup):

    """Render compact HTML through Streamlit Markdown."""

    compact_html = "".join(
        line.strip() for line in markup.splitlines()
    )

    st.markdown(
        compact_html,
        unsafe_allow_html=True
    )


# ==================================================
# 3. LOAD CSS
# ==================================================

if CSS_PATH.exists():

    with open(CSS_PATH, "r", encoding="utf-8") as file:

        st.markdown(
            f"<style>{file.read()}</style>",
            unsafe_allow_html=True
        )


# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

selected_page = render_sidebar()


# ==================================================
# 5. HEADER
# ==================================================

now_ist = datetime.now(
    ZoneInfo("Asia/Kolkata")
)

header_left, header_right = st.columns([3, 1])

with header_left:

    render_html(f"""
        <div class="page-eyebrow">
            INDIAN FINANCIAL MARKETS / WORKSPACE
        </div>

        <div class="page-title">
            {selected_page}
        </div>

        <div class="page-description">
            Your intelligent workspace for portfolio research,
            quantitative analysis and risk intelligence.
        </div>
    """)

with header_right:

    render_html(f"""
        <div class="header-status">
            <div class="header-status-label">
                PLATFORM TIME
            </div>

            <div class="header-time">
                {now_ist.strftime("%H:%M:%S")}
            </div>

            <div class="header-date">
                {now_ist.strftime("%d %B %Y")} · IST
            </div>
        </div>
    """)

render_html("<div class='main-divider'></div>")


# ==================================================
# 6. MARKET SNAPSHOT
# ==================================================

market_data = [
    {
        "name": "NIFTY 50",
        "value": "24,850.65",
        "change": "+1.24%",
        "positive": True
    },
    {
        "name": "SENSEX",
        "value": "81,420.30",
        "change": "+0.86%",
        "positive": True
    },
    {
        "name": "BANK NIFTY",
        "value": "56,240.80",
        "change": "-0.42%",
        "positive": False
    },
    {
        "name": "NIFTY IT",
        "value": "38,620.45",
        "change": "+0.65%",
        "positive": True
    }
]

render_html("""
    <div class="section-topline">
        <span class="section-label">MARKET SNAPSHOT</span>
        <span class="demo-tag">SIMULATED DATA</span>
    </div>
""")

market_columns = st.columns(4)

for column, item in zip(market_columns, market_data):

    change_class = (
        "positive" if item["positive"] else "negative"
    )

    with column:

        render_html(f"""
            <div class="market-card">
                <div class="market-name">
                    {item['name']}
                </div>

                <div class="market-value">
                    {item['value']}
                </div>

                <div class="market-change {change_class}">
                    {item['change']}
                </div>

                <div class="market-caption">
                    DEMO MARKET VALUE
                </div>
            </div>
        """)

render_html("<div class='section-gap'></div>")


# ==================================================
# 7. OVERVIEW DASHBOARD
# ==================================================

if selected_page == "Overview":

    render_html("""
        <div class="section-topline">
            <span class="section-label">
                PORTFOLIO OVERVIEW
            </span>

            <span class="section-caption">
                DEMO PORTFOLIO
            </span>
        </div>
    """)

    metrics = [
        (
            "TOTAL PORTFOLIO VALUE",
            "₹12,50,000",
            "+8.42%",
            "positive"
        ),
        (
            "TOTAL INVESTED",
            "₹11,52,800",
            "Capital deployed",
            "neutral"
        ),
        (
            "TOTAL RETURNS",
            "+₹97,200",
            "+8.42%",
            "positive"
        ),
        (
            "PORTFOLIO VOLATILITY",
            "14.28%",
            "Annualised estimate",
            "neutral"
        )
    ]

    metric_columns = st.columns(4)

    for column, metric in zip(metric_columns, metrics):

        with column:

            render_html(f"""
                <div class="metric-card">
                    <div class="metric-label">
                        {metric[0]}
                    </div>

                    <div class="metric-value">
                        {metric[1]}
                    </div>

                    <div class="metric-foot {metric[3]}">
                        {metric[2]}
                    </div>
                </div>
            """)

    render_html("<div class='section-gap'></div>")

    # --------------------------------------------------
    # PERFORMANCE AND ALLOCATION
    # --------------------------------------------------

    chart_column, allocation_column = st.columns([1.8, 1])

    with chart_column:

        render_html("""
            <div class="panel-heading">
                <div>
                    <div class="panel-title">
                        Portfolio Performance
                    </div>

                    <div class="panel-subtitle">
                        Illustrative portfolio growth
                    </div>
                </div>

                <span class="panel-tag">SIMULATED</span>
            </div>
        """)

        np.random.seed(42)

        dates = pd.date_range(
            end=pd.Timestamp.now().normalize(),
            periods=90,
            freq="D"
        )

        daily_returns = np.random.normal(
            0.001,
            0.009,
            90
        )

        portfolio_values = (
            1000000 * np.cumprod(1 + daily_returns)
        )

        portfolio_values *= (
            1250000 / portfolio_values[-1]
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=dates,
                y=portfolio_values,
                mode="lines",
                name="Portfolio",
                line=dict(
                    color="#1976D2",
                    width=2.8
                ),
                fill="tozeroy",
                fillcolor="rgba(112,191,255,0.15)",
                hovertemplate=(
                    "Date: %{x|%d %b %Y}<br>"
                    "Value: ₹%{y:,.0f}<extra></extra>"
                )
            )
        )

        fig.update_layout(
            height=320,
            margin=dict(l=5, r=5, t=15, b=5),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(
                color="#526D86",
                family="Arial"
            ),
            xaxis=dict(
                showgrid=False,
                zeroline=False,
                color="#71869C"
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor="#E7F0F7",
                zeroline=False,
                tickprefix="₹",
                color="#71869C"
            ),
            showlegend=False,
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )

    with allocation_column:

        render_html("""
            <div class="panel-heading">
                <div>
                    <div class="panel-title">
                        Asset Allocation
                    </div>

                    <div class="panel-subtitle">
                        Portfolio distribution
                    </div>
                </div>

                <span class="panel-tag">DEMO</span>
            </div>
        """)

        allocation_labels = [
            "Large Cap",
            "Mid Cap",
            "Small Cap",
            "Other"
        ]

        allocation_values = [
            45,
            25,
            18,
            12
        ]

        allocation_fig = go.Figure(
            data=[
                go.Pie(
                    labels=allocation_labels,
                    values=allocation_values,
                    hole=0.72,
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
                        "%{label}: %{value}%<extra></extra>"
                    )
                )
            ]
        )

        allocation_fig.update_layout(
            height=260,
            margin=dict(l=0, r=0, t=10, b=0),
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
            allocation_fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )

        for label, value in zip(
            allocation_labels,
            allocation_values
        ):

            render_html(f"""
                <div class="allocation-row">
                    <span>{label}</span>
                    <strong>{value}%</strong>
                </div>
            """)

    # --------------------------------------------------
    # RISK INTELLIGENCE
    # --------------------------------------------------

    render_html("<div class='section-gap'></div>")

    render_html("""
        <div class="section-topline">
            <span class="section-label">
                RISK INTELLIGENCE
            </span>

            <span class="section-caption">
                ILLUSTRATIVE METRICS
            </span>
        </div>
    """)

    risk_metrics = [
        ("SHARPE RATIO", "1.42", "Risk-adjusted return"),
        ("MAX DRAWDOWN", "-8.65%", "Peak-to-trough decline"),
        ("BETA", "0.92", "Market sensitivity"),
        ("VALUE AT RISK", "₹18,500", "95% confidence · 1 day")
    ]

    risk_columns = st.columns(4)

    for column, item in zip(risk_columns, risk_metrics):

        with column:

            render_html(f"""
                <div class="risk-card">
                    <div class="risk-label">
                        {item[0]}
                    </div>

                    <div class="risk-value">
                        {item[1]}
                    </div>

                    <div class="risk-description">
                        {item[2]}
                    </div>
                </div>
            """)

    # --------------------------------------------------
    # DEVELOPMENT NOTICE
    # --------------------------------------------------

    render_html("<div class='section-gap'></div>")

    render_html("""
        <div class="notice-card">
            <div class="notice-icon">ⓘ</div>

            <div>
                <div class="notice-title">
                    DEVELOPMENT MODE
                </div>

                <div class="notice-text">
                    All market values, portfolio figures and risk metrics
                    currently displayed are simulated demonstration data.
                    Live market integration and financial calculation
                    engines are available in their respective modules.
                </div>
            </div>
        </div>
    """)


# ==================================================
# 8. PORTFOLIO MANAGEMENT
# ==================================================

elif selected_page == "Portfolio Management":

    from pages.portfolio_management import render_portfolio_page

    render_portfolio_page()


# ==================================================
# 9. PORTFOLIO OPTIMIZATION
# ==================================================

elif selected_page == "Portfolio Optimization":

    from pages.portfolio_optimization import (
        render_portfolio_optimization_page
    )

    render_portfolio_optimization_page()


# ==================================================
# 10. NSE STOCK SCREENER
# ==================================================

elif selected_page == "NSE Stock Screener":

    from pages.nse_stock_screener import render_nse_stock_screener

    render_nse_stock_screener()


# ==================================================
# 11. EQUITY RESEARCH
# ==================================================

elif selected_page == "Equity Research":

    from pages.equity_research import render_equity_research_page

    render_equity_research_page()


# ==================================================
# 12. QUANTITATIVE RESEARCH
# ==================================================

elif selected_page == "Quantitative Research":

    from pages.quantitative_research import (
        render_quantitative_research_page
    )

    render_quantitative_research_page()


# ==================================================
# 13. RISK INTELLIGENCE
# ==================================================

elif selected_page == "Risk Intelligence":

    from pages.risk_intelligence import (
        render_risk_intelligence_page
    )

    render_risk_intelligence_page()


# ==================================================
# 14. OPTIONS ANALYTICS
# ==================================================

elif selected_page == "Options Analytics":

    from pages.options_analytics import render_options_analytics

    render_options_analytics()


# ==================================================
# 15. ML INTELLIGENCE
# ==================================================

elif selected_page == "ML Intelligence":

    from pages.ml_intelligence import render_ml_intelligence_page

    render_ml_intelligence_page()


# ==================================================
# 16. FOOTER
# ==================================================

render_html("""
    <div class="app-footer">
        <span>TRADESPHERE X</span>
        <span>
            FINANCIAL INTELLIGENCE & RISK ANALYTICS
        </span>
        <span>
            EDUCATIONAL PROJECT · DEMO DATA
        </span>
    </div>
""")
