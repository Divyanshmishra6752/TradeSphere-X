
import streamlit as st

from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

from components.sidebar import render_sidebar
from core.market_data import get_market_index_snapshot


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
# 6. LIVE MARKET SNAPSHOT
# ==================================================

render_html("""
    <div class="section-topline">
        <span class="section-label">
            INDIAN MARKET SNAPSHOT
        </span>

        <span class="demo-tag">
            YAHOO FINANCE DATA
        </span>
    </div>
""")

refresh_column, status_column = st.columns([1, 4])

with refresh_column:

    refresh_market = st.button(
        "↻ Refresh Market Data",
        key="refresh_market_snapshot",
        use_container_width=True
    )

if refresh_market:
    st.cache_data.clear()

@st.cache_data(ttl=60, show_spinner=False)
def load_market_snapshot():
    """Load and temporarily cache market index data."""

    return get_market_index_snapshot()


market_snapshot = []

try:

    with st.spinner("Fetching latest available market data..."):

        market_snapshot = load_market_snapshot()

except Exception as error:

    st.error(
        f"Unable to retrieve market snapshot: {error}"
    )


if market_snapshot:

    market_columns = st.columns(4)

    for column, item in zip(
        market_columns,
        market_snapshot
    ):

        with column:

            if item.get("status") == "Available":

                value = item.get("value")
                change_percent = item.get("change_percent")
                change = item.get("change")

                if value is not None and change_percent is not None:

                    change_class = (
                        "positive"
                        if change_percent >= 0
                        else "negative"
                    )

                    change_sign = (
                        "+"
                        if change_percent >= 0
                        else ""
                    )

                    value_display = f"{value:,.2f}"

                    change_display = (
                        f"{change_sign}{change_percent:.2f}%"
                    )

                    absolute_change = (
                        f"{change_sign}{change:,.2f}"
                    )

                    render_html(f"""
                        <div class="market-card">

                            <div class="market-name">
                                {item['name']}
                            </div>

                            <div class="market-value">
                                {value_display}
                            </div>

                            <div class="market-change {change_class}">
                                {change_display}
                            </div>

                            <div class="market-caption">
                                Daily change: {absolute_change}
                            </div>

                        </div>
                    """)

                else:

                    render_html(f"""
                        <div class="market-card">
                            <div class="market-name">
                                {item['name']}
                            </div>

                            <div class="market-value">
                                N/A
                            </div>

                            <div class="market-caption">
                                Price data unavailable
                            </div>
                        </div>
                    """)

            else:

                render_html(f"""
                    <div class="market-card">

                        <div class="market-name">
                            {item['name']}
                        </div>

                        <div class="market-value">
                            N/A
                        </div>

                        <div class="market-change negative">
                            Unavailable
                        </div>

                        <div class="market-caption">
                            Data source unavailable
                        </div>

                    </div>
                """)

    with status_column:

        available_count = sum(
            1 for item in market_snapshot
            if item.get("status") == "Available"
        )

        st.caption(
            f"{available_count}/{len(market_snapshot)} indices available · "
            "Yahoo Finance · Latest available daily data, not guaranteed "
            "real-time."
        )

else:

    st.warning(
        "Market snapshot is currently unavailable. "
        "Please try refreshing the data."
    )

render_html("<div class='section-gap'></div>")


# ==================================================
# 7. UNIFIED FINANCIAL INTELLIGENCE DASHBOARD
# ==================================================

if selected_page == "Overview":

    from pages.overview import render_overview_page

    render_overview_page()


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

    from pages.nse_stock_screener import (
        render_nse_stock_screener
    )

    render_nse_stock_screener()


# ==================================================
# 11. EQUITY RESEARCH
# ==================================================

elif selected_page == "Equity Research":

    from pages.equity_research import (
        render_equity_research_page
    )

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

    from pages.options_analytics import (
        render_options_analytics
    )

    render_options_analytics()


# ==================================================
# 15. ML INTELLIGENCE
# ==================================================

elif selected_page == "ML Intelligence":

    from pages.ml_intelligence import (
        render_ml_intelligence_page
    )

    render_ml_intelligence_page()


# ==================================================
# 16. STOCK NEWS INTELLIGENCE
# ==================================================

elif selected_page == "Stock News Intelligence":

    from pages.stock_news import (
        render_stock_news_page
    )

    render_stock_news_page()


# ==================================================
# 17. FOOTER
# ==================================================

render_html("""
    <div class="app-footer">
        <span>TRADESPHERE X</span>

        <span>
            FINANCIAL INTELLIGENCE & RISK ANALYTICS
        </span>

        <span>
            EDUCATIONAL PROJECT
        </span>
    </div>
""")
