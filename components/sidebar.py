
import streamlit as st


# ==========================================================
# 1. HTML RENDERING HELPER
# ==========================================================

def render_sidebar_html(markup):
    """Render compact sidebar HTML."""

    compact_html = "".join(
        line.strip() for line in markup.splitlines()
    )

    st.markdown(
        compact_html,
        unsafe_allow_html=True
    )


# ==========================================================
# 2. NAVIGATION CONFIGURATION
# ==========================================================

NAVIGATION = {
    "◈  Overview": "Overview",
    "▦  Portfolio Management": "Portfolio Management",
    "⚖  Portfolio Optimization": "Portfolio Optimization",
    "⌁  NSE Stock Screener": "NSE Stock Screener",
    "⌁  Risk Intelligence": "Risk Intelligence",
    "◉  Quantitative Research": "Quantitative Research",
    "⌂  Equity Research": "Equity Research",
    "◇  Options Analytics": "Options Analytics",
    "🤖  ML Intelligence": "ML Intelligence",
    "📰  Stock News Intelligence": "Stock News Intelligence",
}


# ==========================================================
# 3. SIDEBAR RENDERING
# ==========================================================

def render_sidebar():

    """
    Render the TradeSphere X sidebar.

    Returns:
        str: Name of the selected application page.
    """

    with st.sidebar:

        # --------------------------------------------------
        # BRAND SECTION
        # --------------------------------------------------

        render_sidebar_html("""
            <div class="brand-container">

                <div class="brand-icon">
                    TS
                </div>

                <div>

                    <div class="brand-name">
                        TradeSphere <span>X</span>
                    </div>

                    <div class="brand-subtitle">
                        FINANCIAL INTELLIGENCE
                    </div>

                </div>

            </div>

            <div class="sidebar-divider"></div>

            <div class="nav-heading">
                WORKSPACE
            </div>
        """)

        # --------------------------------------------------
        # NAVIGATION
        # --------------------------------------------------

        selected = st.radio(
            "Navigation",
            options=list(NAVIGATION.keys()),
            index=0,
            key="tradesphere_sidebar_navigation",
            label_visibility="collapsed"
        )

        selected_page = NAVIGATION[selected]

        # --------------------------------------------------
        # SYSTEM STATUS
        # --------------------------------------------------

        render_sidebar_html("""
            <div class="sidebar-bottom">

                <div class="sidebar-divider"></div>

                <div class="system-status">

                    <span class="status-dot"></span>

                    SYSTEM OPERATIONAL

                </div>

                <div class="sidebar-version">

                    TRADESPHERE X | VERSION 1.0

                </div>

            </div>
        """)

    return selected_page
