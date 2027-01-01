
import html
import logging
import math
import time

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

AUTH_PROVIDER = "google"

AUTH_REQUIRED_FIELDS = (
    "redirect_uri",
    "cookie_secret",
    "client_id",
    "client_secret",
    "server_metadata_url",
)

logger = logging.getLogger(__name__)


# ==================================================
# 2. AUTHENTICATION CONFIGURATION
# ==================================================

def get_auth_configuration():
    """
    Check whether Google OIDC configuration is available
    in Streamlit secrets under the [auth] section.
    """

    try:
        auth_settings = st.secrets.get("auth", {})
    except Exception:
        return False

    if not auth_settings:
        return False

    try:
        return all(
            str(auth_settings.get(field, "")).strip()
            for field in AUTH_REQUIRED_FIELDS
        )
    except Exception:
        return False


AUTH_CONFIGURED = get_auth_configuration()


# ==================================================
# 3. AUTHENTICATION HELPERS
# ==================================================

def is_user_logged_in():
    """
    Safely check Streamlit's authentication state.
    """

    try:
        return bool(st.user.is_logged_in)
    except Exception:
        return False


def get_user_claims():
    """
    Return the authenticated OIDC identity claims.
    """

    try:
        return st.user.to_dict()
    except Exception:
        return {}


def clear_tradesphere_session_state():
    """
    Clear TradeSphere-specific session information.

    This prevents cached account-specific information
    from being reused after logout or account switching.
    """

    keys_to_delete = [
        key
        for key in list(st.session_state.keys())
        if isinstance(key, str)
        and key.startswith(
            (
                "tradesphere_",
                "_tradesphere_"
            )
        )
    ]

    for key in keys_to_delete:
        del st.session_state[key]


def is_token_valid(claims):
    """
    Check whether the OIDC identity token has expired.
    """

    expiration = claims.get("exp")

    try:
        expiration = float(expiration)
    except (TypeError, ValueError):
        return False

    if not math.isfinite(expiration):
        return False

    return expiration > time.time()


# ==================================================
# 4. SYNCHRONIZE AUTHENTICATED USER WITH DATABASE
# ==================================================

def synchronize_authenticated_user():
    """
    Synchronize the authenticated Google identity with
    the TradeSphere users table.

    Google OIDC subject (sub) is the stable identity.

    Email is stored as profile information and is not
    used as the account's unique identifier.
    """

    logged_in = is_user_logged_in()

    if not logged_in:

        if (
            "tradesphere_user_id" in st.session_state
            or "_tradesphere_identity_key" in st.session_state
        ):
            clear_tradesphere_session_state()

        return {
            "authenticated": False,
            "ready": False,
            "email": None,
            "name": None,
            "error": None,
        }

    claims = get_user_claims()

    subject = str(
        claims.get("sub", "")
    ).strip()

    email = str(
        claims.get("email", "")
    ).strip().lower()

    display_name = str(
        claims.get("name", "")
    ).strip()

    issuer = str(
        claims.get("iss", "")
    ).strip().rstrip("/")

    email_verified = claims.get("email_verified")

    valid_issuers = {
        "https://accounts.google.com",
        "accounts.google.com",
    }

    # --------------------------------------------------
    # VERIFY IDENTITY PROVIDER
    # --------------------------------------------------

    if issuer not in valid_issuers:

        clear_tradesphere_session_state()

        return {
            "authenticated": True,
            "ready": False,
            "email": email or None,
            "name": display_name or None,
            "error": (
                "The identity provider could not be verified."
            ),
        }

    # --------------------------------------------------
    # VERIFY GOOGLE ACCOUNT CLAIMS
    # --------------------------------------------------

    if (
        not subject
        or not email
        or email_verified is not True
    ):

        clear_tradesphere_session_state()

        return {
            "authenticated": True,
            "ready": False,
            "email": email or None,
            "name": display_name or None,
            "error": (
                "A verified Google account identity "
                "could not be established."
            ),
        }

    # --------------------------------------------------
    # CHECK TOKEN EXPIRATION
    # --------------------------------------------------

    if not is_token_valid(claims):

        clear_tradesphere_session_state()

        st.warning(
            "Your sign-in session has expired. "
            "Please sign in again."
        )

        st.logout()
        st.stop()

    # --------------------------------------------------
    # BUILD STABLE IDENTITY KEY
    # --------------------------------------------------

    identity_key = (
        f"{AUTH_PROVIDER}:{subject}"
    )

    current_identity = st.session_state.get(
        "_tradesphere_identity_key"
    )

    current_user_id = st.session_state.get(
        "tradesphere_user_id"
    )

    # --------------------------------------------------
    # DETECT ACCOUNT SWITCHING
    # --------------------------------------------------

    if (
        current_identity is not None
        and current_identity != identity_key
    ):

        clear_tradesphere_session_state()

        current_user_id = None

    # --------------------------------------------------
    # CREATE OR RETRIEVE DATABASE USER
    # --------------------------------------------------

    if (
        current_identity != identity_key
        or not isinstance(current_user_id, int)
        or isinstance(current_user_id, bool)
        or current_user_id <= 0
    ):

        try:

            from database.user_repository import (
                get_or_create_user
            )

            user_id = get_or_create_user(
                provider_subject=subject,
                email=email,
                display_name=display_name or None,
                provider=AUTH_PROVIDER,
            )

            user_id = int(user_id)

            if user_id <= 0:
                raise ValueError(
                    "Invalid database user ID returned."
                )

            st.session_state[
                "tradesphere_user_id"
            ] = user_id

            st.session_state[
                "_tradesphere_identity_key"
            ] = identity_key

        except Exception:

            logger.exception(
                "TradeSphere user synchronization failed."
            )

            clear_tradesphere_session_state()

            return {
                "authenticated": True,
                "ready": False,
                "email": email,
                "name": display_name or None,
                "error": (
                    "Your Google identity was verified, "
                    "but your TradeSphere account could not "
                    "be initialized. Please check the "
                    "database configuration."
                ),
            }

    return {
        "authenticated": True,
        "ready": True,
        "email": email,
        "name": display_name or None,
        "error": None,
    }


# ==================================================
# 5. AUTHENTICATION STATE
# ==================================================

account_status = synchronize_authenticated_user()


def handle_sidebar_logout():
    """
    Clear application session information and
    log out through Streamlit OIDC.
    """

    clear_tradesphere_session_state()
    st.logout()


# ==================================================
# 6. HTML RENDERING HELPERS
# ==================================================

def render_html(markup):
    """
    Render compact HTML through Streamlit Markdown.
    """

    compact_html = "".join(
        line.strip()
        for line in markup.splitlines()
    )

    st.markdown(
        compact_html,
        unsafe_allow_html=True
    )


def safe_html(value):
    """
    Escape dynamic values before HTML rendering.
    """

    return html.escape(
        str(value),
        quote=True
    )


# ==================================================
# 7. LOAD APPLICATION CSS
# ==================================================

if CSS_PATH.exists():

    with open(
        CSS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        css_content = file.read()

        st.markdown(
            f"<style>{css_content}</style>",
            unsafe_allow_html=True
        )

else:

    st.warning(
        "Application stylesheet not found: assets/styles.css"
    )


# ==================================================
# 7A. PUBLIC LANDING PAGE
# ==================================================

# Show the public landing page to visitors who have not
# authenticated and have not chosen to enter the workspace.
#
# The Enter button sets this session flag and reruns the app.
# The existing sidebar and Google login then become available.
#
# Authenticated users skip the landing page and enter the
# existing application directly.

if (
    not is_user_logged_in()
    and not st.session_state.get(
        "tradesphere_enter_workspace",
        False
    )
):

    from landing.home import render_landing_page

    render_landing_page()

    st.stop()


# ==================================================
# 8. SIDEBAR NAVIGATION AND ACCOUNT
# ==================================================

selected_page = render_sidebar(
    account_status=account_status,
    auth_configured=AUTH_CONFIGURED,
    on_login=st.login if AUTH_CONFIGURED else None,
    on_logout=handle_sidebar_logout
)


# ==================================================
# 9. HEADER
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
            {safe_html(selected_page)}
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

render_html(
    "<div class='main-divider'></div>"
)


# ==================================================
# 10. LIVE MARKET SNAPSHOT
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
        width="stretch"
    )

if refresh_market:

    st.cache_data.clear()


@st.cache_data(
    ttl=60,
    show_spinner=False
)
def load_market_snapshot():
    """
    Load and temporarily cache market index data.

    This avoids repeating the same market snapshot
    download on every page navigation rerun.
    """

    return get_market_index_snapshot()


market_snapshot = []

try:

    with st.spinner(
        "Fetching latest available market data..."
    ):

        market_snapshot = load_market_snapshot()

except Exception:

    logger.exception(
        "Unable to retrieve market snapshot."
    )

    st.warning(
        "Market snapshot is temporarily unavailable. "
        "Please try refreshing the data."
    )


# ==================================================
# 11. DISPLAY MARKET SNAPSHOT
# ==================================================

if market_snapshot:

    market_columns = st.columns(4)

    for column, item in zip(
        market_columns,
        market_snapshot
    ):

        with column:

            market_name = safe_html(
                item.get("name", "Market Index")
            )

            if item.get("status") == "Available":

                value = item.get("value")
                change_percent = item.get("change_percent")
                change = item.get("change")

                if (
                    value is not None
                    and change_percent is not None
                    and change is not None
                ):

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
                                {market_name}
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
                                {market_name}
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
                            {market_name}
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
            1
            for item in market_snapshot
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

render_html(
    "<div class='section-gap'></div>"
)


# ==================================================
# 12. APPLICATION PAGE ROUTING
# ==================================================

if selected_page == "Overview":

    from pages.overview import render_overview_page

    render_overview_page()


elif selected_page == "Portfolio Management":

    from pages.portfolio_management import (
        render_portfolio_page
    )

    render_portfolio_page()


elif selected_page == "Portfolio Optimization":

    from pages.portfolio_optimization import (
        render_portfolio_optimization_page
    )

    render_portfolio_optimization_page()


elif selected_page == "NSE Stock Screener":

    from pages.nse_stock_screener import (
        render_nse_stock_screener
    )

    render_nse_stock_screener()


elif selected_page == "Equity Research":

    from pages.equity_research import (
        render_equity_research_page
    )

    render_equity_research_page()


elif selected_page == "Quantitative Research":

    from pages.quantitative_research import (
        render_quantitative_research_page
    )

    render_quantitative_research_page()


elif selected_page == "Risk Intelligence":

    from pages.risk_intelligence import (
        render_risk_intelligence_page
    )

    render_risk_intelligence_page()


elif selected_page == "Options Analytics":

    from pages.options_analytics import (
        render_options_analytics
    )

    render_options_analytics()


elif selected_page == "ML Intelligence":

    from pages.ml_intelligence import (
        render_ml_intelligence_page
    )

    render_ml_intelligence_page()


elif selected_page == "Stock News Intelligence":

    from pages.stock_news import (
        render_stock_news_page
    )

    render_stock_news_page()


# ==================================================
# 13. FOOTER
# ==================================================

render_html("""
    <div class="app-footer">

        <span>
            TRADESPHERE X
        </span>

        <span>
            FINANCIAL INTELLIGENCE & RISK ANALYTICS
        </span>

        <span>
            EDUCATIONAL PROJECT
        </span>

    </div>
""")
