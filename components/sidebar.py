import html
import streamlit as st


# ==========================================================
# 1. HTML RENDERING HELPER
# ==========================================================

def render_sidebar_html(markup):
    """
    Render compact HTML in the Streamlit sidebar.
    """

    compact_html = "".join(
        line.strip()
        for line in markup.splitlines()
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
    "⌕  NSE Stock Screener": "NSE Stock Screener",
    "◉  Risk Intelligence": "Risk Intelligence",
    "◈  Quantitative Research": "Quantitative Research",
    "⌂  Equity Research": "Equity Research",
    "◇  Options Analytics": "Options Analytics",
    "🤖  ML Intelligence": "ML Intelligence",
    "▤  Stock News Intelligence": "Stock News Intelligence",
}


# ==========================================================
# 3. BRAND SECTION
# ==========================================================

def render_brand():

    render_sidebar_html("""
        <div class="brand-container">

            <div class="brand-icon">
                TS
            </div>

            <div class="brand-text-container">

                <div class="brand-name">
                    TradeSphere <span>X</span>
                </div>

                <div class="brand-subtitle">
                    FINANCIAL INTELLIGENCE
                </div>

            </div>

        </div>
    """)


# ==========================================================
# 4. ACCOUNT SECTION
# ==========================================================

def render_account_section(
    account_status,
    auth_configured,
    on_login,
    on_logout
):
    """
    Show account status and the Google sign-in control.
    """

    authenticated = account_status.get(
        "authenticated",
        False
    )

    ready = account_status.get(
        "ready",
        False
    )

    # ------------------------------------------------------
    # AUTHENTICATED AND READY
    # ------------------------------------------------------

    if authenticated and ready:

        display_name = (
            account_status.get("name")
            or account_status.get("email")
            or "TradeSphere User"
        )

        email = account_status.get("email") or ""

        safe_name = html.escape(
            str(display_name),
            quote=True
        )

        safe_email = html.escape(
            str(email),
            quote=True
        )

        render_sidebar_html(f"""
            <div class="account-panel account-panel-active">

                <div class="account-panel-heading">

                    <div class="account-panel-icon">
                        ✓
                    </div>

                    <div class="account-panel-title">
                        YOUR ACCOUNT
                    </div>

                    <div class="account-status-badge account-status-active">
                        ACTIVE
                    </div>

                </div>

                <div class="account-user-name">
                    {safe_name}
                </div>

                <div class="account-user-email">
                    {safe_email}
                </div>

                <div class="account-description">
                    Your personal financial workspace is active.
                </div>

            </div>
        """)

        st.button(
            "Sign Out",
            key="tradesphere_google_logout",
            width="stretch",
            on_click=on_logout
        )

    # ------------------------------------------------------
    # AUTHENTICATED BUT DATABASE INITIALIZATION FAILED
    # ------------------------------------------------------

    elif authenticated:

        error_message = (
            account_status.get("error")
            or "Account initialization is incomplete."
        )

        safe_error = html.escape(
            str(error_message),
            quote=True
        )

        render_sidebar_html(f"""
            <div class="account-panel account-panel-error">

                <div class="account-panel-heading">

                    <div class="account-panel-title">
                        ACCOUNT VERIFICATION
                    </div>

                    <div class="account-status-badge account-status-error">
                        ERROR
                    </div>

                </div>

                <div class="account-description">
                    {safe_error}
                </div>

            </div>
        """)

        st.button(
            "Sign Out",
            key="tradesphere_google_logout",
            width="stretch",
            on_click=on_logout
        )

    # ------------------------------------------------------
    # GUEST / NOT SIGNED IN
    # ------------------------------------------------------

    else:

        render_sidebar_html("""
            <div class="account-panel">

                <div class="account-panel-heading">

                    <div class="account-panel-icon">
                        TS
                    </div>

                    <div class="account-panel-title">
                        ACCOUNT ACCESS
                    </div>

                    <div class="account-status-badge account-status-guest">
                        GUEST
                    </div>

                </div>

                <div class="account-user-name">
                    Sign in to TradeSphere X
                </div>

                <div class="account-description">
                    Access your personal portfolio, saved transactions,
                    market prices and private risk analytics.
                </div>

            </div>
        """)

        if auth_configured and on_login is not None:

            st.button(
                "Continue with Google",
                key="tradesphere_google_login",
                type="primary",
                width="stretch",
                on_click=on_login
            )

            st.caption(
                "Secure Google account authentication."
            )

        else:

            st.button(
                "Continue with Google",
                key="tradesphere_google_login",
                type="primary",
                width="stretch",
                disabled=True
            )

            st.caption(
                "Google sign-in activates after OAuth setup."
            )


# ==========================================================
# 5. SIDEBAR NAVIGATION
# ==========================================================

def render_sidebar(
    account_status=None,
    auth_configured=False,
    on_login=None,
    on_logout=None
):
    """
    Render the complete TradeSphere X sidebar.

    Returns:
        str: Name of the selected application page.
    """

    if account_status is None:
        account_status = {}

    with st.sidebar:

        # --------------------------------------------------
        # BRAND
        # --------------------------------------------------

        render_brand()

        render_sidebar_html("""
            <div class="sidebar-divider"></div>
        """)

        # --------------------------------------------------
        # ACCOUNT
        # --------------------------------------------------

        render_account_section(
            account_status=account_status,
            auth_configured=auth_configured,
            on_login=on_login,
            on_logout=on_logout
        )

        # --------------------------------------------------
        # WORKSPACE HEADING
        # --------------------------------------------------

        render_sidebar_html("""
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