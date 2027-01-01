
"""
TradeSphere X - Public Landing Page

Premium futuristic institutional fintech design.
Light blue and white visual identity.
"""

import textwrap
import streamlit as st


# ==================================================
# 1. HTML RENDERING HELPER
# ==================================================

def render_html(markup):
    """
    Render HTML directly using Streamlit's native HTML renderer.

    This prevents HTML from being interpreted as Markdown code.
    """

    cleaned_html = textwrap.dedent(markup).strip()

    st.html(cleaned_html)


# ==================================================
# 2. LANDING PAGE
# ==================================================

def render_landing_page():
    """Render the public TradeSphere X landing page."""

    # ==================================================
    # 2.1 FUTURISTIC DESIGN SYSTEM
    # ==================================================

    render_html("""
    <style>

    /* GLOBAL BACKGROUND */

    .stApp {
        background:
            radial-gradient(
                circle at 85% 12%,
                rgba(87, 184, 255, 0.13),
                transparent 28%
            ),
            radial-gradient(
                circle at 10% 45%,
                rgba(102, 204, 255, 0.10),
                transparent 30%
            ),
            linear-gradient(
                135deg,
                #f8fcff 0%,
                #edf7ff 48%,
                #ffffff 100%
            );
        color: #123d60;
    }

    [data-testid="stHeader"] {
        background: rgba(255, 255, 255, 0.65);
    }

    [data-testid="stSidebar"] {
        display: none;
    }

    .block-container {
        max-width: 1240px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    /* BACKGROUND GRID */

    .ts-grid {
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 0;
        opacity: 0.22;

        background-image:
            linear-gradient(
                rgba(50, 145, 205, 0.08) 1px,
                transparent 1px
            ),
            linear-gradient(
                90deg,
                rgba(50, 145, 205, 0.08) 1px,
                transparent 1px
            );

        background-size: 48px 48px;

        mask-image: linear-gradient(
            to bottom,
            black,
            transparent 85%
        );
    }

    /* NAVIGATION */

    .ts-nav {
        display: flex;
        align-items: center;
        justify-content: space-between;

        padding: 15px 22px;

        background: rgba(255, 255, 255, 0.78);

        border: 1px solid rgba(104, 180, 224, 0.25);
        border-radius: 18px;

        box-shadow: 0 8px 35px rgba(49, 119, 165, 0.07);

        backdrop-filter: blur(18px);

        margin-bottom: 65px;
    }

    .ts-brand {
        display: flex;
        align-items: center;
        gap: 12px;

        color: #123d60;

        font-size: 21px;
        font-weight: 800;
        letter-spacing: -0.8px;
    }

    .ts-brand-symbol {
        width: 39px;
        height: 39px;

        border-radius: 12px;

        display: flex;
        align-items: center;
        justify-content: center;

        color: white;
        font-size: 21px;

        background: linear-gradient(
            135deg,
            #31b5f3,
            #0879c9
        );

        box-shadow: 0 5px 18px rgba(27, 153, 222, 0.3);
    }

    .ts-brand-sub {
        display: block;

        font-size: 9px;
        letter-spacing: 2.5px;

        color: #6b9bb9;
        font-weight: 700;

        margin-top: 2px;
    }

    .ts-nav-status {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.4px;

        color: #1688c8;

        background: #e8f6ff;
        border: 1px solid #ccecff;

        border-radius: 30px;

        padding: 9px 15px;
    }

    /* HERO */

    .ts-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 9px;

        border: 1px solid #c8e9fb;
        background: rgba(231, 247, 255, 0.85);

        color: #1687c5;

        border-radius: 40px;
        padding: 9px 15px;

        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2px;

        margin-bottom: 24px;
    }

    .ts-dot {
        width: 7px;
        height: 7px;

        border-radius: 50%;

        background: #20b9e9;

        box-shadow: 0 0 12px #20b9e9;
    }

    .ts-hero-title {
        color: #123d60;

        font-size: clamp(42px, 6.3vw, 76px);
        font-weight: 850;

        line-height: 1.06;
        letter-spacing: -3.7px;

        margin: 0 0 20px 0;
    }

    .ts-gradient-text {
        background: linear-gradient(
            90deg,
            #159edb,
            #3974d5,
            #5b9de8
        );

        -webkit-background-clip: text;
        background-clip: text;

        color: transparent;
    }

    .ts-hero-description {
        color: #607f98;

        font-size: 16px;
        line-height: 1.85;

        max-width: 620px;

        margin-bottom: 27px;
    }

    .ts-trust-line {
        color: #7393a9;

        font-size: 11px;
        letter-spacing: 1px;

        margin-top: 15px;
    }

    /* MARKET INTELLIGENCE TERMINAL */

    .ts-terminal {
        position: relative;
        overflow: hidden;

        padding: 25px;

        border-radius: 25px;

        background:
            radial-gradient(
                circle at 85% 10%,
                rgba(63, 178, 239, 0.18),
                transparent 35%
            ),
            linear-gradient(
                145deg,
                #ffffff,
                #edf7ff
            );

        border: 1px solid rgba(95, 178, 224, 0.32);

        box-shadow:
            0 25px 65px rgba(38, 113, 164, 0.12),
            inset 0 1px 0 white;
    }

    .ts-terminal-top {
        display: flex;
        align-items: center;
        justify-content: space-between;

        padding-bottom: 17px;

        border-bottom: 1px solid #dcecf7;
    }

    .ts-terminal-heading {
        color: #315c7d;

        font-size: 11px;
        font-weight: 800;
        letter-spacing: 2px;
    }

    .ts-terminal-tag {
        color: #1688c8;
        background: #e3f5ff;

        padding: 6px 10px;

        border-radius: 7px;

        font-size: 9px;
        font-weight: 800;
    }

    .ts-terminal-label {
        color: #80a0b7;

        font-size: 10px;
        letter-spacing: 1.5px;

        margin-top: 24px;
    }

    .ts-terminal-value {
        color: #123d60;

        font-size: 27px;
        font-weight: 800;

        margin-top: 8px;

        letter-spacing: -1px;
        line-height: 1.3;
    }

    .ts-terminal-sub {
        color: #7395ad;

        font-size: 11px;

        margin-top: 8px;
    }

    .ts-chart {
        width: 100%;
        height: 115px;

        margin-top: 18px;

        display: block;
    }

    .ts-terminal-bottom {
        display: grid;

        grid-template-columns: repeat(3, 1fr);

        gap: 10px;

        margin-top: 18px;
    }

    .ts-mini-card {
        padding: 12px;

        border: 1px solid #dcecf7;
        border-radius: 12px;

        background: rgba(255, 255, 255, 0.75);
    }

    .ts-mini-label {
        font-size: 9px;
        color: #7b9bb1;
        letter-spacing: 1px;
    }

    .ts-mini-value {
        font-size: 16px;
        color: #24658f;
        font-weight: 800;

        margin-top: 6px;
    }

    .ts-disclaimer-small {
        font-size: 9px;
        color: #8ba6b8;

        margin-top: 14px;
    }

    /* SECTION HEADINGS */

    .ts-section {
        text-align: center;

        margin-top: 85px;
        margin-bottom: 30px;
    }

    .ts-section-label {
        color: #168dcc;

        font-size: 10px;
        font-weight: 800;
        letter-spacing: 3px;
    }

    .ts-section-title {
        color: #123d60;

        font-size: clamp(27px, 4vw, 39px);
        font-weight: 800;

        letter-spacing: -1.3px;

        margin-top: 12px;
    }

    .ts-section-description {
        color: #7391a8;

        font-size: 13px;
        line-height: 1.7;

        margin-top: 10px;
    }

    /* FEATURE CARDS */

    .ts-feature {
        height: 100%;
        min-height: 185px;

        padding: 23px;

        border-radius: 18px;

        background: rgba(255, 255, 255, 0.84);

        border: 1px solid rgba(111, 182, 220, 0.25);

        box-shadow: 0 10px 30px rgba(49, 119, 165, 0.045);

        transition: all 0.25s ease;
    }

    .ts-feature:hover {
        transform: translateY(-5px);

        border-color: #83c9ee;

        box-shadow: 0 16px 35px rgba(49, 145, 198, 0.12);
    }

    .ts-feature-icon {
        width: 43px;
        height: 43px;

        display: flex;
        align-items: center;
        justify-content: center;

        border-radius: 13px;

        background: linear-gradient(
            135deg,
            #e1f5ff,
            #eff8ff
        );

        color: #168ed0;

        font-size: 21px;

        margin-bottom: 18px;
    }

    .ts-feature-title {
        color: #204e70;

        font-size: 16px;
        font-weight: 800;

        margin-bottom: 9px;
    }

    .ts-feature-description {
        color: #7893a8;

        font-size: 12px;
        line-height: 1.7;
    }

    /* CALL TO ACTION */

    .ts-cta {
        margin-top: 85px;

        padding: 45px 25px;

        border-radius: 25px;

        text-align: center;

        background:
            radial-gradient(
                circle at 50% 0%,
                rgba(102, 204, 255, 0.22),
                transparent 55%
            ),
            linear-gradient(
                135deg,
                #e5f5ff,
                #f7fbff
            );

        border: 1px solid #cceafa;

        box-shadow: 0 15px 45px rgba(49, 119, 165, 0.07);
    }

    .ts-cta-title {
        color: #123d60;

        font-size: 32px;
        font-weight: 850;

        letter-spacing: -1px;
    }

    .ts-cta-description {
        color: #718fa6;

        font-size: 13px;

        margin-top: 12px;

        line-height: 1.8;
    }

    /* STREAMLIT BUTTON */

    div.stButton > button {
        min-height: 49px;

        border-radius: 12px;

        border: 1px solid #168fd2;

        background: linear-gradient(
            110deg,
            #23b1ed,
            #1479ce
        );

        color: white;

        font-weight: 800;
        font-size: 12px;
        letter-spacing: 1.4px;

        box-shadow: 0 8px 22px rgba(27, 143, 207, 0.24);

        transition: all 0.25s ease;
    }

    div.stButton > button:hover {
        border-color: #0877c0;

        background: linear-gradient(
            110deg,
            #159edc,
            #0869b7
        );

        color: white;

        transform: translateY(-2px);

        box-shadow: 0 12px 28px rgba(27, 143, 207, 0.34);
    }

    div.stButton > button:focus {
        color: white;
        border-color: #168fd2;
    }

    /* FOOTER */

    .ts-footer {
        margin-top: 65px;

        padding-top: 22px;

        border-top: 1px solid #dcecf7;

        text-align: center;

        color: #83a0b4;

        font-size: 10px;
        line-height: 1.9;
    }

    .ts-footer-brand {
        color: #3a7297;

        font-weight: 800;
        letter-spacing: 1.5px;
    }

    /* RESPONSIVE */

    @media (max-width: 700px) {

        .ts-nav {
            margin-bottom: 35px;
            padding: 12px;
        }

        .ts-hero-title {
            letter-spacing: -2px;
        }

        .ts-terminal {
            margin-top: 25px;
            padding: 18px;
        }

        .ts-terminal-value {
            font-size: 23px;
        }

        .ts-section {
            margin-top: 55px;
        }

        .ts-cta {
            margin-top: 55px;
            padding: 32px 16px;
        }

        .ts-cta-title {
            font-size: 25px;
        }
    }

    </style>
    """)

    # ==================================================
    # 2.2 NAVIGATION
    # ==================================================

    render_html("""
    <div class="ts-grid"></div>

    <div class="ts-nav">

        <div class="ts-brand">

            <div class="ts-brand-symbol">
                T
            </div>

            <div>
                TRADESPHERE X

                <span class="ts-brand-sub">
                    FINANCIAL INTELLIGENCE
                </span>
            </div>

        </div>

        <div class="ts-nav-status">
            ◈ RESEARCH PLATFORM
        </div>

    </div>
    """)

    # ==================================================
    # 2.3 HERO SECTION
    # ==================================================

    hero_left, hero_right = st.columns(
        [1.15, 0.85],
        gap="large"
    )

    with hero_left:

        render_html("""
        <div class="ts-eyebrow">
            <span class="ts-dot"></span>
            NEXT-GENERATION MARKET INTELLIGENCE
        </div>

        <div class="ts-hero-title">
            Understand Markets.<br>

            <span class="ts-gradient-text">
                Think Beyond Data.
            </span>
        </div>

        <div class="ts-hero-description">
            Explore financial markets with an integrated research
            and analytics workspace. Discover insights through
            quantitative analysis, portfolio tools, technical
            indicators and machine learning.
        </div>
        """)

        if st.button(
            "ENTER TRADESPHERE X  →",
            key="landing_enter_workspace",
            use_container_width=True,
            type="primary",
        ):

            st.session_state[
                "tradesphere_enter_workspace"
            ] = True

            st.rerun()

        render_html("""
        <div class="ts-trust-line">
            BUILT FOR MARKET RESEARCH · QUANTITATIVE ANALYSIS
            · FINANCIAL LEARNING
        </div>
        """)

    # ==================================================
    # 2.4 MARKET INTELLIGENCE PREVIEW
    # ==================================================

    with hero_right:

        render_html("""
        <div class="ts-terminal">

            <div class="ts-terminal-top">

                <div class="ts-terminal-heading">
                    ◈ MARKET INTELLIGENCE
                </div>

                <div class="ts-terminal-tag">
                    INTERFACE PREVIEW
                </div>

            </div>

            <div class="ts-terminal-label">
                FINANCIAL DATA WORKSPACE
            </div>

            <div class="ts-terminal-value">
                Intelligence in Motion.
            </div>

            <div class="ts-terminal-sub">
                Research · Analytics · Quantitative Tools
            </div>

            <svg class="ts-chart"
                 viewBox="0 0 500 115"
                 preserveAspectRatio="none">

                <defs>

                    <linearGradient
                        id="tsArea"
                        x1="0"
                        y1="0"
                        x2="0"
                        y2="1">

                        <stop
                            offset="0%"
                            stop-color="#28a9e5"
                            stop-opacity="0.25"/>

                        <stop
                            offset="100%"
                            stop-color="#28a9e5"
                            stop-opacity="0"/>

                    </linearGradient>

                </defs>

                <g stroke="#dcecf7" stroke-width="1">
                    <path d="M0 25 H500"/>
                    <path d="M0 57 H500"/>
                    <path d="M0 89 H500"/>
                </g>

                <path
                    d="M0 88 L35 76 L70 82 L105 52 L140 61
                       L175 43 L210 58 L245 32 L280 44
                       L315 20 L350 35 L385 17 L420 28
                       L455 10 L500 15 L500 115 L0 115 Z"
                    fill="url(#tsArea)"/>

                <path
                    d="M0 88 L35 76 L70 82 L105 52 L140 61
                       L175 43 L210 58 L245 32 L280 44
                       L315 20 L350 35 L385 17 L420 28
                       L455 10 L500 15"
                    fill="none"
                    stroke="#159cdb"
                    stroke-width="3"
                    stroke-linecap="round"
                    stroke-linejoin="round"/>

            </svg>

            <div class="ts-terminal-bottom">

                <div class="ts-mini-card">

                    <div class="ts-mini-label">
                        RESEARCH
                    </div>

                    <div class="ts-mini-value">
                        01
                    </div>

                </div>

                <div class="ts-mini-card">

                    <div class="ts-mini-label">
                        ANALYTICS
                    </div>

                    <div class="ts-mini-value">
                        02
                    </div>

                </div>

                <div class="ts-mini-card">

                    <div class="ts-mini-label">
                        INTELLIGENCE
                    </div>

                    <div class="ts-mini-value">
                        03
                    </div>

                </div>

            </div>

            <div class="ts-disclaimer-small">
                Illustrative interface preview · Not live market data
            </div>

        </div>
        """)

    # ==================================================
    # 2.5 PLATFORM CAPABILITIES
    # ==================================================

    render_html("""
    <div class="ts-section">

        <div class="ts-section-label">
            THE TRADESPHERE ECOSYSTEM
        </div>

        <div class="ts-section-title">
            One Workspace. Multiple Dimensions.
        </div>

        <div class="ts-section-description">
            Explore a connected set of financial research
            and analytics capabilities.
        </div>

    </div>
    """)

    features = [
        (
            "⌁",
            "Market Intelligence",
            "Explore market indices, stock movements, sector information and market trends.",
        ),
        (
            "▦",
            "Portfolio Analytics",
            "Study portfolio allocation, performance, diversification and optimization.",
        ),
        (
            "⌂",
            "Equity Research",
            "Explore company fundamentals, financial statements and valuation metrics.",
        ),
        (
            "⚖",
            "Risk Intelligence",
            "Examine portfolio risk through volatility, VaR, stress testing and diagnostics.",
        ),
        (
            "◈",
            "Quantitative Research",
            "Develop, backtest and evaluate systematic trading strategies using historical data.",
        ),
        (
            "◇",
            "Options Analytics",
            "Explore option pricing, Greeks, payoff profiles and multi-leg strategy analysis.",
        ),
        (
            "◎",
            "Machine Learning",
            "Investigate market regimes, volatility forecasts, stock ranking and anomalies.",
        ),
        (
            "▤",
            "Stock News Intelligence",
            "Explore stock-related news and analytical sentiment and impact signals.",
        ),
    ]

    feature_columns = st.columns(
        4,
        gap="medium"
    )

    for index, (icon, title, description) in enumerate(features):

        with feature_columns[index % 4]:

            render_html(f"""
            <div class="ts-feature">

                <div class="ts-feature-icon">
                    {icon}
                </div>

                <div class="ts-feature-title">
                    {title}
                </div>

                <div class="ts-feature-description">
                    {description}
                </div>

            </div>
            """)

    # ==================================================
    # 2.6 BOTTOM CALL TO ACTION
    # ==================================================

    render_html("""
    <div class="ts-cta">

        <div class="ts-section-label">
            YOUR RESEARCH WORKSPACE AWAITS
        </div>

        <div class="ts-cta-title">
            Move From Information to Understanding.
        </div>

        <div class="ts-cta-description">
            Enter TradeSphere X and explore its financial research,
            analytics and intelligence tools.
        </div>

    </div>
    """)

    if st.button(
        "EXPLORE TRADESPHERE X  →",
        key="landing_enter_workspace_bottom",
        use_container_width=True,
        type="primary",
    ):

        st.session_state[
            "tradesphere_enter_workspace"
        ] = True

        st.rerun()

    # ==================================================
    # 2.7 FOOTER
    # ==================================================

    render_html("""
    <div class="ts-footer">

        <div class="ts-footer-brand">
            TRADESPHERE X
        </div>

        FINANCIAL MARKET RESEARCH &amp;
        TRADING INTELLIGENCE PLATFORM

        <br><br>

        TradeSphere X provides research, educational and
        analytical tools. It does not guarantee investment
        or trading outcomes.

        Nothing on this platform should be interpreted as
        personalized investment advice or a recommendation
        to buy or sell securities.

        <br><br>

        © 2027 TradeSphere X · All rights reserved.

    </div>
    """)
