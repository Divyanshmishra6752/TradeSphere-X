import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from config.settings import format_inr

from components.charts import render_histogram

from core.risk_engine import calculate_portfolio_risk_report
from core.var_engine import generate_var_report

from core.market_monte_carlo_engine import (
    generate_market_monte_carlo_report
)

from core.stress_testing import (
    generate_stress_test_report,
    run_custom_stress_scenario,
    calculate_reverse_stress
)

from database.portfolio_repository import (
    get_or_create_default_portfolio,
    load_portfolio
)

from database.price_repository import load_market_prices

from core.market_data import get_stock_history


# ==========================================================
# 1. GENERAL HELPERS
# ==========================================================

def clean_price_data(history):

    if history is None or history.empty:
        return None

    history = history.copy()

    close_column = next(
        (
            column for column in history.columns
            if str(column).lower() == "close"
        ),
        None
    )

    if close_column is None:
        return None

    prices = pd.to_numeric(
        history[close_column],
        errors="coerce"
    )

    prices.index = pd.to_datetime(
        prices.index,
        errors="coerce"
    )

    prices = prices.dropna()
    prices = prices[~prices.index.isna()]
    prices = prices[prices > 0]
    prices = prices[~prices.index.duplicated(keep="last")]
    prices = prices.sort_index()

    if len(prices) < 30:
        return None

    return prices


# ==========================================================
# 2. INDEPENDENT MARKET MONTE CARLO
# ==========================================================

def render_market_monte_carlo():

    st.divider()

    st.markdown("## Market-Based Monte Carlo Simulation")

    st.caption(
        "Explore thousands of possible future investment outcomes "
        "using historical NSE stock returns. No portfolio or "
        "strategy trade history is required."
    )

    st.info(
        "This tool works independently of Portfolio Management. "
        "Enter any supported NSE stock symbol to begin."
    )

    col1, col2 = st.columns(2)

    with col1:

        symbol = st.text_input(
            "NSE stock symbol",
            value="RELIANCE",
            key="independent_mc_symbol",
            help="Examples: RELIANCE, TCS, INFY, HDFCBANK"
        ).strip().upper()

        capital = st.number_input(
            "Investment amount (₹)",
            min_value=1000.0,
            max_value=100000000.0,
            value=100000.0,
            step=5000.0,
            key="independent_mc_capital"
        )

    with col2:

        horizon_options = {
            "1 Month": 21,
            "3 Months": 63,
            "6 Months": 126,
            "1 Year": 252
        }

        horizon = st.selectbox(
            "Simulation horizon",
            list(horizon_options.keys()),
            index=3,
            key="independent_mc_horizon"
        )

        simulation_count = st.selectbox(
            "Number of simulations",
            [1000, 5000, 10000],
            index=1,
            key="independent_mc_count"
        )

    historical_period = st.selectbox(
        "Historical data period",
        ["1y", "2y", "5y"],
        index=1,
        key="independent_mc_period"
    )

    st.caption(
        "The simulation uses historical daily closing prices. "
        "The model does not guarantee future returns."
    )

    if st.button(
        "Run Market Monte Carlo Simulation",
        type="primary",
        key="independent_mc_run"
    ):

        if not symbol:

            st.error("Please enter a valid NSE stock symbol.")

        else:

            with st.spinner(
                f"Fetching {symbol} historical data and generating scenarios..."
            ):

                try:

                    history = get_stock_history(
                        symbol,
                        period=historical_period,
                        interval="1d"
                    )

                    selected_prices = clean_price_data(history)

                    if selected_prices is None:

                        raise ValueError(
                            "Unable to retrieve at least 30 valid "
                            "historical closing prices. Check the stock "
                            "symbol or try another historical period."
                        )

                    mc_report = generate_market_monte_carlo_report(
                        price_data=selected_prices,
                        initial_capital=capital,
                        simulations=simulation_count,
                        trading_days=horizon_options[horizon],
                        seed=42
                    )

                    st.session_state[
                        "independent_mc_report"
                    ] = mc_report

                    st.session_state[
                        "independent_mc_result_symbol"
                    ] = symbol

                    st.session_state[
                        "independent_mc_result_period"
                    ] = historical_period

                    st.success(
                        "Market Monte Carlo simulation completed."
                    )

                except Exception as error:

                    st.session_state.pop(
                        "independent_mc_report",
                        None
                    )

                    st.error(
                        f"Monte Carlo calculation failed: {error}"
                    )

    # ------------------------------------------------------
    # 2A. DISPLAY RESULTS
    # ------------------------------------------------------

    mc_report = st.session_state.get(
        "independent_mc_report"
    )

    if mc_report is None:
        return

    statistics = mc_report["statistics"]

    drawdowns = mc_report["drawdown_statistics"]

    result_symbol = st.session_state.get(
        "independent_mc_result_symbol",
        symbol
    )

    st.divider()

    st.subheader(
        f"Simulation Results — {result_symbol}"
    )

    st.caption(
        f"{mc_report['simulations']:,} simulations | "
        f"{mc_report['trading_days']} trading days | "
        f"{mc_report['historical_observations']} historical return observations"
    )

    # ------------------------------------------------------
    # 2B. KEY METRICS
    # ------------------------------------------------------

    metric1, metric2, metric3 = st.columns(3)

    with metric1:

        st.metric(
            "Initial Investment",
            format_inr(mc_report["initial_capital"])
        )

    with metric2:

        st.metric(
            "Average Final Capital",
            format_inr(statistics["mean_final_capital"])
        )

    with metric3:

        st.metric(
            "Median Final Capital",
            format_inr(statistics["median_final_capital"])
        )

    metric4, metric5, metric6 = st.columns(3)

    with metric4:

        st.metric(
            "Probability of Profit",
            f"{statistics['probability_of_profit_pct']:.2f}%"
        )

    with metric5:

        st.metric(
            "Probability of Loss",
            f"{statistics['probability_of_loss_pct']:.2f}%"
        )

    with metric6:

        st.metric(
            "Average Maximum Drawdown",
            f"{drawdowns['average_maximum_drawdown_pct']:.2f}%"
        )

    # ------------------------------------------------------
    # 2C. FINAL CAPITAL DISTRIBUTION
    # ------------------------------------------------------

    st.divider()

    st.subheader("Possible Final Investment Values")

    simulation_summary = mc_report["simulation_summary"]

    render_histogram(
        data=simulation_summary,
        column="Final Capital",
        title="Distribution of Simulated Final Capital",
        bins=60,
        color="blue",
        height=420,
        key="market_mc_final_capital_distribution"
    )

    # ------------------------------------------------------
    # 2D. EQUITY PATH PERCENTILES
    # ------------------------------------------------------

    st.divider()

    st.subheader("Simulated Investment Growth Paths")

    path_data = mc_report["path_percentiles"]

    fig_paths = go.Figure()

    path_styles = [
        ("95th Percentile", "#2E8B57", 1.5),
        ("75th Percentile", "#64A9E8", 1.5),
        ("Median", "#123C68", 3),
        ("25th Percentile", "#E6A23C", 1.5),
        ("5th Percentile", "#D9534F", 1.5)
    ]

    for label, color, width in path_styles:

        fig_paths.add_trace(
            go.Scatter(
                x=path_data["Day"],
                y=path_data[label],
                mode="lines",
                name=label,
                line=dict(
                    color=color,
                    width=width
                )
            )
        )

    fig_paths.update_layout(
        title="Possible Investment Value Over Time",
        xaxis_title="Trading Days",
        yaxis_title="Investment Value (₹)",
        template="plotly_white",
        height=480,
        hovermode="x unified",
        yaxis_tickprefix="₹",
        yaxis_tickformat=",.0f"
    )

    st.plotly_chart(
        fig_paths,
        width="stretch"
    )

    # ------------------------------------------------------
    # 2E. CAPITAL PERCENTILES
    # ------------------------------------------------------

    st.divider()

    st.subheader("Final Capital Percentile Analysis")

    percentile_values = statistics[
        "final_capital_percentiles"
    ]

    percentile_data = pd.DataFrame({

        "Scenario": [
            "1st Percentile",
            "5th Percentile",
            "10th Percentile",
            "25th Percentile",
            "50th Percentile (Median)",
            "75th Percentile",
            "90th Percentile",
            "95th Percentile",
            "99th Percentile"
        ],

        "Final Investment Value (₹)": [
            percentile_values["1st"],
            percentile_values["5th"],
            percentile_values["10th"],
            percentile_values["25th"],
            percentile_values["50th"],
            percentile_values["75th"],
            percentile_values["90th"],
            percentile_values["95th"],
            percentile_values["99th"]
        ]

    })

    st.dataframe(
        percentile_data.style.format({
            "Final Investment Value (₹)": lambda value: format_inr(value)
        }),
        width="stretch",
        hide_index=True
    )

    # ------------------------------------------------------
    # 2F. DRAWDOWN DISTRIBUTION
    # ------------------------------------------------------

    st.divider()

    st.subheader("Simulated Maximum Drawdown Distribution")

    render_histogram(
        data=simulation_summary,
        column="Maximum Drawdown (%)",
        title="Distribution of Maximum Drawdowns",
        bins=50,
        color="orange",
        height=400,
        key="market_mc_drawdown_distribution"
    )

    st.metric(
        "Worst Simulated Maximum Drawdown",
        f"{drawdowns['worst_maximum_drawdown_pct']:.2f}%"
    )

    # ------------------------------------------------------
    # 2G. EXPORT RESULTS
    # ------------------------------------------------------

    st.divider()

    st.subheader("Export Monte Carlo Results")

    export_data = simulation_summary.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Monte Carlo Results",
        data=export_data,
        file_name=f"{result_symbol.lower()}_market_monte_carlo.csv",
        mime="text/csv",
        key="independent_mc_download"
    )

    # ------------------------------------------------------
    # 2H. MODEL EXPLANATION
    # ------------------------------------------------------

    with st.expander("Understand Market Monte Carlo Simulation"):

        st.markdown("""
        **What does this simulation do?**

        It uses historical daily stock returns and repeatedly samples
        those returns to generate thousands of possible future
        investment paths.

        **5th Percentile**

        Approximately 5% of simulated final investment values are
        at or below this value.

        **Median Outcome**

        Half of the simulated final investment values are below
        the median and half are above it.

        **Maximum Drawdown**

        The largest percentage decline from a previous simulated
        investment peak.

        **Model limitations**

        - Historical daily returns are sampled with replacement.
        - Each simulated day is sampled independently.
        - Historical return behaviour may not continue in the future.
        - Market regime changes and extreme events may not be represented.
        - Transaction costs, taxes, slippage and liquidity are excluded.
        - This is a scenario analysis, not a guaranteed forecast.
        - This version simulates one stock at a time.
        """)


# ==========================================================
# 3. PORTFOLIO RISK INTELLIGENCE PAGE
# ==========================================================

def render_risk_intelligence_page():

    st.markdown("""
        <style>
        .risk-header {
            padding: 22px;
            border-radius: 14px;
            background: linear-gradient(110deg, #eaf5ff, #ffffff);
            border: 1px solid #d5e9fb;
            margin-bottom: 20px;
        }

        .risk-header h2 {
            color: #123c68;
            margin-bottom: 5px;
        }

        .risk-header p {
            color: #58718b;
            margin-bottom: 0;
        }

        .risk-card {
            background: white;
            border: 1px solid #dceaf6;
            border-radius: 12px;
            padding: 16px;
            min-height: 105px;
            box-shadow: 0 2px 8px rgba(30, 90, 140, 0.04);
        }

        .risk-label {
            color: #637b92;
            font-size: 13px;
            margin-bottom: 7px;
        }

        .risk-value {
            color: #123c68;
            font-size: 25px;
            font-weight: 700;
        }

        .risk-note {
            color: #8294a5;
            font-size: 11px;
            margin-top: 5px;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div class="risk-header">
            <h2>Risk Intelligence</h2>
            <p>Portfolio risk measurement, advanced VaR analysis, stress testing, volatility and diversification analytics.</p>
        </div>
    """, unsafe_allow_html=True)

    # ======================================================
    # 4. INDEPENDENT MARKET MONTE CARLO SECTION
    # ======================================================

    render_market_monte_carlo()

    # ======================================================
    # 5. LOAD SIGNED-IN USER'S PORTFOLIO
    # ======================================================

    st.divider()

    st.markdown("## Portfolio Risk Analytics")

    user_id = st.session_state.get("tradesphere_user_id")

    if (
        not isinstance(user_id, int)
        or isinstance(user_id, bool)
        or user_id <= 0
    ):
        st.info(
            "Sign in to access personal portfolio risk analytics. "
            "The independent market Monte Carlo tool above remains available."
        )
        return

    # Portfolio analysis state is separated by account.
    risk_report_key = f"tradesphere_risk_report_{user_id}"
    risk_price_data_key = f"tradesphere_risk_price_data_{user_id}"
    risk_market_values_key = f"tradesphere_risk_market_values_{user_id}"
    risk_period_key = f"tradesphere_risk_period_{user_id}"
    risk_confidence_key = f"tradesphere_risk_confidence_{user_id}"
    custom_stress_result_key = f"tradesphere_custom_stress_result_{user_id}"

    try:

        portfolio_id = get_or_create_default_portfolio(user_id)

        portfolio = load_portfolio(
            user_id,
            portfolio_id
        )

        current_prices = load_market_prices(
            user_id,
            portfolio_id
        )

    except Exception as error:

        st.error(
            f"Unable to load portfolio data: {error}"
        )

        return

    holdings = portfolio.get(
        "holdings",
        {}
    )

    if not holdings:

        st.info(
            "Your portfolio is empty. You can still use the "
            "independent Monte Carlo simulator above. Add holdings "
            "in Portfolio Management to access portfolio risk analytics."
        )

        return

    valid_holdings = {

        symbol: holding

        for symbol, holding in holdings.items()

        if isinstance(holding, dict)
        and holding.get("quantity", 0) > 0

    }

    if not valid_holdings:

        st.info(
            "No valid long positions were found in your portfolio."
        )

        return

    # ======================================================
    # 6. VALIDATE CURRENT PRICES
    # ======================================================

    missing_prices = []

    for symbol in valid_holdings:

        try:

            price = float(
                current_prices.get(symbol)
            )

            if not np.isfinite(price) or price <= 0:

                missing_prices.append(symbol)

        except (TypeError, ValueError):

            missing_prices.append(symbol)

    if missing_prices:

        st.warning(
            "Current prices are missing for: "
            + ", ".join(missing_prices)
            + ". Update these prices in Portfolio Management first."
        )

        return

    market_values = {

        symbol: float(holding["quantity"])
        * float(current_prices[symbol])

        for symbol, holding in valid_holdings.items()

    }

    market_values = {

        symbol: value

        for symbol, value in market_values.items()

        if value > 0 and np.isfinite(value)

    }

    if not market_values:

        st.info(
            "No positive market values are available."
        )

        return

    total_value = sum(
        market_values.values()
    )

    # ======================================================
    # 7. ANALYSIS SETTINGS
    # ======================================================

    st.subheader("Portfolio Analysis Settings")

    col1, col2 = st.columns(2)

    with col1:

        period = st.selectbox(
            "Historical analysis period",
            ["3mo", "6mo", "1y", "2y", "5y"],
            index=2,
            key=f"risk_analysis_period_{user_id}"
        )

    with col2:

        confidence = st.selectbox(
            "VaR confidence level",
            [0.95, 0.99],
            format_func=lambda x: f"{int(x * 100)}%",
            key=f"risk_confidence_setting_{user_id}"
        )

    st.caption(
        "Historical prices are obtained from Yahoo Finance. "
        "They are not guaranteed to be real-time exchange prices."
    )

    # ======================================================
    # 8. FETCH PORTFOLIO HISTORICAL PRICES
    # ======================================================

    if st.button(
        "Calculate Portfolio Risk",
        type="primary",
        key=f"calculate_portfolio_risk_{user_id}"
    ):

        with st.spinner(
            "Fetching prices and calculating portfolio risk..."
        ):

            try:

                price_series = {}
                failed_symbols = []

                for symbol in market_values:

                    history = get_stock_history(
                        symbol,
                        period=period,
                        interval="1d"
                    )

                    prices = clean_price_data(history)

                    if prices is None:

                        failed_symbols.append(symbol)

                    else:

                        price_series[symbol] = prices

                if failed_symbols:

                    st.warning(
                        "Historical data unavailable for: "
                        + ", ".join(failed_symbols)
                    )

                if len(price_series) < 2:

                    st.session_state[risk_report_key] = None
                    st.session_state[risk_price_data_key] = None

                    st.error(
                        "At least two holdings with valid historical "
                        "price data are required."
                    )

                else:

                    price_data = pd.concat(
                        price_series,
                        axis=1,
                        join="inner"
                    ).dropna()

                    if len(price_data) < 30:

                        st.session_state[risk_report_key] = None
                        st.session_state[risk_price_data_key] = None

                        st.error(
                            "Not enough common historical observations "
                            "are available. At least 30 are required."
                        )

                    else:

                        usable_values = {

                            symbol: market_values[symbol]

                            for symbol in price_data.columns

                        }

                        report = calculate_portfolio_risk_report(
                            price_data=price_data,
                            market_values=usable_values,
                            confidence_level=confidence,
                            portfolio_value=sum(
                                usable_values.values()
                            )
                        )

                        st.session_state[risk_report_key] = report
                        st.session_state[risk_price_data_key] = price_data
                        st.session_state[risk_market_values_key] = usable_values
                        st.session_state[risk_period_key] = period
                        st.session_state[risk_confidence_key] = confidence

                        st.session_state.pop(
                            custom_stress_result_key,
                            None
                        )

                        st.success(
                            "Portfolio risk analysis completed."
                        )

            except Exception as error:

                st.session_state[risk_report_key] = None
                st.session_state[risk_price_data_key] = None
                st.session_state[risk_market_values_key] = {}

                st.error(
                    f"Risk calculation failed: {error}"
                )

    # ======================================================
    # 9. LOAD COMPLETED PORTFOLIO ANALYSIS
    # ======================================================

    report = st.session_state.get(risk_report_key)

    price_data = st.session_state.get(risk_price_data_key)

    analysis_values = st.session_state.get(
        risk_market_values_key,
        {}
    )

    if report is None or price_data is None:

        st.info(
            "Calculate Portfolio Risk to view your portfolio "
            "risk analytics."
        )

        return

    if not analysis_values:

        st.warning(
            "Portfolio market values are unavailable. Recalculate risk."
        )

        return

    total_value = sum(
        analysis_values.values()
    )

    # ======================================================
    # 10. KEY RISK METRICS
    # ======================================================

    st.divider()

    st.subheader("Portfolio Risk Overview")

    volatility = report["volatility"]
    drawdown = report["drawdown"]
    var_data = report["var"]
    cvar_data = report["cvar"]

    metrics = [

        (
            "Portfolio Value",
            format_inr(total_value),
            "Current saved portfolio value"
        ),

        (
            "Annualized Volatility",
            f"{volatility['annualized_volatility_pct']:.2f}%",
            "Historical annualized volatility"
        ),

        (
            "Sharpe Ratio",
            f"{report['sharpe_ratio']:.2f}",
            "Risk-adjusted return"
        ),

        (
            "Maximum Drawdown",
            f"{drawdown['max_drawdown_pct']:.2f}%",
            "Historical peak-to-trough decline"
        ),

        (
            "Historical VaR",
            format_inr(var_data["var_amount"]),
            f"{int(st.session_state[risk_confidence_key] * 100)}% one-day confidence"
        ),

        (
            "Historical CVaR",
            format_inr(cvar_data["cvar_amount"]),
            "Average loss beyond VaR threshold"
        )

    ]

    metric_columns = st.columns(3)

    for index, (label, value, note) in enumerate(metrics):

        with metric_columns[index % 3]:

            st.markdown(
                f"""
                <div class="risk-card">
                    <div class="risk-label">{label}</div>
                    <div class="risk-value">{value}</div>
                    <div class="risk-note">{note}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # ======================================================
    # 11. ADDITIONAL RISK METRICS
    # ======================================================

    st.subheader("Additional Risk Indicators")

    extra1, extra2, extra3 = st.columns(3)

    with extra1:

        st.metric(
            "Sortino Ratio",
            f"{report['sortino_ratio']:.2f}"
        )

    with extra2:

        st.metric(
            "Downside Deviation",
            f"{report['downside_deviation']['annualized_downside_deviation_pct']:.2f}%"
        )

    with extra3:

        st.metric(
            "Diversification Ratio",
            f"{report['diversification_ratio']:.2f}"
        )

    portfolio_returns = report["portfolio_returns"]

    # ======================================================
    # 12. ADVANCED VALUE AT RISK
    # ======================================================

    st.divider()

    st.markdown("## Advanced Value at Risk Analysis")

    st.caption(
        "Compare historical, parametric and Monte Carlo methods "
        "for estimating potential one-day portfolio losses."
    )

    try:

        var_95_report = generate_var_report(
            returns=portfolio_returns,
            portfolio_value=total_value,
            confidence_level=0.95,
            simulations=10000,
            random_seed=42
        )

        var_99_report = generate_var_report(
            returns=portfolio_returns,
            portfolio_value=total_value,
            confidence_level=0.99,
            simulations=10000,
            random_seed=42
        )

        selected_var_report = (
            var_95_report
            if confidence == 0.95
            else var_99_report
        )

        historical_var = selected_var_report["historical_var"]
        parametric_var = selected_var_report["parametric_var"]
        monte_carlo_var = selected_var_report["monte_carlo_var"]

        st.subheader(
            f"{int(confidence * 100)}% Confidence Level — VaR Results"
        )

        var_col1, var_col2, var_col3 = st.columns(3)

        with var_col1:

            st.metric(
                "Historical VaR",
                format_inr(historical_var["var_amount"]),
                f"{historical_var['var_percent']:.2f}% of portfolio"
            )

        with var_col2:

            st.metric(
                "Parametric VaR",
                format_inr(parametric_var["var_amount"]),
                f"{parametric_var['var_percent']:.2f}% of portfolio"
            )

        with var_col3:

            st.metric(
                "Monte Carlo VaR",
                format_inr(monte_carlo_var["var_amount"]),
                f"{monte_carlo_var['var_percent']:.2f}% of portfolio"
            )

        # --------------------------------------------------
        # 12A. METHOD COMPARISON
        # --------------------------------------------------

        st.subheader("VaR Method Comparison")

        comparison = selected_var_report["comparison"].copy()

        comparison = comparison.rename(
            columns={
                "Method": "VaR Method",
                "VaR Amount": "Estimated Loss (₹)",
                "VaR Percentage": "Portfolio Loss (%)"
            }
        )

        st.dataframe(
            comparison.style.format({
                "Estimated Loss (₹)": lambda value: format_inr(value),
                "Portfolio Loss (%)": "{:.2f}%"
            }),
            width="stretch",
            hide_index=True
        )

        fig_var = px.bar(
            comparison,
            x="VaR Method",
            y="Estimated Loss (₹)",
            color="VaR Method",
            title="Estimated One-Day Portfolio Loss",
            text_auto=".2s"
        )

        fig_var.update_layout(
            template="plotly_white",
            height=420,
            showlegend=False,
            yaxis_tickprefix="₹",
            yaxis_tickformat=",.0f"
        )

        st.plotly_chart(
            fig_var,
            width="stretch"
        )

        # --------------------------------------------------
        # 12B. CONFIDENCE COMPARISON
        # --------------------------------------------------

        st.divider()

        st.subheader("95% vs 99% Confidence Comparison")

        confidence_comparison = pd.DataFrame([

            {
                "Confidence Level": "95%",
                "Historical VaR (₹)": var_95_report["historical_var"]["var_amount"],
                "Parametric VaR (₹)": var_95_report["parametric_var"]["var_amount"],
                "Monte Carlo VaR (₹)": var_95_report["monte_carlo_var"]["var_amount"]
            },

            {
                "Confidence Level": "99%",
                "Historical VaR (₹)": var_99_report["historical_var"]["var_amount"],
                "Parametric VaR (₹)": var_99_report["parametric_var"]["var_amount"],
                "Monte Carlo VaR (₹)": var_99_report["monte_carlo_var"]["var_amount"]
            }

        ])

        st.dataframe(
            confidence_comparison.style.format({
                "Historical VaR (₹)": lambda value: format_inr(value),
                "Parametric VaR (₹)": lambda value: format_inr(value),
                "Monte Carlo VaR (₹)": lambda value: format_inr(value)
            }),
            width="stretch",
            hide_index=True
        )

        # --------------------------------------------------
        # 12C. MONTE CARLO VAR DISTRIBUTION
        # --------------------------------------------------

        st.divider()

        st.subheader("One-Day Monte Carlo VaR Distribution")

        simulated_returns = monte_carlo_var["simulated_returns"]

        fig_var_distribution = go.Figure()

        fig_var_distribution.add_trace(
            go.Histogram(
                x=simulated_returns * 100,
                nbinsx=60,
                name="Simulated Returns",
                marker_color="#64A9E8",
                opacity=0.8
            )
        )

        fig_var_distribution.add_vline(
            x=-monte_carlo_var["var_percent"],
            line_dash="dash",
            line_color="#D9534F",
            annotation_text="VaR Threshold"
        )

        fig_var_distribution.update_layout(
            title="Simulated One-Day Portfolio Return Distribution",
            xaxis_title="Simulated Return (%)",
            yaxis_title="Frequency",
            template="plotly_white",
            height=420,
            showlegend=False
        )

        st.plotly_chart(
            fig_var_distribution,
            width="stretch"
        )

        # --------------------------------------------------
        # 12D. EXPORT VAR
        # --------------------------------------------------

        st.subheader("Export VaR Analysis")

        export_data = pd.concat(
            [
                var_95_report["comparison"].assign(
                    **{"Confidence Level": "95%"}
                ),

                var_99_report["comparison"].assign(
                    **{"Confidence Level": "99%"}
                )
            ],
            ignore_index=True
        )

        st.download_button(
            label="Download Complete VaR Report",
            data=export_data.to_csv(index=False).encode("utf-8"),
            file_name="tradesphere_var_analysis.csv",
            mime="text/csv"
        )

        with st.expander("Understand the Three VaR Methods"):

            st.markdown("""
            **Historical VaR:** Uses observed historical returns.

            **Parametric VaR:** Uses mean and standard deviation
            under a normal-distribution assumption.

            **Monte Carlo VaR:** Generates simulated daily returns
            using estimated historical mean and volatility.

            VaR is not the maximum possible loss. Losses can exceed
            the estimated VaR amount.
            """)

    except Exception as error:

        st.error(
            f"Advanced VaR analysis could not be completed: {error}"
        )

    # ======================================================
    # 13. RISK CONTRIBUTION
    # ======================================================

    st.divider()

    st.subheader("Portfolio Risk Contribution")

    contributions = report["risk_contributions"]["contributions"]

    if not contributions.empty:

        contribution_data = contributions.reset_index()

        if contribution_data.columns[0] != "Symbol":

            contribution_data = contribution_data.rename(
                columns={
                    contribution_data.columns[0]: "Symbol"
                }
            )

        fig_contribution = px.bar(
            contribution_data,
            x="Symbol",
            y="percentage_contribution",
            title="Percentage Contribution to Portfolio Volatility",
            labels={
                "percentage_contribution": "Risk Contribution (%)",
                "Symbol": "Stock"
            },
            color="percentage_contribution",
            color_continuous_scale="Blues"
        )

        fig_contribution.update_layout(
            template="plotly_white",
            height=400
        )

        st.plotly_chart(
            fig_contribution,
            width="stretch"
        )

        st.dataframe(
            contributions.style.format({
                "marginal_risk": "{:.4f}",
                "component_risk": "{:.4f}",
                "percentage_contribution": "{:.2f}%"
            }),
            width="stretch"
        )

    # ======================================================
    # 14. CORRELATION MATRIX
    # ======================================================

    st.divider()

    st.subheader("Asset Correlation Matrix")

    correlation = report["correlation_matrix"]

    fig_correlation = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Historical Daily Return Correlation"
    )

    fig_correlation.update_layout(
        template="plotly_white",
        height=500
    )

    st.plotly_chart(
        fig_correlation,
        width="stretch"
    )

    # ======================================================
    # 15. INDIVIDUAL ASSET RISK
    # ======================================================

    st.divider()

    st.subheader("Individual Asset Risk")

    asset_df = pd.DataFrame.from_dict(
        report["asset_analysis"],
        orient="index"
    )

    asset_df.index.name = "Symbol"

    asset_df = asset_df.reset_index()

    st.dataframe(
        asset_df.style.format({
            "annualized_return_pct": "{:.2f}%",
            "annualized_volatility_pct": "{:.2f}%"
        }),
        width="stretch"
    )

    # ======================================================
    # 16. PORTFOLIO HISTORICAL RETURNS
    # ======================================================

    st.divider()

    st.subheader("Portfolio Historical Returns")

    cumulative_returns = (
        (1 + portfolio_returns).cumprod() - 1
    ) * 100

    fig_returns = go.Figure()

    fig_returns.add_trace(
        go.Scatter(
            x=cumulative_returns.index,
            y=cumulative_returns.values,
            mode="lines",
            name="Cumulative Return",
            line=dict(
                width=2,
                color="#1976D2"
            ),
            fill="tozeroy",
            fillcolor="rgba(112,191,255,0.12)"
        )
    )

    fig_returns.update_layout(
        title="Portfolio Cumulative Historical Return",
        xaxis_title="Date",
        yaxis_title="Return (%)",
        template="plotly_white",
        height=420,
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_returns,
        width="stretch"
    )

    # ======================================================
    # 17. PORTFOLIO DRAWDOWN
    # ======================================================

    st.subheader("Portfolio Drawdown")

    drawdown_series = drawdown["drawdown"] * 100

    fig_drawdown = go.Figure()

    fig_drawdown.add_trace(
        go.Scatter(
            x=drawdown_series.index,
            y=drawdown_series.values,
            fill="tozeroy",
            name="Drawdown",
            line=dict(color="#E57373")
        )
    )

    fig_drawdown.update_layout(
        title="Historical Portfolio Drawdown",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        template="plotly_white",
        height=380
    )

    st.plotly_chart(
        fig_drawdown,
        width="stretch"
    )

    # ======================================================
    # 18. PORTFOLIO STRESS TESTING
    # ======================================================

    st.divider()

    st.markdown("## Portfolio Stress Testing")

    st.caption(
        "Estimate how your current portfolio value changes under "
        "hypothetical adverse market scenarios."
    )

    try:

        stress_report = generate_stress_test_report(
            market_values=analysis_values,
            historical_returns=price_data.pct_change().dropna(),
            lookback_days=252
        )

        # --------------------------------------------------
        # 18A. STANDARD MARKET SHOCKS
        # --------------------------------------------------

        st.subheader("Standard Market Crash Scenarios")

        market_scenarios = stress_report["market_scenarios"]

        st.dataframe(
            market_scenarios.style.format({
                "market_shock_pct": "{:.1f}%",
                "initial_value": lambda value: format_inr(value),
                "stressed_value": lambda value: format_inr(value),
                "portfolio_pnl": lambda value: format_inr(value),
                "loss_amount": lambda value: format_inr(value),
                "loss_pct": "{:.2f}%"
            }),
            width="stretch"
        )

        scenario_chart = px.bar(
            market_scenarios,
            x="scenario",
            y="loss_amount",
            title="Estimated Portfolio Loss Under Market Shocks",
            labels={
                "scenario": "Scenario",
                "loss_amount": "Estimated Loss (₹)"
            },
            color="loss_amount",
            color_continuous_scale="Blues"
        )

        scenario_chart.update_layout(
            template="plotly_white",
            height=380,
            yaxis_tickprefix="₹",
            yaxis_tickformat=",.0f"
        )

        st.plotly_chart(
            scenario_chart,
            width="stretch"
        )

        # --------------------------------------------------
        # 18B. CUSTOM STOCK SHOCKS
        # --------------------------------------------------

        st.divider()

        st.subheader("Custom Individual Stock Stress")

        st.write(
            "Enter a hypothetical percentage price change "
            "for each holding. Negative values represent declines."
        )

        custom_shocks = {}

        shock_columns = st.columns(2)

        for index, symbol in enumerate(analysis_values):

            with shock_columns[index % 2]:

                custom_shocks[symbol] = st.number_input(
                    f"{symbol} shock (%)",
                    min_value=-100.0,
                    max_value=100.0,
                    value=-10.0,
                    step=1.0,
                    key=f"stress_shock_{user_id}_{symbol}"
                )

        if st.button(
            "Run Custom Stress Test",
            type="primary",
            key=f"run_custom_stress_{user_id}"
        ):

            custom_result = run_custom_stress_scenario(
                market_values=analysis_values,
                asset_shocks=custom_shocks
            )

            st.session_state[custom_stress_result_key] = custom_result

        custom_result = st.session_state.get(custom_stress_result_key)

        if custom_result is not None:

            st.markdown("### Custom Scenario Results")

            result_col1, result_col2, result_col3 = st.columns(3)

            with result_col1:

                st.metric(
                    "Initial Value",
                    format_inr(custom_result["initial_portfolio_value"])
                )

            with result_col2:

                st.metric(
                    "Stressed Value",
                    format_inr(custom_result["stressed_portfolio_value"])
                )

            with result_col3:

                st.metric(
                    "Portfolio P&L",
                    format_inr(custom_result["portfolio_pnl"]),
                    delta=f"{custom_result['portfolio_return_pct']:.2f}%"
                )

            st.dataframe(
                custom_result["asset_results"].style.format({
                    "current_value": lambda value: format_inr(value),
                    "shock_pct": "{:.2f}%",
                    "estimated_pnl": lambda value: format_inr(value),
                    "stressed_value": lambda value: format_inr(value),
                    "weight_pct": "{:.2f}%"
                }),
                width="stretch"
            )

        # --------------------------------------------------
        # 18C. HISTORICAL WORST ASSET SHOCK
        # --------------------------------------------------

        st.divider()

        st.subheader("Historical Worst Single-Day Asset Shocks")

        historical_result = stress_report["historical_stress"]

        if historical_result is not None:

            st.metric(
                "Historical Stress P&L",
                format_inr(historical_result["portfolio_pnl"]),
                delta=f"{historical_result['portfolio_return_pct']:.2f}%"
            )

            st.caption(
                f"Based on {historical_result['lookback_observations']} "
                "complete historical daily return observations. "
                "Each asset's worst individual daily return is applied "
                "simultaneously. This is a conservative combined shock, "
                "not an actual historical portfolio day."
            )

            st.dataframe(
                historical_result["asset_results"].style.format({
                    "current_value": lambda value: format_inr(value),
                    "shock_pct": "{:.2f}%",
                    "estimated_pnl": lambda value: format_inr(value),
                    "stressed_value": lambda value: format_inr(value),
                    "weight_pct": "{:.2f}%"
                }),
                width="stretch"
            )

        # --------------------------------------------------
        # 18D. REVERSE STRESS TEST
        # --------------------------------------------------

        st.divider()

        st.subheader("Reverse Stress Testing")

        st.write(
            "Calculate the uniform market decline that would "
            "produce a selected portfolio loss."
        )

        target_loss = st.slider(
            "Target portfolio loss (%)",
            min_value=1,
            max_value=100,
            value=20,
            step=1,
            key=f"reverse_stress_target_{user_id}"
        )

        reverse_result = calculate_reverse_stress(
            market_values=analysis_values,
            target_loss_pct=target_loss
        )

        reverse_col1, reverse_col2, reverse_col3 = st.columns(3)

        with reverse_col1:

            st.metric(
                "Target Loss",
                format_inr(reverse_result["target_loss_amount"])
            )

        with reverse_col2:

            st.metric(
                "Required Uniform Shock",
                f"{reverse_result['required_uniform_market_shock_pct']:.2f}%"
            )

        with reverse_col3:

            st.metric(
                "Remaining Portfolio Value",
                format_inr(reverse_result["target_stressed_value"])
            )

        # --------------------------------------------------
        # 18E. EXPORT STRESS REPORT
        # --------------------------------------------------

        st.divider()

        st.subheader("Export Stress Testing Report")

        stress_csv = market_scenarios.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Market Stress Report",
            data=stress_csv,
            file_name="tradesphere_market_stress_report.csv",
            mime="text/csv"
        )

    except Exception as error:

        st.error(
            f"Stress testing could not be completed: {error}"
        )

    # ======================================================
    # 19. EDUCATIONAL EXPLANATION
    # ======================================================

    with st.expander("Understand Risk, VaR and Stress Testing"):

        st.markdown("""
        **Annualized Volatility:** Measures how widely portfolio returns
        fluctuate over time.

        **Sharpe Ratio:** Measures excess return relative to total volatility.

        **Sortino Ratio:** Focuses on downside volatility.

        **Maximum Drawdown:** Measures the largest historical decline
        from a previous portfolio peak.

        **Value at Risk (VaR):** Estimates a one-day loss threshold
        at a selected confidence level.

        **Conditional Value at Risk (CVaR):** Estimates the average
        loss beyond the VaR threshold.

        **Market Stress Testing:** Applies hypothetical market shocks
        to estimate their effect on portfolio value.

        **Reverse Stress Testing:** Calculates the uniform market
        decline corresponding to a selected portfolio loss.

        **Historical Stress:** Applies each asset's worst observed
        daily return as a combined hypothetical shock.

        **Important limitations:** These calculations are mathematical
        estimates, not predictions. They exclude taxes, brokerage,
        dividends, corporate actions and liquidity effects.
        Historical observations do not guarantee future outcomes.
        """)

    # ======================================================
    # 20. FOOTER
    # ======================================================

    st.caption(
        "TradeSphere X | Risk Intelligence | Historical quantitative analysis"
    )