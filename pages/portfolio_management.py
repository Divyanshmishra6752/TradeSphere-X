
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from sqlalchemy import select

from config.settings import format_inr

from components.charts import (
    render_donut_chart,
    render_histogram
)

from core.portfolio_engine import calculate_portfolio_summary

from core.market_data import get_stock_history

from core.portfolio_monte_carlo_engine import (
    generate_portfolio_monte_carlo_report
)

from database.portfolio_repository import (
    get_or_create_default_portfolio,
    load_portfolio,
    save_transaction
)

from database.price_repository import (
    load_market_prices,
    save_market_price
)

from database.db import SessionLocal
from database.models import Transaction


# ==================================================
# 1. TRANSACTION HISTORY
# ==================================================

def get_saved_transactions(portfolio_id):
    """Fetch transaction history from SQLite."""

    with SessionLocal() as db:

        transactions = db.scalars(
            select(Transaction)
            .where(Transaction.portfolio_id == portfolio_id)
            .order_by(
                Transaction.transaction_date.desc(),
                Transaction.id.desc()
            )
        ).all()

        return [
            {
                "Date": transaction.transaction_date.strftime(
                    "%d %b %Y, %I:%M %p"
                ) if transaction.transaction_date else "-",

                "Symbol": transaction.symbol,

                "Type": transaction.transaction_type,

                "Quantity": transaction.quantity,

                "Price": format_inr(transaction.price),

                "Value": format_inr(
                    transaction.quantity * transaction.price
                )
            }
            for transaction in transactions
        ]


# ==================================================
# 2. PORTFOLIO MONTE CARLO SIMULATION
# ==================================================

def render_portfolio_monte_carlo(holdings_df):

    st.subheader("Portfolio Monte Carlo Simulation")

    st.caption(
        "Explore thousands of possible portfolio outcomes using "
        "historical returns of your actual stock holdings."
    )

    if holdings_df.empty:

        st.info(
            "Add stock holdings to your portfolio before running "
            "Portfolio Monte Carlo."
        )

        return

    # --------------------------------------------------
    # PREPARE CURRENT PORTFOLIO ALLOCATION
    # --------------------------------------------------

    required_columns = ["Symbol", "Market Value"]

    if not all(
        column in holdings_df.columns
        for column in required_columns
    ):

        st.error(
            "Portfolio holdings data is missing required columns."
        )

        return

    allocation_df = holdings_df[
        ["Symbol", "Market Value"]
    ].copy()

    allocation_df["Market Value"] = pd.to_numeric(
        allocation_df["Market Value"],
        errors="coerce"
    )

    allocation_df = allocation_df.dropna()

    allocation_df = allocation_df[
        allocation_df["Market Value"] > 0
    ]

    if allocation_df.empty:

        st.warning(
            "Your portfolio does not have valid market values. "
            "Update your saved market prices first."
        )

        return

    total_market_value = allocation_df["Market Value"].sum()

    if total_market_value <= 0:

        st.warning("Portfolio market value must be positive.")

        return

    allocation_df["Weight"] = (
        allocation_df["Market Value"] / total_market_value
    )

    allocation_df["Weight (%)"] = (
        allocation_df["Weight"] * 100
    )

    # --------------------------------------------------
    # CURRENT PORTFOLIO ALLOCATION
    # --------------------------------------------------

    st.markdown("#### Your Current Portfolio Allocation")

    display_allocation = allocation_df[
        ["Symbol", "Market Value", "Weight (%)"]
    ].copy()

    display_allocation["Market Value"] = (
        display_allocation["Market Value"].map(format_inr)
    )

    display_allocation["Weight (%)"] = (
        display_allocation["Weight (%)"].map(
            lambda x: f"{x:.2f}%"
        )
    )

    st.dataframe(
        display_allocation,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Allocation weights are calculated using the current market "
        "value of each stock in your saved portfolio."
    )

    st.divider()

    # --------------------------------------------------
    # SIMULATION SETTINGS
    # --------------------------------------------------

    st.markdown("#### Simulation Settings")

    with st.form("portfolio_monte_carlo_form"):

        col1, col2 = st.columns(2)

        with col1:

            simulation_capital = st.number_input(
                "Starting Portfolio Value (₹)",
                min_value=1000.0,
                value=float(total_market_value),
                step=1000.0,
                format="%.2f"
            )

            simulations = st.selectbox(
                "Number of Simulations",
                [1000, 2500, 5000, 7500, 10000],
                index=2
            )

        with col2:

            trading_days = st.selectbox(
                "Simulation Horizon",
                options=[63, 126, 252, 504, 756],
                format_func=lambda x: (
                    f"{x} trading days "
                    f"(approximately {x / 252:.1f} years)"
                ),
                index=2
            )

            historical_period = st.selectbox(
                "Historical Data Period",
                ["1y", "2y", "5y"],
                index=1
            )

        run_simulation = st.form_submit_button(
            "Run Portfolio Monte Carlo",
            use_container_width=True
        )

    # --------------------------------------------------
    # EXECUTE SIMULATION
    # --------------------------------------------------

    if run_simulation:

        if simulation_capital <= 0:

            st.error("Starting portfolio value must be positive.")

            return

        symbols = allocation_df["Symbol"].tolist()

        weights = dict(
            zip(
                allocation_df["Symbol"],
                allocation_df["Weight"]
            )
        )

        historical_prices = {}

        progress_bar = st.progress(0)

        status_text = st.empty()

        try:

            # ------------------------------------------
            # FETCH HISTORICAL STOCK PRICES
            # ------------------------------------------

            for index, symbol in enumerate(symbols):

                status_text.write(
                    f"Fetching historical data for {symbol}..."
                )

                history = get_stock_history(
                    symbol,
                    period=historical_period,
                    interval="1d"
                )

                if history is None or history.empty:

                    raise ValueError(
                        f"No historical data available for {symbol}."
                    )

                if "Close" not in history.columns:

                    raise ValueError(
                        f"Closing price data is missing for {symbol}."
                    )

                close_prices = pd.to_numeric(
                    history["Close"],
                    errors="coerce"
                )

                close_prices = close_prices.replace(
                    [float("inf"), float("-inf")],
                    float("nan")
                ).dropna()

                if len(close_prices) < 31:

                    raise ValueError(
                        f"Insufficient historical prices for {symbol}."
                    )

                historical_prices[symbol] = close_prices

                progress_bar.progress(
                    (index + 1) / len(symbols)
                )

            # ------------------------------------------
            # ALIGN ALL STOCK PRICE SERIES
            # ------------------------------------------

            status_text.write(
                "Aligning historical stock prices..."
            )

            price_data = pd.concat(
                historical_prices,
                axis=1,
                join="inner"
            )

            price_data = price_data.dropna()

            if len(price_data) < 31:

                raise ValueError(
                    "Insufficient overlapping historical data "
                    "for the selected stocks."
                )

            # ------------------------------------------
            # RUN PORTFOLIO MONTE CARLO ENGINE
            # ------------------------------------------

            status_text.write(
                "Running portfolio simulations..."
            )

            report = generate_portfolio_monte_carlo_report(

                price_data=price_data,

                weights=weights,

                initial_capital=float(simulation_capital),

                simulations=int(simulations),

                trading_days=int(trading_days),

                random_seed=42
            )

            # Store results in session state.
            st.session_state[
                "portfolio_monte_carlo_report"
            ] = report

            st.session_state[
                "portfolio_monte_carlo_settings"
            ] = {
                "symbols": symbols,
                "weights": weights,
                "period": historical_period,
                "simulations": simulations,
                "trading_days": trading_days,
                "capital": simulation_capital
            }

            progress_bar.empty()

            status_text.empty()

            st.success(
                "Portfolio Monte Carlo simulation completed successfully!"
            )

        except Exception as error:

            progress_bar.empty()

            status_text.empty()

            st.error(
                f"Unable to run Portfolio Monte Carlo: {error}"
            )

            return

    # --------------------------------------------------
    # DISPLAY SAVED SIMULATION RESULTS
    # --------------------------------------------------

    report = st.session_state.get(
        "portfolio_monte_carlo_report"
    )

    settings = st.session_state.get(
        "portfolio_monte_carlo_settings"
    )

    if report is None:

        st.info(
            "Configure your simulation and click "
            "'Run Portfolio Monte Carlo' to view results."
        )

        return

    current_symbols = allocation_df["Symbol"].tolist()

    current_weights = dict(
        zip(
            allocation_df["Symbol"],
            allocation_df["Weight"]
        )
    )

    if settings is None or set(settings["symbols"]) != set(
        current_symbols
    ):

        st.warning(
            "Your portfolio holdings have changed since the last "
            "simulation. Run a new simulation to refresh the results."
        )

        return

    # Check whether the portfolio allocation has changed.
    saved_weights = settings.get("weights", {})

    weights_changed = any(
        abs(
            saved_weights.get(symbol, 0)
            - current_weights.get(symbol, 0)
        ) > 0.000001
        for symbol in current_symbols
    )

    if weights_changed:

        st.warning(
            "Your portfolio allocation has changed since the last "
            "simulation. Run a new simulation to refresh the results."
        )

        return

    statistics = report["statistics"]

    drawdown_statistics = report["drawdown_statistics"]

    st.divider()

    # --------------------------------------------------
    # SIMULATION INFORMATION
    # --------------------------------------------------

    st.markdown("#### Simulation Overview")

    info1, info2, info3, info4 = st.columns(4)

    info1.metric(
        "Starting Capital",
        format_inr(statistics["Initial Capital"])
    )

    info2.metric(
        "Simulations",
        f"{settings['simulations']:,}"
    )

    info3.metric(
        "Simulation Horizon",
        f"{settings['trading_days']} days"
    )

    info4.metric(
        "Historical Period",
        settings["period"]
    )

    # --------------------------------------------------
    # FINAL PORTFOLIO VALUE
    # --------------------------------------------------

    st.markdown("#### Possible Portfolio Outcomes")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Average Final Value",
        format_inr(statistics["Mean Final Capital"])
    )

    metric2.metric(
        "Median Final Value",
        format_inr(statistics["Median Final Capital"])
    )

    metric3.metric(
        "Worst Simulated Value",
        format_inr(statistics["Worst Final Capital"])
    )

    metric4, metric5, metric6 = st.columns(3)

    metric4.metric(
        "Best Simulated Value",
        format_inr(statistics["Best Final Capital"])
    )

    metric5.metric(
        "Average Return",
        f"{statistics['Mean Return (%)']:.2f}%"
    )

    metric6.metric(
        "Median Return",
        f"{statistics['Median Return (%)']:.2f}%"
    )

    st.divider()

    # --------------------------------------------------
    # PROFIT AND LOSS PROBABILITIES
    # --------------------------------------------------

    st.markdown("#### Probability Analysis")

    probability1, probability2, probability3 = st.columns(3)

    probability1.metric(
        "Probability of Profit",
        f"{statistics['Probability of Profit (%)']:.2f}%"
    )

    probability2.metric(
        "Probability of Loss",
        f"{statistics['Probability of Loss (%)']:.2f}%"
    )

    probability3.metric(
        "Capital Preservation",
        f"{statistics['Probability of Capital Preservation (%)']:.2f}%"
    )

    st.caption(
        "These percentages represent the proportion of simulated "
        "scenarios ending above or below your starting capital. "
        "They are not guaranteed real-world probabilities."
    )

    st.divider()

    # --------------------------------------------------
    # FINAL VALUE DISTRIBUTION
    # --------------------------------------------------

    st.markdown("#### Distribution of Final Portfolio Values")

    simulation_df = report["simulation_summary"]

    render_histogram(
        data=simulation_df,
        column="Final Capital",
        title="Distribution Across Simulated Scenarios",
        bins=60,
        color="blue",
        height=420,
        key="portfolio_monte_carlo_final_distribution"
    )

    st.divider()

    # --------------------------------------------------
    # SIMULATED PORTFOLIO PATHS
    # --------------------------------------------------

    st.markdown("#### Simulated Portfolio Growth")

    st.caption(
        "The chart displays the 5th, 25th, 50th, 75th and "
        "95th percentile portfolio paths."
    )

    percentile_df = report["path_percentiles"]

    fig_paths = go.Figure()

    percentile_columns = [
        ("5th Percentile", "5th Percentile"),
        ("25th Percentile", "25th Percentile"),
        ("Median", "Median"),
        ("75th Percentile", "75th Percentile"),
        ("95th Percentile", "95th Percentile")
    ]

    for column, label in percentile_columns:

        fig_paths.add_trace(
            go.Scatter(
                x=percentile_df["Trading Day"],
                y=percentile_df[column],
                mode="lines",
                name=label,
                line=dict(
                    width=2.5 if column == "Median" else 1.5
                )
            )
        )

    fig_paths.add_hline(
        y=statistics["Initial Capital"],
        line_dash="dash",
        annotation_text="Starting Capital"
    )

    fig_paths.update_layout(
        title="Portfolio Monte Carlo Projection",
        xaxis_title="Trading Days",
        yaxis_title="Portfolio Value (₹)",
        height=480,
        hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=55, b=30, l=20, r=20),
        legend_title_text="Scenario Range"
    )

    st.plotly_chart(
        fig_paths,
        use_container_width=True
    )

    # --------------------------------------------------
    # PERCENTILE TABLE
    # --------------------------------------------------

    st.markdown("#### Portfolio Value at Different Percentiles")

    percentile_display = percentile_df.copy()

    for column in [
        "5th Percentile",
        "25th Percentile",
        "Median",
        "75th Percentile",
        "95th Percentile"
    ]:

        percentile_display[column] = (
            percentile_display[column].map(format_inr)
        )

    st.dataframe(
        percentile_display,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------
    # DRAWDOWN ANALYSIS
    # --------------------------------------------------

    st.markdown("#### Portfolio Drawdown Analysis")

    dd1, dd2, dd3 = st.columns(3)

    dd1.metric(
        "Average Maximum Drawdown",
        f"{drawdown_statistics['Average Maximum Drawdown (%)']:.2f}%"
    )

    dd2.metric(
        "Median Maximum Drawdown",
        f"{drawdown_statistics['Median Maximum Drawdown (%)']:.2f}%"
    )

    dd3.metric(
        "Worst Maximum Drawdown",
        f"{drawdown_statistics['Worst Maximum Drawdown (%)']:.2f}%"
    )

    dd4, dd5 = st.columns(2)

    dd4.metric(
        "Probability of Drawdown Beyond 10%",
        f"{drawdown_statistics['Probability of Drawdown Beyond 10% (%)']:.2f}%"
    )

    dd5.metric(
        "Probability of Drawdown Beyond 20%",
        f"{drawdown_statistics['Probability of Drawdown Beyond 20% (%)']:.2f}%"
    )

    render_histogram(
        data=simulation_df,
        column="Maximum Drawdown (%)",
        title="Distribution of Maximum Portfolio Drawdowns",
        bins=50,
        color="orange",
        height=380,
        key="portfolio_monte_carlo_drawdown_distribution"
    )

    st.divider()

    # --------------------------------------------------
    # RISK PERCENTILES
    # --------------------------------------------------

    st.markdown("#### Final Portfolio Value Risk Levels")

    risk_table = pd.DataFrame({

        "Percentile": [
            "5th Percentile",
            "25th Percentile",
            "50th Percentile (Median)",
            "75th Percentile",
            "95th Percentile"
        ],

        "Final Portfolio Value": [
            statistics["5th Percentile Capital"],
            statistics["25th Percentile Capital"],
            statistics["Median Final Capital"],
            statistics["75th Percentile Capital"],
            statistics["95th Percentile Capital"]
        ]
    })

    risk_table["Final Portfolio Value"] = (
        risk_table["Final Portfolio Value"].map(format_inr)
    )

    st.dataframe(
        risk_table,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # EXPORT SIMULATION RESULTS
    # --------------------------------------------------

    st.markdown("#### Download Simulation Results")

    export_col1, export_col2 = st.columns(2)

    with export_col1:

        simulation_csv = simulation_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Simulation Results",
            data=simulation_csv,
            file_name="tradesphere_portfolio_monte_carlo.csv",
            mime="text/csv",
            use_container_width=True
        )

    with export_col2:

        percentile_csv = percentile_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Percentile Paths",
            data=percentile_csv,
            file_name="tradesphere_portfolio_percentiles.csv",
            mime="text/csv",
            use_container_width=True
        )

    # --------------------------------------------------
    # MODEL EXPLANATION
    # --------------------------------------------------

    with st.expander(
        "Understand How Portfolio Monte Carlo Works"
    ):

        st.markdown(
            """
            **1. Historical price collection**

            The system collects historical closing prices for
            every stock in your portfolio.

            **2. Daily return calculation**

            Historical stock prices are converted into daily
            percentage returns.

            **3. Correlated historical sampling**

            The engine samples complete daily return rows
            together. This preserves the historical same-day
            relationships between the stocks.

            **4. Portfolio simulation**

            The initial capital is allocated according to your
            actual portfolio weights. Stock values then change
            according to their simulated returns.

            **5. Risk measurement**

            Thousands of simulated scenarios are analysed to
            estimate possible returns, losses and drawdowns.

            **Important assumptions**

            - The simulation uses historical daily returns.
            - Historical cross-stock relationships are preserved
              within sampled days.
            - Daily observations are sampled independently over time.
            - Portfolio weights are not rebalanced daily.
            - Brokerage, taxes and slippage are excluded.
            - Historical performance does not guarantee future results.

            **Remember:** These are hypothetical scenarios,
            not predictions of actual future market prices.
            """
        )

    st.caption(
        "Model: Correlated Historical Bootstrap | "
        "Portfolio Method: Buy and Hold | "
        "Currency: INR (₹)"
    )


# ==================================================
# 3. PORTFOLIO DASHBOARD
# ==================================================

def render_portfolio_page():

    st.title("Portfolio Management")

    st.caption(
        "Manage your Indian equity holdings, transactions "
        "and portfolio performance."
    )

    # --------------------------------------------------
    # LOAD PORTFOLIO FROM SQLITE
    # --------------------------------------------------

    if "portfolio_id" not in st.session_state:

        st.session_state.portfolio_id = (
            get_or_create_default_portfolio()
        )

    portfolio_id = st.session_state.portfolio_id

    portfolio = load_portfolio(portfolio_id)

    current_prices = load_market_prices(portfolio_id)

    summary = calculate_portfolio_summary(
        portfolio,
        current_prices
    )

    # --------------------------------------------------
    # PORTFOLIO HEADER
    # --------------------------------------------------

    st.markdown(
        """
        <div style="
            background: linear-gradient(120deg, #eaf5ff, #ffffff);
            border: 1px solid #cfe6ff;
            border-radius: 14px;
            padding: 18px 22px;
            margin-bottom: 18px;
        ">
            <div style="font-size:13px;color:#52718f;">
                ACTIVE PORTFOLIO
            </div>
            <div style="
                font-size:24px;
                font-weight:700;
                color:#123b63;
                margin-top:4px;
            ">
                My First Portfolio
            </div>
            <div style="font-size:12px;color:#64809b;margin-top:5px;">
                Transactions and manually entered market prices
                are stored in your local SQLite database.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------
    # SUMMARY METRICS
    # --------------------------------------------------

    st.subheader("Portfolio Overview")

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "Total Invested",
        format_inr(summary["total_invested"])
    )

    metric2.metric(
        "Current Market Value",
        format_inr(summary["market_value"])
    )

    unrealized_return = (
        summary["unrealized_pnl"]
        / summary["total_invested"] * 100
        if summary["total_invested"] > 0 else 0
    )

    metric3.metric(
        "Unrealized P&L",
        format_inr(summary["unrealized_pnl"]),
        f"{unrealized_return:.2f}%"
    )

    metric4.metric(
        "Realized P&L",
        format_inr(summary["realized_pnl"])
    )

    st.divider()

    # --------------------------------------------------
    # TRANSACTION AND PRICE TABS
    # --------------------------------------------------

    transaction_tab, price_tab = st.tabs([
        "Add Transaction",
        "Update Market Prices"
    ])

    # --------------------------------------------------
    # ADD TRANSACTION
    # --------------------------------------------------

    with transaction_tab:

        st.subheader("Record a Stock Transaction")

        st.caption(
            "Record a BUY or SELL transaction in your portfolio."
        )

        with st.form("transaction_form"):

            col1, col2 = st.columns(2)

            with col1:

                symbol = st.text_input(
                    "Stock Symbol",
                    placeholder="Example: RELIANCE"
                ).strip().upper()

                transaction_type = st.selectbox(
                    "Transaction Type",
                    ["BUY", "SELL"]
                )

            with col2:

                quantity = st.number_input(
                    "Quantity",
                    min_value=1,
                    value=1,
                    step=1
                )

                price = st.number_input(
                    "Transaction Price (₹)",
                    min_value=0.01,
                    value=100.0,
                    step=1.0,
                    format="%.2f"
                )

            submitted = st.form_submit_button(
                "Save Transaction",
                use_container_width=True
            )

            if submitted:

                if not symbol:

                    st.error("Please enter a stock symbol.")

                else:

                    try:

                        save_transaction(
                            portfolio_id=portfolio_id,
                            symbol=symbol,
                            transaction_type=transaction_type,
                            quantity=int(quantity),
                            price=float(price)
                        )

                        st.success(
                            f"{transaction_type} transaction for "
                            f"{symbol} saved successfully!"
                        )

                        st.rerun()

                    except ValueError as error:

                        st.error(str(error))

                    except Exception as error:

                        st.error(
                            f"Unable to save transaction: {error}"
                        )

    # --------------------------------------------------
    # UPDATE MARKET PRICES
    # --------------------------------------------------

    with price_tab:

        st.subheader("Update Current Market Prices")

        st.caption(
            "Enter stock prices manually. Prices are saved permanently "
            "in your SQLite database. They are not live exchange prices."
        )

        holdings = portfolio["holdings"]

        available_symbols = [
            symbol
            for symbol, position in holdings.items()
            if position["quantity"] > 0
        ]

        if available_symbols:

            with st.form("market_price_form"):

                selected_symbol = st.selectbox(
                    "Select Stock",
                    available_symbols
                )

                new_price = st.number_input(
                    "Current Market Price (₹)",
                    min_value=0.01,
                    value=float(
                        current_prices.get(
                            selected_symbol,
                            holdings[selected_symbol]["average_price"]
                        )
                    ),
                    step=1.0,
                    format="%.2f"
                )

                price_submitted = st.form_submit_button(
                    "Save Market Price",
                    use_container_width=True
                )

                if price_submitted:

                    try:

                        save_market_price(
                            portfolio_id=portfolio_id,
                            symbol=selected_symbol,
                            current_price=float(new_price)
                        )

                        st.success(
                            f"Market price for {selected_symbol} "
                            "saved successfully!"
                        )

                        st.rerun()

                    except ValueError as error:

                        st.error(str(error))

                    except Exception as error:

                        st.error(
                            f"Unable to save market price: {error}"
                        )

        else:

            st.info(
                "Add a BUY transaction first to update a stock's market price."
            )

        # --------------------------------------------------
        # SAVED MARKET PRICES
        # --------------------------------------------------

        if current_prices:

            st.markdown("#### Saved Market Prices")

            price_df = pd.DataFrame(
                [
                    {
                        "Stock": symbol,
                        "Saved Market Price": format_inr(price)
                    }
                    for symbol, price in current_prices.items()
                ]
            )

            st.dataframe(
                price_df,
                use_container_width=True,
                hide_index=True
            )

    st.divider()

    # --------------------------------------------------
    # HOLDINGS TABLE
    # --------------------------------------------------

    st.subheader("Current Holdings")

    holdings_df = summary["holdings"]

    if not holdings_df.empty:

        display_df = holdings_df.copy()

        currency_columns = [
            "Average Buy Price",
            "Current Price",
            "Invested Value",
            "Market Value",
            "Unrealized P&L"
        ]

        for column in currency_columns:

            display_df[column] = display_df[column].map(
                format_inr
            )

        display_df["Return (%)"] = display_df["Return (%)"].map(
            lambda value: f"{value:.2f}%"
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        # --------------------------------------------------
        # PROFIT AND LOSS
        # --------------------------------------------------

        st.subheader("Profit & Loss Analysis")

        pnl_col1, pnl_col2, pnl_col3 = st.columns(3)

        pnl_col1.metric(
            "Realized P&L",
            format_inr(summary["realized_pnl"])
        )

        pnl_col2.metric(
            "Unrealized P&L",
            format_inr(summary["unrealized_pnl"])
        )

        pnl_col3.metric(
            "Total P&L",
            format_inr(summary["total_pnl"])
        )

        st.divider()

        # --------------------------------------------------
        # PORTFOLIO ALLOCATION
        # --------------------------------------------------

        st.subheader("Portfolio Allocation")

        allocation_df = holdings_df[
            ["Symbol", "Market Value"]
        ].copy()

        allocation_df["Market Value"] = pd.to_numeric(
            allocation_df["Market Value"],
            errors="coerce"
        )

        allocation_df = allocation_df.dropna()

        allocation_df = allocation_df[
            allocation_df["Market Value"] > 0
        ]

        if not allocation_df.empty:

            render_donut_chart(
                data=allocation_df,
                label_column="Symbol",
                value_column="Market Value",
                title="Allocation by Current Market Value",
                height=420,
                hole=0.62,
                key="portfolio_holdings_allocation"
            )

            allocation_display = allocation_df.copy()

            allocation_display["Weight (%)"] = (
                allocation_display["Market Value"]
                / allocation_display["Market Value"].sum()
                * 100
            )

            allocation_display["Market Value"] = (
                allocation_display["Market Value"].map(format_inr)
            )

            allocation_display["Weight (%)"] = (
                allocation_display["Weight (%)"].map(
                    lambda value: f"{value:.2f}%"
                )
            )

            st.markdown("#### Allocation Breakdown")

            st.dataframe(
                allocation_display,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "Update market prices to view allocation by market value."
            )

        st.divider()

        # --------------------------------------------------
        # PORTFOLIO MONTE CARLO
        # --------------------------------------------------

        render_portfolio_monte_carlo(holdings_df)

    else:

        st.info(
            "Your portfolio is currently empty. "
            "Add your first BUY transaction to get started."
        )

    st.divider()

    # --------------------------------------------------
    # TRANSACTION HISTORY
    # --------------------------------------------------

    st.subheader("Transaction History")

    transaction_history = get_saved_transactions(portfolio_id)

    if transaction_history:

        history_df = pd.DataFrame(transaction_history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Transaction History (CSV)",
            data=csv_data,
            file_name="tradesphere_transactions.csv",
            mime="text/csv"
        )

    else:

        st.info("No transactions have been recorded yet.")

    # --------------------------------------------------
    # DATA STATUS
    # --------------------------------------------------

    st.divider()

    st.caption(
        "Display Currency: INR (₹) | "
        "Database: SQLite | "
        "Transaction storage: Persistent | "
        "Manual market prices: Persistent | "
        "Live exchange prices: Not connected yet | "
        "Brokerage, taxes, dividends and corporate actions: "
        "Not included yet."
    )
