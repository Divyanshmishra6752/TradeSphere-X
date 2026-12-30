
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from datetime import datetime
from zoneinfo import ZoneInfo

from core.market_data import (
    load_nse_stock_master,
    get_stock_history
)

from core.optimization_engine import (
    generate_optimization_report,
    calculate_custom_weight_portfolio,
    calculate_single_stock_analysis,
    calculate_amount_based_portfolio,
    calculate_portfolio_diagnostics,
    generate_alternative_portfolio_scenarios
)

from core.portfolio_calculation_explainer import (
    calculate_portfolio_calculation_breakdown
)


# ==========================================================
# 1. GENERAL HELPERS
# ==========================================================

IST = ZoneInfo("Asia/Kolkata")


def format_percentage(value, decimals=2):
    try:
        value = float(value)
        if not np.isfinite(value):
            return "N/A"
        return f"{value:.{decimals}f}%"
    except (TypeError, ValueError):
        return "N/A"


def format_ratio(value):
    try:
        value = float(value)
        if not np.isfinite(value):
            return "N/A"
        return f"{value:.3f}"
    except (TypeError, ValueError):
        return "N/A"


def format_inr(value):
    try:
        value = float(value)
        if not np.isfinite(value):
            return "N/A"
        return f"₹{value:,.2f}"
    except (TypeError, ValueError):
        return "N/A"


def safe_float(value, default=0.0):
    try:
        value = float(value)
        if np.isfinite(value):
            return value
        return default
    except (TypeError, ValueError):
        return default


def get_history_close(history):

    if history is None or history.empty:
        return None

    df = history.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            str(column[0]).strip()
            for column in df.columns
        ]

    close_column = next(
        (
            column for column in df.columns
            if str(column).strip().lower() == "close"
        ),
        None
    )

    if close_column is None:
        return None

    date_column = next(
        (
            column for column in df.columns
            if str(column).strip().lower()
            in ["date", "datetime", "timestamp"]
        ),
        None
    )

    if date_column is not None:

        df[date_column] = pd.to_datetime(
            df[date_column],
            errors="coerce"
        )

        df = df.dropna(subset=[date_column])
        df = df.set_index(date_column)

    else:

        converted_index = pd.to_datetime(
            df.index,
            errors="coerce"
        )

        valid_mask = ~converted_index.isna()

        df = df.loc[valid_mask].copy()
        df.index = converted_index[valid_mask]

    close = pd.to_numeric(
        df[close_column],
        errors="coerce"
    ).dropna()

    close.index = pd.to_datetime(
        close.index,
        errors="coerce"
    )

    close = close[~close.index.isna()]
    close = close.sort_index()
    close = close[
        ~close.index.duplicated(keep="last")
    ]
    close = close[close > 0]

    return close if not close.empty else None


@st.cache_data(ttl=3600, show_spinner=False)
def load_stock_directory():
    return load_nse_stock_master()


@st.cache_data(ttl=1800, show_spinner=False)
def load_asset_history(symbol, period):
    return get_stock_history(
        symbol,
        period=period,
        interval="1d"
    )


def prepare_optimization_data(selected_symbols, period):

    price_series = {}
    failed_symbols = []

    for symbol in selected_symbols:

        try:
            history = load_asset_history(symbol, period)
            close = get_history_close(history)

            if close is None or len(close) < 31:
                failed_symbols.append(symbol)
                continue

            price_series[symbol] = close

        except Exception:
            failed_symbols.append(symbol)

    if len(price_series) < 2:
        raise ValueError(
            "At least two stocks with sufficient historical "
            "data are required."
        )

    prices = pd.DataFrame(price_series)

    prices.index = pd.to_datetime(
        prices.index,
        errors="coerce"
    )

    prices = prices[~prices.index.isna()]
    prices = prices.sort_index()
    prices = prices[
        ~prices.index.duplicated(keep="last")
    ]
    prices = prices.dropna(how="any")

    if len(prices) < 31:
        raise ValueError(
            "Insufficient overlapping historical price data. "
            "Try selecting stocks with more common trading history."
        )

    returns = prices.pct_change().replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if len(returns) < 30:
        raise ValueError(
            "At least 30 common daily returns are required."
        )

    return prices, returns, failed_symbols


def prepare_single_stock_data(symbol, period):

    history = load_asset_history(symbol, period)
    close = get_history_close(history)

    if close is None or len(close) < 31:
        raise ValueError(
            f"Insufficient historical data for {symbol}."
        )

    returns = close.pct_change().replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if len(returns) < 30:
        raise ValueError(
            "At least 30 daily returns are required "
            "for the single-stock analysis."
        )

    return close, returns


def get_metric(metrics, possible_names, default=None):

    if not isinstance(metrics, dict):
        return default

    for name in possible_names:
        if name in metrics:
            return metrics[name]

    return default


def get_result_metrics(result):

    if not isinstance(result, dict):
        return {}

    metrics = result.get("metrics")

    if isinstance(metrics, dict):
        return metrics

    return result


def show_portfolio_metrics(result):

    metrics = get_result_metrics(result)

    expected_return = get_metric(
        metrics,
        ["expected_return", "annual_return", "return"]
    )

    volatility = get_metric(
        metrics,
        ["volatility", "annual_volatility", "risk"]
    )

    sharpe = get_metric(
        metrics,
        ["sharpe_ratio", "sharpe"]
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Estimated Annual Return",
            format_percentage(
                safe_float(expected_return) * 100
                if expected_return is not None else None
            )
        )

    with col2:
        st.metric(
            "Estimated Annual Risk",
            format_percentage(
                safe_float(volatility) * 100
                if volatility is not None else None
            )
        )

    with col3:
        st.metric(
            "Sharpe Ratio",
            format_ratio(sharpe)
        )


# ==========================================================
# 2. TRANSPARENT CALCULATION EXPLAINER
# ==========================================================

def render_calculation_explainer(
    returns,
    weights,
    risk_free_rate,
    investment_amount=None,
    title="How This Portfolio Was Calculated",
    key_prefix="calculation"
):
    """
    Displays the actual intermediate calculations used
    to calculate portfolio return, risk and Sharpe ratio.
    """

    if not isinstance(weights, dict) or not weights:
        st.warning(
            "Calculation details are unavailable because "
            "valid portfolio weights were not supplied."
        )
        return

    try:

        breakdown = calculate_portfolio_calculation_breakdown(
            asset_returns=returns,
            weights=weights,
            risk_free_rate=risk_free_rate / 100,
            investment_amount=investment_amount
        )

    except Exception as error:

        st.warning(
            f"Detailed calculation could not be displayed: {error}"
        )
        return

    with st.expander(title):

        st.markdown("### 1. Data used in the calculation")

        st.write(
            f"TradeSphere used **{breakdown['observations']:,} "
            f"common daily return observations** for the selected stocks."
        )

        st.write(
            "Only dates with available return data for all selected "
            "stocks are used in this calculation."
        )

        st.caption(
            "Annualization uses 252 trading days, a standard "
            "convention for daily stock-market data."
        )

        st.markdown("### 2. How individual stock returns are calculated")

        st.latex(
            r"R_i = \bar{r}_i \times 252"
        )

        st.write(
            "First, TradeSphere calculates the average daily return "
            "of each stock. It then multiplies that average by 252 "
            "to estimate its annualized arithmetic return."
        )

        stock_table = breakdown["stock_table"].copy()

        display_columns = [
            "Symbol",
            "Portfolio Weight (%)",
            "Annualized Stock Return (%)",
            "Return Contribution (%)",
            "Individual Volatility (%)",
            "Risk Contribution (%)"
        ]

        if "Investment Amount (₹)" in stock_table.columns:
            display_columns.append("Investment Amount (₹)")

        st.dataframe(
            stock_table[display_columns].style.format({
                "Portfolio Weight (%)": "{:.2f}%",
                "Annualized Stock Return (%)": "{:.2f}%",
                "Return Contribution (%)": "{:.2f}%",
                "Individual Volatility (%)": "{:.2f}%",
                "Risk Contribution (%)": "{:.2f}%",
                "Investment Amount (₹)": "₹{:,.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "**Return Contribution** shows how much each stock's "
            "estimated annual return contributes to the overall "
            "portfolio return after considering its portfolio weight."
        )

        st.markdown("### 3. How expected portfolio return is calculated")

        st.latex(
            r"R_p = \sum_{i=1}^{n} w_i R_i"
        )

        st.write(
            "Portfolio return is the sum of each stock's annualized "
            "return multiplied by its portfolio weight."
        )

        st.markdown(
            f"**Calculated portfolio return: "
            f"{breakdown['portfolio_return'] * 100:.2f}% per year**"
        )

        st.markdown("### 4. How portfolio risk is calculated")

        st.write(
            "Portfolio risk depends not only on the volatility "
            "of each stock, but also on how the stocks move "
            "in relation to one another."
        )

        st.latex(
            r"\Sigma_{\mathrm{annual}} = 252 \times \Sigma_{\mathrm{daily}}"
        )

        st.latex(
            r"\sigma_p = \sqrt{w^T \Sigma w}"
        )

        st.write(
            "**Annualized covariance matrix:**"
        )

        st.dataframe(
            breakdown["annualized_covariance"].style.format(
                "{:.6f}"
            ),
            use_container_width=True
        )

        st.caption(
            "Covariance values measure how two stocks' returns "
            "move together. These are decimal-return squared units, "
            "not percentages."
        )

        st.markdown(
            f"**Calculated annualized portfolio volatility: "
            f"{breakdown['portfolio_volatility'] * 100:.2f}%**"
        )

        st.markdown("### 5. How the Sharpe Ratio is calculated")

        st.latex(
            r"\mathrm{Sharpe} = \frac{R_p - R_f}{\sigma_p}"
        )

        st.write(
            f"- Estimated portfolio return: "
            f"{breakdown['portfolio_return'] * 100:.2f}%"
        )

        st.write(
            f"- Assumed annual benchmark rate: "
            f"{breakdown['risk_free_rate'] * 100:.2f}%"
        )

        st.write(
            f"- Annualized portfolio volatility: "
            f"{breakdown['portfolio_volatility'] * 100:.2f}%"
        )

        st.markdown(
            f"**Calculated Sharpe Ratio: "
            f"{format_ratio(breakdown['sharpe_ratio'])}**"
        )

        st.caption(
            "A higher Sharpe Ratio indicates more historical "
            "excess return per unit of historical volatility. "
            "It does not guarantee future performance."
        )

        st.markdown("### 6. How the stock correlation is calculated")

        st.write(
            "Correlation measures how closely two stocks' returns "
            "have moved together historically."
        )

        st.dataframe(
            breakdown["correlation_matrix"].style.format(
                "{:.2f}"
            ),
            use_container_width=True
        )

        st.markdown("### 7. Understanding portfolio concentration")

        st.write(
            f"**Concentration index:** "
            f"{breakdown['concentration_index']:.4f}"
        )

        st.write(
            f"**Effective number of equally weighted holdings:** "
            f"{breakdown['effective_number_of_assets']:.2f}"
        )

        st.caption(
            "The effective number of holdings is a concentration "
            "measure. It estimates how many equally weighted stocks "
            "would create a similar allocation concentration."
        )

        if investment_amount is not None:

            st.markdown("### 8. How your money is divided")

            st.latex(
                r"\text{Stock Allocation} = "
                r"\text{Total Investment} \times \text{Stock Weight}"
            )

            st.write(
                f"Total investment amount: **{format_inr(investment_amount)}**"
            )

            st.caption(
                "The rupee amounts are illustrative allocations. "
                "They do not account for whole-share quantities, "
                "brokerage, taxes or other transaction costs."
            )

        st.divider()

        st.caption(
            "All figures above are calculated from historical "
            "daily returns using Python. They are estimates, "
            "not predictions of future performance."
        )


def allocation_dataframe_to_weights(allocation):

    if not isinstance(allocation, pd.DataFrame):
        return {}

    if not {"Symbol", "Weight (%)"}.issubset(allocation.columns):
        return {}

    weights = {}

    for _, row in allocation.iterrows():

        symbol = str(row["Symbol"])
        weight = safe_float(row["Weight (%)"])

        weights[symbol] = weight / 100

    return weights


# ==========================================================
# 3. CHARTS
# ==========================================================

def create_allocation_chart(allocation, title):

    if allocation is None or allocation.empty:
        return go.Figure()

    fig = px.pie(
        allocation,
        names="Symbol",
        values="Weight (%)",
        hole=0.55,
        title=title
    )

    fig.update_traces(
        textposition="inside",
        textinfo="label+percent",
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Allocation: %{value:.2f}%"
            "<extra></extra>"
        )
    )

    fig.update_layout(
        height=380,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#244766"),
        margin=dict(l=20, r=20, t=60, b=20)
    )

    return fig


def create_frontier_chart(frontier, comparison):

    fig = go.Figure()

    if frontier is not None and not frontier.empty:

        fig.add_trace(
            go.Scatter(
                x=frontier["Volatility (%)"],
                y=frontier["Expected Return (%)"],
                mode="lines+markers",
                name="Efficient Frontier",
                line=dict(color="#2476C5", width=3),
                marker=dict(size=7),
                hovertemplate=(
                    "Risk: %{x:.2f}%<br>"
                    "Estimated Return: %{y:.2f}%"
                    "<extra></extra>"
                )
            )
        )

    for _, row in comparison.iterrows():

        fig.add_trace(
            go.Scatter(
                x=[row["Volatility (%)"]],
                y=[row["Expected Return (%)"]],
                mode="markers",
                name=row["Strategy"],
                marker=dict(size=12),
                hovertemplate=(
                    f"{row['Strategy']}<br>"
                    "Risk: %{x:.2f}%<br>"
                    "Estimated Return: %{y:.2f}%"
                    "<extra></extra>"
                )
            )
        )

    fig.update_layout(
        title="Potential Return Compared with Risk",
        xaxis_title="Annualized Risk / Volatility (%)",
        yaxis_title="Estimated Annual Return (%)",
        height=500,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#244766"),
        hovermode="closest"
    )

    return fig


def create_comparison_chart(comparison):

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=comparison["Strategy"],
            y=comparison["Expected Return (%)"],
            name="Estimated Return",
            marker_color="#3188D5"
        )
    )

    fig.add_trace(
        go.Bar(
            x=comparison["Strategy"],
            y=comparison["Volatility (%)"],
            name="Risk",
            marker_color="#72B8E8"
        )
    )

    fig.update_layout(
        title="Compare Portfolio Strategies",
        barmode="group",
        height=400,
        paper_bgcolor="white",
        plot_bgcolor="white",
        yaxis_title="Annualized Percentage (%)",
        font=dict(color="#244766")
    )

    return fig


def add_rupee_allocation(allocation, investment_amount):

    result = allocation.copy()

    result["Investment Amount (₹)"] = (
        result["Weight (%)"] / 100
    ) * investment_amount

    return result


def create_performance_chart(prices):

    normalized_prices = (
        prices / prices.iloc[0]
    ) * 100

    fig = go.Figure()

    for symbol in normalized_prices.columns:

        fig.add_trace(
            go.Scatter(
                x=normalized_prices.index,
                y=normalized_prices[symbol],
                mode="lines",
                name=symbol
            )
        )

    fig.update_layout(
        title="Stock Performance Comparison (Starting Value = 100)",
        xaxis_title="Date",
        yaxis_title="Indexed Price",
        height=450,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#244766"),
        hovermode="x unified"
    )

    return fig


# ==========================================================
# 4. SINGLE STOCK ANALYSIS
# ==========================================================

def render_single_stock_analysis(
    available_symbols,
    period_mapping,
    selected_period,
    risk_free_rate
):

    st.subheader("02 | Analyse One Company")

    st.write(
        "Study one NSE-listed company independently. "
        "You can examine its historical performance, risk "
        "and an illustrative investment amount."
    )

    selected_stock = st.selectbox(
        "Select a company",
        options=available_symbols,
        index=(
            available_symbols.index("RELIANCE")
            if "RELIANCE" in available_symbols else 0
        ),
        key="single_stock_symbol"
    )

    investment_amount = st.number_input(
        "How much would you like to invest in this company? (₹)",
        min_value=0.0,
        max_value=1000000000.0,
        value=50000.0,
        step=5000.0,
        key="single_stock_investment"
    )

    if st.button(
        "Analyse This Company",
        type="primary",
        use_container_width=True,
        key="run_single_stock_analysis"
    ):

        try:

            with st.spinner(
                f"Analysing historical data for {selected_stock}..."
            ):

                prices, returns = prepare_single_stock_data(
                    selected_stock,
                    period_mapping[selected_period]
                )

                latest_price = float(prices.iloc[-1])

                result = calculate_single_stock_analysis(
                    asset_returns=returns,
                    investment_amount=investment_amount,
                    latest_price=latest_price,
                    risk_free_rate=risk_free_rate / 100
                )

                st.session_state[
                    "single_stock_analysis_result"
                ] = result

                st.session_state[
                    "single_stock_prices"
                ] = prices

                st.session_state[
                    "single_stock_symbol_result"
                ] = selected_stock

                st.session_state[
                    "single_stock_period_result"
                ] = selected_period

            st.success(
                f"Analysis for {selected_stock} is ready."
            )

        except Exception as error:
            st.error(f"Single-stock analysis failed: {error}")

    if "single_stock_analysis_result" not in st.session_state:
        return

    result = st.session_state["single_stock_analysis_result"]
    prices = st.session_state["single_stock_prices"]
    symbol = st.session_state["single_stock_symbol_result"]

    if symbol != selected_stock:
        return

    st.divider()
    st.markdown(f"### {symbol} | Historical Analysis")

    latest_price = result.get("latest_price")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Latest Available Price",
            format_inr(latest_price)
        )

    with col2:
        st.metric(
            "Historical Trading Days",
            f"{result.get('observations', 'N/A'):,}"
            if isinstance(result.get("observations"), (int, float))
            else "N/A"
        )

    with col3:
        st.metric(
            "Historical Total Return",
            format_percentage(
                safe_float(result.get("historical_total_return")) * 100
            )
        )

    st.markdown("#### Risk and Return Statistics")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Estimated Annual Return",
            format_percentage(
                safe_float(result.get("annual_return")) * 100
            )
        )

    with col2:
        st.metric(
            "Annualized Volatility",
            format_percentage(
                safe_float(result.get("annual_volatility")) * 100
            )
        )

    with col3:
        st.metric(
            "Sharpe Ratio",
            format_ratio(result.get("sharpe_ratio"))
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Historical Maximum Drawdown",
            format_percentage(
                safe_float(result.get("max_drawdown")) * 100
            )
        )

    with col2:
        st.metric(
            "Best Daily Return",
            format_percentage(
                safe_float(result.get("best_daily_return")) * 100
            )
        )

    with col3:
        st.metric(
            "Worst Daily Return",
            format_percentage(
                safe_float(result.get("worst_daily_return")) * 100
            )
        )

    st.markdown("#### What Could Your Investment Look Like?")

    estimated_shares = result.get("estimated_shares")
    remaining_cash = result.get("remaining_cash")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Investment Amount",
            format_inr(result.get("investment_amount"))
        )

    with col2:
        st.metric(
            "Estimated Whole Shares",
            (
                f"{int(estimated_shares):,}"
                if estimated_shares is not None
                and np.isfinite(safe_float(estimated_shares, np.nan))
                else "N/A"
            )
        )

    with col3:
        st.metric(
            "Estimated Remaining Cash",
            format_inr(remaining_cash)
        )

    st.caption(
        "Share quantity is estimated using the latest available "
        "historical closing price. It excludes brokerage, taxes "
        "and other transaction costs."
    )

    st.markdown("#### Historical Price Chart")

    price_fig = go.Figure()

    price_fig.add_trace(
        go.Scatter(
            x=prices.index,
            y=prices.values,
            mode="lines",
            name=symbol,
            line=dict(color="#2476C5", width=2)
        )
    )

    price_fig.update_layout(
        title=f"{symbol} Historical Closing Price",
        xaxis_title="Date",
        yaxis_title="Price (₹)",
        height=420,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#244766")
    )

    st.plotly_chart(price_fig, use_container_width=True)

    with st.expander("Show the single-stock calculation"):

        st.write(
            "The single-stock analysis uses the same historical "
            "daily-return data to estimate annualized return, "
            "volatility and the Sharpe Ratio."
        )

        st.latex(r"R = \bar{r} \times 252")
        st.latex(r"\sigma = s_r \times \sqrt{252}")
        st.latex(
            r"\mathrm{Sharpe} = \frac{R-R_f}{\sigma}"
        )

        st.write(
            f"Historical observations: "
            f"{result.get('observations', 'N/A')}"
        )

        st.write(
            f"Annualized return: "
            f"{format_percentage(safe_float(result.get('annual_return')) * 100)}"
        )

        st.write(
            f"Annualized volatility: "
            f"{format_percentage(safe_float(result.get('annual_volatility')) * 100)}"
        )

        st.write(
            f"Assumed annual benchmark rate: "
            f"{format_percentage(risk_free_rate)}"
        )

        st.write(
            f"Sharpe Ratio: "
            f"{format_ratio(result.get('sharpe_ratio'))}"
        )

    st.info(
        "A single company can be analysed for its own historical "
        "return and risk, but it cannot provide diversification "
        "across multiple companies. Add more stocks in the "
        "multi-stock modes to study portfolio diversification."
    )


# ==========================================================
# 5. AMOUNT-BASED PORTFOLIO
# ==========================================================

def render_amount_based_portfolio(
    returns,
    symbols,
    risk_free_rate
):

    st.subheader("07 | Allocate Different Amounts to Companies")

    st.write(
        "You do not have to invest the same amount in every company. "
        "Enter the amount you want to allocate to each stock."
    )

    st.caption(
        "Example: ₹40,000 in RELIANCE, ₹30,000 in TCS, "
        "₹20,000 in INFY and ₹10,000 in HDFCBANK."
    )

    st.markdown("#### Enter your investment amounts")

    investment_amounts = {}

    columns = st.columns(min(3, len(symbols)))

    for index, symbol in enumerate(symbols):

        with columns[index % len(columns)]:

            investment_amounts[symbol] = st.number_input(
                f"{symbol} investment (₹)",
                min_value=0.0,
                max_value=1000000000.0,
                value=25000.0,
                step=5000.0,
                key=f"amount_allocation_{symbol}"
            )

    total_amount = sum(investment_amounts.values())

    st.metric(
        "Total Amount Allocated",
        format_inr(total_amount)
    )

    if total_amount <= 0:
        st.warning(
            "Enter an investment amount greater than zero "
            "for at least one company."
        )

    if st.button(
        "Calculate My Rupee-Based Portfolio",
        use_container_width=True,
        type="primary",
        key="calculate_amount_portfolio"
    ):

        try:

            if total_amount <= 0:
                raise ValueError(
                    "Your total investment amount must be greater than zero."
                )

            with st.spinner(
                "Calculating your investment weights and portfolio risk..."
            ):

                result = calculate_amount_based_portfolio(
                    asset_returns=returns,
                    investment_amounts=investment_amounts,
                    risk_free_rate=risk_free_rate / 100
                )

                st.session_state[
                    "amount_based_portfolio_result"
                ] = result

                st.session_state[
                    "amount_based_portfolio_symbols"
                ] = list(symbols)

                st.session_state[
                    "amount_based_portfolio_inputs"
                ] = investment_amounts.copy()

            st.success(
                "Your amount-based portfolio has been calculated."
            )

        except Exception as error:
            st.error(f"Unable to calculate your portfolio: {error}")

    result = st.session_state.get(
        "amount_based_portfolio_result"
    )

    saved_symbols = st.session_state.get(
        "amount_based_portfolio_symbols",
        []
    )

    if result is None or set(saved_symbols) != set(symbols):
        return

    st.divider()
    st.markdown("#### Your Calculated Allocation")

    allocation = result.get("allocation")

    if isinstance(allocation, pd.DataFrame):

        st.plotly_chart(
            create_allocation_chart(
                allocation,
                "Your Investment Allocation"
            ),
            use_container_width=True
        )

        st.dataframe(
            allocation.style.format({
                "Weight (%)": "{:.2f}%",
                "Investment Amount (₹)": "₹{:,.2f}"
            }),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("The allocation table could not be displayed.")

    st.markdown("#### Portfolio Statistics")
    show_portfolio_metrics(result)

    st.caption(
        "These statistics estimate the historical risk and return "
        "of the allocation you entered. They are not forecasts."
    )

    weights = result.get("weights")

    investment_amount = sum(
        safe_float(value)
        for value in st.session_state.get(
            "amount_based_portfolio_inputs",
            {}
        ).values()
    )

    if isinstance(weights, dict):

        render_calculation_explainer(
            returns=returns,
            weights=weights,
            risk_free_rate=risk_free_rate,
            investment_amount=(
                investment_amount if investment_amount > 0 else None
            ),
            title="Show How Your Rupee-Based Portfolio Was Calculated",
            key_prefix="amount_portfolio_calculation"
        )


# ==========================================================
# 6. PORTFOLIO DIAGNOSTICS AND IMPROVEMENT
# ==========================================================

def render_portfolio_improvement(
    returns,
    symbols,
    risk_free_rate,
    max_weight
):

    st.subheader("08 | Find Ways to Improve Your Portfolio")

    st.write(
        "This section studies how your current allocation is "
        "distributed and compares it with alternative historical "
        "optimization scenarios."
    )

    st.info(
        "To use this section, first calculate your portfolio "
        "using the different rupee amounts above. Then return "
        "here to examine the results."
    )

    amount_result = st.session_state.get(
        "amount_based_portfolio_result"
    )

    saved_symbols = st.session_state.get(
        "amount_based_portfolio_symbols",
        []
    )

    if amount_result is None or set(saved_symbols) != set(symbols):

        st.warning(
            "Calculate your rupee-based portfolio first. "
            "Your current allocation will then be available here."
        )

        return

    weights = amount_result.get("weights")

    if not isinstance(weights, dict):

        st.warning(
            "The portfolio weights could not be read from "
            "the amount-based calculation."
        )

        return

    investment_amount = sum(
        safe_float(value)
        for value in st.session_state.get(
            "amount_based_portfolio_inputs",
            {}
        ).values()
    )

    if investment_amount <= 0:

        allocation = amount_result.get("allocation")

        if isinstance(allocation, pd.DataFrame):

            if "Investment Amount (₹)" in allocation.columns:
                investment_amount = allocation[
                    "Investment Amount (₹)"
                ].sum()

    try:

        diagnostics = calculate_portfolio_diagnostics(
            asset_returns=returns,
            weights=weights,
            investment_amount=(
                investment_amount if investment_amount > 0 else None
            )
        )

    except Exception as error:
        st.error(
            f"Portfolio diagnostics could not be calculated: {error}"
        )
        return

    st.markdown("#### 1. Understand Your Current Portfolio")

    if isinstance(diagnostics, dict):

        largest_weight = get_metric(
            diagnostics,
            ["largest_weight", "maximum_weight"]
        )

        concentration = get_metric(
            diagnostics,
            ["concentration_index", "hhi"]
        )

        effective_assets = get_metric(
            diagnostics,
            ["effective_number_of_assets", "effective_assets"]
        )

        average_correlation = get_metric(
            diagnostics,
            ["average_correlation"]
        )

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Largest Stock Allocation",
                format_percentage(
                    safe_float(largest_weight) * 100
                    if largest_weight is not None else None
                )
            )

        with col2:
            st.metric(
                "Concentration Index",
                format_ratio(concentration)
            )

        with col3:
            st.metric(
                "Effective Number of Stocks",
                (
                    f"{safe_float(effective_assets):.2f}"
                    if effective_assets is not None else "N/A"
                )
            )

        with col4:
            st.metric(
                "Average Stock Correlation",
                format_ratio(average_correlation)
            )

        st.caption(
            "The effective number of stocks is an estimate of "
            "how many equally weighted holdings would produce "
            "a similar concentration level."
        )

        st.markdown("#### Risk Contribution by Company")

        risk_contributions = diagnostics.get("risk_contributions")

        if isinstance(risk_contributions, pd.DataFrame):
            st.dataframe(
                risk_contributions,
                use_container_width=True,
                hide_index=True
            )

        st.markdown("#### Stock Correlation")

        correlation_matrix = diagnostics.get("correlation_matrix")

        if isinstance(correlation_matrix, pd.DataFrame):
            st.dataframe(
                correlation_matrix.style.format("{:.2f}"),
                use_container_width=True
            )

        suggestions = diagnostics.get("suggestions", [])

        st.markdown("#### What Could You Review?")

        if isinstance(suggestions, (list, tuple)) and suggestions:

            for suggestion in suggestions:
                st.info(str(suggestion))

        elif isinstance(suggestions, str) and suggestions:
            st.info(suggestions)

        else:
            st.write(
                "No additional written suggestions were returned "
                "by the diagnostics engine. Review the allocation, "
                "correlation and risk-contribution results above."
            )

    # ------------------------------------------------------
    # ALTERNATIVE PORTFOLIO SCENARIOS
    # ------------------------------------------------------

    st.divider()
    st.markdown("#### 2. Compare Alternative Portfolio Combinations")

    st.write(
        "TradeSphere will compare your current allocation "
        "with alternative allocations calculated from the "
        "same historical stock data."
    )

    if st.button(
        "Find Alternative Portfolio Combinations",
        type="primary",
        use_container_width=True,
        key="generate_alternative_scenarios"
    ):

        try:

            with st.spinner(
                "Calculating alternative portfolio scenarios..."
            ):

                alternative_result = (
                    generate_alternative_portfolio_scenarios(
                        asset_returns=returns,
                        current_weights=weights,
                        risk_free_rate=risk_free_rate / 100,
                        max_weight=max_weight / 100
                    )
                )

                st.session_state[
                    "alternative_portfolio_result"
                ] = alternative_result

                st.session_state[
                    "alternative_portfolio_symbols"
                ] = list(symbols)

            st.success(
                "Alternative portfolio scenarios are ready."
            )

        except Exception as error:
            st.error(
                f"Alternative scenario calculation failed: {error}"
            )

    alternative_result = st.session_state.get(
        "alternative_portfolio_result"
    )

    alternative_symbols = st.session_state.get(
        "alternative_portfolio_symbols",
        []
    )

    if (
        alternative_result is None
        or set(alternative_symbols) != set(symbols)
    ):
        return

    errors = alternative_result.get("errors", [])

    if errors:

        with st.expander("Scenario calculation notes"):

            for error in errors:
                st.warning(str(error))

    alternative_comparison = alternative_result.get("comparison")

    if (
        isinstance(alternative_comparison, pd.DataFrame)
        and not alternative_comparison.empty
    ):

        st.markdown("#### Scenario Comparison")

        st.dataframe(
            alternative_comparison,
            use_container_width=True,
            hide_index=True
        )

    scenarios = alternative_result.get("scenarios", [])

    if isinstance(scenarios, dict):

        scenarios = [
            {
                "strategy": name,
                **value
            }
            for name, value in scenarios.items()
            if isinstance(value, dict)
        ]

    if isinstance(scenarios, list) and scenarios:

        st.markdown("#### Alternative Allocations")

        for scenario_index, scenario in enumerate(scenarios):

            if not isinstance(scenario, dict):
                continue

            scenario_name = scenario.get(
                "strategy",
                scenario.get("name", "Alternative Strategy")
            )

            allocation = scenario.get("allocation")

            with st.container(border=True):

                st.markdown(f"**{scenario_name}**")

                if isinstance(allocation, pd.DataFrame):

                    st.dataframe(
                        allocation,
                        use_container_width=True,
                        hide_index=True
                    )

                    scenario_weights = allocation_dataframe_to_weights(
                        allocation
                    )

                elif isinstance(allocation, dict):

                    scenario_weights = {
                        symbol: safe_float(value)
                        for symbol, value in allocation.items()
                    }

                    total_scenario_weight = sum(
                        scenario_weights.values()
                    )

                    if total_scenario_weight > 1.5:
                        scenario_weights = {
                            symbol: value / 100
                            for symbol, value in scenario_weights.items()
                        }

                    scenario_table = pd.DataFrame({
                        "Symbol": list(scenario_weights.keys()),
                        "Weight (%)": [
                            value * 100
                            for value in scenario_weights.values()
                        ]
                    })

                    st.dataframe(
                        scenario_table.style.format({
                            "Weight (%)": "{:.2f}%"
                        }),
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    scenario_weights = {}
                    st.caption(
                        "Allocation details are unavailable "
                        "for this scenario."
                    )

                if scenario_weights:

                    render_calculation_explainer(
                        returns=returns,
                        weights=scenario_weights,
                        risk_free_rate=risk_free_rate,
                        investment_amount=(
                            investment_amount
                            if investment_amount > 0 else None
                        ),
                        title=(
                            f"Show Calculation Details — {scenario_name}"
                        ),
                        key_prefix=f"scenario_calculation_{scenario_index}"
                    )

    allocation_comparison = alternative_result.get(
        "allocation_comparison"
    )

    if isinstance(allocation_comparison, pd.DataFrame):

        if not allocation_comparison.empty:

            st.markdown("#### How Allocations Change Between Scenarios")

            st.dataframe(
                allocation_comparison,
                use_container_width=True,
                hide_index=True
            )

    st.warning(
        "Alternative scenarios are mathematical comparisons "
        "based on historical data. They are not personalised "
        "investment recommendations and do not guarantee "
        "better future performance."
    )


# ==========================================================
# 7. MAIN PAGE
# ==========================================================

def render_portfolio_optimization_page():

    # ------------------------------------------------------
    # HEADER
    # ------------------------------------------------------

    st.markdown("""
    <div style="
        background:linear-gradient(110deg,#E4F1FF,#FFFFFF);
        padding:25px;
        border-radius:16px;
        border:1px solid #D6E8FA;
        margin-bottom:20px;
    ">
        <h1 style="color:#123B66;margin:0;">
            ⚖️ Portfolio Optimization
        </h1>
        <p style="color:#54718F;margin-top:8px;">
            Analyse individual companies, distribute your
            investment across multiple stocks, and explore
            alternative portfolio combinations.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "TradeSphere X | Portfolio Intelligence | "
        + datetime.now(IST).strftime(
            "%d %b %Y • %I:%M:%S %p IST"
        )
    )

    # ------------------------------------------------------
    # LOAD NSE DIRECTORY
    # ------------------------------------------------------

    try:

        stock_master = load_stock_directory()

        if stock_master is None or stock_master.empty:
            st.error("NSE stock directory is unavailable.")
            return

    except Exception as error:
        st.error(f"Unable to load stock directory: {error}")
        return

    if "SYMBOL" not in stock_master.columns:
        st.error("NSE stock directory has an unexpected format.")
        return

    available_symbols = sorted(
        stock_master["SYMBOL"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    if not available_symbols:
        st.error("No NSE stock symbols are available.")
        return

    default_symbols = [
        symbol
        for symbol in [
            "RELIANCE",
            "TCS",
            "INFY",
            "HDFCBANK"
        ]
        if symbol in available_symbols
    ]

    if len(default_symbols) < 2:
        default_symbols = available_symbols[:4]

    # ------------------------------------------------------
    # MODE SELECTION
    # ------------------------------------------------------

    st.subheader("01 | Choose What You Want to Do")

    analysis_mode = st.radio(
        "Select an analysis mode",
        options=[
            "Analyse One Stock",
            "Manage My Portfolio",
            "Improve My Portfolio"
        ],
        horizontal=True,
        key="portfolio_optimization_mode"
    )

    st.caption(
        "Start with one company for individual analysis, "
        "or choose multiple companies to study portfolio "
        "allocation and diversification."
    )

    # ------------------------------------------------------
    # PERIOD AND RISK-FREE RATE
    # ------------------------------------------------------

    st.markdown("#### Historical Data Period")

    selected_period = st.selectbox(
        "How much past stock performance should we study?",
        options=[
            "Last 3 months",
            "Last 6 months",
            "Last 1 year",
            "Last 2 years",
            "Last 5 years"
        ],
        index=2,
        key="portfolio_optimization_period"
    )

    period_mapping = {
        "Last 3 months": "3mo",
        "Last 6 months": "6mo",
        "Last 1 year": "1y",
        "Last 2 years": "2y",
        "Last 5 years": "5y"
    }

    with st.expander("Advanced Settings (Optional)"):

        risk_free_rate = st.number_input(
            "Benchmark interest rate (%)",
            min_value=0.0,
            max_value=30.0,
            value=6.0,
            step=0.25,
            help=(
                "Used in the Sharpe Ratio calculation. "
                "It represents the assumed annual return "
                "of a low-risk benchmark."
            ),
            key="optimization_risk_free_rate"
        )

    # ------------------------------------------------------
    # SINGLE STOCK MODE
    # ------------------------------------------------------

    if analysis_mode == "Analyse One Stock":

        render_single_stock_analysis(
            available_symbols=available_symbols,
            period_mapping=period_mapping,
            selected_period=selected_period,
            risk_free_rate=risk_free_rate
        )

        st.divider()

        with st.expander("Understand the single-stock terminology"):

            st.markdown("""
            **Historical Return**

            Shows how the stock price changed over the selected
            historical period.

            **Annualized Volatility**

            Measures how much the stock's daily returns have
            fluctuated, expressed as an annual percentage.

            **Maximum Drawdown**

            Measures the largest historical fall from a previous
            peak to a later low.

            **Sharpe Ratio**

            Compares historical excess return with volatility.

            **Estimated Shares**

            Divides your investment amount by the latest available
            historical closing price and rounds down to whole shares.
            """)

        return

    # ------------------------------------------------------
    # MULTI-STOCK INPUTS
    # ------------------------------------------------------

    st.subheader("02 | Build Your Multi-Company Portfolio")

    st.write(
        "Choose the companies you want to include in your "
        "portfolio analysis."
    )

    selected_symbols = st.multiselect(
        "Select NSE-listed companies",
        options=available_symbols,
        default=default_symbols,
        max_selections=15,
        key="multi_stock_symbols",
        help="Select at least two companies."
    )

    st.markdown("#### Maximum allocation to one company")

    max_weight = st.slider(
        "Maximum percentage of your portfolio in one stock",
        min_value=10,
        max_value=100,
        value=40,
        step=5,
        key="multi_stock_max_weight",
        help=(
            "For example, 40% means that constrained "
            "optimization strategies cannot allocate more "
            "than 40% to one stock."
        )
    )

    st.info(
        f"Selected maximum allocation: **{max_weight}% per stock**. "
        "This limit applies to constrained optimization strategies."
    )

    # ------------------------------------------------------
    # RUN MULTI-STOCK ANALYSIS
    # ------------------------------------------------------

    if st.button(
        "Calculate My Portfolio",
        use_container_width=True,
        type="primary",
        key="run_multi_stock_optimization"
    ):

        if len(selected_symbols) < 2:

            st.error("Please select at least two companies.")

        elif len(selected_symbols) * (max_weight / 100) < 1:

            st.error(
                "Your maximum allocation is too low for "
                "the number of selected stocks. Increase "
                "the limit so the combined allocation can "
                "reach 100%."
            )

        else:

            try:

                with st.spinner(
                    "Studying historical stock performance "
                    "and calculating portfolio strategies..."
                ):

                    prices, returns, failed_symbols = (
                        prepare_optimization_data(
                            selected_symbols,
                            period_mapping[selected_period]
                        )
                    )

                    report = generate_optimization_report(
                        asset_returns=returns,
                        risk_free_rate=risk_free_rate / 100,
                        max_weight=max_weight / 100,
                        frontier_points=30
                    )

                    st.session_state["optimization_report"] = report
                    st.session_state["optimization_prices"] = prices
                    st.session_state["optimization_returns"] = returns

                    st.session_state[
                        "optimization_failed_symbols"
                    ] = failed_symbols

                    st.session_state[
                        "optimization_period"
                    ] = selected_period

                    st.session_state[
                        "optimization_symbols"
                    ] = list(returns.columns)

                    st.session_state[
                        "optimization_investment_amount"
                    ] = None

                    st.session_state.pop(
                        "custom_optimization_result",
                        None
                    )

                    st.session_state.pop(
                        "amount_based_portfolio_result",
                        None
                    )

                    st.session_state.pop(
                        "amount_based_portfolio_inputs",
                        None
                    )

                    st.session_state.pop(
                        "alternative_portfolio_result",
                        None
                    )

                st.success("Your portfolio analysis is ready!")

            except Exception as error:
                st.error(f"Portfolio optimization failed: {error}")

    # ------------------------------------------------------
    # DISPLAY MULTI-STOCK RESULTS
    # ------------------------------------------------------

    report = st.session_state.get("optimization_report")

    if report is None:

        st.divider()
        st.subheader("Your Analysis Will Appear Here")

        st.info(
            "Select at least two stocks and click "
            "'Calculate My Portfolio' to begin."
        )

        st.markdown("""
        **What can you explore?**

        - Different ways to distribute money across companies.
        - Historical return and portfolio risk.
        - The Efficient Frontier.
        - Your own custom allocation.
        - Alternative portfolio combinations.
        """)

        return

    report_symbols = report.get("asset_symbols", [])

    current_symbols = st.session_state.get(
        "optimization_symbols",
        []
    )

    if set(report_symbols) != set(current_symbols):

        st.warning(
            "Your selected companies have changed. "
            "Click 'Calculate My Portfolio' again to refresh "
            "the analysis."
        )

        return

    prices = st.session_state["optimization_prices"]
    returns = st.session_state["optimization_returns"]

    failed_symbols = st.session_state.get(
        "optimization_failed_symbols",
        []
    )

    # ------------------------------------------------------
    # ANALYSIS SUMMARY
    # ------------------------------------------------------

    st.divider()
    st.subheader("03 | Your Analysis Summary")

    m1, m2, m3 = st.columns(3)

    m1.metric("Companies Analysed", len(report["asset_symbols"]))

    m2.metric(
        "Historical Trading Days",
        f"{report['observations']:,}"
    )

    m3.metric(
        "Historical Period",
        st.session_state["optimization_period"]
    )

    date_index = pd.to_datetime(
        prices.index,
        errors="coerce"
    )

    valid_dates = date_index[~date_index.isna()]

    if len(valid_dates) > 0:

        st.caption(
            f"Data studied from "
            f"{valid_dates.min().strftime('%d %b %Y')} "
            f"to "
            f"{valid_dates.max().strftime('%d %b %Y')}"
        )

    if failed_symbols:

        st.warning(
            "Historical data could not be loaded for: "
            + ", ".join(failed_symbols)
        )

    # ------------------------------------------------------
    # STRATEGY EXPLANATIONS
    # ------------------------------------------------------

    st.subheader("04 | Compare Different Investment Approaches")

    strategy_explanations = {
        "Equal Weight": (
            "Divides your money equally among all selected stocks."
        ),
        "Minimum Volatility": (
            "Looks for an allocation with the lowest estimated "
            "overall portfolio price movement."
        ),
        "Maximum Sharpe": (
            "Looks for the highest estimated excess return "
            "relative to portfolio risk."
        ),
        "Risk Parity": (
            "Attempts to distribute the portfolio's overall "
            "risk more evenly across the selected stocks."
        )
    }

    for strategy_name, explanation in strategy_explanations.items():

        with st.container(border=True):
            st.markdown(f"**{strategy_name}**")
            st.caption(explanation)

    # ------------------------------------------------------
    # STRATEGY COMPARISON
    # ------------------------------------------------------

    st.subheader("05 | Portfolio Strategy Comparison")

    comparison = report["comparison"]

    st.dataframe(
        comparison.style.format({
            "Expected Return (%)": "{:.2f}%",
            "Volatility (%)": "{:.2f}%",
            "Sharpe Ratio": "{:.3f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Estimated returns are calculated from historical data. "
        "Volatility represents how much returns have fluctuated."
    )

    st.plotly_chart(
        create_comparison_chart(comparison),
        use_container_width=True
    )

    # ------------------------------------------------------
    # EFFICIENT FRONTIER
    # ------------------------------------------------------

    st.subheader("06 | Understand the Risk and Return Trade-off")

    with st.expander("What is the Efficient Frontier?"):

        st.markdown("""
        Imagine you have several stocks and many possible
        ways to divide your money between them.

        Some combinations may have high risk without offering
        a better estimated return.

        The Efficient Frontier highlights combinations that
        offer the highest estimated return for a given level
        of risk, or the lowest estimated risk for a given
        expected return.

        **Each point represents a possible portfolio combination.**

        The frontier is calculated using historical data.
        It is not a guaranteed future outcome.
        """)

    frontier = report["efficient_frontier"]

    if frontier is not None and not frontier.empty:

        st.plotly_chart(
            create_frontier_chart(frontier, comparison),
            use_container_width=True
        )

    else:

        st.warning(
            "The engine could not generate enough feasible "
            "frontier points for this stock selection and "
            "allocation limit. Try changing the stocks or "
            "maximum allocation."
        )

    # ------------------------------------------------------
    # SELECTED STRATEGY
    # ------------------------------------------------------

    st.subheader("07 | Explore a Portfolio Strategy")

    strategy_options = [
        "Equal Weight",
        "Minimum Volatility",
        "Maximum Sharpe",
        "Risk Parity"
    ]

    strategy_map = {
        "Equal Weight": "Equal Weight",
        "Minimum Volatility": "minimum_volatility",
        "Maximum Sharpe": "maximum_sharpe",
        "Risk Parity": "risk_parity"
    }

    selected_strategy = st.selectbox(
        "Choose an investment approach",
        strategy_options,
        key="optimization_selected_strategy"
    )

    st.caption(strategy_explanations[selected_strategy])

    selected_result = next(
        (
            item for item in report["strategies"]
            if item["strategy"] == strategy_map[selected_strategy]
        ),
        None
    )

    if selected_result is not None:

        allocation = selected_result["allocation"]

        left, right = st.columns([1.1, 1])

        with left:

            st.plotly_chart(
                create_allocation_chart(
                    allocation,
                    selected_strategy + " Allocation"
                ),
                use_container_width=True
            )

        with right:

            st.markdown("#### Estimated Portfolio Statistics")

            st.metric(
                "Estimated Annual Return",
                format_percentage(
                    selected_result["expected_return"] * 100
                )
            )

            st.metric(
                "Estimated Annual Risk",
                format_percentage(
                    selected_result["volatility"] * 100
                )
            )

            st.metric(
                "Sharpe Ratio",
                format_ratio(selected_result["sharpe_ratio"])
            )

        st.markdown("#### Allocation Percentages")

        st.dataframe(
            allocation.style.format({
                "Weight (%)": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

        selected_weights = allocation_dataframe_to_weights(
            allocation
        )

        render_calculation_explainer(
            returns=returns,
            weights=selected_weights,
            risk_free_rate=risk_free_rate,
            title=(
                f"Show How the {selected_strategy} Strategy "
                "Was Calculated"
            ),
            key_prefix="selected_strategy_calculation"
        )

    else:

        st.warning(
            "The selected strategy was not available "
            "in the optimization results."
        )

    # ------------------------------------------------------
    # CUSTOM PORTFOLIO
    # ------------------------------------------------------

    st.subheader("08 | Try Your Own Percentage Allocation")

    st.write(
        "Enter the percentage you want to allocate to each company."
    )

    st.caption(
        "Example: 40% in RELIANCE, 30% in TCS, "
        "20% in INFY and 10% in HDFCBANK."
    )

    custom_weights = {}

    custom_columns = st.columns(
        min(3, len(report["asset_symbols"]))
    )

    default_weight = round(
        100 / len(report["asset_symbols"]),
        2
    )

    for index, symbol in enumerate(report["asset_symbols"]):

        with custom_columns[index % len(custom_columns)]:

            custom_weights[symbol] = st.number_input(
                f"{symbol} allocation (%)",
                min_value=0.0,
                max_value=100.0,
                value=default_weight,
                step=1.0,
                key=f"custom_weight_{symbol}"
            )

    total_custom_weight = sum(custom_weights.values())

    st.metric(
        "Total Allocation Entered",
        format_percentage(total_custom_weight)
    )

    if not np.isclose(
        total_custom_weight,
        100.0,
        atol=0.01
    ):

        st.caption(
            "Your entered percentages will be normalized "
            "to a total of 100% by the calculation engine."
        )

    if st.button(
        "Calculate My Custom Portfolio",
        use_container_width=True,
        key="calculate_custom_portfolio"
    ):

        try:

            custom_result = calculate_custom_weight_portfolio(
                returns,
                custom_weights
            )

            st.session_state[
                "custom_optimization_result"
            ] = custom_result

        except Exception as error:
            st.error(f"Custom portfolio calculation failed: {error}")

    custom_result = st.session_state.get(
        "custom_optimization_result"
    )

    if custom_result is not None:

        if set(custom_result["weights"].keys()) == set(
            report["asset_symbols"]
        ):

            st.success(
                "Your custom allocation has been calculated."
            )

            custom_col1, custom_col2 = st.columns(2)

            with custom_col1:

                st.plotly_chart(
                    create_allocation_chart(
                        custom_result["allocation"],
                        "Your Custom Allocation"
                    ),
                    use_container_width=True
                )

            with custom_col2:
                show_portfolio_metrics(custom_result)

            st.dataframe(
                custom_result["allocation"].style.format({
                    "Weight (%)": "{:.2f}%"
                }),
                use_container_width=True,
                hide_index=True
            )

            render_calculation_explainer(
                returns=returns,
                weights=custom_result["weights"],
                risk_free_rate=risk_free_rate,
                title="Show How Your Custom Portfolio Was Calculated",
                key_prefix="custom_portfolio_calculation"
            )

    # ------------------------------------------------------
    # AMOUNT-BASED PORTFOLIO
    # ------------------------------------------------------

    st.divider()

    render_amount_based_portfolio(
        returns=returns,
        symbols=report["asset_symbols"],
        risk_free_rate=risk_free_rate
    )

    # ------------------------------------------------------
    # PORTFOLIO IMPROVEMENT
    # ------------------------------------------------------

    st.divider()

    render_portfolio_improvement(
        returns=returns,
        symbols=report["asset_symbols"],
        risk_free_rate=risk_free_rate,
        max_weight=max_weight
    )

    # ------------------------------------------------------
    # HISTORICAL PERFORMANCE
    # ------------------------------------------------------

    st.divider()
    st.subheader("09 | Historical Stock Performance")

    st.caption(
        "Compare how each selected stock performed "
        "over the historical period."
    )

    st.plotly_chart(
        create_performance_chart(prices),
        use_container_width=True
    )

    # ------------------------------------------------------
    # DOWNLOAD RESULTS
    # ------------------------------------------------------

    st.subheader("10 | Download Your Analysis")

    download_col1, download_col2 = st.columns(2)

    with download_col1:

        st.download_button(
            "Download Strategy Comparison",
            data=comparison.to_csv(index=False).encode("utf-8"),
            file_name="tradesphere_strategy_comparison.csv",
            mime="text/csv",
            use_container_width=True
        )

    with download_col2:

        st.download_button(
            "Download Efficient Frontier Data",
            data=frontier.drop(
                columns=["Weights"],
                errors="ignore"
            ).to_csv(index=False).encode("utf-8"),
            file_name="tradesphere_efficient_frontier.csv",
            mime="text/csv",
            use_container_width=True
        )

    # ------------------------------------------------------
    # EDUCATION AND DISCLAIMER
    # ------------------------------------------------------

    with st.expander("Learn how these calculations work"):

        st.markdown("""
        **Equal Weight**

        Gives every selected stock the same percentage.

        **Minimum Volatility**

        Finds an allocation designed to minimize estimated
        portfolio price fluctuations.

        **Maximum Sharpe**

        Searches for the highest estimated excess return
        relative to risk.

        **Risk Parity**

        Attempts to distribute total portfolio risk
        more evenly between holdings.

        **Annual Risk**

        Measures how much portfolio returns have fluctuated,
        expressed as an annualized percentage.

        **Sharpe Ratio**

        Measures estimated excess return relative to
        portfolio volatility.

        **Efficient Frontier**

        Shows efficient combinations of estimated return
        and portfolio risk.

        **Maximum Allocation**

        Sets a limit on the percentage of the portfolio
        that a constrained optimization strategy can place
        in a single stock.

        **Important limitations**

        - Calculations use historical stock returns.
        - Historical performance does not guarantee future returns.
        - Brokerage, taxes and slippage are excluded.
        - The optimization model assumes long-only investments.
        - The rupee allocation is illustrative.
        - Whole-share quantities and transaction costs are
          not included in multi-stock allocations.
        - Alternative allocations are research scenarios,
          not guaranteed investment recommendations.
        """)

    st.divider()

    st.caption(
        "TradeSphere X | Portfolio Intelligence | "
        "For educational and quantitative research purposes."
    )
