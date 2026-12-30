
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from config.settings import format_inr

from core.market_data import (
    load_nse_stock_master,
    get_stock_history
)

from core.support_resistance_engine import (
    detect_support_resistance,
    detect_price_action_signals,
    get_support_resistance_summary,
    run_support_resistance_backtest as run_sr_engine_backtest
)

from pages.advanced_strategy_builder import (
    render_advanced_strategy_builder
)


# ==================================================
# 1. GENERAL HELPERS
# ==================================================

def calculate_rsi(prices, period=14):

    delta = prices.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    average_gain = gains.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    relative_strength = (
        average_gain /
        average_loss.replace(0, np.nan)
    )

    rsi = 100 - (100 / (1 + relative_strength))

    rsi = rsi.mask(
        (average_loss == 0) & (average_gain > 0),
        100
    )

    rsi = rsi.mask(
        (average_gain == 0) & (average_loss > 0),
        0
    )

    return rsi


def calculate_indicators(data):

    df = data.copy()

    df["Close"] = pd.to_numeric(
        df["Close"],
        errors="coerce"
    )

    df = df.dropna(subset=["Close"]).copy()

    df["Daily Return"] = df["Close"].pct_change() * 100

    df["Cumulative Return"] = (
        (1 + df["Close"].pct_change().fillna(0)).cumprod() - 1
    ) * 100

    df["SMA 20"] = df["Close"].rolling(20).mean()
    df["SMA 50"] = df["Close"].rolling(50).mean()

    df["RSI 14"] = calculate_rsi(df["Close"])

    ema_12 = df["Close"].ewm(
        span=12,
        adjust=False
    ).mean()

    ema_26 = df["Close"].ewm(
        span=26,
        adjust=False
    ).mean()

    df["MACD"] = ema_12 - ema_26

    df["MACD Signal"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    return df


def prepare_history(history):

    df = history.copy()

    if "Date" in df.columns:

        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce"
        )

        df = df.set_index("Date")

    elif "Datetime" in df.columns:

        df["Datetime"] = pd.to_datetime(
            df["Datetime"],
            errors="coerce"
        )

        df = df.set_index("Datetime")

    df.index = pd.to_datetime(
        df.index,
        errors="coerce"
    )

    df = df[~df.index.isna()]
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    return df


# ==================================================
# 2. TECHNICAL STRATEGY SIGNALS
# ==================================================

ENTRY_RULES = [
    "SMA 20 crosses above SMA 50",
    "RSI crosses above entry level",
    "MACD crosses above Signal",
    "Price crosses above SMA 50"
]

EXIT_RULES = [
    "SMA 20 crosses below SMA 50",
    "RSI crosses above exit level",
    "MACD crosses below Signal",
    "Price crosses below SMA 50"
]


def generate_strategy_signals(
    df,
    entry_rule,
    exit_rule,
    rsi_entry=30,
    rsi_exit=70
):

    data = df.copy()

    if entry_rule == ENTRY_RULES[0]:

        entry_signal = (
            (data["SMA 20"] > data["SMA 50"]) &
            (data["SMA 20"].shift(1) <= data["SMA 50"].shift(1))
        )

    elif entry_rule == ENTRY_RULES[1]:

        entry_signal = (
            (data["RSI 14"] >= rsi_entry) &
            (data["RSI 14"].shift(1) < rsi_entry)
        )

    elif entry_rule == ENTRY_RULES[2]:

        entry_signal = (
            (data["MACD"] > data["MACD Signal"]) &
            (data["MACD"].shift(1) <= data["MACD Signal"].shift(1))
        )

    else:

        entry_signal = (
            (data["Close"] > data["SMA 50"]) &
            (data["Close"].shift(1) <= data["SMA 50"].shift(1))
        )

    if exit_rule == EXIT_RULES[0]:

        exit_signal = (
            (data["SMA 20"] < data["SMA 50"]) &
            (data["SMA 20"].shift(1) >= data["SMA 50"].shift(1))
        )

    elif exit_rule == EXIT_RULES[1]:

        exit_signal = (
            (data["RSI 14"] >= rsi_exit) &
            (data["RSI 14"].shift(1) < rsi_exit)
        )

    elif exit_rule == EXIT_RULES[2]:

        exit_signal = (
            (data["MACD"] < data["MACD Signal"]) &
            (data["MACD"].shift(1) >= data["MACD Signal"].shift(1))
        )

    else:

        exit_signal = (
            (data["Close"] < data["SMA 50"]) &
            (data["Close"].shift(1) >= data["SMA 50"].shift(1))
        )

    return (
        entry_signal.fillna(False),
        exit_signal.fillna(False)
    )


# ==================================================
# 3. ORIGINAL LONG-ONLY TECHNICAL BACKTEST
# ==================================================

def run_strategy_backtest(
    df,
    entry_rule,
    exit_rule,
    initial_capital=100000,
    stop_loss=5.0,
    take_profit=10.0,
    transaction_cost=0.10,
    rsi_entry=30,
    rsi_exit=70
):

    if len(df) < 60:
        raise ValueError(
            "At least 60 trading sessions are required."
        )

    if initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    if stop_loss <= 0 or take_profit <= 0:
        raise ValueError(
            "Stop-loss and target must be greater than zero."
        )

    if transaction_cost < 0 or transaction_cost >= 100:
        raise ValueError(
            "Transaction cost must be between 0 and 100 percent."
        )

    data = df.copy()

    entry_signal, exit_signal = generate_strategy_signals(
        data,
        entry_rule,
        exit_rule,
        rsi_entry,
        rsi_exit
    )

    capital = float(initial_capital)

    position = 0
    entry_price = None
    entry_date = None

    trades = []
    equity_values = []
    strategy_returns = []
    position_values = []

    cost_rate = transaction_cost / 100

    for i in range(len(data)):

        current_price = float(data["Close"].iloc[i])
        current_date = data.index[i]

        previous_position = position
        daily_return = 0.0

        if i > 0:

            previous_price = float(data["Close"].iloc[i - 1])

            if previous_price > 0:

                daily_return = (
                    current_price / previous_price
                ) - 1

        capital *= (
            1 + previous_position * daily_return
        )

        if position == 1:

            price_return = (
                (current_price - entry_price) / entry_price
            ) * 100

            stop_hit = price_return <= -stop_loss
            target_hit = price_return >= take_profit
            signal_hit = bool(exit_signal.iloc[i])

            exit_reason = None

            if stop_hit:
                exit_reason = "Stop-loss"

            elif target_hit:
                exit_reason = "Target"

            elif signal_hit:
                exit_reason = "Exit signal"

            if exit_reason is not None:

                capital *= (1 - cost_rate)

                trades.append({
                    "Direction": "LONG",
                    "Entry Date": entry_date,
                    "Exit Date": current_date,
                    "Entry Price": entry_price,
                    "Exit Price": current_price,
                    "Return (%)": price_return,
                    "Exit Reason": exit_reason
                })

                position = 0
                entry_price = None
                entry_date = None

        elif (
            previous_position == 0
            and bool(entry_signal.iloc[i])
        ):

            position = 1
            entry_price = current_price
            entry_date = current_date

            capital *= (1 - cost_rate)

        equity_values.append(capital)

        strategy_returns.append(
            (
                capital / equity_values[-2] - 1
            ) * 100
            if len(equity_values) > 1
            else 0.0
        )

        position_values.append(position)

    if position == 1:

        final_price = float(data["Close"].iloc[-1])

        final_return = (
            (final_price - entry_price) / entry_price
        ) * 100

        capital *= (1 - cost_rate)

        equity_values[-1] = capital

        trades.append({
            "Direction": "LONG",
            "Entry Date": entry_date,
            "Exit Date": data.index[-1],
            "Entry Price": entry_price,
            "Exit Price": final_price,
            "Return (%)": final_return,
            "Exit Reason": "End of backtest"
        })

        position_values[-1] = 0

        if len(equity_values) > 1:

            strategy_returns[-1] = (
                capital / equity_values[-2] - 1
            ) * 100

    equity_series = pd.Series(
        equity_values,
        index=data.index,
        name="Strategy Equity"
    )

    return_series = pd.Series(
        strategy_returns,
        index=data.index,
        name="Strategy Return (%)"
    )

    position_series = pd.Series(
        position_values,
        index=data.index,
        name="Position"
    )

    running_peak = equity_series.cummax()

    drawdown = (
        (equity_series / running_peak) - 1
    ) * 100

    total_return = (
        (capital / initial_capital) - 1
    ) * 100

    daily_strategy_returns = return_series / 100

    if daily_strategy_returns.std() > 0:

        sharpe_ratio = (
            daily_strategy_returns.mean() /
            daily_strategy_returns.std()
        ) * np.sqrt(252)

    else:

        sharpe_ratio = np.nan

    trade_df = pd.DataFrame(trades)

    if not trade_df.empty:

        win_rate = (
            (trade_df["Return (%)"] > 0).mean()
        ) * 100

        average_trade_return = (
            trade_df["Return (%)"].mean()
        )

    else:

        win_rate = 0.0
        average_trade_return = 0.0

    benchmark_return = (
        (data["Close"].iloc[-1] /
         data["Close"].iloc[0]) - 1
    ) * 100

    return {
        "initial_capital": initial_capital,
        "final_capital": capital,
        "total_return": total_return,
        "benchmark_return": benchmark_return,
        "max_drawdown": drawdown.min(),
        "sharpe_ratio": sharpe_ratio,
        "total_trades": len(trade_df),
        "win_rate": win_rate,
        "average_trade_return": average_trade_return,
        "equity_curve": equity_series,
        "strategy_returns": return_series,
        "drawdown": drawdown,
        "positions": position_series,
        "trades": trade_df
    }


# ==================================================
# 4. SUPPORT & RESISTANCE CHART
# ==================================================

def create_support_resistance_chart(result, signals):

    data = result["data"].copy()

    chart = go.Figure()

    chart.add_trace(
        go.Candlestick(
            x=data.index,
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"],
            name="1-Hour Candles",
            increasing_line_color="#16A085",
            decreasing_line_color="#E74C3C"
        )
    )

    for index, support in enumerate(result["supports"]):

        chart.add_hrect(
            y0=support["lower"],
            y1=support["upper"],
            fillcolor="rgba(22, 160, 133, 0.15)",
            line_width=0,
            annotation_text=(
                f"Support {index + 1} "
                f"({support['touches']} touches)"
            ),
            annotation_position="top left"
        )

        chart.add_hline(
            y=support["level"],
            line_dash="dot",
            line_color="#16A085",
            line_width=1
        )

    for index, resistance in enumerate(result["resistances"]):

        chart.add_hrect(
            y0=resistance["lower"],
            y1=resistance["upper"],
            fillcolor="rgba(231, 76, 60, 0.15)",
            line_width=0,
            annotation_text=(
                f"Resistance {index + 1} "
                f"({resistance['touches']} touches)"
            ),
            annotation_position="bottom left"
        )

        chart.add_hline(
            y=resistance["level"],
            line_dash="dot",
            line_color="#E74C3C",
            line_width=1
        )

    for signal in signals:

        is_buy = signal["signal"] == "BUY"

        chart.add_trace(
            go.Scatter(
                x=[data.index[-1]],
                y=[signal["price"]],
                mode="markers+text",
                name=signal["signal"],
                marker=dict(
                    size=14,
                    color="#16A085" if is_buy else "#E74C3C",
                    symbol=(
                        "triangle-up" if is_buy
                        else "triangle-down"
                    )
                ),
                text=[signal["signal"]],
                textposition="top center"
            )
        )

    chart.update_layout(
        template="plotly_white",
        height=600,
        title="1-Hour Support & Resistance Map",
        xaxis_title="Date and Time",
        yaxis_title="Price (INR)",
        yaxis=dict(tickprefix="₹"),
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        legend=dict(
            orientation="h",
            y=1.08
        )
    )

    return chart


# ==================================================
# 5. SUPPORT & RESISTANCE ANALYSIS INTERFACE
# ==================================================

def render_support_resistance(symbol):

    st.divider()

    st.header("Support & Resistance Intelligence")

    st.caption(
        "Automatic price-zone detection using repeated "
        "market reactions on the 1-hour timeframe."
    )

    st.info(
        "The engine identifies swing highs and lows, groups "
        "nearby reactions into price zones and evaluates the "
        "latest available candle for possible BUY and SELL signals."
    )

    st.subheader("Detection Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:

        minimum_touches = st.selectbox(
            "Minimum Zone Touches",
            [2, 3, 4, 5],
            index=1,
            key="sr_minimum_touches"
        )

    with col2:

        tolerance = st.slider(
            "Zone Tolerance (%)",
            min_value=0.1,
            max_value=2.0,
            value=0.5,
            step=0.1,
            key="sr_tolerance"
        )

    with col3:

        rejection_ratio = st.slider(
            "Rejection Wick / Body Ratio",
            min_value=1.0,
            max_value=4.0,
            value=1.5,
            step=0.1,
            key="sr_rejection_ratio"
        )

    st.caption(
        "A touch is counted using a confirmed swing point. "
        "Nearby reactions are grouped into a price zone."
    )

    analyse_sr = st.button(
        "Analyse 1-Hour Support & Resistance",
        type="primary",
        use_container_width=True,
        key="analyse_support_resistance"
    )

    if analyse_sr:

        try:

            with st.spinner(
                f"Loading 1-hour market data for {symbol}..."
            ):

                hourly_history = get_stock_history(
                    symbol,
                    period="3mo",
                    interval="1h"
                )

                if hourly_history is None or hourly_history.empty:

                    raise ValueError(
                        "No 1-hour historical data was returned."
                    )

                sr_result = detect_support_resistance(
                    hourly_data=hourly_history,
                    tolerance_percent=tolerance,
                    minimum_touches=minimum_touches,
                    left_bars=3,
                    right_bars=3,
                    minimum_separation=3
                )

                support = sr_result["nearest_support"]
                resistance = sr_result["nearest_resistance"]

                signals = detect_price_action_signals(
                    hourly_data=sr_result["data"],
                    support=support,
                    resistance=resistance,
                    rejection_wick_ratio=rejection_ratio
                )

                st.session_state["sr_result"] = sr_result
                st.session_state["sr_signals"] = signals
                st.session_state["sr_symbol"] = symbol

        except Exception as error:

            st.error(
                f"Support and resistance analysis failed: {error}"
            )

            st.session_state.pop("sr_result", None)
            st.session_state.pop("sr_signals", None)
            st.session_state.pop("sr_symbol", None)

    if (
        st.session_state.get("sr_symbol") == symbol
        and "sr_result" in st.session_state
    ):

        result = st.session_state["sr_result"]

        signals = st.session_state.get(
            "sr_signals",
            []
        )

        data = result["data"]

        latest_price = float(data["Close"].iloc[-1])

        support = result["nearest_support"]
        resistance = result["nearest_resistance"]

        st.divider()

        st.subheader("Hourly Market Overview")

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Latest Hourly Close",
            format_inr(latest_price)
        )

        m2.metric(
            "Nearest Support",
            format_inr(support["level"])
            if support else "Not detected"
        )

        m3.metric(
            "Nearest Resistance",
            format_inr(resistance["level"])
            if resistance else "Not detected"
        )

        st.subheader("Latest Price Action Signal")

        if not signals:

            st.warning(
                "No BUY or SELL signal was detected on the "
                "latest available hourly candle."
            )

        else:

            for signal in signals:

                if signal["signal"] == "BUY":

                    st.success(
                        f"BUY SIGNAL — {signal['reason']}"
                    )

                else:

                    st.error(
                        f"SELL SIGNAL — {signal['reason']}"
                    )

                signal_col1, signal_col2, signal_col3 = st.columns(3)

                signal_col1.metric(
                    "Signal Price",
                    format_inr(signal["price"])
                )

                signal_col2.metric(
                    "Reference Level",
                    format_inr(signal["level"])
                )

                signal_col3.metric(
                    "Zone Touches",
                    signal["touches"]
                )

                st.caption(
                    f"Confirmation: {signal['confirmation']}"
                )

        st.subheader("Support & Resistance Chart")

        chart = create_support_resistance_chart(
            result,
            signals
        )

        st.plotly_chart(
            chart,
            use_container_width=True
        )

        st.subheader("Detected Price Zones")

        summary = get_support_resistance_summary(result)

        if not summary.empty:

            summary["Centre Price"] = summary["Centre Price"].apply(
                format_inr
            )

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "No price zones met the selected requirements."
            )

        with st.expander("View Confirmed Swing Points"):

            swing_rows = []

            for point in result["swing_highs"]:

                swing_rows.append({
                    "Type": "Swing High",
                    "Date": point["date"],
                    "Price": format_inr(point["price"])
                })

            for point in result["swing_lows"]:

                swing_rows.append({
                    "Type": "Swing Low",
                    "Date": point["date"],
                    "Price": format_inr(point["price"])
                })

            if swing_rows:

                swing_df = pd.DataFrame(swing_rows)

                st.dataframe(
                    swing_df.sort_values(
                        "Date",
                        ascending=False
                    ),
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "No confirmed swing points were detected."
                )

        st.subheader("Hourly Market Dataset")

        st.dataframe(
            data.sort_index(ascending=False),
            use_container_width=True
        )

        hourly_csv = data.to_csv().encode("utf-8")

        st.download_button(
            "Download 1-Hour Market Data",
            data=hourly_csv,
            file_name=f"{symbol}_hourly_market_data.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption(
            f"Data source: Yahoo Finance | "
            f"Symbol: {symbol}.NS | "
            f"Interval: 1 hour | "
            f"Records: {len(data)}"
        )

        st.warning(
            "The latest returned hourly candle may still be forming. "
            "Confirm that the candle has closed before treating its "
            "signal as confirmed. Price zones are estimates, not guarantees."
        )


# ==================================================
# 6. SUPPORT & RESISTANCE STRATEGY INTERFACE
# ==================================================

def render_sr_strategy_builder(symbol):

    st.divider()

    st.header("Support & Resistance Strategy")

    st.caption(
        "Walk-forward historical testing of support and resistance "
        "rejections, breakouts and breakdowns."
    )

    st.info(
        "BUY signals open long positions. SELL signals open short "
        "positions. Signals are generated using earlier candles and "
        "executed at the following candle's opening price."
    )

    st.subheader("1. Strategy Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:

        sr_capital = st.number_input(
            "Initial Capital (₹)",
            min_value=1000,
            max_value=100000000,
            value=100000,
            step=10000,
            key="sr_bt_capital"
        )

    with col2:

        sr_stop = st.number_input(
            "Stop-loss (%)",
            min_value=0.1,
            max_value=25.0,
            value=2.0,
            step=0.1,
            key="sr_bt_stop"
        )

    with col3:

        sr_target = st.number_input(
            "Target (%)",
            min_value=0.1,
            max_value=50.0,
            value=4.0,
            step=0.1,
            key="sr_bt_target"
        )

    col4, col5, col6 = st.columns(3)

    with col4:

        sr_minimum_touches = st.selectbox(
            "Minimum Zone Touches",
            [2, 3, 4, 5],
            index=0,
            key="sr_bt_touches"
        )

    with col5:

        sr_tolerance = st.slider(
            "Zone Tolerance (%)",
            min_value=0.1,
            max_value=2.0,
            value=0.5,
            step=0.1,
            key="sr_bt_tolerance"
        )

    with col6:

        sr_wick_ratio = st.slider(
            "Rejection Wick / Body Ratio",
            min_value=1.0,
            max_value=4.0,
            value=1.5,
            step=0.1,
            key="sr_bt_wick"
        )

    sr_lookback = st.select_slider(
        "Historical Level Detection Window",
        options=[60, 90, 120, 150, 180, 200],
        value=120,
        key="sr_bt_lookback"
    )

    sr_cost = st.number_input(
        "Transaction Cost per Side (%)",
        min_value=0.0,
        max_value=5.0,
        value=0.10,
        step=0.05,
        key="sr_bt_cost"
    )

    sr_slippage = st.number_input(
        "Estimated Slippage per Side (%)",
        min_value=0.0,
        max_value=2.0,
        value=0.02,
        step=0.01,
        key="sr_bt_slippage"
    )

    sr_position_size = st.slider(
        "Capital Allocated per Trade (%)",
        min_value=10,
        max_value=100,
        value=100,
        step=5,
        key="sr_bt_position_size"
    )

    st.caption(
        "The detection window controls how many earlier hourly "
        "candles are used to identify price zones. Position size "
        "determines the percentage of available cash allocated "
        "to each trade."
    )

    st.subheader("2. Run Walk-Forward Backtest")

    run_sr_backtest = st.button(
        "Run S&R Walk-Forward Backtest",
        type="primary",
        use_container_width=True,
        key="run_sr_walk_forward"
    )

    if run_sr_backtest:

        try:

            with st.spinner(
                "Fetching hourly data and evaluating historical "
                "support and resistance signals. This may take a while..."
            ):

                hourly_data = get_stock_history(
                    symbol,
                    period="3mo",
                    interval="1h"
                )

                if hourly_data is None or hourly_data.empty:

                    raise ValueError(
                        "Hourly market data is unavailable."
                    )

                hourly_data = prepare_history(hourly_data)

                if len(hourly_data) < 25:

                    raise ValueError(
                        "Not enough hourly candles for walk-forward testing."
                    )

                result = run_sr_engine_backtest(
                    hourly_data=hourly_data,
                    initial_capital=sr_capital,
                    position_size_pct=sr_position_size,
                    stop_loss_pct=sr_stop,
                    target_pct=sr_target,
                    transaction_cost_pct=sr_cost,
                    slippage_pct=sr_slippage,
                    tolerance_percent=sr_tolerance,
                    minimum_touches=sr_minimum_touches,
                    left_bars=3,
                    right_bars=3,
                    minimum_separation=3,
                    rejection_wick_ratio=sr_wick_ratio,
                    lookback_bars=sr_lookback
                )

                st.session_state["sr_strategy_result"] = result
                st.session_state["sr_strategy_symbol"] = symbol

        except Exception as error:

            st.error(
                f"S&R backtest failed: {error}"
            )

            st.session_state.pop(
                "sr_strategy_result",
                None
            )

            st.session_state.pop(
                "sr_strategy_symbol",
                None
            )

    if (
        "sr_strategy_result" in st.session_state
        and st.session_state.get("sr_strategy_symbol") == symbol
    ):

        result = st.session_state["sr_strategy_result"]

        metrics = result["metrics"]
        equity_df = result["equity_curve"]
        trades_df = result["trades"]
        signals_df = result["signals"]

        st.divider()

        st.subheader("3. Backtest Performance")

        st.caption(
            "The following figures represent a simplified historical "
            "simulation, not actual trading performance."
        )

        k1, k2, k3, k4 = st.columns(4)

        k1.metric(
            "Final Equity",
            format_inr(metrics["Final Equity"])
        )

        k2.metric(
            "Net Profit",
            format_inr(metrics["Net Profit"])
        )

        k3.metric(
            "Total Return",
            f'{metrics["Total Return (%)"]:.2f}%'
        )

        k4.metric(
            "Maximum Drawdown",
            f'{metrics["Maximum Drawdown (%)"]:.2f}%'
        )

        k5, k6, k7, k8 = st.columns(4)

        k5.metric(
            "Total Trades",
            metrics["Total Trades"]
        )

        k6.metric(
            "Win Rate",
            f'{metrics["Win Rate (%)"]:.2f}%'
        )

        k7.metric(
            "Profit Factor",
            f'{metrics["Profit Factor"]:.2f}'
            if np.isfinite(metrics["Profit Factor"])
            else "Unlimited"
        )

        k8.metric(
            "Average Trade P&L",
            format_inr(metrics["Average Trade P&L"])
        )

        k9, k10, k11 = st.columns(3)

        k9.metric(
            "Winning Trades",
            metrics["Winning Trades"]
        )

        k10.metric(
            "Losing Trades",
            metrics["Losing Trades"]
        )

        k11.metric(
            "Total Transaction Costs",
            format_inr(metrics["Total Transaction Costs"])
        )

        st.subheader("Strategy Equity Curve")

        if not equity_df.empty:

            equity_chart = go.Figure()

            equity_chart.add_trace(
                go.Scatter(
                    x=equity_df["Date"],
                    y=equity_df["Equity"],
                    name="S&R Strategy Equity",
                    line=dict(
                        color="#1976D2",
                        width=2.5
                    )
                )
            )

            equity_chart.add_hline(
                y=metrics["Initial Capital"],
                line_dash="dash",
                line_color="gray",
                annotation_text="Initial Capital"
            )

            equity_chart.update_layout(
                template="plotly_white",
                height=400,
                xaxis_title="Date",
                yaxis_title="Portfolio Value (INR)",
                yaxis=dict(tickprefix="₹"),
                hovermode="x unified"
            )

            st.plotly_chart(
                equity_chart,
                use_container_width=True
            )

            st.subheader("Strategy Drawdown")

            drawdown_chart = go.Figure()

            drawdown_chart.add_trace(
                go.Scatter(
                    x=equity_df["Date"],
                    y=equity_df["Drawdown (%)"],
                    name="Drawdown",
                    fill="tozeroy",
                    line=dict(
                        color="#E67E22",
                        width=2
                    )
                )
            )

            drawdown_chart.update_layout(
                template="plotly_white",
                height=300,
                xaxis_title="Date",
                yaxis_title="Drawdown (%)"
            )

            st.plotly_chart(
                drawdown_chart,
                use_container_width=True
            )

        st.subheader("Walk-Forward Signal History")

        if not signals_df.empty:

            signal_display = signals_df.copy()

            signal_display = signal_display.rename(
                columns={
                    "signal_date": "Signal Date",
                    "signal": "Signal",
                    "reason": "Reason",
                    "signal_price": "Signal Price",
                    "level": "Reference Level",
                    "touches": "Zone Touches"
                }
            )

            if "Signal Price" in signal_display.columns:

                signal_display["Signal Price"] = (
                    signal_display["Signal Price"].apply(format_inr)
                )

            if "Reference Level" in signal_display.columns:

                signal_display["Reference Level"] = (
                    signal_display["Reference Level"].apply(format_inr)
                )

            st.dataframe(
                signal_display.sort_values(
                    "Signal Date",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

            signals_csv = signals_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download S&R Signal History",
                data=signals_csv,
                file_name=f"{symbol}_sr_signals.csv",
                mime="text/csv",
                use_container_width=True
            )

        else:

            st.warning(
                "No qualifying historical support and resistance "
                "signals were detected using these settings."
            )

        st.subheader("Trade History")

        if not trades_df.empty:

            trade_display = trades_df.copy()

            for column in [
                "Entry Price",
                "Exit Price",
                "Gross P&L",
                "Total Costs",
                "Net P&L"
            ]:

                if column in trade_display.columns:

                    trade_display[column] = (
                        trade_display[column].apply(format_inr)
                    )

            st.dataframe(
                trade_display,
                use_container_width=True,
                hide_index=True
            )

            trade_csv = trades_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download S&R Trade History",
                data=trade_csv,
                file_name=f"{symbol}_sr_trades.csv",
                mime="text/csv",
                use_container_width=True
            )

        else:

            st.warning(
                "No completed trades were generated for these settings."
            )

        st.warning(
            "Backtest assumptions: signals are calculated using "
            "historical candles and executed at the following candle's "
            "open. Stop-loss and target execution use candle OHLC data. "
            "If both stop and target are touched in one candle, the "
            "engine assumes the stop-loss is hit first. Actual execution "
            "may differ because of liquidity, gaps, brokerage, taxes "
            "and slippage."
        )

        st.info(
            "This is an academic research simulation. It does not place "
            "orders, predict future prices or guarantee profitability."
        )


# ==================================================
# 7. QUANTITATIVE RESEARCH PAGE
# ==================================================

def render_quantitative_research_page():

    st.title("Quantitative Research")

    st.caption(
        "Statistical market research, technical indicators, "
        "support and resistance intelligence and quantitative "
        "strategy testing for Indian equities."
    )

    st.divider()

    # --------------------------------------------------
    # NSE STOCK DIRECTORY
    # --------------------------------------------------

    try:

        stock_master = load_nse_stock_master()

    except Exception as error:

        st.error(
            f"Unable to load NSE stock directory: {error}"
        )

        return

    if stock_master.empty:

        st.warning("NSE stock directory is empty.")
        return

    stock_options = (
        stock_master["SYMBOL"]
        .astype(str)
        .sort_values()
        .unique()
        .tolist()
    )

    if not stock_options:

        st.warning("No NSE stocks available.")
        return

    # --------------------------------------------------
    # RESEARCH CONTROLS
    # --------------------------------------------------

    st.subheader("Research Configuration")

    col1, col2 = st.columns(2)

    with col1:

        default_symbol = (
            "RELIANCE"
            if "RELIANCE" in stock_options
            else stock_options[0]
        )

        selected_symbol = st.selectbox(
            "Select NSE Stock",
            stock_options,
            index=stock_options.index(default_symbol)
        )

    with col2:

        period = st.selectbox(
            "Historical Data Period",
            ["1mo", "3mo", "6mo", "1y", "2y", "5y"],
            index=3
        )

    analyse_button = st.button(
        "Run Quantitative Analysis",
        type="primary",
        use_container_width=True
    )

    # --------------------------------------------------
    # FETCH DAILY DATA
    # --------------------------------------------------

    if analyse_button:

        try:

            with st.spinner(
                f"Analysing historical data for {selected_symbol}..."
            ):

                history = get_stock_history(
                    selected_symbol,
                    period=period,
                    interval="1d"
                )

                if history is None or history.empty:

                    raise ValueError(
                        "No historical market data was returned."
                    )

                if "Close" not in history.columns:

                    raise ValueError(
                        "Historical data does not contain a Close column."
                    )

                history = prepare_history(history)

                if history.empty:

                    raise ValueError(
                        "No valid historical records were found."
                    )

                analysis = calculate_indicators(history)

                st.session_state["quant_analysis"] = analysis
                st.session_state["quant_symbol"] = selected_symbol
                st.session_state["quant_period"] = period

                st.session_state.pop("strategy_result", None)
                st.session_state.pop("strategy_symbol", None)
                st.session_state.pop("sr_strategy_result", None)
                st.session_state.pop("sr_strategy_symbol", None)
                st.session_state.pop("advanced_strategy_result", None)
                st.session_state.pop("advanced_strategy_symbol", None)

        except Exception as error:

            st.error(
                f"Quantitative analysis failed: {error}"
            )

            st.session_state.pop("quant_analysis", None)
            st.session_state.pop("quant_symbol", None)
            st.session_state.pop("strategy_result", None)
            st.session_state.pop("strategy_symbol", None)
            st.session_state.pop("sr_strategy_result", None)
            st.session_state.pop("sr_strategy_symbol", None)
            st.session_state.pop("advanced_strategy_result", None)
            st.session_state.pop("advanced_strategy_symbol", None)

    # --------------------------------------------------
    # DISPLAY DAILY ANALYSIS
    # --------------------------------------------------

    if (
        st.session_state.get("quant_symbol") == selected_symbol
        and "quant_analysis" in st.session_state
    ):

        df = st.session_state["quant_analysis"].copy()

        st.divider()

        st.subheader(
            f"{selected_symbol} | Quantitative Dashboard"
        )

        daily_returns = df["Close"].pct_change().dropna()

        average_daily_return = (
            daily_returns.mean() * 100
            if not daily_returns.empty else np.nan
        )

        annualized_volatility = (
            daily_returns.std() * np.sqrt(252) * 100
            if len(daily_returns) > 1 else np.nan
        )

        cumulative_return = df["Cumulative Return"].iloc[-1]
        latest_price = df["Close"].iloc[-1]

        latest_rsi = df["RSI 14"].dropna()

        latest_rsi_value = (
            latest_rsi.iloc[-1]
            if not latest_rsi.empty else np.nan
        )

        # --------------------------------------------------
        # KEY METRICS
        # --------------------------------------------------

        st.subheader("Quantitative Metrics")

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Latest Close",
            format_inr(latest_price)
        )

        m2.metric(
            "Cumulative Return",
            f"{cumulative_return:.2f}%"
            if pd.notna(cumulative_return) else "N/A"
        )

        m3.metric(
            "Annualized Volatility",
            f"{annualized_volatility:.2f}%"
            if pd.notna(annualized_volatility) else "N/A"
        )

        m4.metric(
            "Average Daily Return",
            f"{average_daily_return:.3f}%"
            if pd.notna(average_daily_return) else "N/A"
        )

        st.divider()

        # --------------------------------------------------
        # INDICATOR METRICS
        # --------------------------------------------------

        st.subheader("Technical Indicators")

        i1, i2, i3 = st.columns(3)

        i1.metric(
            "SMA 20",
            format_inr(
                df["SMA 20"].dropna().iloc[-1]
            ) if df["SMA 20"].notna().any() else "N/A"
        )

        i2.metric(
            "SMA 50",
            format_inr(
                df["SMA 50"].dropna().iloc[-1]
            ) if df["SMA 50"].notna().any() else "N/A"
        )

        i3.metric(
            "RSI 14",
            f"{latest_rsi_value:.2f}"
            if pd.notna(latest_rsi_value) else "N/A"
        )

        st.caption(
            "RSI is a momentum indicator. Values above 70 are often "
            "described as overbought and below 30 as oversold."
        )

        st.divider()

        # --------------------------------------------------
        # PRICE AND MOVING AVERAGES
        # --------------------------------------------------

        st.subheader("Price and Moving Average Analysis")

        price_chart = go.Figure()

        price_chart.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"],
                name="Closing Price",
                line=dict(color="#1976D2", width=2.5)
            )
        )

        price_chart.add_trace(
            go.Scatter(
                x=df.index,
                y=df["SMA 20"],
                name="SMA 20",
                line=dict(color="#16A085", width=2)
            )
        )

        price_chart.add_trace(
            go.Scatter(
                x=df.index,
                y=df["SMA 50"],
                name="SMA 50",
                line=dict(color="#E67E22", width=2)
            )
        )

        price_chart.update_layout(
            template="plotly_white",
            height=450,
            hovermode="x unified",
            yaxis_title="Price (INR)",
            xaxis_title="Date",
            yaxis=dict(tickprefix="₹"),
            legend=dict(orientation="h", y=1.12)
        )

        st.plotly_chart(
            price_chart,
            use_container_width=True
        )

        # --------------------------------------------------
        # CUMULATIVE RETURNS
        # --------------------------------------------------

        st.subheader("Cumulative Return Analysis")

        return_chart = go.Figure()

        return_chart.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Cumulative Return"],
                name="Cumulative Return",
                fill="tozeroy",
                line=dict(color="#16A085", width=2.5)
            )
        )

        return_chart.add_hline(
            y=0,
            line_dash="dash",
            line_color="gray"
        )

        return_chart.update_layout(
            template="plotly_white",
            height=350,
            yaxis_title="Return (%)",
            xaxis_title="Date",
            hovermode="x unified"
        )

        st.plotly_chart(
            return_chart,
            use_container_width=True
        )

        # --------------------------------------------------
        # DAILY RETURNS
        # --------------------------------------------------

        st.subheader("Daily Return Distribution")

        returns_data = df["Daily Return"].dropna()

        if not returns_data.empty:

            return_histogram = go.Figure()

            return_histogram.add_trace(
                go.Histogram(
                    x=returns_data,
                    nbinsx=40,
                    name="Daily Returns",
                    marker_color="#1976D2"
                )
            )

            return_histogram.update_layout(
                template="plotly_white",
                height=350,
                xaxis_title="Daily Return (%)",
                yaxis_title="Frequency"
            )

            st.plotly_chart(
                return_histogram,
                use_container_width=True
            )

        else:

            st.info(
                "Insufficient data for daily return distribution."
            )

        # --------------------------------------------------
        # RSI ANALYSIS
        # --------------------------------------------------

        st.subheader("Relative Strength Index")

        rsi_chart = go.Figure()

        rsi_chart.add_trace(
            go.Scatter(
                x=df.index,
                y=df["RSI 14"],
                name="RSI 14",
                line=dict(color="#8E44AD", width=2)
            )
        )

        rsi_chart.add_hline(
            y=70,
            line_dash="dash",
            line_color="red",
            annotation_text="70"
        )

        rsi_chart.add_hline(
            y=30,
            line_dash="dash",
            line_color="green",
            annotation_text="30"
        )

        rsi_chart.update_layout(
            template="plotly_white",
            height=350,
            yaxis=dict(range=[0, 100], title="RSI"),
            xaxis_title="Date"
        )

        st.plotly_chart(
            rsi_chart,
            use_container_width=True
        )

        # --------------------------------------------------
        # SUPPORT & RESISTANCE ANALYSIS
        # --------------------------------------------------

        render_support_resistance(selected_symbol)

        # ==================================================
        # VISUAL STRATEGY BUILDER
        # ==================================================

        st.divider()

        st.header("Visual Strategy Builder")

        st.caption(
            "Design, test and evaluate quantitative trading strategies."
        )

        strategy_tab1, strategy_tab2, strategy_tab3 = st.tabs([
            "Technical Indicator Strategy",
            "Support & Resistance Strategy",
            "Advanced Strategy Builder"
        ])

        # ==================================================
        # TAB 1: ORIGINAL TECHNICAL STRATEGY
        # ==================================================

        with strategy_tab1:

            st.info(
                "Build a long-only strategy using technical indicators. "
                "This strategy does not place real trades."
            )

            st.subheader("1. Configure Entry and Exit Rules")

            rule_col1, rule_col2 = st.columns(2)

            with rule_col1:

                entry_rule = st.selectbox(
                    "Entry Condition",
                    ENTRY_RULES,
                    key="strategy_entry_rule"
                )

            with rule_col2:

                exit_rule = st.selectbox(
                    "Exit Condition",
                    EXIT_RULES,
                    key="strategy_exit_rule"
                )

            rsi_col1, rsi_col2 = st.columns(2)

            with rsi_col1:

                rsi_entry = st.slider(
                    "RSI Entry Level",
                    min_value=10,
                    max_value=50,
                    value=30,
                    key="strategy_rsi_entry"
                )

            with rsi_col2:

                rsi_exit = st.slider(
                    "RSI Exit Level",
                    min_value=50,
                    max_value=90,
                    value=70,
                    key="strategy_rsi_exit"
                )

            st.divider()

            st.subheader("2. Configure Risk Management")

            risk_col1, risk_col2, risk_col3 = st.columns(3)

            with risk_col1:

                initial_capital = st.number_input(
                    "Initial Capital (₹)",
                    min_value=1000,
                    max_value=100000000,
                    value=100000,
                    step=10000,
                    key="strategy_capital"
                )

            with risk_col2:

                stop_loss = st.number_input(
                    "Stop-loss (%)",
                    min_value=0.1,
                    max_value=50.0,
                    value=5.0,
                    step=0.5,
                    key="strategy_stop_loss"
                )

            with risk_col3:

                take_profit = st.number_input(
                    "Target (%)",
                    min_value=0.1,
                    max_value=100.0,
                    value=10.0,
                    step=0.5,
                    key="strategy_target"
                )

            transaction_cost = st.number_input(
                "Estimated Transaction Cost per Side (%)",
                min_value=0.0,
                max_value=5.0,
                value=0.10,
                step=0.05,
                key="strategy_cost"
            )

            st.caption(
                "Transaction cost is a simplified percentage assumption. "
                "Actual brokerage, STT, GST, exchange charges, stamp duty "
                "and slippage can differ."
            )

            st.subheader("3. Strategy Summary")

            st.markdown(
                f"""
                **Selected stock:** {selected_symbol}

                **Entry rule:** {entry_rule}

                **Exit rule:** {exit_rule}

                **Stop-loss:** {stop_loss:.2f}%

                **Target:** {take_profit:.2f}%

                **Initial capital:** {format_inr(initial_capital)}
                """
            )

            run_backtest = st.button(
                "Run Technical Strategy Backtest",
                type="primary",
                use_container_width=True,
                key="run_strategy_backtest"
            )

            if run_backtest:

                try:

                    with st.spinner(
                        "Running historical strategy simulation..."
                    ):

                        result = run_strategy_backtest(
                            df=df,
                            entry_rule=entry_rule,
                            exit_rule=exit_rule,
                            initial_capital=initial_capital,
                            stop_loss=stop_loss,
                            take_profit=take_profit,
                            transaction_cost=transaction_cost,
                            rsi_entry=rsi_entry,
                            rsi_exit=rsi_exit
                        )

                        st.session_state["strategy_result"] = result
                        st.session_state["strategy_symbol"] = selected_symbol
                        st.session_state["strategy_period"] = period

                except Exception as error:

                    st.error(
                        f"Strategy backtest failed: {error}"
                    )

                    st.session_state.pop(
                        "strategy_result",
                        None
                    )

            if (
                "strategy_result" in st.session_state
                and st.session_state.get("strategy_symbol") == selected_symbol
                and st.session_state.get("strategy_period") == period
            ):

                result = st.session_state["strategy_result"]

                st.divider()

                st.subheader("4. Strategy Performance")

                k1, k2, k3, k4 = st.columns(4)

                k1.metric(
                    "Final Capital",
                    format_inr(result["final_capital"])
                )

                k2.metric(
                    "Strategy Return",
                    f'{result["total_return"]:.2f}%'
                )

                k3.metric(
                    "Benchmark Return",
                    f'{result["benchmark_return"]:.2f}%'
                )

                k4.metric(
                    "Maximum Drawdown",
                    f'{result["max_drawdown"]:.2f}%'
                )

                k5, k6, k7, k8 = st.columns(4)

                k5.metric(
                    "Total Trades",
                    result["total_trades"]
                )

                k6.metric(
                    "Win Rate",
                    f'{result["win_rate"]:.2f}%'
                )

                k7.metric(
                    "Sharpe Ratio",
                    f'{result["sharpe_ratio"]:.2f}'
                    if pd.notna(result["sharpe_ratio"])
                    else "N/A"
                )

                k8.metric(
                    "Average Trade Return",
                    f'{result["average_trade_return"]:.2f}%'
                )

                st.subheader("Strategy Equity Curve")

                equity_chart = go.Figure()

                equity_chart.add_trace(
                    go.Scatter(
                        x=result["equity_curve"].index,
                        y=result["equity_curve"].values,
                        name="Strategy Equity",
                        line=dict(
                            color="#1976D2",
                            width=2.5
                        )
                    )
                )

                equity_chart.add_hline(
                    y=initial_capital,
                    line_dash="dash",
                    line_color="gray",
                    annotation_text="Initial Capital"
                )

                equity_chart.update_layout(
                    template="plotly_white",
                    height=400,
                    xaxis_title="Date",
                    yaxis_title="Portfolio Value (INR)",
                    yaxis=dict(tickprefix="₹"),
                    hovermode="x unified"
                )

                st.plotly_chart(
                    equity_chart,
                    use_container_width=True
                )

                st.subheader("Strategy Drawdown")

                drawdown_chart = go.Figure()

                drawdown_chart.add_trace(
                    go.Scatter(
                        x=result["drawdown"].index,
                        y=result["drawdown"].values,
                        name="Drawdown",
                        fill="tozeroy",
                        line=dict(
                            color="#E67E22",
                            width=2
                        )
                    )
                )

                drawdown_chart.update_layout(
                    template="plotly_white",
                    height=300,
                    xaxis_title="Date",
                    yaxis_title="Drawdown (%)"
                )

                st.plotly_chart(
                    drawdown_chart,
                    use_container_width=True
                )

                st.subheader("Trade History")

                if not result["trades"].empty:

                    st.dataframe(
                        result["trades"],
                        use_container_width=True,
                        hide_index=True
                    )

                    trade_csv = result["trades"].to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Technical Strategy Trades",
                        data=trade_csv,
                        file_name=f"{selected_symbol}_technical_trades.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                else:

                    st.warning(
                        "No completed trades were generated."
                    )

        # ==================================================
        # TAB 2: SUPPORT & RESISTANCE STRATEGY
        # ==================================================

        with strategy_tab2:

            render_sr_strategy_builder(selected_symbol)

        # ==================================================
        # TAB 3: ADVANCED STRATEGY BUILDER
        # ==================================================

        with strategy_tab3:

            st.info(
                "Create a multi-condition strategy using configurable "
                "technical indicators, combine conditions with AND/OR "
                "logic, and evaluate the strategy using historical data."
            )

            if len(df) < 30:

                st.warning(
                    "The selected historical period contains fewer than "
                    "30 observations. Select a longer historical period "
                    "before running the advanced strategy."
                )

            else:

                render_advanced_strategy_builder(
                    symbol=selected_symbol,
                    data=df
                )

        # --------------------------------------------------
        # HISTORICAL DATA TABLE
        # --------------------------------------------------

        st.divider()

        st.subheader("Historical Quantitative Dataset")

        display_columns = [
            "Close",
            "Daily Return",
            "Cumulative Return",
            "SMA 20",
            "SMA 50",
            "RSI 14",
            "MACD",
            "MACD Signal"
        ]

        available_columns = [
            column for column in display_columns
            if column in df.columns
        ]

        st.dataframe(
            df[available_columns].sort_index(ascending=False),
            use_container_width=True
        )

        # --------------------------------------------------
        # EXPORT
        # --------------------------------------------------

        csv_data = df.to_csv().encode("utf-8")

        st.download_button(
            "Download Quantitative Dataset",
            data=csv_data,
            file_name=f"{selected_symbol}_quantitative_analysis.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.divider()

        st.caption(
            f"Data source: Yahoo Finance | "
            f"Symbol: {selected_symbol}.NS | "
            f"Period: {st.session_state.get('quant_period', period)}"
        )

        st.info(
            "Historical prices are not necessarily real-time. "
            "Annualized daily volatility uses 252 trading days. "
            "Strategy results are simplified historical simulations."
        )

    else:

        st.info(
            "Select an NSE stock, choose a historical period, "
            "and click Run Quantitative Analysis."
        )
