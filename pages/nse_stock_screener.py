
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from plotly.subplots import make_subplots

from core.market_data import (
    load_nse_stock_master,
    search_nse_stocks,
    get_stock_history,
    get_latest_stock_price,
    get_market_data_status
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

CURRENCY_SYMBOL = "₹"

CHART_COLORS = {
    "bullish": "#00A884",
    "bearish": "#E05260",
    "ema20": "#00A6D6",
    "ema50": "#F39C12",
    "ema200": "#8B5CF6",
    "sma20": "#2563EB",
    "sma50": "#D97706",
    "vwap": "#DB2777",
    "upper_band": "#94A3B8",
    "lower_band": "#94A3B8",
    "macd": "#2563EB",
    "signal": "#F59E0B",
    "rsi": "#7C3AED"
}


# Yahoo Finance interval and period combinations.
# Availability is subject to Yahoo Finance restrictions.

TIMEFRAME_CONFIG = {
    "1 Minute": {
        "interval": "1m",
        "periods": ["1d", "5d", "7d"],
        "default": "5d"
    },
    "5 Minutes": {
        "interval": "5m",
        "periods": ["1d", "5d", "1mo"],
        "default": "5d"
    },
    "15 Minutes": {
        "interval": "15m",
        "periods": ["5d", "1mo"],
        "default": "1mo"
    },
    "30 Minutes": {
        "interval": "30m",
        "periods": ["5d", "1mo"],
        "default": "1mo"
    },
    "1 Hour": {
        "interval": "60m",
        "periods": ["5d", "1mo", "3mo", "6mo", "1y", "2y"],
        "default": "3mo"
    },
    "1 Day": {
        "interval": "1d",
        "periods": ["1mo", "3mo", "6mo", "1y", "2y", "5y"],
        "default": "1y"
    },
    "1 Week": {
        "interval": "1wk",
        "periods": ["6mo", "1y", "2y", "5y", "10y"],
        "default": "5y"
    },
    "1 Month": {
        "interval": "1mo",
        "periods": ["1y", "2y", "5y", "10y", "max"],
        "default": "5y"
    }
}


def format_inr(value, decimals=2):

    if value is None or pd.isna(value):
        return "Unavailable"

    return f"₹{value:,.{decimals}f}"


def safe_float(value, default=0.0):

    try:
        result = float(value)

        return result if np.isfinite(result) else default

    except (TypeError, ValueError):
        return default


# ==========================================================
# 2. DATA VALIDATION
# ==========================================================

def validate_history(history):

    if history is None or history.empty:
        raise ValueError("Historical price data is empty.")

    data = history.copy()

    required_columns = [
        "Date", "Open", "High", "Low", "Close"
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required market data columns: {missing}"
        )

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    for column in [
        "Open", "High", "Low", "Close", "Volume"
    ]:

        if column in data.columns:

            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

    data = data.dropna(
        subset=["Date", "Open", "High", "Low", "Close"]
    )

    data = data.sort_values("Date")

    data = data.drop_duplicates(
        subset=["Date"],
        keep="last"
    )

    data = data.reset_index(drop=True)

    if data.empty:
        raise ValueError("No valid historical records remain.")

    if (data["Close"] <= 0).any():
        raise ValueError("Invalid closing prices found.")

    if (data["High"] < data["Low"]).any():
        raise ValueError("Invalid OHLC records found.")

    if "Volume" not in data.columns:
        data["Volume"] = 0

    data["Volume"] = data["Volume"].fillna(0).clip(lower=0)

    return data


# ==========================================================
# 3. TECHNICAL INDICATOR ENGINE
# ==========================================================

def calculate_indicators(history, interval="1d"):

    data = validate_history(history)

    close = data["Close"]
    high = data["High"]
    low = data["Low"]
    volume = data["Volume"]

    # ------------------------------------------------------
    # Moving averages
    # ------------------------------------------------------

    data["SMA_20"] = close.rolling(20).mean()
    data["SMA_50"] = close.rolling(50).mean()
    data["SMA_200"] = close.rolling(200).mean()

    data["EMA_20"] = close.ewm(
        span=20,
        adjust=False
    ).mean()

    data["EMA_50"] = close.ewm(
        span=50,
        adjust=False
    ).mean()

    data["EMA_200"] = close.ewm(
        span=200,
        adjust=False
    ).mean()

    # ------------------------------------------------------
    # Bollinger Bands
    # ------------------------------------------------------

    data["BB_MIDDLE"] = close.rolling(20).mean()

    standard_deviation = close.rolling(20).std()

    data["BB_UPPER"] = (
        data["BB_MIDDLE"] + 2 * standard_deviation
    )

    data["BB_LOWER"] = (
        data["BB_MIDDLE"] - 2 * standard_deviation
    )

    # ------------------------------------------------------
    # Daily / candle return
    # ------------------------------------------------------

    data["Daily_Return"] = close.pct_change() * 100

    # ------------------------------------------------------
    # RSI 14
    # ------------------------------------------------------

    change = close.diff()

    gains = change.clip(lower=0)
    losses = -change.clip(upper=0)

    average_gain = gains.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    relative_strength = (
        average_gain /
        average_loss.replace(0, np.nan)
    )

    data["RSI_14"] = (
        100 - (100 / (1 + relative_strength))
    )

    data.loc[
        (average_loss == 0) & (average_gain > 0),
        "RSI_14"
    ] = 100

    data.loc[
        (average_loss == 0) & (average_gain == 0),
        "RSI_14"
    ] = 50

    # ------------------------------------------------------
    # MACD
    # ------------------------------------------------------

    ema12 = close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False
    ).mean()

    data["MACD"] = ema12 - ema26

    data["MACD_SIGNAL"] = data["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    data["MACD_HIST"] = (
        data["MACD"] - data["MACD_SIGNAL"]
    )

    # ------------------------------------------------------
    # VWAP
    # ------------------------------------------------------

    typical_price = (high + low + close) / 3

    volume_value = typical_price * volume

    # For intraday data, reset VWAP each calendar session.
    # For daily, weekly and monthly candles, use cumulative
    # volume-weighted price over the available data window.

    if interval in ["1m", "2m", "5m", "15m", "30m", "60m", "90m"]:

        session_key = data["Date"].dt.date

        cumulative_volume = volume.groupby(
            session_key
        ).cumsum()

        cumulative_value = volume_value.groupby(
            session_key
        ).cumsum()

    else:

        cumulative_volume = volume.cumsum()
        cumulative_value = volume_value.cumsum()

    data["VWAP"] = (
        cumulative_value /
        cumulative_volume.replace(0, np.nan)
    )

    # ------------------------------------------------------
    # Volume average
    # ------------------------------------------------------

    data["VOLUME_SMA_20"] = volume.rolling(20).mean()

    return data


# ==========================================================
# 4. SUPPORT AND RESISTANCE DETECTION
# ==========================================================

def detect_support_resistance(
    history,
    window=5,
    max_levels=3
):

    if len(history) < window * 2 + 1:
        return [], []

    highs = history["High"].to_numpy()
    lows = history["Low"].to_numpy()

    resistance = []
    support = []

    for i in range(window, len(history) - window):

        local_high = highs[
            i - window:i + window + 1
        ]

        local_low = lows[
            i - window:i + window + 1
        ]

        if highs[i] == np.max(local_high):
            resistance.append(float(highs[i]))

        if lows[i] == np.min(local_low):
            support.append(float(lows[i]))

    def cluster_levels(levels):

        if not levels:
            return []

        levels = sorted(levels)

        clusters = []

        for level in levels:

            if not clusters:

                clusters.append([level])

            elif (
                abs(level - np.mean(clusters[-1]))
                / max(abs(np.mean(clusters[-1])), 0.01)
                <= 0.012
            ):

                clusters[-1].append(level)

            else:

                clusters.append([level])

        ranked = sorted(
            clusters,
            key=lambda cluster: len(cluster),
            reverse=True
        )

        return [
            float(np.mean(cluster))
            for cluster in ranked[:max_levels]
        ]

    return (
        cluster_levels(support),
        cluster_levels(resistance)
    )


# ==========================================================
# 5. ADVANCED CHART ENGINE
# ==========================================================

def render_advanced_chart(history, symbol):

    st.subheader("Advanced Trading Terminal")

    st.caption(
        f"{symbol} | NSE | Historical candles | INR (₹)"
    )

    # ------------------------------------------------------
    # Chart settings
    # ------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        chart_theme = st.selectbox(
            "Chart appearance",
            [
                "Dark Trading Terminal",
                "Light Professional"
            ],
            key=f"chart_theme_{symbol}"
        )

    with col2:

        chart_type = st.selectbox(
            "Chart type",
            ["Candlestick", "OHLC"],
            key=f"chart_type_{symbol}"
        )

    with col3:

        visible_range = st.selectbox(
            "Visible chart range",
            [
                "All Data",
                "Last 3 Months",
                "Last 1 Month"
            ],
            key=f"visible_range_{symbol}"
        )

    # ------------------------------------------------------
    # Indicator controls
    # ------------------------------------------------------

    st.markdown("**Price Indicators**")

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        show_ema = st.checkbox(
            "EMA 20",
            True,
            key=f"ema20_{symbol}"
        )

        show_ema50 = st.checkbox(
            "EMA 50",
            True,
            key=f"ema50_{symbol}"
        )

    with c2:

        show_ema200 = st.checkbox(
            "EMA 200",
            False,
            key=f"ema200_{symbol}"
        )

        show_sma = st.checkbox(
            "SMA 20",
            False,
            key=f"sma20_{symbol}"
        )

    with c3:

        show_sma50 = st.checkbox(
            "SMA 50",
            False,
            key=f"sma50_{symbol}"
        )

        show_bollinger = st.checkbox(
            "Bollinger Bands",
            False,
            key=f"bb_{symbol}"
        )

    with c4:

        show_vwap = st.checkbox(
            "VWAP",
            False,
            key=f"vwap_{symbol}"
        )

        show_levels = st.checkbox(
            "Support / Resistance",
            True,
            key=f"levels_{symbol}"
        )

    st.markdown("**Indicator Panels**")

    p1, p2, p3 = st.columns(3)

    with p1:

        show_volume = st.checkbox(
            "Volume",
            True,
            key=f"volume_{symbol}"
        )

    with p2:

        show_rsi = st.checkbox(
            "RSI",
            True,
            key=f"rsi_{symbol}"
        )

    with p3:

        show_macd = st.checkbox(
            "MACD",
            True,
            key=f"macd_{symbol}"
        )

    # ------------------------------------------------------
    # Visible data range
    # ------------------------------------------------------

    chart_data = history.copy()

    if visible_range == "Last 3 Months":

        cutoff = (
            chart_data["Date"].max()
            - pd.Timedelta(days=90)
        )

        chart_data = chart_data[
            chart_data["Date"] >= cutoff
        ]

    elif visible_range == "Last 1 Month":

        cutoff = (
            chart_data["Date"].max()
            - pd.Timedelta(days=30)
        )

        chart_data = chart_data[
            chart_data["Date"] >= cutoff
        ]

    chart_data = chart_data.reset_index(drop=True)

    if chart_data.empty:

        st.warning("No chart data available.")
        return

    # ------------------------------------------------------
    # Theme
    # ------------------------------------------------------

    dark_mode = (
        chart_theme == "Dark Trading Terminal"
    )

    background = (
        "#0B1220" if dark_mode else "#FFFFFF"
    )

    text_color = (
        "#DCE6F1" if dark_mode else "#243247"
    )

    grid_color = (
        "#263448" if dark_mode else "#E6EDF5"
    )

    # ------------------------------------------------------
    # Subplot layout
    # ------------------------------------------------------

    panel_names = ["Price"]

    if show_volume:
        panel_names.append("Volume")

    if show_rsi:
        panel_names.append("RSI")

    if show_macd:
        panel_names.append("MACD")

    row_heights = [0.55]

    for _ in panel_names[1:]:
        row_heights.append(0.15)

    row_heights = [
        value / sum(row_heights)
        for value in row_heights
    ]

    fig = make_subplots(
        rows=len(panel_names),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=row_heights,
        subplot_titles=panel_names
    )

    # ------------------------------------------------------
    # Candlestick
    # ------------------------------------------------------

    if chart_type == "Candlestick":

        fig.add_trace(
            go.Candlestick(
                x=chart_data["Date"],
                open=chart_data["Open"],
                high=chart_data["High"],
                low=chart_data["Low"],
                close=chart_data["Close"],
                name="NSE Price",
                increasing_line_color=CHART_COLORS["bullish"],
                increasing_fillcolor=CHART_COLORS["bullish"],
                decreasing_line_color=CHART_COLORS["bearish"],
                decreasing_fillcolor=CHART_COLORS["bearish"],
                hovertemplate=(
                    "Date: %{x}<br>"
                    "Open: ₹%{open:,.2f}<br>"
                    "High: ₹%{high:,.2f}<br>"
                    "Low: ₹%{low:,.2f}<br>"
                    "Close: ₹%{close:,.2f}"
                    "<extra></extra>"
                )
            ),
            row=1,
            col=1
        )

    else:

        fig.add_trace(
            go.Ohlc(
                x=chart_data["Date"],
                open=chart_data["Open"],
                high=chart_data["High"],
                low=chart_data["Low"],
                close=chart_data["Close"],
                name="NSE OHLC",
                increasing_line_color=CHART_COLORS["bullish"],
                decreasing_line_color=CHART_COLORS["bearish"]
            ),
            row=1,
            col=1
        )

    # ------------------------------------------------------
    # Moving averages
    # ------------------------------------------------------

    moving_averages = [
        (show_ema, "EMA_20", "EMA 20", "ema20"),
        (show_ema50, "EMA_50", "EMA 50", "ema50"),
        (show_ema200, "EMA_200", "EMA 200", "ema200"),
        (show_sma, "SMA_20", "SMA 20", "sma20"),
        (show_sma50, "SMA_50", "SMA 50", "sma50")
    ]

    for enabled, column, name, color_key in moving_averages:

        if enabled:

            fig.add_trace(
                go.Scatter(
                    x=chart_data["Date"],
                    y=chart_data[column],
                    mode="lines",
                    name=name,
                    line=dict(
                        color=CHART_COLORS[color_key],
                        width=1.6
                    )
                ),
                row=1,
                col=1
            )

    # ------------------------------------------------------
    # Bollinger Bands
    # ------------------------------------------------------

    if show_bollinger:

        fig.add_trace(
            go.Scatter(
                x=chart_data["Date"],
                y=chart_data["BB_UPPER"],
                name="BB Upper",
                line=dict(
                    color=CHART_COLORS["upper_band"],
                    width=1,
                    dash="dash"
                )
            ),
            row=1,
            col=1
        )

        fig.add_trace(
            go.Scatter(
                x=chart_data["Date"],
                y=chart_data["BB_LOWER"],
                name="BB Lower",
                line=dict(
                    color=CHART_COLORS["lower_band"],
                    width=1,
                    dash="dash"
                ),
                fill="tonexty",
                fillcolor="rgba(148,163,184,0.10)"
            ),
            row=1,
            col=1
        )

    # ------------------------------------------------------
    # VWAP
    # ------------------------------------------------------

    if show_vwap:

        fig.add_trace(
            go.Scatter(
                x=chart_data["Date"],
                y=chart_data["VWAP"],
                name="VWAP",
                line=dict(
                    color=CHART_COLORS["vwap"],
                    width=1.8
                )
            ),
            row=1,
            col=1
        )

    # ------------------------------------------------------
    # Support and resistance
    # ------------------------------------------------------

    if show_levels:

        support, resistance = detect_support_resistance(
            history,
            window=5,
            max_levels=3
        )

        for level in support:

            fig.add_hline(
                y=level,
                line_dash="dot",
                line_color="#16A34A",
                line_width=1,
                annotation_text=f"Support ₹{level:,.2f}",
                annotation_position="bottom right",
                row=1,
                col=1
            )

        for level in resistance:

            fig.add_hline(
                y=level,
                line_dash="dot",
                line_color="#EF4444",
                line_width=1,
                annotation_text=f"Resistance ₹{level:,.2f}",
                annotation_position="top right",
                row=1,
                col=1
            )

    # ------------------------------------------------------
    # Additional panels
    # ------------------------------------------------------

    current_row = 2

    if show_volume:

        volume_colors = np.where(
            chart_data["Close"] >= chart_data["Open"],
            CHART_COLORS["bullish"],
            CHART_COLORS["bearish"]
        )

        fig.add_trace(
            go.Bar(
                x=chart_data["Date"],
                y=chart_data["Volume"],
                name="Volume",
                marker_color=volume_colors,
                opacity=0.8
            ),
            row=current_row,
            col=1
        )

        current_row += 1

    if show_rsi:

        fig.add_trace(
            go.Scatter(
                x=chart_data["Date"],
                y=chart_data["RSI_14"],
                name="RSI 14",
                line=dict(
                    color=CHART_COLORS["rsi"],
                    width=1.8
                )
            ),
            row=current_row,
            col=1
        )

        fig.add_hline(
            y=70,
            line_dash="dash",
            line_color="#EF4444",
            row=current_row,
            col=1
        )

        fig.add_hline(
            y=30,
            line_dash="dash",
            line_color="#16A34A",
            row=current_row,
            col=1
        )

        fig.update_yaxes(
            range=[0, 100],
            title_text="RSI",
            row=current_row,
            col=1
        )

        current_row += 1

    if show_macd:

        macd_colors = np.where(
            chart_data["MACD_HIST"] >= 0,
            CHART_COLORS["bullish"],
            CHART_COLORS["bearish"]
        )

        fig.add_trace(
            go.Bar(
                x=chart_data["Date"],
                y=chart_data["MACD_HIST"],
                name="MACD Histogram",
                marker_color=macd_colors,
                opacity=0.6
            ),
            row=current_row,
            col=1
        )

        fig.add_trace(
            go.Scatter(
                x=chart_data["Date"],
                y=chart_data["MACD"],
                name="MACD",
                line=dict(
                    color=CHART_COLORS["macd"],
                    width=1.5
                )
            ),
            row=current_row,
            col=1
        )

        fig.add_trace(
            go.Scatter(
                x=chart_data["Date"],
                y=chart_data["MACD_SIGNAL"],
                name="MACD Signal",
                line=dict(
                    color=CHART_COLORS["signal"],
                    width=1.5
                )
            ),
            row=current_row,
            col=1
        )

        fig.add_hline(
            y=0,
            line_dash="dot",
            line_color=grid_color,
            row=current_row,
            col=1
        )

    # ------------------------------------------------------
    # Layout
    # ------------------------------------------------------

    fig.update_layout(
        height=850 if len(panel_names) >= 3 else 600,
        template=(
            "plotly_dark" if dark_mode
            else "plotly_white"
        ),
        paper_bgcolor=background,
        plot_bgcolor=background,
        font=dict(color=text_color),
        margin=dict(
            l=20,
            r=35,
            t=65,
            b=20
        ),
        hovermode="x unified",
        dragmode="pan",
        xaxis_rangeslider_visible=False,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor=grid_color,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
        rangeslider_visible=False
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor=grid_color,
        zeroline=False
    )

    fig.update_yaxes(
        title_text="Price (₹)",
        tickprefix="₹",
        separatethousands=True,
        row=1,
        col=1
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "scrollZoom": True,
            "displaylogo": False,
            "responsive": True,
            "modeBarButtonsToAdd": [
                "drawline",
                "drawrect",
                "drawcircle",
                "eraseshape"
            ]
        }
    )

    st.caption(
        "Indicators are calculated from historical candles. "
        "Support and resistance are estimated pivot zones, "
        "not guaranteed trading levels."
    )


# ==========================================================
# 6. MAIN NSE STOCK SCREENER
# ==========================================================

def render_nse_stock_screener():

    st.title("NSE Stock Screener")

    st.caption(
        "Advanced NSE equity research, technical analysis "
        "and interactive trading terminal."
    )

    st.caption("Currency configuration: INR (₹)")

    # ------------------------------------------------------
    # Stock directory
    # ------------------------------------------------------

    try:

        stock_master = load_nse_stock_master()

    except Exception as error:

        st.error(
            f"Unable to load NSE stock directory: {error}"
        )

        return

    if stock_master is None or stock_master.empty:

        st.warning("No NSE stocks are available.")
        return

    st.subheader("NSE Equity Universe")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Listed Equity Records",
        f"{len(stock_master):,}"
    )

    col2.metric("Exchange", "NSE")

    col3.metric("Currency", "INR (₹)")

    st.divider()

    # ------------------------------------------------------
    # Stock search
    # ------------------------------------------------------

    st.subheader("Search and Filter NSE Stocks")

    search_text = st.text_input(
        "Company name or stock symbol",
        placeholder="Example: RELIANCE, TCS, Infosys..."
    )

    try:

        if search_text.strip():

            filtered_stocks = search_nse_stocks(
                search_text,
                limit=100
            )

        else:

            filtered_stocks = stock_master.head(100).copy()

    except Exception as error:

        st.error(f"Stock search failed: {error}")
        return

    if not filtered_stocks.empty:

        display_columns = [
            column
            for column in [
                "SYMBOL",
                "COMPANY_NAME",
                "YAHOO_TICKER",
                "EXCHANGE"
            ]
            if column in filtered_stocks.columns
        ]

        st.caption(
            f"{len(filtered_stocks)} matching records displayed."
        )

        st.dataframe(
            filtered_stocks[display_columns],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No matching NSE stocks found.")

    st.divider()

    # ------------------------------------------------------
    # Select stock and timeframe
    # ------------------------------------------------------

    st.subheader("Individual Stock Analysis")

    stock_options = (
        stock_master["SYMBOL"]
        .dropna()
        .astype(str)
        .sort_values()
        .unique()
        .tolist()
    )

    if not stock_options:

        st.warning("No stock symbols are available.")
        return

    default_symbol = (
        "RELIANCE"
        if "RELIANCE" in stock_options
        else stock_options[0]
    )

    selected_symbol = st.selectbox(
        "Select an NSE stock",
        stock_options,
        index=stock_options.index(default_symbol)
    )

    timeframe_col, period_col = st.columns(2)

    with timeframe_col:

        selected_timeframe = st.selectbox(
            "Chart Timeframe",
            list(TIMEFRAME_CONFIG.keys()),
            index=5,
            key="nse_chart_timeframe"
        )

    settings = TIMEFRAME_CONFIG[selected_timeframe]

    with period_col:

        period = st.selectbox(
            "Historical Data Range",
            settings["periods"],
            index=settings["periods"].index(
                settings["default"]
            ),
            key="nse_chart_period"
        )

    selected_interval = settings["interval"]

    load_button = st.button(
        "Load Advanced Stock Analysis",
        use_container_width=True,
        type="primary"
    )

    if load_button:

        try:

            with st.spinner(
                f"Fetching {selected_symbol} {selected_timeframe} data..."
            ):

                raw_history = get_stock_history(
                    selected_symbol,
                    period=period,
                    interval=selected_interval
                )

                latest = get_latest_stock_price(
                    selected_symbol
                )

                if raw_history is None or raw_history.empty:

                    st.error(
                        "No historical data was returned. "
                        "The selected interval may not be available."
                    )

                    return

                history = calculate_indicators(
                    raw_history,
                    interval=selected_interval
                )

                st.session_state["screener_history"] = history
                st.session_state["screener_latest"] = latest
                st.session_state["screener_symbol"] = selected_symbol
                st.session_state["screener_period"] = period
                st.session_state["screener_timeframe"] = selected_timeframe
                st.session_state["screener_interval"] = selected_interval

        except Exception as error:

            st.error(
                f"Unable to load {selected_symbol}: {error}"
            )

    # ------------------------------------------------------
    # Verify loaded selection
    # ------------------------------------------------------

    matching_data = (
        "screener_history" in st.session_state
        and st.session_state.get("screener_symbol") == selected_symbol
        and st.session_state.get("screener_period") == period
        and st.session_state.get("screener_timeframe") == selected_timeframe
        and st.session_state.get("screener_interval") == selected_interval
    )

    if not matching_data:

        st.info(
            "Select a stock, timeframe and historical range, "
            "then click Load Advanced Stock Analysis."
        )

    else:

        history = st.session_state[
            "screener_history"
        ].copy()

        latest = st.session_state.get(
            "screener_latest"
        )

        if history.empty:

            st.warning("Historical data is unavailable.")
            return

        st.divider()

        st.subheader(
            f"{selected_symbol} — Market Analysis"
        )

        st.caption(
            f"Selected timeframe: {selected_timeframe} | "
            f"Historical range: {period}"
        )

        # --------------------------------------------------
        # Price metrics
        # --------------------------------------------------

        latest_close = safe_float(
            history["Close"].iloc[-1]
        )

        previous_close = (
            safe_float(history["Close"].iloc[-2])
            if len(history) >= 2
            else latest_close
        )

        daily_change = latest_close - previous_close

        daily_change_percent = (
            daily_change / previous_close * 100
            if previous_close != 0
            else 0
        )

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Latest Available Close",
            format_inr(latest_close)
        )

        metric2.metric(
            "Previous Candle Change",
            format_inr(daily_change),
            f"{daily_change_percent:+.2f}%"
        )

        metric3.metric(
            "Period High",
            format_inr(history["High"].max())
        )

        metric4.metric(
            "Period Low",
            format_inr(history["Low"].min())
        )

        st.caption(
            f"Latest historical candle: "
            f"{history['Date'].iloc[-1]}"
        )

        # --------------------------------------------------
        # Indicator snapshot
        # --------------------------------------------------

        st.subheader("Technical Indicator Snapshot")

        latest_row = history.iloc[-1]

        snapshot = [
            ("EMA 20", latest_row["EMA_20"]),
            ("EMA 50", latest_row["EMA_50"]),
            ("EMA 200", latest_row["EMA_200"]),
            ("RSI 14", latest_row["RSI_14"]),
            ("MACD", latest_row["MACD"])
        ]

        indicator_columns = st.columns(5)

        for column, (label, value) in zip(
            indicator_columns,
            snapshot
        ):

            formatted = (
                f"{value:.2f}"
                if pd.notna(value)
                else "Insufficient data"
            )

            column.metric(label, formatted)

        rsi = latest_row["RSI_14"]

        if pd.notna(rsi):

            if rsi >= 70:

                st.warning(
                    "RSI is at or above 70: commonly considered "
                    "an overbought reading."
                )

            elif rsi <= 30:

                st.warning(
                    "RSI is at or below 30: commonly considered "
                    "an oversold reading."
                )

            else:

                st.info(
                    "RSI is currently between 30 and 70."
                )

        # --------------------------------------------------
        # Advanced chart
        # --------------------------------------------------

        st.divider()

        render_advanced_chart(
            history,
            selected_symbol
        )

        # --------------------------------------------------
        # 52-week analysis for daily or longer timeframes
        # --------------------------------------------------

        st.divider()

        st.subheader("52-Week Price Analysis")

        cutoff_date = (
            history["Date"].max()
            - pd.Timedelta(days=365)
        )

        one_year_data = history[
            history["Date"] >= cutoff_date
        ]

        if (
            not one_year_data.empty
            and (
                one_year_data["Date"].max()
                - one_year_data["Date"].min()
            ).days >= 350
        ):

            high_52 = float(one_year_data["High"].max())
            low_52 = float(one_year_data["Low"].min())

            distance_from_high = (
                latest_close / high_52 - 1
            ) * 100

            distance_from_low = (
                latest_close / low_52 - 1
            ) * 100

            a, b, c, d = st.columns(4)

            a.metric("52-Week High", format_inr(high_52))
            b.metric("52-Week Low", format_inr(low_52))

            c.metric(
                "Distance from High",
                f"{distance_from_high:.2f}%"
            )

            d.metric(
                "Distance from Low",
                f"{distance_from_low:.2f}%"
            )

        else:

            st.info(
                "A full 52-week historical period is not "
                "available for this selection."
            )

        # --------------------------------------------------
        # Historical data filtering
        # --------------------------------------------------

        st.divider()

        st.subheader("Historical Market Data")

        min_price = float(history["Close"].min())
        max_price = float(history["Close"].max())

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:

            lower_price = st.number_input(
                "Minimum closing price (₹)",
                min_value=0.0,
                max_value=max_price,
                value=min_price,
                step=1.0,
                key=f"lower_price_{selected_symbol}"
            )

        with filter_col2:

            upper_price = st.number_input(
                "Maximum closing price (₹)",
                min_value=0.0,
                max_value=max_price,
                value=max_price,
                step=1.0,
                key=f"upper_price_{selected_symbol}"
            )

        if lower_price > upper_price:

            st.warning(
                "Minimum price cannot exceed maximum price."
            )

            filtered_history = history.iloc[0:0].copy()

        else:

            filtered_history = history[
                (history["Close"] >= lower_price)
                & (history["Close"] <= upper_price)
            ].copy()

        st.caption(
            f"{len(filtered_history)} records match the "
            "selected closing-price range."
        )

        display_history = filtered_history.copy()

        currency_columns = [
            "Open", "High", "Low", "Close",
            "SMA_20", "SMA_50", "SMA_200",
            "EMA_20", "EMA_50", "EMA_200",
            "VWAP", "BB_UPPER", "BB_LOWER"
        ]

        for column in currency_columns:

            if column in display_history.columns:

                display_history[column] = display_history[column].map(
                    lambda value: (
                        format_inr(value)
                        if pd.notna(value)
                        else "—"
                    )
                )

        numeric_columns = [
            "RSI_14",
            "Daily_Return",
            "MACD",
            "MACD_SIGNAL",
            "MACD_HIST"
        ]

        for column in numeric_columns:

            if column in display_history.columns:

                display_history[column] = (
                    display_history[column].round(2)
                )

        st.dataframe(
            display_history.sort_values(
                "Date",
                ascending=False
            ).head(100),
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # Download data
        # --------------------------------------------------

        st.download_button(
            "Download Historical Data (CSV)",
            data=history.to_csv(
                index=False
            ).encode("utf-8"),
            file_name=(
                f"{selected_symbol}_{selected_interval}_"
                f"historical_data_INR.csv"
            ),
            mime="text/csv"
        )

        # --------------------------------------------------
        # Source information
        # --------------------------------------------------

        latest_date = (
            latest.get("date", "Not available")
            if isinstance(latest, dict)
            else "Not available"
        )

        retrieved_at = (
            latest.get("retrieved_at", "Not available")
            if isinstance(latest, dict)
            else "Not available"
        )

        st.caption(
            f"Source: Yahoo Finance | Currency: INR (₹) | "
            f"Price date: {latest_date} | "
            f"Retrieved: {retrieved_at}"
        )

    # ------------------------------------------------------
    # Data status
    # ------------------------------------------------------

    st.divider()

    try:

        status = get_market_data_status()

        st.caption(
            f"Stock directory source: "
            f"{status.get('source', 'Unknown')} | "
            f"Local stock master available: "
            f"{status.get('stock_master_available', False)}"
        )

    except Exception as error:

        st.warning(
            f"Market data status unavailable: {error}"
        )

    st.caption(
        "Market data may be delayed or unavailable. "
        "Intraday history availability and retention are "
        "subject to Yahoo Finance limitations. This is not "
        "a live broker-connected trading terminal."
    )
