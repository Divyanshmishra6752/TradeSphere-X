
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from core.market_data import get_stock_history

from ml_engine.market_regime import detect_market_regimes
from ml_engine.volatility_forecast import forecast_volatility
from ml_engine.stock_ranking import train_stock_ranking_model
from ml_engine.anomaly_detection import detect_market_anomalies
from ml_engine.feature_engineering import create_market_features
from ml_engine.model_evaluation import walk_forward_validation

from sklearn.ensemble import RandomForestRegressor


# ==========================================================
# CONFIGURATION
# ==========================================================

DEFAULT_SYMBOLS = [
    "RELIANCE",
    "TCS",
    "INFY",
    "HDFCBANK",
    "ICICIBANK",
]

TIME_PERIODS = {
    "1 Year": "1y",
    "2 Years": "2y",
    "3 Years": "3y",
    "5 Years": "5y",
}

# Volatility engine requires at least 2 days.
FORECAST_HORIZONS = [2, 3, 5, 10, 20]


# ==========================================================
# DATA LOADING
# ==========================================================

@st.cache_data(ttl=300, show_spinner=False)
def load_stock_data(symbol, period):
    return get_stock_history(
        symbol,
        period=period,
        interval="1d"
    )


@st.cache_data(ttl=300, show_spinner=False)
def load_universe_data(symbols, period):
    stock_data = {}

    for symbol in symbols:
        try:
            data = get_stock_history(
                symbol,
                period=period,
                interval="1d"
            )

            if data is not None and not data.empty:
                stock_data[symbol] = data

        except Exception:
            continue

    return stock_data


# ==========================================================
# DISPLAY HELPERS
# ==========================================================

def show_explanation(title, explanation):
    with st.expander(f"Understand: {title}"):
        st.write(explanation)


def show_feature_importance(data, title):
    if (
        data is None
        or not isinstance(data, pd.DataFrame)
        or data.empty
        or not {"Feature", "Importance"}.issubset(data.columns)
    ):
        st.info("Feature importance is not available for this analysis.")
        return

    importance = data.sort_values(
        "Importance",
        ascending=True
    )

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title=title,
        labels={
            "Importance": "Relative importance",
            "Feature": "Market factor"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================================
# MAIN PAGE
# ==========================================================

def render_ml_intelligence_page():

    # ------------------------------------------------------
    # PAGE STYLING
    # ------------------------------------------------------

    st.markdown(
        """
        <style>
        .ml-header {
            padding: 24px;
            border-radius: 14px;
            background: linear-gradient(110deg, #e7f3ff, #f8fbff);
            border: 1px solid #c9e2ff;
            margin-bottom: 18px;
        }

        .ml-header h2 {
            color: #123b65;
            margin-bottom: 8px;
        }

        .ml-header p {
            color: #42617f;
            margin-bottom: 0;
        }

        .ml-intro {
            background: #f5faff;
            border: 1px solid #d6e9fa;
            padding: 16px;
            border-radius: 12px;
            margin-bottom: 15px;
        }

        .ml-intro p {
            color: #36536f;
            margin-bottom: 0;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # HEADER
    # ------------------------------------------------------

    st.markdown(
        """
        <div class="ml-header">
            <h2>🤖 ML Intelligence Center</h2>
            <p>
                Understand market behaviour, identify unusual activity,
                estimate future risk and compare stocks using machine learning.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="ml-intro">
            <p>
                <b>What is this page?</b><br>
                This section uses historical stock market data to identify
                patterns. It helps you investigate market behaviour and
                understand possible risks. It does not guarantee future returns.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # ------------------------------------------------------
    # USER CONTROLS
    # ------------------------------------------------------

    st.subheader("Choose your research settings")

    control1, control2, control3 = st.columns(3)

    with control1:
        selected_symbol = st.text_input(
            "Stock symbol",
            value="RELIANCE",
            help="Enter an NSE stock symbol, for example RELIANCE, TCS or INFY."
        ).strip().upper()

    with control2:
        period_label = st.selectbox(
            "How much historical data?",
            list(TIME_PERIODS.keys()),
            index=3
        )

    with control3:
        forecast_horizon = st.selectbox(
            "Look ahead (trading days)",
            FORECAST_HORIZONS,
            index=2,
            help=(
                "For example, 5 means the model studies an outcome "
                "over the next five trading days."
            )
        )

    selected_period = TIME_PERIODS[period_label]

    with st.expander("Advanced model settings"):
        st.caption(
            "These settings affect how the algorithms group or identify "
            "unusual historical observations. Beginners can leave them unchanged."
        )

        advanced1, advanced2 = st.columns(2)

        with advanced1:
            regime_clusters = st.slider(
                "Number of market behaviour groups",
                min_value=2,
                max_value=5,
                value=3
            )

        with advanced2:
            anomaly_contamination = st.slider(
                "Expected unusual observations",
                min_value=0.01,
                max_value=0.10,
                value=0.03,
                step=0.01,
                format="%.2f"
            )

    if not selected_symbol:
        st.warning("Enter a valid NSE stock symbol to continue.")
        return

    # ------------------------------------------------------
    # LOAD DATA
    # ------------------------------------------------------

    try:
        with st.spinner(
            f"Loading historical data for {selected_symbol}..."
        ):
            stock_df = load_stock_data(
                selected_symbol,
                selected_period
            )

        if stock_df is None or stock_df.empty:
            st.error(
                "No historical data was found. Check the stock symbol "
                "or select a different historical period."
            )
            return

        if "Close" not in stock_df.columns:
            st.error("The downloaded data does not contain closing prices.")
            return

        stock_df = stock_df.copy()

        stock_df["Close"] = pd.to_numeric(
            stock_df["Close"],
            errors="coerce"
        )

        stock_df = stock_df.dropna(
            subset=["Close"]
        )

        if len(stock_df) < 30:
            st.error(
                "There is not enough historical data for analysis. "
                "Try a longer historical period."
            )
            return

    except Exception as error:
        st.error(f"Unable to load stock data: {error}")
        return

    # ------------------------------------------------------
    # STOCK OVERVIEW
    # ------------------------------------------------------

    latest_price = float(stock_df["Close"].iloc[-1])

    previous_price = (
        float(stock_df["Close"].iloc[-2])
        if len(stock_df) > 1
        else latest_price
    )

    price_change_pct = (
        ((latest_price - previous_price) / previous_price) * 100
        if previous_price != 0
        else 0
    )

    st.divider()

    st.subheader(f"{selected_symbol} — Stock Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Latest closing price",
        f"₹{latest_price:,.2f}",
        f"{price_change_pct:+.2f}%"
    )

    col2.metric(
        "Historical trading days",
        f"{len(stock_df):,}"
    )

    col3.metric(
        "Historical period",
        period_label
    )

    col4.metric(
        "Analysis horizon",
        f"{forecast_horizon} days"
    )

    st.caption(
        "Prices are historical market data, not necessarily live prices. "
        "The latest available observation may be delayed."
    )

    # ------------------------------------------------------
    # STOCK PRICE CHART
    # ------------------------------------------------------

    with st.expander("View historical stock price"):
        price_fig = px.line(
            stock_df,
            x="Date" if "Date" in stock_df.columns else stock_df.index,
            y="Close",
            title=f"{selected_symbol} Historical Closing Price",
            labels={
                "Close": "Closing price (₹)",
                "Date": "Date"
            }
        )

        st.plotly_chart(
            price_fig,
            use_container_width=True
        )

    st.divider()

    # ------------------------------------------------------
    # MAIN ANALYSIS TABS
    # ------------------------------------------------------

    tabs = st.tabs([
        "Market Behaviour",
        "Future Risk",
        "Compare Stocks",
        "Unusual Activity",
        "Model Reliability"
    ])

    # ======================================================
    # TAB 1 — MARKET BEHAVIOUR
    # ======================================================

    with tabs[0]:

        st.subheader("How has this stock been behaving?")

        st.write(
            "The model groups historical market conditions that look "
            "similar to each other. This helps you study different types "
            "of market behaviour."
        )

        show_explanation(
            "Market behaviour groups",
            """
            Imagine a stock that sometimes moves steadily, sometimes
            experiences large price swings, and sometimes stays relatively
            quiet.

            Machine learning can group similar historical observations
            together. These groups are called market regimes.

            The algorithm does not automatically know which group is
            bullish or bearish. You must interpret the actual market data
            behind each group.
            """
        )

        if st.button(
            "Analyse Market Behaviour",
            key="run_regime"
        ):

            with st.spinner("Studying historical market behaviour..."):

                try:
                    result = detect_market_regimes(
                        stock_df,
                        n_clusters=regime_clusters
                    )

                    regime_data = result["data"]
                    summary = result["regime_summary"]

                    counts = (
                        regime_data["Regime"]
                        .value_counts()
                        .sort_index()
                    )

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Different behaviour groups found",
                        len(counts)
                    )

                    c2.metric(
                        "Historical observations studied",
                        len(regime_data)
                    )

                    st.markdown("### How frequently did each behaviour occur?")

                    distribution = pd.DataFrame({
                        "Market behaviour group": counts.index.astype(str),
                        "Number of days": counts.values
                    })

                    fig = px.bar(
                        distribution,
                        x="Market behaviour group",
                        y="Number of days",
                        title="Frequency of Historical Market Behaviour"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.markdown("### When did these behaviours occur?")

                    fig = px.scatter(
                        regime_data,
                        x="Date",
                        y="Close",
                        color="Regime",
                        title="Stock Price Across Different Behaviour Groups",
                        labels={
                            "Close": "Closing price (₹)",
                            "Regime": "Behaviour group"
                        }
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.markdown("### Understand each group")

                    st.dataframe(
                        summary,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.info(
                        "Compare the characteristics of each group. "
                        "A group with higher volatility, for example, "
                        "represents a period of larger price swings. "
                        "The group number itself does not indicate whether "
                        "the stock is a buy or sell."
                    )

                except Exception as error:
                    st.error(
                        f"Market behaviour analysis failed: {error}"
                    )

    # ======================================================
    # TAB 2 — FUTURE RISK
    # ======================================================

    with tabs[1]:

        st.subheader("How much price movement might lie ahead?")

        st.write(
            "This model studies historical price movements and estimates "
            "how volatile the stock could be over your selected horizon."
        )

        show_explanation(
            "Volatility",
            """
            Volatility describes how much a stock's price moves.

            Higher volatility means larger price fluctuations.
            Lower volatility means relatively smaller fluctuations.

            Volatility does not tell you whether the price will go up
            or down. It is a measure of uncertainty and risk.
            """
        )

        if st.button(
            "Estimate Future Volatility",
            key="run_volatility"
        ):

            with st.spinner("Training the volatility model..."):

                try:
                    result = forecast_volatility(
                        stock_df,
                        forecast_horizon=forecast_horizon
                    )

                    forecast = result["latest_forecast"]
                    metrics = result["metrics"]

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Estimated future volatility",
                        f"{forecast:.2f}%"
                    )

                    c2.metric(
                        "Average prediction error (MAE)",
                        f"{metrics.get('MAE', np.nan):.4f}"
                    )

                    c3.metric(
                        "Large-error-sensitive score (RMSE)",
                        f"{metrics.get('RMSE', np.nan):.4f}"
                    )

                    st.markdown("### What does this result tell you?")

                    st.info(
                        f"The model estimates annualised volatility of "
                        f"{forecast:.2f}% for the selected forecast period. "
                        "This is a risk estimate, not a price target."
                    )

                    st.markdown("### How accurate was the model historically?")

                    st.write(
                        "MAE and RMSE measure how far the model's historical "
                        "estimates were from the observed outcomes. Lower "
                        "errors generally indicate better predictions."
                    )

                    st.json(metrics)

                    st.markdown("### Which factors influenced the model?")

                    show_feature_importance(
                        result.get("feature_importance"),
                        "Factors Used by the Volatility Model"
                    )

                    st.markdown("### Historical test predictions")

                    predictions = result["predictions"]

                    st.dataframe(
                        predictions.tail(30),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.warning(
                        "A volatility estimate cannot predict the exact "
                        "future price or guarantee how much the stock will move."
                    )

                except Exception as error:
                    st.error(
                        f"Volatility analysis failed: {error}"
                    )

    # ======================================================
    # TAB 3 — STOCK COMPARISON
    # ======================================================

    with tabs[2]:

        st.subheader("Which stocks look stronger in the model?")

        st.write(
            "Compare multiple NSE stocks using historical market data "
            "and a machine learning model that estimates future returns."
        )

        show_explanation(
            "ML stock ranking",
            """
            The model studies historical price, momentum, volatility,
            trading activity and other market features.

            It learns relationships between these features and subsequent
            stock returns. It then estimates returns for the test period
            and ranks the selected stocks.

            A higher model estimate does not mean that a stock will
            definitely outperform another stock.
            """
        )

        ranking_symbols = st.multiselect(
            "Choose stocks to compare",
            options=sorted(
                set(DEFAULT_SYMBOLS + [selected_symbol])
            ),
            default=DEFAULT_SYMBOLS,
            key="ranking_symbols"
        )

        st.caption(
            "Choose at least two stocks. The selected stocks are compared "
            "using the same forecast horizon."
        )

        if len(ranking_symbols) < 2:
            st.info("Select at least two stocks to begin the comparison.")

        elif st.button(
            "Compare Selected Stocks",
            key="run_ranking"
        ):

            with st.spinner(
                "Downloading stock data and training the ranking model..."
            ):

                try:
                    stock_data = load_universe_data(
                        tuple(ranking_symbols),
                        selected_period
                    )

                    if len(stock_data) < 2:
                        st.error(
                            "At least two stocks need valid historical data."
                        )

                    else:
                        result = train_stock_ranking_model(
                            stock_data,
                            forecast_horizon=forecast_horizon
                        )

                        rankings = result["rankings"]

                        st.markdown("### Model-based stock comparison")

                        st.dataframe(
                            rankings,
                            use_container_width=True,
                            hide_index=True
                        )

                        if (
                            "Ticker" in rankings.columns
                            and "Predicted_Return" in rankings.columns
                        ):

                            fig = px.bar(
                                rankings,
                                x="Ticker",
                                y="Predicted_Return",
                                title="Estimated Future Returns",
                                labels={
                                    "Ticker": "Stock",
                                    "Predicted_Return": "Estimated return"
                                }
                            )

                            st.plotly_chart(
                                fig,
                                use_container_width=True
                            )

                        st.markdown("### How did the model perform?")

                        st.write(
                            "These metrics describe how well the model "
                            "estimated returns on historical test data. "
                            "They do not measure guaranteed investment returns."
                        )

                        st.json(result["metrics"])

                        st.markdown("### What influenced the comparison?")

                        show_feature_importance(
                            result.get("feature_importance"),
                            "Factors Influencing Stock Estimates"
                        )

                        st.warning(
                            "This is a research comparison, not a buy/sell "
                            "recommendation. Consider valuation, business "
                            "quality, financial results, liquidity and risk "
                            "before making an investment decision."
                        )

                except Exception as error:
                    st.error(
                        f"Stock comparison failed: {error}"
                    )

    # ======================================================
    # TAB 4 — UNUSUAL ACTIVITY
    # ======================================================

    with tabs[3]:

        st.subheader("Has anything unusual happened in this stock?")

        st.write(
            "This model searches for historical observations where price, "
            "volume or volatility behaved differently from normal patterns."
        )

        show_explanation(
            "Anomaly detection",
            """
            Imagine a stock that normally moves within a relatively
            consistent range, but suddenly experiences an unusually
            large movement or unusual trading activity.

            An anomaly detection model can flag such observations
            for further investigation.

            An unusual observation is not proof of fraud, manipulation
            or insider trading. It only means the observation looks
            statistically different from the rest of the data.
            """
        )

        if st.button(
            "Scan for Unusual Activity",
            key="run_anomaly"
        ):

            with st.spinner("Examining historical market observations..."):

                try:
                    result = detect_market_anomalies(
                        stock_df,
                        contamination=anomaly_contamination
                    )

                    anomaly_data = result["data"]
                    anomaly_records = result["anomalies"]
                    summary = result["summary"]

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Unusual observations",
                        summary["total_anomalies"]
                    )

                    c2.metric(
                        "Share of observations",
                        f"{summary['anomaly_percentage']:.2f}%"
                    )

                    c3.metric(
                        "Total observations",
                        summary["total_observations"]
                    )

                    st.markdown("### Where did unusual activity occur?")

                    normal_data = anomaly_data[
                        anomaly_data["Anomaly"] == 1
                    ]

                    unusual_data = anomaly_data[
                        anomaly_data["Anomaly"] == -1
                    ]

                    fig = go.Figure()

                    fig.add_trace(
                        go.Scatter(
                            x=normal_data["Date"],
                            y=normal_data["Close"],
                            mode="lines",
                            name="Usual observations"
                        )
                    )

                    fig.add_trace(
                        go.Scatter(
                            x=unusual_data["Date"],
                            y=unusual_data["Close"],
                            mode="markers",
                            name="Flagged observations",
                            marker=dict(
                                size=9,
                                symbol="x"
                            )
                        )
                    )

                    fig.update_layout(
                        title="Historical Price and Flagged Observations",
                        xaxis_title="Date",
                        yaxis_title="Closing price (₹)"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.markdown("### Observations that need attention")

                    if (
                        anomaly_records is not None
                        and not anomaly_records.empty
                    ):
                        st.dataframe(
                            anomaly_records,
                            use_container_width=True,
                            hide_index=True
                        )
                    else:
                        st.info(
                            "No unusual observations were returned."
                        )

                    st.markdown("### How unusual observations were classified")

                    st.dataframe(
                        summary["severity_summary"],
                        use_container_width=True,
                        hide_index=True
                    )

                    st.info(
                        "Use these dates as starting points for further "
                        "research. Check company announcements, financial "
                        "results and relevant market news before drawing "
                        "any conclusions."
                    )

                except Exception as error:
                    st.error(
                        f"Unusual activity analysis failed: {error}"
                    )

    # ======================================================
    # TAB 5 — MODEL RELIABILITY
    # ======================================================

    with tabs[4]:

        st.subheader("Can we trust the model's historical performance?")

        st.write(
            "Before using a machine learning model for research, "
            "we need to test how it performs on historical data "
            "that it was not trained on."
        )

        show_explanation(
            "Walk-forward validation",
            """
            A common mistake in financial machine learning is to train
            a model using future information.

            Walk-forward validation avoids randomly mixing past and
            future observations.

            Instead, the model trains on earlier observations and
            tests on later observations. The training window then moves
            forward and the experiment is repeated.

            This gives a more realistic view of how a model might
            behave when analysing new market data.
            """
        )

        if st.button(
            "Test Model Reliability",
            key="run_validation"
        ):

            with st.spinner(
                "Preparing historical data and testing the model..."
            ):

                try:
                    feature_data = create_market_features(
                        stock_df,
                        include_target=True,
                        target_horizon=forecast_horizon
                    )

                    feature_columns = [
                        "Daily_Return",
                        "Volatility_5",
                        "Volatility_10",
                        "Volatility_20",
                        "RSI_14",
                        "Momentum_5",
                        "Momentum_10",
                        "Momentum_20",
                        "ATR_Percentage",
                        "Volume_Ratio",
                        "BB_Width",
                        "Price_to_SMA20",
                        "SMA20_to_SMA50",
                    ]

                    validation_columns = (
                        ["Date"]
                        + feature_columns
                        + ["Future_Return"]
                    )

                    validation_data = (
                        feature_data[validation_columns]
                        .replace([np.inf, -np.inf], np.nan)
                        .dropna()
                        .reset_index(drop=True)
                    )

                    if len(validation_data) < 100:
                        st.error(
                            "Not enough usable observations for this "
                            "validation experiment. Try a longer historical period."
                        )

                    else:
                        validation_model = RandomForestRegressor(
                            n_estimators=200,
                            max_depth=8,
                            min_samples_split=10,
                            min_samples_leaf=5,
                            random_state=42,
                            n_jobs=-1
                        )

                        result = walk_forward_validation(
                            data=validation_data,
                            feature_columns=feature_columns,
                            target_column="Future_Return",
                            model=validation_model,
                            n_splits=5,
                            min_train_size=0.50,
                            target_horizon=forecast_horizon
                        )

                        metrics = result["overall_metrics"]

                        c1, c2, c3 = st.columns(3)

                        c1.metric(
                            "Average prediction error",
                            f"{metrics.get('MAE', np.nan):.4f}"
                        )

                        c2.metric(
                            "Large-error-sensitive score",
                            f"{metrics.get('RMSE', np.nan):.4f}"
                        )

                        c3.metric(
                            "R² score",
                            f"{metrics.get('R2', np.nan):.4f}"
                        )

                        st.markdown("### What do these scores mean?")

                        st.write(
                            "**MAE:** The average absolute difference "
                            "between actual and predicted returns. Lower is better."
                        )

                        st.write(
                            "**RMSE:** Similar to MAE, but it penalises "
                            "larger prediction errors more heavily. Lower is better."
                        )

                        st.write(
                            "**R²:** Shows how much of the variation in "
                            "the target the model explains relative to a "
                            "simple average-based baseline. A negative "
                            "value means the model performed worse than "
                            "that baseline on the tested data."
                        )

                        st.markdown("### Performance across different tests")

                        st.dataframe(
                            result["fold_metrics"],
                            use_container_width=True,
                            hide_index=True
                        )

                        prediction_data = result["predictions"]

                        st.markdown("### Actual returns vs model estimates")

                        fig = go.Figure()

                        fig.add_trace(
                            go.Scatter(
                                x=prediction_data["Date"],
                                y=prediction_data["Actual"],
                                mode="lines",
                                name="Actual return"
                            )
                        )

                        fig.add_trace(
                            go.Scatter(
                                x=prediction_data["Date"],
                                y=prediction_data["Predicted"],
                                mode="lines",
                                name="Model estimate"
                            )
                        )

                        fig.update_layout(
                            title="Historical Actual and Predicted Returns",
                            xaxis_title="Date",
                            yaxis_title="Future return"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        st.markdown("### Recent validation results")

                        st.dataframe(
                            prediction_data.tail(30),
                            use_container_width=True,
                            hide_index=True
                        )

                        st.success(
                            f"The model completed "
                            f"{result['n_splits']} chronological validation tests."
                        )

                        st.warning(
                            "Good historical scores do not prove that a "
                            "model will make profitable trades. Further "
                            "testing must account for transaction costs, "
                            "slippage, changing market conditions and "
                            "performance on genuinely unseen data."
                        )

                except Exception as error:
                    st.error(
                        f"Model reliability testing failed: {error}"
                    )

    # ------------------------------------------------------
    # FOOTER
    # ------------------------------------------------------

    st.divider()

    st.caption(
        "TradeSphere X | Machine Learning Research"
    )

    st.caption(
        "All model outputs are estimates based on historical data. "
        "They are intended for financial research and education, "
        "not as guaranteed predictions or investment advice."
    )
