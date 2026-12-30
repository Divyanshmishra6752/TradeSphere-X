
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from core.advanced_strategy_engine import (
    calculate_advanced_indicators,
    run_advanced_backtest
)

from core.strategy_robustness_engine import (
    run_in_sample_out_sample_test,
    run_walk_forward_analysis,
    run_parameter_sensitivity,
    generate_robustness_summary
)

from core.strategy_monte_carlo_engine import (
    generate_strategy_monte_carlo_report
)


# ==========================================================
# 1. FORMATTING
# ==========================================================

def format_inr(value):

    if value is None or pd.isna(value):
        return "N/A"

    return f"₹{value:,.2f}"


# ==========================================================
# 2. CONDITION BUILDER
# ==========================================================

def build_condition(prefix, index, indicator_options):

    st.markdown(f"**Condition {index + 1}**")

    col1, col2, col3 = st.columns(3)

    with col1:

        left = st.selectbox(
            "Indicator",
            indicator_options,
            key=f"{prefix}_left_{index}"
        )

    with col2:

        operator = st.selectbox(
            "Operator",
            [
                "greater_than",
                "less_than",
                "greater_equal",
                "less_equal",
                "crosses_above",
                "crosses_below"
            ],
            format_func=lambda x: {
                "greater_than": "Greater than",
                "less_than": "Less than",
                "greater_equal": "Greater than or equal",
                "less_equal": "Less than or equal",
                "crosses_above": "Crosses above",
                "crosses_below": "Crosses below"
            }[x],
            key=f"{prefix}_operator_{index}"
        )

    with col3:

        right_type = st.selectbox(
            "Compare with",
            ["Indicator", "Fixed value"],
            key=f"{prefix}_right_type_{index}"
        )

        if right_type == "Indicator":

            right = st.selectbox(
                "Comparison indicator",
                indicator_options,
                key=f"{prefix}_right_indicator_{index}"
            )

        else:

            right = st.number_input(
                "Comparison value",
                value=30.0,
                key=f"{prefix}_right_value_{index}"
            )

    return {
        "left": left,
        "operator": operator,
        "right": right
    }


# ==========================================================
# 3. BUILD STRATEGY CONFIGURATION
# ==========================================================

def build_strategy_config(
    entry_conditions,
    exit_conditions,
    initial_capital,
    stop_loss,
    take_profit,
    transaction_cost,
    position_sizing,
    risk_per_trade,
    allocation_pct,
    entry_logic,
    exit_logic,
    sma_fast,
    sma_slow,
    ema_period,
    rsi_period,
    macd_fast,
    macd_slow,
    macd_signal
):

    return {
        "entry_conditions": entry_conditions,
        "exit_conditions": exit_conditions,
        "initial_capital": float(initial_capital),
        "stop_loss_pct": float(stop_loss),
        "take_profit_pct": float(take_profit),
        "transaction_cost_pct": float(transaction_cost),
        "position_sizing": position_sizing,
        "risk_per_trade_pct": float(risk_per_trade),
        "allocation_pct": float(allocation_pct),
        "entry_logic": entry_logic,
        "exit_logic": exit_logic,
        "sma_periods": [
            int(sma_fast),
            int(sma_slow)
        ],
        "ema_periods": [int(ema_period)],
        "rsi_period": int(rsi_period),
        "macd_fast": int(macd_fast),
        "macd_slow": int(macd_slow),
        "macd_signal": int(macd_signal)
    }


# ==========================================================
# 4. ROBUSTNESS REPORT DISPLAY
# ==========================================================

def display_robustness_report(report):

    st.subheader("Robustness Assessment")

    score = report["robustness_score"]
    classification = report["classification"]

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Robustness Score",
            f"{score}/100"
        )

        st.progress(score / 100)

    with col2:

        st.metric(
            "Consistency Classification",
            classification
        )

    st.markdown("**Research observations**")

    for observation in report["observations"]:
        st.write(f"• {observation}")

    degradation = report["return_degradation_pct"]

    if degradation is not None:

        st.metric(
            "Return Degradation",
            f"{degradation:.2f}%"
        )

    st.warning(report["warning"])


# ==========================================================
# 5. STRATEGY ROBUSTNESS INTERFACE
# ==========================================================

def render_strategy_robustness(
    symbol,
    data,
    strategy_config
):

    st.divider()

    st.header("Strategy Robustness & Validation")

    st.caption(
        "Evaluate how consistently your strategy performs "
        "across different historical periods and parameter settings."
    )

    st.info(
        "These are historical research tests. A high robustness "
        "score does not guarantee future profitability."
    )

    # ------------------------------------------------------
    # DATA INFORMATION
    # ------------------------------------------------------

    st.subheader("1. Historical Data Overview")

    total_rows = len(data)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Available Observations",
        total_rows
    )

    col2.metric(
        "First Date",
        str(data.index[0].date())
    )

    col3.metric(
        "Last Date",
        str(data.index[-1].date())
    )

    if total_rows < 60:

        st.warning(
            "At least 60 historical observations are required "
            "for robustness testing. Select a longer historical period."
        )

        return

    # ------------------------------------------------------
    # VALIDATION SETTINGS
    # ------------------------------------------------------

    st.subheader("2. Validation Settings")

    in_sample_pct = st.slider(
        "In-sample training period (%)",
        min_value=50,
        max_value=90,
        value=70,
        step=5,
        key=f"robustness_in_sample_{symbol}"
    )

    st.caption(
        f"The first {in_sample_pct}% of observations will be "
        "used for in-sample testing. The remaining observations "
        "will be reserved for out-of-sample testing."
    )

    # ------------------------------------------------------
    # RUN VALIDATION
    # ------------------------------------------------------

    if st.button(
        "Run Robustness Validation",
        type="primary",
        use_container_width=True,
        key=f"run_robustness_{symbol}"
    ):

        try:

            with st.spinner(
                "Running in-sample, out-of-sample and walk-forward tests..."
            ):

                comparison_result = (
                    run_in_sample_out_sample_test(
                        data=data,
                        strategy_config=strategy_config,
                        in_sample_pct=in_sample_pct
                    )
                )

                walk_forward_result = (
                    run_walk_forward_analysis(
                        data=data,
                        strategy_config=strategy_config,
                        train_pct=60,
                        test_pct=20,
                        step_pct=20
                    )
                )

                sensitivity_result = (
                    run_parameter_sensitivity(
                        data=data,
                        strategy_config=strategy_config,
                        parameter_name="macd_signal",
                        parameter_values=[5, 7, 9, 11, 13]
                    )
                )

                robustness_report = (
                    generate_robustness_summary(
                        comparison_result["in_sample"],
                        comparison_result["out_of_sample"],
                        walk_forward_result
                    )
                )

                st.session_state[
                    "strategy_robustness_result"
                ] = {
                    "comparison": comparison_result,
                    "walk_forward": walk_forward_result,
                    "sensitivity": sensitivity_result,
                    "report": robustness_report,
                    "symbol": symbol
                }

        except Exception as error:

            st.error(
                f"Robustness validation failed: {error}"
            )

            st.session_state.pop(
                "strategy_robustness_result",
                None
            )

    # ------------------------------------------------------
    # DISPLAY SAVED RESULTS
    # ------------------------------------------------------

    saved_result = st.session_state.get(
        "strategy_robustness_result"
    )

    if (
        not saved_result
        or saved_result.get("symbol") != symbol
    ):
        return

    comparison_result = saved_result["comparison"]
    walk_forward_result = saved_result["walk_forward"]
    sensitivity_result = saved_result["sensitivity"]
    robustness_report = saved_result["report"]

    st.divider()

    # ------------------------------------------------------
    # IN-SAMPLE / OUT-OF-SAMPLE
    # ------------------------------------------------------

    st.subheader("3. In-Sample vs Out-of-Sample Performance")

    comparison_table = comparison_result["comparison"]

    st.dataframe(
        comparison_table,
        use_container_width=True,
        hide_index=True
    )

    in_metrics = comparison_result["in_sample"]["metrics"]
    out_metrics = comparison_result["out_of_sample"]["metrics"]

    comparison_chart = go.Figure()

    comparison_chart.add_trace(
        go.Bar(
            x=["In-Sample", "Out-of-Sample"],
            y=[
                in_metrics["total_return_pct"],
                out_metrics["total_return_pct"]
            ],
            name="Strategy Return (%)"
        )
    )

    comparison_chart.update_layout(
        template="plotly_white",
        height=350,
        title="Historical Return Comparison",
        yaxis_title="Return (%)",
        xaxis_title="Testing Period"
    )

    st.plotly_chart(
        comparison_chart,
        use_container_width=True
    )

    st.caption(
        "Out-of-sample results are more informative when the "
        "strategy parameters were fixed before evaluating that period."
    )

    # ------------------------------------------------------
    # WALK-FORWARD RESULTS
    # ------------------------------------------------------

    st.divider()

    st.subheader("4. Walk-Forward Analysis")

    st.caption(
        "The strategy is evaluated across successive historical "
        "test windows using fixed parameters. Training observations "
        "are shown for context; this version does not optimize "
        "parameters inside each training window."
    )

    wf_col1, wf_col2, wf_col3 = st.columns(3)

    wf_col1.metric(
        "Testing Windows",
        walk_forward_result["total_windows"]
    )

    wf_col2.metric(
        "Average Window Return",
        f'{walk_forward_result["average_return_pct"]:.2f}%'
    )

    wf_col3.metric(
        "Positive Windows",
        f'{walk_forward_result["positive_window_pct"]:.1f}%'
    )

    st.dataframe(
        walk_forward_result["windows"],
        use_container_width=True,
        hide_index=True
    )

    wf_chart = go.Figure()

    wf_chart.add_trace(
        go.Bar(
            x=walk_forward_result["windows"]["Window"],
            y=walk_forward_result["windows"]["Return (%)"],
            name="Window Return"
        )
    )

    wf_chart.add_hline(
        y=0,
        line_dash="dash",
        line_color="gray"
    )

    wf_chart.update_layout(
        template="plotly_white",
        height=350,
        title="Walk-Forward Window Returns",
        xaxis_title="Testing Window",
        yaxis_title="Return (%)"
    )

    st.plotly_chart(
        wf_chart,
        use_container_width=True
    )

    # ------------------------------------------------------
    # PARAMETER SENSITIVITY
    # ------------------------------------------------------

    st.divider()

    st.subheader("5. Parameter Sensitivity Analysis")

    st.caption(
        "Compare the strategy's historical performance when "
        "the MACD signal period is changed. All other settings "
        "remain unchanged."
    )

    st.dataframe(
        sensitivity_result,
        use_container_width=True,
        hide_index=True
    )

    valid_sensitivity = sensitivity_result.dropna(
        subset=["Return (%)"]
    )

    if not valid_sensitivity.empty:

        sensitivity_chart = go.Figure()

        sensitivity_chart.add_trace(
            go.Scatter(
                x=valid_sensitivity["Value"],
                y=valid_sensitivity["Return (%)"],
                mode="lines+markers",
                name="Strategy Return"
            )
        )

        sensitivity_chart.update_layout(
            template="plotly_white",
            height=350,
            title="MACD Signal Period Sensitivity",
            xaxis_title="MACD Signal Period",
            yaxis_title="Return (%)"
        )

        st.plotly_chart(
            sensitivity_chart,
            use_container_width=True
        )

    st.caption(
        "A strategy that performs reasonably across nearby parameter "
        "values may be less dependent on one finely tuned setting. "
        "This is only one diagnostic and does not establish robustness."
    )

    # ------------------------------------------------------
    # ROBUSTNESS SUMMARY
    # ------------------------------------------------------

    st.divider()

    st.subheader("6. Overall Robustness Report")

    display_robustness_report(
        robustness_report
    )

    # ------------------------------------------------------
    # EXPORT
    # ------------------------------------------------------

    st.divider()

    st.subheader("7. Download Validation Results")

    report_csv = comparison_table.to_csv(
        index=False
    ).encode("utf-8")

    walk_forward_csv = walk_forward_result[
        "windows"
    ].to_csv(
        index=False
    ).encode("utf-8")

    sensitivity_csv = sensitivity_result.to_csv(
        index=False
    ).encode("utf-8")

    export_col1, export_col2, export_col3 = st.columns(3)

    with export_col1:

        st.download_button(
            "Download Period Comparison",
            data=report_csv,
            file_name=f"{symbol}_period_comparison.csv",
            mime="text/csv",
            use_container_width=True
        )

    with export_col2:

        st.download_button(
            "Download Walk-Forward Results",
            data=walk_forward_csv,
            file_name=f"{symbol}_walk_forward.csv",
            mime="text/csv",
            use_container_width=True
        )

    with export_col3:

        st.download_button(
            "Download Sensitivity Results",
            data=sensitivity_csv,
            file_name=f"{symbol}_parameter_sensitivity.csv",
            mime="text/csv",
            use_container_width=True
        )


# ==========================================================
# 6. STRATEGY MONTE CARLO INTERFACE
# ==========================================================

def render_strategy_monte_carlo(
    symbol,
    trades,
    initial_capital
):

    st.divider()

    st.header("Strategy Monte Carlo Simulation")

    st.caption(
        "Explore how different random sequences of your "
        "historical completed trades could affect strategy outcomes."
    )

    st.info(
        "Monte Carlo simulation resamples historical net trade profits. "
        "It is a statistical research tool, not a forecast or guarantee."
    )

    if trades is None or trades.empty:

        st.warning(
            "Monte Carlo simulation requires completed historical trades. "
            "Run a strategy that generates at least five completed trades."
        )

        return

    if len(trades) < 5:

        st.warning(
            "At least five completed trades are required. "
            f"Your current strategy has {len(trades)} completed trades."
        )

        return

    # ------------------------------------------------------
    # HISTORICAL TRADE OVERVIEW
    # ------------------------------------------------------

    st.subheader("1. Historical Trade Sample")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Completed Historical Trades",
        len(trades)
    )

    col2.metric(
        "Initial Capital",
        format_inr(initial_capital)
    )

    col3.metric(
        "Average Historical Net P&L",
        format_inr(trades["net_profit"].mean())
    )

    # ------------------------------------------------------
    # SIMULATION SETTINGS
    # ------------------------------------------------------

    st.subheader("2. Simulation Settings")

    settings_col1, settings_col2 = st.columns(2)

    with settings_col1:

        simulations = st.selectbox(
            "Number of simulations",
            [1000, 2500, 5000, 10000],
            index=2,
            key=f"strategy_mc_simulations_{symbol}"
        )

    with settings_col2:

        trades_per_simulation = st.number_input(
            "Trades in each simulated sequence",
            min_value=5,
            max_value=1000,
            value=len(trades),
            step=1,
            key=f"strategy_mc_trade_count_{symbol}"
        )

    st.caption(
        "Each simulation randomly selects historical trade profits "
        "with replacement. By default, every simulated sequence "
        "contains the same number of trades as your original backtest."
    )

    # ------------------------------------------------------
    # RUN SIMULATION
    # ------------------------------------------------------

    if st.button(
        "Run Strategy Monte Carlo Simulation",
        type="primary",
        use_container_width=True,
        key=f"run_strategy_monte_carlo_{symbol}"
    ):

        try:

            with st.spinner(
                f"Running {simulations:,} randomized trade sequences..."
            ):

                report = generate_strategy_monte_carlo_report(
                    trades=trades,
                    initial_capital=initial_capital,
                    simulations=int(simulations),
                    trades_per_simulation=int(
                        trades_per_simulation
                    ),
                    seed=42
                )

                st.session_state[
                    "strategy_monte_carlo_result"
                ] = {
                    "report": report,
                    "symbol": symbol
                }

        except Exception as error:

            st.error(
                f"Monte Carlo simulation failed: {error}"
            )

            st.session_state.pop(
                "strategy_monte_carlo_result",
                None
            )

    # ------------------------------------------------------
    # LOAD RESULTS
    # ------------------------------------------------------

    saved_result = st.session_state.get(
        "strategy_monte_carlo_result"
    )

    if (
        not saved_result
        or saved_result.get("symbol") != symbol
    ):
        return

    report = saved_result["report"]

    statistics = report["statistics"]

    drawdown = report["drawdown_statistics"]

    # ------------------------------------------------------
    # TERMINAL CAPITAL RESULTS
    # ------------------------------------------------------

    st.divider()

    st.subheader("3. Simulated Capital Outcomes")

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric(
        "Average Final Capital",
        format_inr(statistics["mean_terminal_capital"])
    )

    metric_col2.metric(
        "Median Final Capital",
        format_inr(statistics["median_terminal_capital"])
    )

    metric_col3.metric(
        "Best Simulated Capital",
        format_inr(statistics["best_terminal_capital"])
    )

    metric_col4, metric_col5, metric_col6 = st.columns(3)

    metric_col4.metric(
        "Worst Simulated Capital",
        format_inr(statistics["worst_terminal_capital"])
    )

    metric_col5.metric(
        "Average Return",
        f'{statistics["mean_return_pct"]:.2f}%'
    )

    metric_col6.metric(
        "Median Return",
        f'{statistics["median_return_pct"]:.2f}%'
    )

    # ------------------------------------------------------
    # PROFIT / LOSS PROBABILITY
    # ------------------------------------------------------

    st.divider()

    st.subheader("4. Simulated Profit and Loss Probabilities")

    probability_col1, probability_col2 = st.columns(2)

    probability_col1.metric(
        "Probability of Profit",
        f'{statistics["probability_of_profit_pct"]:.2f}%'
    )

    probability_col2.metric(
        "Probability of Loss",
        f'{statistics["probability_of_loss_pct"]:.2f}%'
    )

    st.caption(
        "These percentages describe the proportion of simulated "
        "sequences ending above or below initial capital. "
        "They are not real-world probabilities of future performance."
    )

    # ------------------------------------------------------
    # TERMINAL CAPITAL DISTRIBUTION
    # ------------------------------------------------------

    st.divider()

    st.subheader("5. Final Capital Distribution")

    simulation_summary = report["simulation_summary"]

    distribution_chart = go.Figure()

    distribution_chart.add_trace(
        go.Histogram(
            x=simulation_summary["Final Capital"],
            nbinsx=50,
            name="Simulated Final Capital",
            marker=dict(
                color="#1976D2"
            )
        )
    )

    distribution_chart.add_vline(
        x=initial_capital,
        line_dash="dash",
        line_color="#E67E22",
        annotation_text="Initial Capital"
    )

    distribution_chart.add_vline(
        x=statistics["median_terminal_capital"],
        line_dash="dot",
        line_color="#16A085",
        annotation_text="Median Final Capital"
    )

    distribution_chart.update_layout(
        template="plotly_white",
        height=400,
        title="Distribution of Simulated Final Portfolio Values",
        xaxis_title="Final Capital (₹)",
        yaxis_title="Number of Simulations",
        xaxis=dict(tickprefix="₹")
    )

    st.plotly_chart(
        distribution_chart,
        use_container_width=True
    )

    # ------------------------------------------------------
    # EQUITY CURVE PERCENTILES
    # ------------------------------------------------------

    st.divider()

    st.subheader("6. Simulated Equity Curve Range")

    st.caption(
        "The lines represent percentile outcomes across all "
        "simulated trade sequences at each trade number."
    )

    path_data = report["path_percentiles"]

    path_chart = go.Figure()

    path_chart.add_trace(
        go.Scatter(
            x=path_data["Trade Number"],
            y=path_data["95th Percentile"],
            mode="lines",
            name="95th Percentile",
            line=dict(
                color="#16A085",
                dash="dash"
            )
        )
    )

    path_chart.add_trace(
        go.Scatter(
            x=path_data["Trade Number"],
            y=path_data["5th Percentile"],
            mode="lines",
            name="5th Percentile",
            line=dict(
                color="#E67E22",
                dash="dash"
            ),
            fill="tonexty",
            fillcolor="rgba(25,118,210,0.10)"
        )
    )

    path_chart.add_trace(
        go.Scatter(
            x=path_data["Trade Number"],
            y=path_data["Median"],
            mode="lines",
            name="Median Outcome",
            line=dict(
                color="#1976D2",
                width=3
            )
        )
    )

    path_chart.add_hline(
        y=initial_capital,
        line_dash="dot",
        line_color="gray",
        annotation_text="Initial Capital"
    )

    path_chart.update_layout(
        template="plotly_white",
        height=450,
        title="Monte Carlo Simulated Equity Paths",
        xaxis_title="Simulated Trade Number",
        yaxis_title="Portfolio Value (₹)",
        yaxis=dict(tickprefix="₹"),
        hovermode="x unified"
    )

    st.plotly_chart(
        path_chart,
        use_container_width=True
    )

    # ------------------------------------------------------
    # DRAWDOWN ANALYSIS
    # ------------------------------------------------------

    st.divider()

    st.subheader("7. Simulated Maximum Drawdown")

    dd_col1, dd_col2, dd_col3 = st.columns(3)

    dd_col1.metric(
        "Average Maximum Drawdown",
        f'{drawdown["average_maximum_drawdown"]:.2f}%'
    )

    dd_col2.metric(
        "Median Maximum Drawdown",
        f'{drawdown["median_maximum_drawdown"]:.2f}%'
    )

    dd_col3.metric(
        "Worst Simulated Drawdown",
        f'{drawdown["worst_maximum_drawdown"]:.2f}%'
    )

    drawdown_chart = go.Figure()

    drawdown_chart.add_trace(
        go.Histogram(
            x=simulation_summary["Maximum Drawdown (%)"],
            nbinsx=40,
            name="Maximum Drawdown",
            marker=dict(
                color="#E67E22"
            )
        )
    )

    drawdown_chart.update_layout(
        template="plotly_white",
        height=350,
        title="Distribution of Simulated Maximum Drawdowns",
        xaxis_title="Maximum Drawdown (%)",
        yaxis_title="Number of Simulations"
    )

    st.plotly_chart(
        drawdown_chart,
        use_container_width=True
    )

    # ------------------------------------------------------
    # PERCENTILE TABLE
    # ------------------------------------------------------

    st.divider()

    st.subheader("8. Simulated Capital Percentiles")

    percentile_table = pd.DataFrame([
        {
            "Percentile": key,
            "Final Capital": value,
            "Profit / Loss": value - initial_capital,
            "Return (%)": (
                value / initial_capital - 1
            ) * 100
        }
        for key, value in statistics["percentiles"].items()
    ])

    percentile_table["Final Capital"] = (
        percentile_table["Final Capital"].map(format_inr)
    )

    percentile_table["Profit / Loss"] = (
        percentile_table["Profit / Loss"].map(format_inr)
    )

    percentile_table["Return (%)"] = (
        percentile_table["Return (%)"].map(
            lambda value: f"{value:.2f}%"
        )
    )

    st.dataframe(
        percentile_table,
        use_container_width=True,
        hide_index=True
    )

    # ------------------------------------------------------
    # EXPORT
    # ------------------------------------------------------

    st.divider()

    st.subheader("9. Download Monte Carlo Results")

    simulation_csv = simulation_summary.to_csv(
        index=False
    ).encode("utf-8")

    percentile_csv = path_data.to_csv(
        index=False
    ).encode("utf-8")

    export_col1, export_col2 = st.columns(2)

    with export_col1:

        st.download_button(
            "Download Simulation Results",
            data=simulation_csv,
            file_name=f"{symbol}_strategy_monte_carlo.csv",
            mime="text/csv",
            use_container_width=True
        )

    with export_col2:

        st.download_button(
            "Download Equity Percentiles",
            data=percentile_csv,
            file_name=f"{symbol}_monte_carlo_percentiles.csv",
            mime="text/csv",
            use_container_width=True
        )

    # ------------------------------------------------------
    # MODEL ASSUMPTIONS
    # ------------------------------------------------------

    with st.expander("Understand the Monte Carlo Model"):

        st.write(
            "**Simulation method:** Historical trade bootstrap."
        )

        st.write(
            "**Sampling:** Random sampling with replacement."
        )

        st.write(
            "**Profit calculation:** Historical net trade P&L in rupees."
        )

        st.write(
            "**Position sizing:** Historical rupee P&L amounts are "
            "resampled. Dynamic position resizing is not modelled."
        )

        st.write(
            "**Important limitation:** The simulation assumes the "
            "historical distribution of trade outcomes remains relevant. "
            "It does not model changing market regimes, dependence "
            "between consecutive trades, or future execution conditions."
        )


# ==========================================================
# 7. MAIN ADVANCED STRATEGY INTERFACE
# ==========================================================

def render_advanced_strategy_builder(symbol, data):

    st.header("Advanced Strategy Builder")

    st.caption(
        "Build multi-condition trading strategies, configure "
        "position sizing and compare historical performance "
        "against a Buy & Hold benchmark."
    )

    st.info(
        "This is a long-only historical research simulator. "
        "It does not place real orders or guarantee future returns."
    )

    if data is None or data.empty:

        st.warning("Historical market data is unavailable.")
        return

    # ------------------------------------------------------
    # INDICATOR CONFIGURATION
    # ------------------------------------------------------

    st.subheader("1. Configure Technical Indicators")

    col1, col2, col3 = st.columns(3)

    with col1:

        sma_fast = st.number_input(
            "Fast SMA Period",
            min_value=2,
            max_value=200,
            value=20,
            step=1,
            key="advanced_sma_fast"
        )

        sma_slow = st.number_input(
            "Slow SMA Period",
            min_value=3,
            max_value=300,
            value=50,
            step=1,
            key="advanced_sma_slow"
        )

    with col2:

        ema_period = st.number_input(
            "EMA Period",
            min_value=2,
            max_value=200,
            value=21,
            step=1,
            key="advanced_ema_period"
        )

        rsi_period = st.number_input(
            "RSI Period",
            min_value=2,
            max_value=100,
            value=14,
            step=1,
            key="advanced_rsi_period"
        )

    with col3:

        macd_fast = st.number_input(
            "MACD Fast Period",
            min_value=2,
            max_value=50,
            value=12,
            key="advanced_macd_fast"
        )

        macd_slow = st.number_input(
            "MACD Slow Period",
            min_value=3,
            max_value=100,
            value=26,
            key="advanced_macd_slow"
        )

        macd_signal = st.number_input(
            "MACD Signal Period",
            min_value=2,
            max_value=50,
            value=9,
            key="advanced_macd_signal"
        )

    if sma_fast >= sma_slow:

        st.error(
            "Fast SMA period must be smaller than slow SMA period."
        )
        return

    if macd_fast >= macd_slow:

        st.error(
            "MACD fast period must be smaller than slow period."
        )
        return

    # ------------------------------------------------------
    # AVAILABLE INDICATORS
    # ------------------------------------------------------

    indicator_options = [
        "Close",
        f"SMA_{sma_fast}",
        f"SMA_{sma_slow}",
        f"EMA_{ema_period}",
        f"RSI_{rsi_period}",
        "MACD",
        "MACD_SIGNAL",
        "MACD_HISTOGRAM"
    ]

    # ------------------------------------------------------
    # ENTRY CONDITIONS
    # ------------------------------------------------------

    st.divider()

    st.subheader("2. Configure Entry Conditions")

    st.caption(
        "Entry conditions determine when the simulator opens "
        "a long position."
    )

    entry_count = st.selectbox(
        "Number of entry conditions",
        [1, 2, 3],
        index=0,
        key="advanced_entry_count"
    )

    entry_logic = st.radio(
        "Combine entry conditions using",
        ["AND", "OR"],
        horizontal=True,
        key="advanced_entry_logic"
    )

    entry_conditions = []

    for i in range(entry_count):

        condition = build_condition(
            "advanced_entry",
            i,
            indicator_options
        )

        entry_conditions.append(condition)

    # ------------------------------------------------------
    # EXIT CONDITIONS
    # ------------------------------------------------------

    st.divider()

    st.subheader("3. Configure Exit Conditions")

    st.caption(
        "Exit conditions determine when the simulator closes "
        "an existing long position."
    )

    exit_count = st.selectbox(
        "Number of exit conditions",
        [1, 2, 3],
        index=0,
        key="advanced_exit_count"
    )

    exit_logic = st.radio(
        "Combine exit conditions using",
        ["AND", "OR"],
        horizontal=True,
        key="advanced_exit_logic"
    )

    exit_conditions = []

    for i in range(exit_count):

        condition = build_condition(
            "advanced_exit",
            i,
            indicator_options
        )

        exit_conditions.append(condition)

    # ------------------------------------------------------
    # RISK MANAGEMENT
    # ------------------------------------------------------

    st.divider()

    st.subheader("4. Configure Capital and Risk Management")

    col1, col2, col3 = st.columns(3)

    with col1:

        initial_capital = st.number_input(
            "Initial Capital (₹)",
            min_value=1000,
            max_value=100000000,
            value=100000,
            step=10000,
            key="advanced_initial_capital"
        )

    with col2:

        stop_loss = st.number_input(
            "Stop-loss (%)",
            min_value=0.1,
            max_value=50.0,
            value=5.0,
            step=0.5,
            key="advanced_stop_loss"
        )

    with col3:

        take_profit = st.number_input(
            "Take-profit (%)",
            min_value=0.1,
            max_value=100.0,
            value=10.0,
            step=0.5,
            key="advanced_take_profit"
        )

    st.markdown("**Position Sizing Method**")

    position_sizing_label = st.radio(
        "How should the position size be calculated?",
        [
            "Risk a fixed percentage of capital",
            "Invest a fixed percentage of capital"
        ],
        key="advanced_position_sizing"
    )

    if position_sizing_label == "Risk a fixed percentage of capital":

        position_sizing = "risk_based"

        risk_per_trade = st.slider(
            "Capital risk per trade (%)",
            min_value=0.1,
            max_value=10.0,
            value=1.0,
            step=0.1,
            key="advanced_risk_per_trade"
        )

        allocation_pct = 100.0

        st.caption(
            "Example: With ₹1,00,000 capital and 1% risk, "
            "the intended maximum loss at the stop-loss is "
            "approximately ₹1,000, subject to whole-share sizing."
        )

    else:

        position_sizing = "capital_based"

        allocation_pct = st.slider(
            "Capital allocation per trade (%)",
            min_value=1.0,
            max_value=100.0,
            value=50.0,
            step=1.0,
            key="advanced_allocation"
        )

        risk_per_trade = 1.0

        st.caption(
            "Example: With ₹1,00,000 capital and 50% allocation, "
            "the simulator will use up to ₹50,000 for a position."
        )

    transaction_cost = st.number_input(
        "Estimated Transaction Cost per Side (%)",
        min_value=0.0,
        max_value=5.0,
        value=0.10,
        step=0.05,
        key="advanced_transaction_cost"
    )

    risk_reward = take_profit / stop_loss

    st.metric(
        "Planned Risk-to-Reward Ratio",
        f"1 : {risk_reward:.2f}"
    )

    st.caption(
        "This is the planned target-to-stop distance ratio. "
        "Actual realised trade returns may differ."
    )

    # ------------------------------------------------------
    # STRATEGY SUMMARY
    # ------------------------------------------------------

    st.divider()

    st.subheader("5. Strategy Configuration Summary")

    summary_col1, summary_col2 = st.columns(2)

    with summary_col1:

        st.markdown("**Entry Rules**")

        for i, condition in enumerate(entry_conditions):

            st.write(
                f"{i + 1}. {condition['left']} "
                f"{condition['operator']} "
                f"{condition['right']}"
            )

        st.write(f"Entry combination: **{entry_logic}**")

    with summary_col2:

        st.markdown("**Exit Rules**")

        for i, condition in enumerate(exit_conditions):

            st.write(
                f"{i + 1}. {condition['left']} "
                f"{condition['operator']} "
                f"{condition['right']}"
            )

        st.write(f"Exit combination: **{exit_logic}**")

    # ------------------------------------------------------
    # BUILD CONFIGURATION
    # ------------------------------------------------------

    strategy_config = build_strategy_config(
        entry_conditions=entry_conditions,
        exit_conditions=exit_conditions,
        initial_capital=initial_capital,
        stop_loss=stop_loss,
        take_profit=take_profit,
        transaction_cost=transaction_cost,
        position_sizing=position_sizing,
        risk_per_trade=risk_per_trade,
        allocation_pct=allocation_pct,
        entry_logic=entry_logic,
        exit_logic=exit_logic,
        sma_fast=sma_fast,
        sma_slow=sma_slow,
        ema_period=ema_period,
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal
    )

    # ------------------------------------------------------
    # RUN BACKTEST
    # ------------------------------------------------------

    st.divider()

    run_button = st.button(
        "Run Advanced Strategy Backtest",
        type="primary",
        use_container_width=True,
        key="run_advanced_strategy"
    )

    if run_button:

        try:

            with st.spinner(
                "Calculating indicators and running strategy simulation..."
            ):

                result = run_advanced_backtest(
                    data=data,
                    entry_conditions=entry_conditions,
                    exit_conditions=exit_conditions,
                    initial_capital=initial_capital,
                    stop_loss_pct=stop_loss,
                    take_profit_pct=take_profit,
                    transaction_cost_pct=transaction_cost,
                    position_sizing=position_sizing,
                    risk_per_trade_pct=risk_per_trade,
                    allocation_pct=allocation_pct,
                    entry_logic=entry_logic,
                    exit_logic=exit_logic,
                    sma_periods=[
                        int(sma_fast),
                        int(sma_slow)
                    ],
                    ema_periods=[int(ema_period)],
                    rsi_period=int(rsi_period),
                    macd_fast=int(macd_fast),
                    macd_slow=int(macd_slow),
                    macd_signal=int(macd_signal)
                )

                st.session_state[
                    "advanced_strategy_result"
                ] = result

                st.session_state[
                    "advanced_strategy_symbol"
                ] = symbol

                st.session_state[
                    "advanced_strategy_config"
                ] = strategy_config

                st.session_state.pop(
                    "strategy_robustness_result",
                    None
                )

                st.session_state.pop(
                    "strategy_monte_carlo_result",
                    None
                )

        except Exception as error:

            st.error(
                f"Advanced strategy backtest failed: {error}"
            )

            st.session_state.pop(
                "advanced_strategy_result",
                None
            )

            st.session_state.pop(
                "advanced_strategy_symbol",
                None
            )

            st.session_state.pop(
                "advanced_strategy_config",
                None
            )

            st.session_state.pop(
                "strategy_robustness_result",
                None
            )

            st.session_state.pop(
                "strategy_monte_carlo_result",
                None
            )

    # ------------------------------------------------------
    # DISPLAY BACKTEST RESULTS
    # ------------------------------------------------------

    if (
        "advanced_strategy_result" in st.session_state
        and st.session_state.get("advanced_strategy_symbol") == symbol
    ):

        result = st.session_state["advanced_strategy_result"]

        metrics = result["metrics"]

        st.divider()

        st.subheader("6. Strategy Performance")

        k1, k2, k3, k4 = st.columns(4)

        k1.metric(
            "Final Capital",
            format_inr(metrics["final_equity"])
        )

        k2.metric(
            "Strategy Return",
            f'{metrics["total_return_pct"]:.2f}%'
        )

        k3.metric(
            "Buy & Hold Return",
            f'{metrics["benchmark_return_pct"]:.2f}%'
        )

        k4.metric(
            "Outperformance",
            f'{metrics["outperformance_pct"]:.2f}%'
        )

        k5, k6, k7, k8 = st.columns(4)

        k5.metric(
            "Maximum Drawdown",
            f'{metrics["max_drawdown_pct"]:.2f}%'
        )

        k6.metric(
            "Total Trades",
            metrics["total_trades"]
        )

        k7.metric(
            "Win Rate",
            f'{metrics["win_rate_pct"]:.2f}%'
        )

        k8.metric(
            "Sharpe Ratio",
            f'{metrics["sharpe_ratio"]:.2f}'
        )

        st.metric(
            "Average Trade Return",
            f'{metrics["average_trade_return_pct"]:.2f}%'
        )

        # --------------------------------------------------
        # EQUITY CURVE
        # --------------------------------------------------

        st.subheader("7. Strategy vs Buy & Hold")

        equity_data = result["equity_curve"]

        equity_chart = go.Figure()

        equity_chart.add_trace(
            go.Scatter(
                x=equity_data.index,
                y=equity_data["Strategy_Equity"],
                name="Advanced Strategy",
                line=dict(
                    color="#1976D2",
                    width=2.5
                )
            )
        )

        equity_chart.add_trace(
            go.Scatter(
                x=equity_data.index,
                y=equity_data["Buy_Hold_Equity"],
                name="Buy & Hold",
                line=dict(
                    color="#16A085",
                    width=2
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
            height=450,
            xaxis_title="Date",
            yaxis_title="Portfolio Value (INR)",
            yaxis=dict(tickprefix="₹"),
            hovermode="x unified"
        )

        st.plotly_chart(
            equity_chart,
            use_container_width=True
        )

        # --------------------------------------------------
        # DRAWDOWN
        # --------------------------------------------------

        st.subheader("8. Strategy Drawdown")

        drawdown_chart = go.Figure()

        drawdown_chart.add_trace(
            go.Scatter(
                x=result["drawdown"].index,
                y=result["drawdown"]["Strategy_Drawdown"],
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

        # --------------------------------------------------
        # TRADE HISTORY
        # --------------------------------------------------

        st.subheader("9. Trade History")

        trades = result["trades"]

        if not trades.empty:

            st.dataframe(
                trades,
                use_container_width=True,
                hide_index=True
            )

            trade_csv = trades.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Advanced Strategy Trades",
                data=trade_csv,
                file_name=f"{symbol}_advanced_strategy_trades.csv",
                mime="text/csv",
                use_container_width=True
            )

        else:

            st.warning(
                "No completed trades were generated with these conditions."
            )

        # --------------------------------------------------
        # SIGNAL HISTORY
        # --------------------------------------------------

        st.subheader("10. Entry and Exit Signals")

        signal_data = result["signals"]

        st.dataframe(
            signal_data,
            use_container_width=True
        )

        st.warning(
            "Backtest assumptions: signals execute on the next bar. "
            "When both stop-loss and target are touched in the same "
            "daily candle, the engine assumes the stop-loss was hit "
            "first. Actual market execution, slippage, taxes and "
            "liquidity are not fully modelled."
        )

        # --------------------------------------------------
        # STRATEGY ROBUSTNESS
        # --------------------------------------------------

        saved_config = st.session_state.get(
            "advanced_strategy_config"
        )

        if saved_config is not None:

            render_strategy_robustness(
                symbol=symbol,
                data=data,
                strategy_config=saved_config
            )

        # --------------------------------------------------
        # STRATEGY MONTE CARLO
        # --------------------------------------------------

        render_strategy_monte_carlo(
            symbol=symbol,
            trades=trades,
            initial_capital=metrics["initial_capital"]
        )
