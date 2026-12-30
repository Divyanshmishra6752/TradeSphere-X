
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np

from core.options_engine import (
    generate_option_analysis_report,
    calculate_option_price,
    calculate_option_payoff,
    calculate_strategy_payoff,
    generate_payoff_summary,
    generate_strategy_risk_report
)

from core.strategy_greeks_engine import (
    generate_strategy_greeks_report
)

from core.options_scenario_engine import (
    generate_options_scenario_report
)

from core.options_optimization_engine import (
    generate_options_optimization_report
)


# ==========================================================
# 1. HELPER FUNCTIONS
# ==========================================================

def format_inr(value):

    if np.isposinf(value):
        return "Unlimited"

    if np.isneginf(value):
        return "Unlimited Loss"

    return f"₹{value:,.2f}"


def format_probability(value):
    return f"{value:.2f}%"


def calculate_strategy_metrics(payoff_df):

    pnl = payoff_df["Profit / Loss (₹)"].to_numpy()
    prices = payoff_df["Expiry Underlying Price (₹)"].to_numpy()

    return generate_payoff_summary(prices, pnl)


def create_strategy_legs(strategy, spot_price, lot_size):

    if strategy == "Bull Call Spread":

        return [
            {
                "name": "Buy Lower Strike Call",
                "option_type": "call",
                "position": "long",
                "strike": spot_price * 0.98,
                "premium": 300,
                "quantity": 1,
                "lot_size": lot_size
            },
            {
                "name": "Sell Higher Strike Call",
                "option_type": "call",
                "position": "short",
                "strike": spot_price * 1.02,
                "premium": 150,
                "quantity": 1,
                "lot_size": lot_size
            }
        ]

    elif strategy == "Bear Put Spread":

        return [
            {
                "name": "Buy Higher Strike Put",
                "option_type": "put",
                "position": "long",
                "strike": spot_price * 1.02,
                "premium": 300,
                "quantity": 1,
                "lot_size": lot_size
            },
            {
                "name": "Sell Lower Strike Put",
                "option_type": "put",
                "position": "short",
                "strike": spot_price * 0.98,
                "premium": 150,
                "quantity": 1,
                "lot_size": lot_size
            }
        ]

    elif strategy == "Long Straddle":

        return [
            {
                "name": "Buy ATM Call",
                "option_type": "call",
                "position": "long",
                "strike": spot_price,
                "premium": 250,
                "quantity": 1,
                "lot_size": lot_size
            },
            {
                "name": "Buy ATM Put",
                "option_type": "put",
                "position": "long",
                "strike": spot_price,
                "premium": 250,
                "quantity": 1,
                "lot_size": lot_size
            }
        ]

    elif strategy == "Long Strangle":

        return [
            {
                "name": "Buy OTM Call",
                "option_type": "call",
                "position": "long",
                "strike": spot_price * 1.03,
                "premium": 150,
                "quantity": 1,
                "lot_size": lot_size
            },
            {
                "name": "Buy OTM Put",
                "option_type": "put",
                "position": "long",
                "strike": spot_price * 0.97,
                "premium": 150,
                "quantity": 1,
                "lot_size": lot_size
            }
        ]

    elif strategy == "Iron Condor":

        return [
            {
                "name": "Buy Lower Strike Put",
                "option_type": "put",
                "position": "long",
                "strike": spot_price * 0.94,
                "premium": 80,
                "quantity": 1,
                "lot_size": lot_size
            },
            {
                "name": "Sell Higher Strike Put",
                "option_type": "put",
                "position": "short",
                "strike": spot_price * 0.97,
                "premium": 150,
                "quantity": 1,
                "lot_size": lot_size
            },
            {
                "name": "Sell Lower Strike Call",
                "option_type": "call",
                "position": "short",
                "strike": spot_price * 1.03,
                "premium": 150,
                "quantity": 1,
                "lot_size": lot_size
            },
            {
                "name": "Buy Higher Strike Call",
                "option_type": "call",
                "position": "long",
                "strike": spot_price * 1.06,
                "premium": 80,
                "quantity": 1,
                "lot_size": lot_size
            }
        ]

    return []


def render_custom_strategy(spot_price):

    st.subheader("Custom Strategy Builder")

    st.write(
        "Configure your own combination of long and short option contracts."
    )

    number_of_legs = st.number_input(
        "Number of Option Legs",
        min_value=1,
        max_value=10,
        value=2,
        step=1,
        key="custom_strategy_leg_count"
    )

    legs = []

    for i in range(int(number_of_legs)):

        st.markdown(f"#### Option Leg {i + 1}")

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            option_type = st.selectbox(
                "Option Type",
                ["Call", "Put"],
                key=f"custom_type_{i}"
            )

        with col2:
            position = st.selectbox(
                "Position",
                ["Long", "Short"],
                key=f"custom_position_{i}"
            )

        with col3:
            strike = st.number_input(
                "Strike (₹)",
                min_value=0.01,
                value=float(spot_price),
                step=100.0,
                key=f"custom_strike_{i}"
            )

        with col4:
            premium = st.number_input(
                "Premium (₹)",
                min_value=0.0,
                value=200.0,
                step=5.0,
                key=f"custom_premium_{i}"
            )

        with col5:
            quantity = st.number_input(
                "Lots",
                min_value=1,
                max_value=100,
                value=1,
                key=f"custom_quantity_{i}"
            )

        legs.append({
            "name": f"Custom Leg {i + 1}",
            "option_type": option_type.lower(),
            "position": position.lower(),
            "strike": strike,
            "premium": premium,
            "quantity": quantity
        })

    return legs


# ==========================================================
# 2. SCENARIO ANALYSIS DISPLAY
# ==========================================================

def render_scenario_analysis():

    st.markdown("---")
    st.header("Options Strategy Scenario Analysis")

    st.caption(
        "Evaluate how your strategy's theoretical value and P&L "
        "change under different underlying prices, volatility levels "
        "and time-to-expiry conditions."
    )

    engine_legs = st.session_state.get(
        "multi_strategy_engine_legs"
    )

    base_inputs = st.session_state.get(
        "multi_strategy_base_inputs"
    )

    if engine_legs is None or base_inputs is None:

        st.info(
            "Calculate a multi-leg strategy first to enable "
            "scenario analysis."
        )

        return

    st.markdown("### Scenario Configuration")

    st.write(
        "The engine will evaluate combinations of price, volatility "
        "and time changes using the Black–Scholes model."
    )

    col1, col2 = st.columns(2)

    with col1:

        spot_range = st.selectbox(
            "Underlying Price Scenario Range",
            ["±10%", "±20%", "±30%"],
            index=1,
            key="scenario_spot_range"
        )

    with col2:

        volatility_range = st.selectbox(
            "Volatility Scenario Range",
            [
                "±10 percentage points",
                "±20 percentage points",
                "±30 percentage points"
            ],
            index=1,
            key="scenario_vol_range"
        )

    spot_limit = int(
        spot_range.replace("%", "").replace("±", "")
    )

    volatility_limit = int(
        volatility_range.split()[0].replace("±", "")
    )

    spot_changes = list(
        range(-spot_limit, spot_limit + 1, 5)
    )

    volatility_changes = list(
        range(
            -volatility_limit,
            volatility_limit + 1,
            10
        )
    )

    days_forward = [0, 7, 14, 30, 60]

    st.caption(
        f"Selected configuration: {len(spot_changes)} spot levels × "
        f"{len(volatility_changes)} volatility levels × "
        f"{len(days_forward)} time intervals."
    )

    if st.button(
        "Generate Scenario Analysis",
        type="primary",
        use_container_width=True,
        key="generate_options_scenarios"
    ):

        try:

            scenario_report = generate_options_scenario_report(

                legs=engine_legs,

                spot_price=base_inputs["spot_price"],

                time_to_expiry=base_inputs["time_to_expiry"],

                risk_free_rate=base_inputs["risk_free_rate"],

                volatility=base_inputs["volatility"],

                spot_changes=spot_changes,

                volatility_changes=volatility_changes,

                days_forward=days_forward
            )

            st.session_state["options_scenario_report"] = (
                scenario_report
            )

            st.session_state["options_scenario_days"] = days_forward

            st.success(
                "Options scenario analysis generated successfully."
            )

        except Exception as error:

            st.error(
                f"Scenario analysis error: {error}"
            )

    scenario_report = st.session_state.get(
        "options_scenario_report"
    )

    if scenario_report is None:
        return

    # ======================================================
    # SCENARIO SUMMARY
    # ======================================================

    st.markdown("---")
    st.subheader("Scenario Summary")

    summary = scenario_report["summary"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Scenarios",
        f"{summary['Total Scenarios']:,}"
    )

    col2.metric(
        "Best Scenario P&L",
        format_inr(summary["Best Scenario P&L"])
    )

    col3.metric(
        "Worst Scenario P&L",
        format_inr(summary["Worst Scenario P&L"])
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Average Scenario P&L",
        format_inr(summary["Average Scenario P&L"])
    )

    col5.metric(
        "Profitable Scenarios",
        format_probability(
            summary["Profitable Scenarios (%)"]
        )
    )

    col6.metric(
        "Loss Scenarios",
        format_probability(
            summary["Loss Scenarios (%)"]
        )
    )

    # ======================================================
    # BEST AND WORST SCENARIOS
    # ======================================================

    st.markdown("---")
    st.subheader("Best and Worst Scenarios")

    best = scenario_report["best_scenario"]
    worst = scenario_report["worst_scenario"]

    best_col, worst_col = st.columns(2)

    with best_col:

        st.markdown("#### Best Scenario")

        st.metric(
            "Scenario P&L",
            format_inr(best["Strategy P&L"])
        )

        st.write(
            f"Spot change: {best['Spot Change (%)']:.1f}%"
        )

        st.write(
            f"Scenario spot: {format_inr(best['Scenario Spot'])}"
        )

        st.write(
            f"Volatility: {best['Scenario Volatility (%)']:.2f}%"
        )

        st.write(
            f"Days forward: {best['Days Forward']}"
        )

    with worst_col:

        st.markdown("#### Worst Scenario")

        st.metric(
            "Scenario P&L",
            format_inr(worst["Strategy P&L"])
        )

        st.write(
            f"Spot change: {worst['Spot Change (%)']:.1f}%"
        )

        st.write(
            f"Scenario spot: {format_inr(worst['Scenario Spot'])}"
        )

        st.write(
            f"Volatility: {worst['Scenario Volatility (%)']:.2f}%"
        )

        st.write(
            f"Days forward: {worst['Days Forward']}"
        )

    # ======================================================
    # SELECT TIME INTERVAL
    # ======================================================

    st.markdown("---")
    st.subheader("Scenario P&L Heatmap")

    scenarios = scenario_report["scenarios"]

    available_days = sorted(
        scenarios["Days Forward"].unique().tolist()
    )

    selected_day = st.selectbox(
        "Select Days Forward",
        available_days,
        key="scenario_heatmap_days"
    )

    filtered = scenarios[
        scenarios["Days Forward"] == selected_day
    ].copy()

    heatmap_data = filtered.pivot(
        index="Volatility Change (pp)",
        columns="Spot Change (%)",
        values="Strategy P&L"
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=heatmap_data.values,
            x=heatmap_data.columns,
            y=heatmap_data.index,
            colorscale="RdYlGn",
            colorbar=dict(
                title="P&L (₹)"
            ),
            hovertemplate=(
                "Spot change: %{x}%<br>"
                "Volatility change: %{y} pp<br>"
                "Strategy P&L: ₹%{z:,.2f}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title=f"Strategy P&L — {selected_day} Days Forward",
        xaxis_title="Underlying Spot Price Change (%)",
        yaxis_title="Volatility Change (Percentage Points)",
        template="plotly_white",
        height=500
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Green and red areas represent positive and negative "
        "theoretical P&L respectively. The displayed values are "
        "relative to the initial premiums paid or received."
    )

    # ======================================================
    # COMPLETE SCENARIO TABLE
    # ======================================================

    st.markdown("---")
    st.subheader("Complete Scenario Results")

    display_df = scenarios.copy()

    display_df["Scenario Spot"] = (
        display_df["Scenario Spot"].round(2)
    )

    display_df["Scenario Volatility (%)"] = (
        display_df["Scenario Volatility (%)"].round(2)
    )

    display_df["Strategy Value"] = (
        display_df["Strategy Value"].round(2)
    )

    display_df["Strategy P&L"] = (
        display_df["Strategy P&L"].round(2)
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    # ======================================================
    # SCENARIO CSV EXPORT
    # ======================================================

    st.download_button(
        "Download Complete Scenario Analysis CSV",
        data=scenarios.to_csv(index=False).encode("utf-8"),
        file_name="options_strategy_scenario_analysis.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================================
# 3. OPTIONS STRATEGY OPTIMIZATION DISPLAY
# ==========================================================

def render_options_optimization():

    st.markdown("---")
    st.header("Options Strategy Optimization")

    st.caption(
        "Generate and rank theoretical vertical spread candidates "
        "using Black-Scholes premiums and expiry risk metrics."
    )

    st.info(
        "This is a theoretical strategy screening tool. "
        "It does not use live NSE option-chain premiums or generate "
        "guaranteed trading recommendations."
    )

    st.subheader("Optimization Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:

        optimization_spot = st.number_input(
            "Underlying Spot Price (₹)",
            min_value=0.01,
            value=25000.0,
            step=100.0,
            key="optimization_spot"
        )

        optimization_interval = st.number_input(
            "Strike Interval (₹)",
            min_value=1,
            value=100,
            step=50,
            key="optimization_interval"
        )

    with col2:

        optimization_steps = st.number_input(
            "Strike Steps Around Spot",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
            key="optimization_steps"
        )

        optimization_lot_size = st.number_input(
            "Lot Size",
            min_value=1,
            max_value=100000,
            value=1,
            step=1,
            key="optimization_lot_size"
        )

    with col3:

        optimization_volatility = st.number_input(
            "Implied Volatility (%)",
            min_value=0.1,
            max_value=500.0,
            value=20.0,
            step=1.0,
            key="optimization_volatility"
        )

        optimization_days = st.number_input(
            "Days to Expiry",
            min_value=1,
            max_value=3650,
            value=30,
            step=1,
            key="optimization_days"
        )

    optimization_rate = st.number_input(
        "Risk-Free Interest Rate (%)",
        min_value=0.0,
        max_value=30.0,
        value=6.5,
        step=0.25,
        key="optimization_rate"
    )

    ranking_criteria = st.selectbox(
        "Strategy Ranking Objective",
        [
            "Risk Reward",
            "Maximum Profit",
            "Lowest Maximum Loss",
            "Lowest Net Premium"
        ],
        key="optimization_ranking"
    )

    st.caption(
        "The ranking objective determines how candidate strategies "
        "are sorted. It does not measure every aspect of strategy quality."
    )

    if st.button(
        "Run Options Strategy Optimization",
        type="primary",
        use_container_width=True,
        key="run_options_optimization"
    ):

        try:

            optimization_report = (
                generate_options_optimization_report(

                    spot_price=float(optimization_spot),

                    strike_interval=float(optimization_interval),

                    strike_steps=int(optimization_steps),

                    risk_free_rate=float(
                        optimization_rate / 100
                    ),

                    volatility=float(
                        optimization_volatility / 100
                    ),

                    time_to_expiry=float(
                        optimization_days / 365
                    ),

                    lot_size=int(optimization_lot_size),

                    ranking_criteria=ranking_criteria
                )
            )

            st.session_state[
                "options_optimization_report"
            ] = optimization_report

            st.success(
                "Options strategy optimization completed successfully."
            )

        except Exception as error:

            st.error(
                f"Optimization error: {error}"
            )

    optimization_report = st.session_state.get(
        "options_optimization_report"
    )

    if optimization_report is None:
        return

    # ======================================================
    # OPTIMIZATION SUMMARY
    # ======================================================

    st.markdown("---")
    st.subheader("Optimization Summary")

    summary = optimization_report["summary"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Candidate Strategies",
        f"{summary['Total Candidates']:,}"
    )

    col2.metric(
        "Best Strategy",
        summary["Best Strategy"]
    )

    best_ratio = summary["Best Risk Reward"]

    col3.metric(
        "Best Risk–Reward Ratio",
        (
            "Unlimited"
            if np.isinf(best_ratio)
            else f"{best_ratio:.2f}:1"
        )
    )

    st.write(
        f"**Ranking Objective:** {summary['Ranking Criteria']}"
    )

    st.write(
        f"**Underlying Spot Price:** "
        f"{format_inr(summary['Spot Price'])}"
    )

    # ======================================================
    # TOP STRATEGIES
    # ======================================================

    st.markdown("---")
    st.subheader("Top Ranked Strategies")

    ranked = optimization_report["ranked_strategies"].copy()

    if ranked.empty:

        st.warning(
            "The optimizer did not generate any candidate strategies. "
            "Please review the optimization parameters and try again."
        )

        return

    # FIX: Safely handle fewer than five candidate strategies.

    total_ranked = len(ranked)

    if total_ranked >= 5:

        minimum_top_count = 5
        maximum_top_count = min(50, total_ranked)
        default_top_count = min(10, total_ranked)

        top_count = st.slider(
            "Number of Strategies to Display",
            min_value=minimum_top_count,
            max_value=maximum_top_count,
            value=default_top_count,
            key="optimization_top_count"
        )

    else:

        st.info(
            f"The optimizer generated {total_ranked} candidate strategies. "
            "All available strategies are displayed."
        )

        top_count = total_ranked

    top_strategies = ranked.head(top_count).copy()

    st.dataframe(
        top_strategies,
        use_container_width=True,
        hide_index=True
    )

    # ======================================================
    # BEST STRATEGY DETAILS
    # ======================================================

    st.markdown("---")
    st.subheader("Highest Ranked Strategy Details")

    best_strategy = ranked.iloc[0]

    detail1, detail2, detail3 = st.columns(3)

    detail1.metric(
        "Maximum Profit",
        format_inr(best_strategy["Maximum Profit"])
    )

    detail2.metric(
        "Maximum Loss",
        format_inr(best_strategy["Maximum Loss"])
    )

    detail3.metric(
        "Net Premium",
        format_inr(best_strategy["Net Premium"])
    )

    detail4, detail5, detail6 = st.columns(3)

    detail4.metric(
        "Long Strike",
        format_inr(best_strategy["Long Strike"])
    )

    detail5.metric(
        "Short Strike",
        format_inr(best_strategy["Short Strike"])
    )

    detail6.metric(
        "Breakeven",
        format_inr(best_strategy["Breakeven"])
    )

    st.write(
        f"**Strategy Type:** {best_strategy['Strategy']}"
    )

    st.write(
        f"**Option Type:** {best_strategy['Option Type']}"
    )

    # ======================================================
    # RANKING COMPARISON CHART
    # ======================================================

    st.markdown("---")
    st.subheader("Candidate Strategy Comparison")

    chart_data = top_strategies.copy()

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=chart_data["Rank"],
            y=chart_data["Maximum Profit"],
            name="Maximum Profit"
        )
    )

    fig.add_trace(
        go.Bar(
            x=chart_data["Rank"],
            y=chart_data["Maximum Loss"],
            name="Maximum Loss"
        )
    )

    fig.update_layout(
        title="Maximum Profit vs Maximum Loss",
        xaxis_title="Strategy Rank",
        yaxis_title="Amount (₹)",
        barmode="group",
        template="plotly_white",
        height=450
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ======================================================
    # RISK REWARD COMPARISON
    # ======================================================

    st.subheader("Risk–Reward Comparison")

    finite_ratios = chart_data[
        np.isfinite(chart_data["Risk Reward Ratio"])
    ].copy()

    if not finite_ratios.empty:

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=finite_ratios["Rank"],
                y=finite_ratios["Risk Reward Ratio"],
                name="Risk–Reward Ratio"
            )
        )

        fig.update_layout(
            title="Risk–Reward Ratio by Strategy Rank",
            xaxis_title="Strategy Rank",
            yaxis_title="Reward / Risk",
            template="plotly_white",
            height=400
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "No finite risk–reward ratios are available for this selection."
        )

    # ======================================================
    # ALL CANDIDATE STRATEGIES
    # ======================================================

    st.markdown("---")
    st.subheader("Complete Optimization Results")

    st.dataframe(
        ranked,
        use_container_width=True,
        hide_index=True
    )

    # ======================================================
    # MODEL ASSUMPTIONS
    # ======================================================

    st.markdown("---")

    with st.expander("Optimization Model Assumptions"):

        assumptions = optimization_report["assumptions"]

        for key, value in assumptions.items():

            st.write(f"**{key}:** {value}")

        st.markdown("""
        **Important limitations:**

        - Premiums are theoretical Black-Scholes values.
        - The engine currently evaluates Bull Call Spreads and Bear Put Spreads.
        - A common volatility and expiry are assumed.
        - No live NSE option-chain data is used.
        - Brokerage, taxes, slippage and bid–ask spreads are excluded.
        - Ranking is based on the selected mathematical objective.
        - The highest-ranked candidate is not necessarily the best real-world trade.
        """)

    # ======================================================
    # CSV EXPORT
    # ======================================================

    st.markdown("---")
    st.subheader("Export Optimization Results")

    st.download_button(
        "Download Complete Optimization Results CSV",
        data=ranked.to_csv(index=False).encode("utf-8"),
        file_name="options_strategy_optimization.csv",
        mime="text/csv",
        use_container_width=True
    )


# ==========================================================
# 4. MAIN PAGE
# ==========================================================

def render_options_analytics():

    st.title("Options Analytics")

    st.caption(
        "Options pricing, Greeks, payoff simulation and strategy risk analysis"
    )

    st.markdown("---")

    # ======================================================
    # 5. OPTION PRICING INPUTS
    # ======================================================

    st.subheader("Option Contract Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:

        spot_price = st.number_input(
            "Underlying Spot Price (₹)",
            min_value=0.01,
            value=25000.0,
            step=100.0,
            key="oa_spot"
        )

        strike_price = st.number_input(
            "Strike Price (₹)",
            min_value=0.01,
            value=25000.0,
            step=100.0,
            key="oa_strike"
        )

    with col2:

        days_to_expiry = st.number_input(
            "Days to Expiry",
            min_value=1,
            max_value=3650,
            value=30,
            key="oa_days"
        )

        risk_free_rate = st.number_input(
            "Risk-Free Interest Rate (%)",
            min_value=-5.0,
            max_value=30.0,
            value=6.5,
            step=0.25,
            key="oa_rate"
        )

    with col3:

        volatility = st.number_input(
            "Implied Volatility (%)",
            min_value=0.1,
            max_value=500.0,
            value=20.0,
            step=1.0,
            key="oa_volatility"
        )

        option_type = st.selectbox(
            "Option Type",
            ["Call", "Put"],
            key="oa_option_type"
        )

    # ======================================================
    # 6. OPTION PRICING CALCULATION
    # ======================================================

    st.markdown("---")

    if st.button(
        "Calculate Option Analytics",
        type="primary",
        use_container_width=True
    ):

        try:

            report = generate_option_analysis_report(
                spot_price=spot_price,
                strike_price=strike_price,
                time_to_expiry=days_to_expiry / 365,
                risk_free_rate=risk_free_rate / 100,
                volatility=volatility / 100,
                option_type=option_type.lower()
            )

            st.session_state["option_analysis_report"] = report

            st.success("Option analysis calculated successfully.")

        except Exception as error:
            st.error(f"Calculation error: {error}")

    # ======================================================
    # 7. OPTION PRICING RESULTS
    # ======================================================

    report = st.session_state.get("option_analysis_report")

    if report is not None:

        st.subheader("Option Valuation Dashboard")

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Theoretical Premium",
            format_inr(report["Theoretical Premium"])
        )

        metric2.metric(
            "Intrinsic Value",
            format_inr(report["Intrinsic Value"])
        )

        metric3.metric(
            "Time Value",
            format_inr(report["Time Value"])
        )

        # ==================================================
        # 8. INDIVIDUAL OPTION GREEKS
        # ==================================================

        st.markdown("---")
        st.subheader("Individual Option Greeks")

        greeks = report["Greeks"]

        greek_columns = st.columns(5)

        greek_columns[0].metric("Delta", f"{greeks['Delta']:.4f}")
        greek_columns[1].metric("Gamma", f"{greeks['Gamma']:.6f}")
        greek_columns[2].metric("Theta / Day", f"{greeks['Theta']:.4f}")
        greek_columns[3].metric("Vega / 1% IV", f"{greeks['Vega']:.4f}")
        greek_columns[4].metric("Rho / 1% Rate", f"{greeks['Rho']:.4f}")

        st.subheader("Understanding the Greeks")

        greek_explanations = pd.DataFrame({
            "Greek": ["Delta", "Gamma", "Theta", "Vega", "Rho"],
            "Meaning": [
                "Premium sensitivity to a ₹1 underlying price change.",
                "Change in Delta for a ₹1 underlying price change.",
                "Estimated daily time decay.",
                "Premium sensitivity to a 1 percentage-point volatility change.",
                "Premium sensitivity to a 1 percentage-point interest-rate change."
            ],
            "Calculated Value": [
                greeks["Delta"],
                greeks["Gamma"],
                greeks["Theta"],
                greeks["Vega"],
                greeks["Rho"]
            ]
        })

        st.dataframe(
            greek_explanations,
            use_container_width=True,
            hide_index=True
        )

        # ==================================================
        # 9. SPOT PRICE SENSITIVITY
        # ==================================================

        st.markdown("---")
        st.subheader("Option Premium Sensitivity")

        price_range = np.linspace(
            spot_price * 0.80,
            spot_price * 1.20,
            100
        )

        option_prices = []

        for simulated_spot in price_range:

            premium = calculate_option_price(
                spot_price=float(simulated_spot),
                strike_price=strike_price,
                time_to_expiry=days_to_expiry / 365,
                risk_free_rate=risk_free_rate / 100,
                volatility=volatility / 100,
                option_type=option_type.lower()
            )

            option_prices.append(premium)

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=price_range,
                y=option_prices,
                mode="lines",
                name="Theoretical Option Premium",
                line=dict(width=3)
            )
        )

        fig.add_vline(
            x=spot_price,
            line_dash="dash",
            annotation_text="Current Spot Price"
        )

        fig.add_vline(
            x=strike_price,
            line_dash="dot",
            annotation_text="Strike Price"
        )

        fig.update_layout(
            title="Underlying Price vs Option Premium",
            xaxis_title="Underlying Price (₹)",
            yaxis_title="Theoretical Premium (₹)",
            template="plotly_white",
            height=450,
            hovermode="x unified"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:

        st.info(
            "Calculate option analytics to display pricing and Greeks."
        )

    # ======================================================
    # 10. SINGLE-LEG PAYOFF SIMULATOR
    # ======================================================

    st.markdown("---")
    st.header("Options Payoff Simulator")

    payoff_col1, payoff_col2, payoff_col3 = st.columns(3)

    with payoff_col1:

        payoff_option_type = st.selectbox(
            "Payoff Option Type",
            ["Call", "Put"],
            key="payoff_option_type"
        )

        payoff_position = st.selectbox(
            "Position",
            ["Long", "Short"],
            key="payoff_position"
        )

    with payoff_col2:

        payoff_strike = st.number_input(
            "Payoff Strike Price (₹)",
            min_value=0.01,
            value=25000.0,
            step=100.0,
            key="payoff_strike"
        )

        payoff_premium = st.number_input(
            "Option Premium (₹)",
            min_value=0.0,
            value=200.0,
            step=5.0,
            key="payoff_premium"
        )

    with payoff_col3:

        payoff_lot_size = st.number_input(
            "Lot Size",
            min_value=1,
            max_value=100000,
            value=1,
            step=1,
            key="payoff_lot"
        )

        price_range_percent = st.slider(
            "Expiry Price Range (+/- %)",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
            key="payoff_range"
        )

    if st.button(
        "Generate Payoff Analysis",
        type="primary",
        use_container_width=True
    ):

        try:

            expiry_prices = np.linspace(
                spot_price * (1 - price_range_percent / 100),
                spot_price * (1 + price_range_percent / 100),
                301
            )

            pnl = calculate_option_payoff(
                spot_prices=expiry_prices,
                strike_price=payoff_strike,
                premium=payoff_premium,
                option_type=payoff_option_type.lower(),
                position=payoff_position.lower(),
                lot_size=payoff_lot_size
            )

            summary = generate_payoff_summary(expiry_prices, pnl)

            st.session_state["options_payoff_df"] = pd.DataFrame({
                "Expiry Underlying Price (₹)": expiry_prices,
                "Profit / Loss (₹)": pnl
            })

            st.session_state["options_payoff_summary"] = summary

            st.success("Payoff analysis generated successfully.")

        except Exception as error:
            st.error(f"Payoff calculation error: {error}")

    payoff_df = st.session_state.get("options_payoff_df")
    payoff_summary = st.session_state.get("options_payoff_summary")

    if payoff_df is not None and payoff_summary is not None:

        st.subheader("Single-Leg Payoff Results")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Maximum Profit in Range",
            format_inr(payoff_summary["Maximum Profit"])
        )

        c2.metric(
            "Maximum Loss in Range",
            format_inr(payoff_summary["Maximum Loss"])
        )

        c3.metric(
            "Profitable Scenarios",
            format_probability(payoff_summary["Profitable Scenarios (%)"])
        )

        if payoff_summary["Breakeven Points"]:

            st.write("Breakeven Points")

            st.write(
                ", ".join(
                    format_inr(value)
                    for value in payoff_summary["Breakeven Points"]
                )
            )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=payoff_df["Expiry Underlying Price (₹)"],
                y=payoff_df["Profit / Loss (₹)"],
                mode="lines",
                name="Option P&L",
                line=dict(width=3)
            )
        )

        fig.add_hline(y=0, line_dash="dash")

        fig.update_layout(
            title="Single-Leg Expiry Payoff",
            xaxis_title="Underlying Price at Expiry (₹)",
            yaxis_title="Profit / Loss (₹)",
            template="plotly_white",
            height=450
        )

        st.plotly_chart(fig, use_container_width=True)

        st.download_button(
            "Download Single-Leg Payoff CSV",
            data=payoff_df.to_csv(index=False).encode("utf-8"),
            file_name="single_leg_payoff.csv",
            mime="text/csv"
        )

    # ======================================================
    # 11. MULTI-LEG STRATEGY BUILDER
    # ======================================================

    st.markdown("---")
    st.header("Multi-Leg Options Strategy Builder")

    st.write(
        "Construct multi-leg option strategies and analyze "
        "their combined expiry profit and loss."
    )

    strategy_name = st.selectbox(
        "Select Strategy",
        [
            "Bull Call Spread",
            "Bear Put Spread",
            "Long Straddle",
            "Long Strangle",
            "Iron Condor",
            "Custom Strategy"
        ],
        key="multi_strategy_name"
    )

    descriptions = {
        "Bull Call Spread": "Bullish outlook with defined maximum risk.",
        "Bear Put Spread": "Bearish outlook with defined maximum risk.",
        "Long Straddle": "Expects a large move in either direction.",
        "Long Strangle": "Expects a large move beyond two breakeven points.",
        "Iron Condor": "Range-bound outlook with defined risk.",
        "Custom Strategy": "Create your own combination of option legs."
    }

    st.info(descriptions[strategy_name])

    strategy_lot_size = st.number_input(
        "Strategy Lot Size",
        min_value=1,
        max_value=100000,
        value=1,
        step=1,
        key="strategy_lot_size"
    )

    if strategy_name == "Custom Strategy":

        custom_legs = render_custom_strategy(spot_price)

        strategy_legs = [
            {
                **leg,
                "lot_size": strategy_lot_size
            }
            for leg in custom_legs
        ]

    else:

        strategy_legs = create_strategy_legs(
            strategy_name,
            spot_price,
            strategy_lot_size
        )

        st.subheader("Review and Customize Strategy Legs")

        for index, leg in enumerate(strategy_legs):

            st.markdown(f"**{leg['name']}**")

            col1, col2, col3 = st.columns(3)

            with col1:

                leg["strike"] = st.number_input(
                    "Strike Price (₹)",
                    min_value=0.01,
                    value=float(leg["strike"]),
                    step=100.0,
                    key=f"preset_strike_{index}"
                )

            with col2:

                leg["premium"] = st.number_input(
                    "Premium (₹)",
                    min_value=0.0,
                    value=float(leg["premium"]),
                    step=5.0,
                    key=f"preset_premium_{index}"
                )

            with col3:

                leg["quantity"] = st.number_input(
                    "Number of Lots",
                    min_value=1,
                    max_value=100,
                    value=1,
                    key=f"preset_quantity_{index}"
                )

            leg["lot_size"] = strategy_lot_size

    # ======================================================
    # 12. STRATEGY COMPOSITION
    # ======================================================

    strategy_legs_df = pd.DataFrame([
        {
            "Leg": leg["name"],
            "Option": leg["option_type"].upper(),
            "Position": leg["position"].upper(),
            "Strike (₹)": leg["strike"],
            "Premium (₹)": leg["premium"],
            "Lots": leg["quantity"],
            "Lot Size": leg["lot_size"]
        }
        for leg in strategy_legs
    ])

    st.subheader("Strategy Composition")

    st.dataframe(
        strategy_legs_df,
        use_container_width=True,
        hide_index=True
    )

    # ======================================================
    # 13. STRATEGY CALCULATION
    # ======================================================

    if st.button(
        "Calculate Multi-Leg Strategy",
        type="primary",
        use_container_width=True
    ):

        try:

            engine_legs = [
                {
                    "name": leg["name"],
                    "strike": leg["strike"],
                    "premium": leg["premium"],
                    "option_type": leg["option_type"],
                    "position": leg["position"],
                    "quantity": int(
                        leg["quantity"] * leg["lot_size"]
                    )
                }
                for leg in strategy_legs
            ]

            expiry_prices = np.linspace(
                spot_price * (1 - price_range_percent / 100),
                spot_price * (1 + price_range_percent / 100),
                501
            )

            total_pnl = calculate_strategy_payoff(
                spot_prices=expiry_prices,
                legs=engine_legs
            )

            strategy_df = pd.DataFrame({
                "Expiry Underlying Price (₹)": expiry_prices,
                "Profit / Loss (₹)": total_pnl
            })

            strategy_metrics = calculate_strategy_metrics(strategy_df)

            risk_report = generate_strategy_risk_report(
                legs=engine_legs,
                spot_price=spot_price,
                time_to_expiry=days_to_expiry / 365,
                risk_free_rate=risk_free_rate / 100,
                volatility=volatility / 100
            )

            greeks_report = generate_strategy_greeks_report(
                legs=engine_legs,
                spot_price=spot_price,
                time_to_expiry=days_to_expiry / 365,
                risk_free_rate=risk_free_rate / 100,
                volatility=volatility / 100
            )

            st.session_state["multi_strategy_df"] = strategy_df
            st.session_state["multi_strategy_metrics"] = strategy_metrics
            st.session_state["multi_strategy_risk_report"] = risk_report
            st.session_state["multi_strategy_greeks_report"] = greeks_report
            st.session_state["multi_strategy_legs"] = strategy_legs_df

            st.session_state["multi_strategy_engine_legs"] = engine_legs

            st.session_state["multi_strategy_base_inputs"] = {
                "spot_price": float(spot_price),
                "time_to_expiry": float(days_to_expiry / 365),
                "risk_free_rate": float(risk_free_rate / 100),
                "volatility": float(volatility / 100)
            }

            st.session_state.pop(
                "options_scenario_report",
                None
            )

            st.success(
                "Strategy payoff, risk and combined Greeks calculated successfully."
            )

        except Exception as error:
            st.error(f"Strategy calculation error: {error}")

    # ======================================================
    # 14. STRATEGY RESULTS
    # ======================================================

    strategy_df = st.session_state.get("multi_strategy_df")

    strategy_metrics = st.session_state.get(
        "multi_strategy_metrics"
    )

    risk_report = st.session_state.get(
        "multi_strategy_risk_report"
    )

    greeks_report = st.session_state.get(
        "multi_strategy_greeks_report"
    )

    if (
        strategy_df is not None
        and strategy_metrics is not None
        and risk_report is not None
        and greeks_report is not None
    ):

        st.markdown("---")
        st.subheader("Strategy Performance Analysis")

        # ==================================================
        # 15. GLOBAL EXPIRY RISK LIMITS
        # ==================================================

        st.markdown("### Global Expiry Risk Limits")

        result1, result2, result3 = st.columns(3)

        result1.metric(
            "Theoretical Maximum Profit",
            format_inr(risk_report["Maximum Profit"])
        )

        result2.metric(
            "Theoretical Maximum Loss",
            format_inr(risk_report["Maximum Loss"])
        )

        result3.metric(
            "Risk–Reward Ratio",
            (
                f"{risk_report['Risk Reward Ratio']:.2f}:1"
                if risk_report["Risk Reward Ratio"] is not None
                else "Not defined"
            )
        )

        st.caption(
            "These are analytical expiry limits across all non-negative "
            "underlying prices, not merely the selected chart range."
        )

        # ==================================================
        # 16. RISK CLASSIFICATION
        # ==================================================

        st.markdown("### Strategy Risk Classification")

        st.info(risk_report["Risk Classification"])

        risk_col1, risk_col2 = st.columns(2)

        risk_col1.metric(
            "Defined Maximum Risk",
            "Yes" if risk_report["Is Defined Risk"] else "No"
        )

        risk_col2.metric(
            "Defined Maximum Reward",
            "Yes" if risk_report["Is Defined Reward"] else "No"
        )

        # ==================================================
        # 17. COMBINED STRATEGY GREEKS
        # ==================================================

        st.markdown("---")
        st.header("Combined Strategy Greeks")

        st.caption(
            "Net Greeks represent the combined sensitivity of all option "
            "legs, including long/short positions and contract quantities."
        )

        net_greeks = [
            ("Net Delta", "Net Delta", "Directional exposure"),
            ("Net Gamma", "Net Gamma", "Change in Delta"),
            ("Net Theta", "Net Theta", "Daily time decay"),
            ("Net Vega", "Net Vega", "Sensitivity to 1% IV change"),
            ("Net Rho", "Net Rho", "Sensitivity to 1% rate change")
        ]

        greek_columns = st.columns(5)

        for column, (label, key, help_text) in zip(
            greek_columns,
            net_greeks
        ):

            column.metric(
                label,
                f"{greeks_report[key]:,.6f}",
                help=help_text
            )

        st.markdown("### Individual Option Leg Greeks")

        individual_greeks = pd.DataFrame(
            greeks_report["Individual Leg Greeks"]
        )

        st.dataframe(
            individual_greeks,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Long positions contribute positive exposure and short positions "
            "contribute negative exposure. Quantities include lot sizes."
        )

        st.markdown("### How to Interpret Combined Greeks")

        with st.expander("Delta — Directional Exposure"):

            st.write(
                "Net Delta estimates how much the combined option strategy "
                "value changes for a ₹1 movement in the underlying, under "
                "the model assumptions. Positive Delta indicates bullish "
                "directional exposure; negative Delta indicates bearish exposure."
            )

        with st.expander("Gamma — Delta Sensitivity"):

            st.write(
                "Net Gamma estimates how much the strategy's Delta changes "
                "when the underlying moves by ₹1. Positive Gamma generally "
                "benefits from larger underlying movements, while negative "
                "Gamma creates greater sensitivity to adverse movements."
            )

        with st.expander("Theta — Time Decay"):

            st.write(
                "Net Theta estimates the daily change in the strategy's "
                "theoretical value due to the passage of time, assuming "
                "other inputs remain unchanged. Negative Theta generally "
                "means the strategy loses theoretical value as time passes."
            )

        with st.expander("Vega — Volatility Sensitivity"):

            st.write(
                "Net Vega estimates the change in strategy value for a "
                "one-percentage-point change in implied volatility. "
                "Positive Vega benefits from rising implied volatility."
            )

        with st.expander("Rho — Interest Rate Sensitivity"):

            st.write(
                "Net Rho estimates the change in strategy value for a "
                "one-percentage-point change in the risk-free interest rate."
            )

        # ==================================================
        # 18. GREEKS CSV EXPORT
        # ==================================================

        st.markdown("### Export Strategy Greeks")

        greek_export = pd.DataFrame([
            {
                "Greek": "Delta",
                "Net Exposure": greeks_report["Net Delta"],
                "Unit": greeks_report["Units"]["Delta"]
            },
            {
                "Greek": "Gamma",
                "Net Exposure": greeks_report["Net Gamma"],
                "Unit": greeks_report["Units"]["Gamma"]
            },
            {
                "Greek": "Theta",
                "Net Exposure": greeks_report["Net Theta"],
                "Unit": greeks_report["Units"]["Theta"]
            },
            {
                "Greek": "Vega",
                "Net Exposure": greeks_report["Net Vega"],
                "Unit": greeks_report["Units"]["Vega"]
            },
            {
                "Greek": "Rho",
                "Net Exposure": greeks_report["Net Rho"],
                "Unit": greeks_report["Units"]["Rho"]
            }
        ])

        greek_download_col1, greek_download_col2 = st.columns(2)

        with greek_download_col1:

            st.download_button(
                "Download Combined Greeks CSV",
                data=greek_export.to_csv(index=False).encode("utf-8"),
                file_name="combined_strategy_greeks.csv",
                mime="text/csv",
                use_container_width=True
            )

        with greek_download_col2:

            st.download_button(
                "Download Individual Leg Greeks CSV",
                data=individual_greeks.to_csv(index=False).encode("utf-8"),
                file_name="individual_leg_greeks.csv",
                mime="text/csv",
                use_container_width=True
            )

        # ==================================================
        # 19. BREAKEVEN ANALYSIS
        # ==================================================

        st.markdown("---")
        st.markdown("### Analytical Breakeven Points")

        breakevens = risk_report["Breakeven Points"]

        if breakevens:

            breakeven_columns = st.columns(
                min(len(breakevens), 4)
            )

            for index, value in enumerate(breakevens):

                breakeven_columns[index % len(breakeven_columns)].metric(
                    f"Breakeven {index + 1}",
                    format_inr(value)
                )

        else:

            st.info(
                "No breakeven point was detected for this strategy."
            )

        # ==================================================
        # 20. PROBABILITY ANALYSIS
        # ==================================================

        st.markdown("### Probability Analysis")

        probability_col1, probability_col2 = st.columns(2)

        probability_col1.metric(
            "Estimated Probability of Profit",
            format_probability(
                risk_report["Probability of Profit (%)"]
            )
        )

        probability_col2.metric(
            "Estimated Probability of Loss",
            format_probability(
                risk_report["Probability of Loss (%)"]
            )
        )

        st.caption(
            "Model: "
            + risk_report["Probability Model"]
            + ". This is a risk-neutral lognormal estimate, not a "
            "historically validated real-world probability."
        )

        # ==================================================
        # 21. INITIAL PREMIUM CASH FLOW
        # ==================================================

        st.markdown("### Initial Premium Analysis")

        st.metric(
            "Net Premium Cash Flow",
            format_inr(risk_report["Net Premium Cash Flow"]),
            help=(
                "Positive value means net premium received. "
                "Negative value means net premium paid."
            )
        )

        # ==================================================
        # 22. SELECTED RANGE RESULTS
        # ==================================================

        st.markdown("### Selected Chart Range Results")

        range_col1, range_col2, range_col3 = st.columns(3)

        range_col1.metric(
            "Maximum Profit in Range",
            format_inr(strategy_metrics["Maximum Profit"])
        )

        range_col2.metric(
            "Maximum Loss in Range",
            format_inr(strategy_metrics["Maximum Loss"])
        )

        range_col3.metric(
            "Profitable Scenarios in Range",
            format_probability(
                strategy_metrics["Profitable Scenarios (%)"]
            )
        )

        # ==================================================
        # 23. COMBINED PAYOFF GRAPH
        # ==================================================

        st.markdown("---")
        st.subheader("Combined Strategy Payoff Diagram")

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=strategy_df["Expiry Underlying Price (₹)"],
                y=strategy_df["Profit / Loss (₹)"],
                mode="lines",
                name="Combined Strategy P&L",
                line=dict(width=3)
            )
        )

        fig.add_hline(
            y=0,
            line_dash="dash",
            annotation_text="Zero P&L"
        )

        fig.add_vline(
            x=st.session_state["multi_strategy_base_inputs"]["spot_price"],
            line_dash="dash",
            annotation_text="Current Spot"
        )

        for index, breakeven in enumerate(breakevens):

            if (
                strategy_df["Expiry Underlying Price (₹)"].min()
                <= breakeven
                <= strategy_df["Expiry Underlying Price (₹)"].max()
            ):

                fig.add_vline(
                    x=breakeven,
                    line_dash="dot",
                    annotation_text=f"BE {index + 1}"
                )

        fig.update_layout(
            title=f"{strategy_name} — Expiry Payoff",
            xaxis_title="Underlying Price at Expiry (₹)",
            yaxis_title="Profit / Loss (₹)",
            template="plotly_white",
            height=500,
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ==================================================
        # 24. OPTIONS SCENARIO ANALYSIS
        # ==================================================

        render_scenario_analysis()

        # ==================================================
        # 25. DOWNLOAD STRATEGY REPORTS
        # ==================================================

        st.markdown("---")
        st.subheader("Download Strategy Reports")

        download_col1, download_col2 = st.columns(2)

        with download_col1:

            st.download_button(
                "Download Payoff CSV",
                data=strategy_df.to_csv(index=False).encode("utf-8"),
                file_name="multi_leg_strategy_payoff.csv",
                mime="text/csv",
                use_container_width=True
            )

        with download_col2:

            risk_export = pd.DataFrame([
                {
                    "Metric": key,
                    "Value": value
                }
                for key, value in risk_report.items()
                if not isinstance(value, (dict, list))
            ])

            st.download_button(
                "Download Risk Report CSV",
                data=risk_export.to_csv(index=False).encode("utf-8"),
                file_name="options_strategy_risk_report.csv",
                mime="text/csv",
                use_container_width=True
            )

    # ======================================================
    # 26. OPTIONS STRATEGY OPTIMIZATION
    # ======================================================

    render_options_optimization()

    # ======================================================
    # 27. MODEL ASSUMPTIONS
    # ======================================================

    st.markdown("---")

    with st.expander("Model Assumptions and Limitations"):

        st.markdown("""
        **Option pricing model:**
        - Black–Scholes theoretical pricing.
        - European-style exercise assumption.
        - Constant volatility and risk-free interest rate.
        - No dividend yield in the current pricing model.

        **Strategy payoff model:**
        - Uses manually entered option premiums.
        - Calculates expiry intrinsic value.
        - Includes selected contract quantities and lot sizes.
        - Excludes brokerage, exchange charges, taxes and slippage.

        **Strategy Greeks:**
        - Uses Black–Scholes theoretical Greeks.
        - Assumes all legs share the same underlying, expiry,
          risk-free rate and implied volatility.
        - Long and short positions are signed separately.
        - Contract quantities include lot sizes.
        - Greeks are local sensitivity estimates, not guaranteed outcomes.

        **Risk analysis:**
        - Maximum profit and loss are analytical expiry limits.
        - Breakeven points are calculated from the complete piecewise-linear payoff.
        - Risk classification is based on mathematical payoff exposure.
        - Probability of profit uses a risk-neutral lognormal distribution.
        - Probability estimates are model-dependent and are not guaranteed forecasts.

        **Scenario analysis:**
        - Uses theoretical Black–Scholes option values.
        - Changes spot price, volatility and remaining time to expiry.
        - Keeps the risk-free rate constant.
        - P&L is measured against the manually entered initial premiums.
        - Scenario combinations are not forecasts or probabilities.

        **Optimization analysis:**
        - Generates theoretical Bull Call Spread and Bear Put Spread candidates.
        - Uses Black–Scholes theoretical premiums.
        - Ranks strategies using the selected ranking objective.
        - Does not use live NSE option-chain prices.
        - Does not include brokerage, taxes, slippage or bid–ask spreads.

        **Important:**
        This research module does not use live NSE option-chain premiums,
        exchange margin calculations, early exercise modelling or
        real-world probability calibration.
        """)
