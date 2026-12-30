
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from core.dcf_engine import (
    calculate_dcf_valuation,
    generate_dcf_summary
)

from core.dcf_sensitivity_engine import (
    generate_dcf_sensitivity_report
)


# ==========================================================
# 1. FORMATTING
# ==========================================================

def format_dcf_currency(value, currency="INR"):

    symbols = {
        "INR": "₹",
        "USD": "$",
        "EUR": "€",
        "GBP": "£"
    }

    if value is None:
        return "N/A"

    try:
        value = float(value)
    except (TypeError, ValueError):
        return "N/A"

    if not np.isfinite(value):
        return "N/A"

    symbol = symbols.get(currency, currency + " ")

    return f"{symbol}{value:,.2f}"


# ==========================================================
# 2. DCF SENSITIVITY ANALYSIS DISPLAY
# ==========================================================

def render_dcf_sensitivity_analysis(
    inputs,
    currency="INR",
    current_market_price=None
):

    st.divider()

    st.subheader("DCF Sensitivity Analysis")

    st.caption(
        "Analyze how changes in WACC and terminal growth "
        "affect the estimated intrinsic value per share."
    )

    try:

        sensitivity_report = generate_dcf_sensitivity_report(
            inputs=inputs,
            current_market_price=current_market_price,
            wacc_variations=[
                -0.02,
                -0.01,
                0.00,
                0.01,
                0.02
            ],
            terminal_growth_variations=[
                -0.02,
                -0.01,
                0.00,
                0.01,
                0.02
            ]
        )

    except Exception as error:

        st.error(
            f"Unable to generate sensitivity analysis: {error}"
        )

        return

    matrix = sensitivity_report["sensitivity_matrix"]

    summary = sensitivity_report["summary"]

    # ------------------------------------------------------
    # SENSITIVITY SUMMARY
    # ------------------------------------------------------

    st.markdown("### Sensitivity Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Base Intrinsic Value",
        format_dcf_currency(
            sensitivity_report["base_intrinsic_value"],
            currency
        )
    )

    col2.metric(
        "Best Case Value",
        format_dcf_currency(
            sensitivity_report["best_case_value"],
            currency
        )
    )

    col3.metric(
        "Worst Case Value",
        format_dcf_currency(
            sensitivity_report["worst_case_value"],
            currency
        )
    )

    # ------------------------------------------------------
    # HEATMAP
    # ------------------------------------------------------

    st.markdown("### WACC vs Terminal Growth Heatmap")

    heatmap_values = matrix.to_numpy(dtype=float)

    fig = go.Figure(
        data=go.Heatmap(
            z=heatmap_values,
            x=matrix.columns.tolist(),
            y=matrix.index.tolist(),
            colorscale="Blues",
            colorbar=dict(
                title="Value / Share"
            ),
            hovertemplate=(
                "WACC: %{y}<br>"
                "Terminal Growth: %{x}<br>"
                "Intrinsic Value: %{z:,.2f}"
                "<extra></extra>"
            ),
            text=[
                [
                    (
                        format_dcf_currency(value, currency)
                        if np.isfinite(value)
                        else "Invalid"
                    )
                    for value in row
                ]
                for row in heatmap_values
            ]
        )
    )

    fig.update_layout(
        title="Intrinsic Value Sensitivity Matrix",
        template="plotly_white",
        height=480,
        xaxis_title="Terminal Growth Rate",
        yaxis_title="WACC"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ------------------------------------------------------
    # SENSITIVITY TABLE
    # ------------------------------------------------------

    st.markdown("### Intrinsic Value Sensitivity Matrix")

    matrix_display = matrix.copy()

    for column in matrix_display.columns:

        matrix_display[column] = matrix_display[column].apply(
            lambda value: (
                format_dcf_currency(value, currency)
                if pd.notna(value)
                else "N/A"
            )
        )

    st.dataframe(
        matrix_display,
        use_container_width=True
    )

    st.caption(
        "Rows represent WACC assumptions. Columns represent "
        "terminal growth assumptions. Higher WACC generally "
        "reduces valuation, while higher terminal growth "
        "generally increases valuation."
    )

    # ------------------------------------------------------
    # UPSIDE / DOWNSIDE
    # ------------------------------------------------------

    st.markdown("### Market Price Comparison")

    if current_market_price is not None:

        upside = sensitivity_report[
            "upside_downside_percentage"
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Current Market Price",
            format_dcf_currency(
                current_market_price,
                currency
            )
        )

        col2.metric(
            "Intrinsic Value",
            format_dcf_currency(
                sensitivity_report["base_intrinsic_value"],
                currency
            )
        )

        col3.metric(
            "Estimated Upside / Downside",
            f"{upside:+.2f}%",
            delta=f"{upside:+.2f}%"
        )

        if upside > 0:

            st.success(
                "The base DCF estimate is above the entered "
                "market price."
            )

        elif upside < 0:

            st.warning(
                "The base DCF estimate is below the entered "
                "market price."
            )

        else:

            st.info(
                "The base DCF estimate equals the entered "
                "market price."
            )

    else:

        st.info(
            "Enter a current market price in the DCF assumptions "
            "to calculate estimated upside or downside."
        )

    # ------------------------------------------------------
    # SENSITIVITY RANGE
    # ------------------------------------------------------

    st.markdown("### Valuation Range")

    range_value = summary["Sensitivity Range"]

    st.metric(
        "Difference Between Best and Worst Case",
        format_dcf_currency(
            range_value,
            currency
        )
    )

    # ------------------------------------------------------
    # DOWNLOAD
    # ------------------------------------------------------

    st.download_button(
        label="Download DCF Sensitivity CSV",
        data=matrix.to_csv().encode("utf-8"),
        file_name="tradesphere_dcf_sensitivity.csv",
        mime="text/csv",
        use_container_width=True
    )

    # ------------------------------------------------------
    # EXPLANATION
    # ------------------------------------------------------

    with st.expander(
        "Understanding DCF Sensitivity Analysis"
    ):

        st.write(
            "**WACC:** Weighted Average Cost of Capital. "
            "A higher discount rate generally reduces the "
            "present value of future cash flows."
        )

        st.write(
            "**Terminal Growth Rate:** The assumed long-term "
            "growth rate after the explicit forecast period."
        )

        st.write(
            "**Best Case:** The highest valid intrinsic value "
            "in the sensitivity matrix."
        )

        st.write(
            "**Worst Case:** The lowest valid intrinsic value "
            "in the sensitivity matrix."
        )

        st.write(
            "**Important:** These scenarios are mathematical "
            "sensitivity tests, not probability-weighted forecasts."
        )


# ==========================================================
# 3. DCF VALUATION INTERFACE
# ==========================================================

def render_dcf_valuation(result, symbol, currency="INR"):

    st.divider()

    st.header("Discounted Cash Flow (DCF) Valuation")

    st.caption(
        "Estimate a company's intrinsic value using projected "
        "Free Cash Flow to Firm (FCFF), WACC and terminal growth."
    )

    ratios = result.get("ratios", {})

    reported_revenue = ratios.get("revenue")

    if reported_revenue is None:

        st.warning(
            "Reported revenue is unavailable. DCF valuation "
            "requires a positive base revenue."
        )

        return

    try:

        reported_revenue = float(reported_revenue)

    except (TypeError, ValueError):

        st.warning(
            "The reported revenue is not a valid number."
        )

        return

    if (
        not np.isfinite(reported_revenue)
        or reported_revenue <= 0
    ):

        st.warning(
            "DCF valuation requires positive and valid reported revenue."
        )

        return

    # ------------------------------------------------------
    # REPORTED FINANCIAL INFORMATION
    # ------------------------------------------------------

    st.markdown("### Reported Financial Information")

    st.metric(
        "Latest Available Revenue",
        format_dcf_currency(
            reported_revenue,
            currency
        )
    )

    st.caption(
        "Confirm the reporting period and financial units of "
        "the reported revenue before entering DCF assumptions."
    )

    st.warning(
        "Important: Revenue, net debt and shares outstanding must "
        "use consistent units. For example, if revenue and net "
        "debt are entered in ₹ crore, shares outstanding must "
        "be entered in crore shares."
    )

    # ------------------------------------------------------
    # ASSUMPTIONS
    # ------------------------------------------------------

    st.markdown("### DCF Model Assumptions")

    st.info(
        "Enter assumptions based on your research. Growth, margins, "
        "WACC and terminal growth are analyst inputs, not guaranteed "
        "future results."
    )

    with st.form(key=f"dcf_form_{symbol}"):

        st.markdown("#### Forecast Assumptions")

        col1, col2 = st.columns(2)

        with col1:

            base_revenue = st.number_input(
                "Base Revenue",
                min_value=0.01,
                value=float(reported_revenue),
                step=max(float(reported_revenue) * 0.01, 0.01),
                format="%.2f",
                help="Use the same units as the financial statements."
            )

            forecast_years = st.selectbox(
                "Forecast Period",
                options=[3, 5, 7, 10],
                index=1
            )

            ebit_margin = st.number_input(
                "EBIT Margin (%)",
                min_value=-100.0,
                max_value=100.0,
                value=20.0,
                step=0.5
            )

            tax_rate = st.number_input(
                "Tax Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=25.0,
                step=0.5
            )

        with col2:

            da_percentage = st.number_input(
                "D&A as % of Revenue",
                min_value=0.0,
                max_value=100.0,
                value=4.0,
                step=0.5
            )

            capex_percentage = st.number_input(
                "CapEx as % of Revenue",
                min_value=0.0,
                max_value=200.0,
                value=6.0,
                step=0.5
            )

            nwc_percentage = st.number_input(
                "Net Working Capital as % of Revenue",
                min_value=0.0,
                max_value=200.0,
                value=10.0,
                step=0.5
            )

        st.markdown("#### Annual Revenue Growth Assumptions")

        growth_rates = []

        growth_columns = st.columns(
            min(forecast_years, 5)
        )

        for year in range(forecast_years):

            with growth_columns[year % len(growth_columns)]:

                growth = st.number_input(
                    f"Year {year + 1} Growth (%)",
                    min_value=-99.0,
                    max_value=200.0,
                    value=(
                        12.0 - year * 1.0
                        if year < 5
                        else 7.0
                    ),
                    step=0.5,
                    key=f"dcf_{symbol}_growth_{year}"
                )

                growth_rates.append(growth / 100)

        st.markdown("#### Valuation Assumptions")

        valuation_col1, valuation_col2 = st.columns(2)

        with valuation_col1:

            wacc = st.number_input(
                "WACC (%)",
                min_value=0.1,
                max_value=100.0,
                value=12.0,
                step=0.25
            )

            terminal_growth_rate = st.number_input(
                "Terminal Growth Rate (%)",
                min_value=-10.0,
                max_value=50.0,
                value=4.0,
                step=0.25
            )

        with valuation_col2:

            net_debt = st.number_input(
                "Net Debt",
                value=0.0,
                step=100.0,
                help=(
                    "Net debt = Total Debt minus Cash and Cash Equivalents. "
                    "Use the same financial units as revenue."
                )
            )

            shares_outstanding = st.number_input(
                "Shares Outstanding",
                min_value=0.000001,
                value=100.0,
                step=1.0,
                help=(
                    "Use shares in the same scale as the financial "
                    "amounts. For example, crore shares if financial "
                    "amounts are in ₹ crore."
                )
            )

        st.markdown("#### Market Price Comparison")

        current_market_price = st.number_input(
            "Current Market Price Per Share",
            min_value=0.0,
            value=0.0,
            step=1.0,
            help=(
                "Enter the current share price. Leave at zero "
                "if you do not want market price comparison."
            )
        )

        st.caption(
            "All financial amounts and share counts must use "
            "consistent units. For example, ₹ crore and crore "
            "shares produce an intrinsic value in ₹ per share."
        )

        calculate_button = st.form_submit_button(
            "Calculate DCF Intrinsic Value",
            type="primary",
            use_container_width=True
        )

    # ------------------------------------------------------
    # CALCULATION
    # ------------------------------------------------------

    if calculate_button:

        inputs = {

            "base_revenue": base_revenue,

            "revenue_growth_rates": growth_rates,

            "ebit_margin": ebit_margin / 100,

            "tax_rate": tax_rate / 100,

            "da_percentage": da_percentage / 100,

            "capex_percentage": capex_percentage / 100,

            "nwc_percentage": nwc_percentage / 100,

            "wacc": wacc / 100,

            "terminal_growth_rate": terminal_growth_rate / 100,

            "net_debt": net_debt,

            "shares_outstanding": shares_outstanding
        }

        try:

            with st.spinner("Calculating DCF valuation..."):

                report = calculate_dcf_valuation(inputs)

                summary = generate_dcf_summary(report)

                sensitivity_report = generate_dcf_sensitivity_report(
                    inputs=inputs,
                    current_market_price=(
                        current_market_price
                        if current_market_price > 0
                        else None
                    )
                )

                st.session_state[f"dcf_report_{symbol}"] = {

                    "report": report,

                    "summary": summary,

                    "inputs": inputs,

                    "sensitivity_report": sensitivity_report,

                    "current_market_price": (
                        current_market_price
                        if current_market_price > 0
                        else None
                    )
                }

        except Exception as error:

            st.error(
                f"DCF calculation failed: {error}"
            )

            st.session_state.pop(
                f"dcf_report_{symbol}",
                None
            )

    # ------------------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------------------

    saved_result = st.session_state.get(
        f"dcf_report_{symbol}"
    )

    if not saved_result:

        st.info(
            "Enter your assumptions and calculate the DCF "
            "valuation to view the intrinsic value."
        )

        return

    report = saved_result["report"]

    summary = saved_result["summary"]

    inputs = saved_result["inputs"]

    market_price = saved_result.get(
        "current_market_price"
    )

    st.divider()

    st.subheader("DCF Valuation Results")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Intrinsic Value Per Share",
        format_dcf_currency(
            summary["Intrinsic Value Per Share"],
            currency
        )
    )

    metric2.metric(
        "Enterprise Value",
        format_dcf_currency(
            summary["Enterprise Value"],
            currency
        )
    )

    metric3.metric(
        "Equity Value",
        format_dcf_currency(
            summary["Equity Value"],
            currency
        )
    )

    # ------------------------------------------------------
    # VALUATION BREAKDOWN
    # ------------------------------------------------------

    st.markdown("### Enterprise Value Breakdown")

    breakdown = pd.DataFrame({

        "Component": [

            "Present Value of Forecast FCFF",

            "Present Value of Terminal Value",

            "Enterprise Value",

            "Net Debt",

            "Equity Value"
        ],

        "Value": [

            report["pv_forecast_fcff"],

            report["pv_terminal_value"],

            report["enterprise_value"],

            report["net_debt"],

            report["equity_value"]
        ]
    })

    breakdown_display = breakdown.copy()

    breakdown_display["Value"] = (
        breakdown_display["Value"].apply(
            lambda value: format_dcf_currency(
                value,
                currency
            )
        )
    )

    st.dataframe(
        breakdown_display,
        use_container_width=True,
        hide_index=True
    )

    # ------------------------------------------------------
    # FCFF PROJECTIONS
    # ------------------------------------------------------

    st.markdown("### Projected Free Cash Flow")

    projections = report["projections"].copy()

    projection_display = projections.copy()

    monetary_columns = [

        "Revenue",

        "EBIT",

        "NOPAT",

        "Depreciation & Amortisation",

        "Capital Expenditure",

        "Change in NWC",

        "Free Cash Flow to Firm",

        "FCFF",

        "Present Value of FCFF"
    ]

    for column in monetary_columns:

        if column in projection_display.columns:

            projection_display[column] = (
                projection_display[column].apply(
                    lambda value: format_dcf_currency(
                        value,
                        currency
                    )
                )
            )

    st.dataframe(
        projection_display,
        use_container_width=True,
        hide_index=True
    )

    # ------------------------------------------------------
    # REVENUE AND FCFF CHART
    # ------------------------------------------------------

    required_columns = [
        "Year",
        "Revenue",
        "FCFF"
    ]

    if all(
        column in projections.columns
        for column in required_columns
    ):

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=projections["Year"],
                y=projections["Revenue"],
                name="Revenue",
                marker_color="#1976D2"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=projections["Year"],
                y=projections["FCFF"],
                name="FCFF",
                mode="lines+markers",
                line=dict(
                    color="#16A085",
                    width=3
                )
            )
        )

        fig.update_layout(
            title="Revenue and Free Cash Flow Projections",
            template="plotly_white",
            height=420,
            xaxis_title="Forecast Year",
            yaxis_title=f"Amount ({currency})",
            yaxis=dict(
                tickprefix="₹" if currency == "INR" else ""
            ),
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ------------------------------------------------------
    # DCF KEY INDICATORS
    # ------------------------------------------------------

    st.markdown("### DCF Model Indicators")

    indicator1, indicator2, indicator3 = st.columns(3)

    indicator1.metric(
        "WACC",
        f'{summary["WACC (%)"]:.2f}%'
    )

    indicator2.metric(
        "Terminal Growth",
        f'{summary["Terminal Growth Rate (%)"]:.2f}%'
    )

    terminal_contribution = (
        summary["Terminal Value Contribution (%)"]
    )

    indicator3.metric(
        "Terminal Value Contribution",
        (
            f"{terminal_contribution:.2f}%"
            if terminal_contribution is not None
            else "N/A"
        )
    )

    if (
        terminal_contribution is not None
        and terminal_contribution > 75
    ):

        st.warning(
            "A large proportion of the valuation comes from "
            "terminal value. This makes the result particularly "
            "sensitive to WACC and terminal growth assumptions."
        )

    # ------------------------------------------------------
    # DCF SENSITIVITY INTEGRATION
    # ------------------------------------------------------

    render_dcf_sensitivity_analysis(
        inputs=inputs,
        currency=currency,
        current_market_price=market_price
    )

    # ------------------------------------------------------
    # DOWNLOAD
    # ------------------------------------------------------

    st.divider()

    st.download_button(
        label="Download DCF Projection CSV",
        data=projections.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=(
            f"tradesphere_{symbol.lower()}_dcf_projection.csv"
        ),
        mime="text/csv",
        use_container_width=True
    )

    # ------------------------------------------------------
    # ASSUMPTIONS AND INTERPRETATION
    # ------------------------------------------------------

    with st.expander(
        "DCF Model Assumptions and Interpretation"
    ):

        for key, value in report.get(
            "assumptions", {}
        ).items():

            if key in [
                "Base Revenue",
                "Net Debt"
            ]:

                value = format_dcf_currency(
                    value,
                    currency
                )

            st.write(
                f"**{key}:** {value}"
            )

        st.write(
            "**FCFF:** Cash flow available to all capital providers "
            "after operating expenses, taxes, capital expenditure "
            "and changes in working capital."
        )

        st.write(
            "**WACC:** The discount rate used to calculate the "
            "present value of forecast cash flows."
        )

        st.write(
            "**Terminal Growth:** The assumed perpetual growth rate "
            "after the explicit forecast period."
        )

    st.caption(
        "DCF output is sensitive to forecast assumptions. It is "
        "a valuation estimate, not a guaranteed market price or "
        "investment recommendation."
    )
