
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from config.settings import (
    format_currency,
    format_inr,
    get_currency_symbol,
    format_indian_number
)

from core.market_data import load_nse_stock_master
from core.fundamental_engine import get_fundamental_analysis

from core.valuation_engine import (
    generate_comparable_company_report
)

from core.report_generator import (
    generate_cca_pdf_report
)

from core.credit_risk_engine import (
    generate_credit_risk_report,
    generate_historical_credit_risk_report,
    generate_credit_risk_comparison_report
)

from pages.dcf_valuation import render_dcf_valuation


# ==========================================================
# 1. CURRENCY AND FORMATTING
# ==========================================================

def format_number(value):

    if value is None or pd.isna(value):
        return "N/A"

    return format_indian_number(value, decimals=2)


def format_percentage(value):

    if value is None or pd.isna(value):
        return "N/A"

    return f"{value:.2f}%"


def format_ratio(value):

    if value is None or pd.isna(value):
        return "N/A"

    if np.isinf(value):
        return "∞"

    return f"{value:.2f}x"


def format_comparison_ratio(value):

    if value is None or pd.isna(value):
        return "N/A"

    if np.isinf(value):
        return "∞"

    return f"{value:.3f}x"


def safe_display_dataframe(data):

    if isinstance(data, pd.DataFrame) and not data.empty:

        st.dataframe(
            data,
            width="stretch",
            hide_index=True
        )

    else:

        st.info("No data is available for this section.")


# ==========================================================
# 2. COMPARABLE COMPANY ANALYSIS
# ==========================================================

def render_comparable_company_analysis(
    stock_master,
    selected_symbol
):

    st.divider()

    st.header("Comparable Company Analysis")

    st.caption(
        "Relative valuation using peer-company trading multiples. "
        "Select companies with similar business models for a more "
        "meaningful comparison."
    )

    stock_options = sorted(
        stock_master["SYMBOL"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    peer_options = [
        symbol
        for symbol in stock_options
        if symbol != selected_symbol
    ]

    selected_peers = st.multiselect(
        "Select peer companies",
        options=peer_options,
        key=f"cca_peers_{selected_symbol}",
        help=(
            "Select at least two NSE-listed companies. "
            "Choose companies with similar business models."
        )
    )

    st.caption(
        f"Target company: {selected_symbol} | "
        f"Selected peers: {len(selected_peers)}"
    )

    generate_button = st.button(
        "Generate Comparable Company Analysis",
        type="primary",
        width="stretch",
        key=f"generate_cca_{selected_symbol}"
    )

    cache_key = f"cca_report_{selected_symbol}"

    if generate_button:

        if len(selected_peers) < 2:

            st.error(
                "Please select at least two peer companies."
            )

            st.session_state.pop(cache_key, None)

        else:

            try:

                with st.spinner(
                    "Retrieving company financials and calculating "
                    "peer valuation multiples..."
                ):

                    report = generate_comparable_company_report(
                        target_symbol=selected_symbol,
                        peer_symbols=selected_peers
                    )

                st.session_state[cache_key] = {
                    "report": report,
                    "target": selected_symbol,
                    "peers": selected_peers.copy()
                }

                st.success(
                    "Comparable Company Analysis generated successfully."
                )

            except Exception as error:

                st.error(
                    f"Unable to generate comparable company analysis: {error}"
                )

                st.session_state.pop(cache_key, None)

    cca_state = st.session_state.get(cache_key)

    if not cca_state:
        return

    if (
        cca_state["target"] != selected_symbol
        or cca_state["peers"] != selected_peers
    ):

        st.info(
            "Your company selection has changed. "
            "Click Generate Comparable Company Analysis "
            "to refresh the results."
        )

        return

    report = cca_state["report"]

    st.divider()

    # ------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------

    st.subheader("Valuation Summary")

    summary = report.get("summary", {})

    if isinstance(summary, dict) and summary:

        summary_items = list(summary.items())

        for start in range(0, len(summary_items), 4):

            columns = st.columns(4)

            for index, (key, value) in enumerate(
                summary_items[start:start + 4]
            ):

                if isinstance(value, (float, np.floating)):

                    display_value = f"{value:,.2f}"

                elif isinstance(value, (int, np.integer)):

                    display_value = str(value)

                else:

                    display_value = str(value)

                columns[index].metric(
                    str(key),
                    display_value
                )

    else:

        st.info("Valuation summary is unavailable.")

    # ------------------------------------------------------
    # PEER VALUATION MULTIPLES
    # ------------------------------------------------------

    st.markdown("### Peer Valuation Multiples")

    median_table = report.get("median_table")

    safe_display_dataframe(median_table)

    st.caption(
        "Peer medians are calculated from the available valid "
        "peer-company multiples. Missing or invalid multiples "
        "are excluded."
    )

    # ------------------------------------------------------
    # IMPLIED VALUATION
    # ------------------------------------------------------

    st.markdown("### Implied Share Valuation")

    valuation_table = report.get("valuation_table")

    safe_display_dataframe(valuation_table)

    st.caption(
        "Implied share prices are based on peer valuation multiples "
        "and the target company's available financial information. "
        "They are model outputs, not guaranteed market prices."
    )

    # ------------------------------------------------------
    # UPSIDE / DOWNSIDE CHART
    # ------------------------------------------------------

    if (
        isinstance(valuation_table, pd.DataFrame)
        and not valuation_table.empty
        and "Upside / Downside (%)" in valuation_table.columns
        and "Valuation Method" in valuation_table.columns
    ):

        chart_data = valuation_table.copy()

        chart_data["Upside / Downside (%)"] = pd.to_numeric(
            chart_data["Upside / Downside (%)"],
            errors="coerce"
        )

        chart_data = chart_data.dropna(
            subset=["Upside / Downside (%)"]
        )

        if not chart_data.empty:

            st.markdown(
                "### Implied Upside / Downside Comparison"
            )

            colors = [
                "#16A085" if value >= 0 else "#D64545"
                for value in chart_data["Upside / Downside (%)"]
            ]

            fig = go.Figure()

            fig.add_trace(
                go.Bar(
                    x=chart_data["Valuation Method"],
                    y=chart_data["Upside / Downside (%)"],
                    marker_color=colors,
                    text=[
                        f"{value:.2f}%"
                        for value in chart_data[
                            "Upside / Downside (%)"
                        ]
                    ],
                    textposition="outside",
                    hovertemplate=(
                        "Method: %{x}<br>"
                        "Upside / Downside: %{y:.2f}%"
                        "<extra></extra>"
                    )
                )
            )

            fig.add_hline(
                y=0,
                line_dash="dash",
                line_color="#64748B"
            )

            fig.update_layout(
                height=400,
                template="plotly_white",
                xaxis_title="Valuation Method",
                yaxis_title="Upside / Downside (%)",
                showlegend=False,
                margin=dict(
                    l=20,
                    r=20,
                    t=35,
                    b=40
                )
            )

            st.plotly_chart(
                fig,
                width="stretch",
                config={"displayModeBar": False}
            )

    # ------------------------------------------------------
    # COMPANY COMPARISON
    # ------------------------------------------------------

    st.markdown("### Company Valuation Comparison")

    comparison_table = report.get("comparison_table")

    safe_display_dataframe(comparison_table)

    # ------------------------------------------------------
    # FAILED PEERS
    # ------------------------------------------------------

    failed_peers = report.get("failed_peers", [])

    if failed_peers:

        st.warning(
            "Some selected peer companies could not be included "
            "because the required financial information was unavailable."
        )

        if isinstance(failed_peers, pd.DataFrame):

            safe_display_dataframe(failed_peers)

        else:

            st.write(failed_peers)

    else:

        st.success(
            "All selected peer companies were successfully retrieved."
        )

    # ------------------------------------------------------
    # CSV AND PDF EXPORT
    # ------------------------------------------------------

    st.markdown("### Download Analysis")

    # PEER COMPARISON CSV

    if isinstance(comparison_table, pd.DataFrame):

        csv_data = comparison_table.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Peer Comparison CSV",
            data=csv_data,
            file_name=f"tradesphere_cca_{selected_symbol}.csv",
            mime="text/csv",
            width="stretch",
            key=f"download_cca_{selected_symbol}"
        )

    # IMPLIED VALUATION CSV

    if isinstance(valuation_table, pd.DataFrame):

        valuation_csv = valuation_table.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Implied Valuation CSV",
            data=valuation_csv,
            file_name=(
                f"tradesphere_implied_valuation_{selected_symbol}.csv"
            ),
            mime="text/csv",
            width="stretch",
            key=f"download_cca_valuation_{selected_symbol}"
        )

    # PROFESSIONAL PDF RESEARCH REPORT

    st.markdown("#### Professional Research Report")

    try:

        pdf_bytes = generate_cca_pdf_report(report)

        st.download_button(
            label="Download CCA Research Report (PDF)",
            data=pdf_bytes,
            file_name=(
                f"TradeSphere_{selected_symbol}_"
                "CCA_Research_Report.pdf"
            ),
            mime="application/pdf",
            width="stretch",
            key=f"download_cca_pdf_{selected_symbol}"
        )

        st.caption(
            "The PDF includes the valuation summary, peer comparison, "
            "peer median multiples, implied share valuation, "
            "assumptions and research limitations."
        )

    except Exception as error:

        st.warning(
            f"PDF report could not be generated: {error}"
        )

    # ------------------------------------------------------
    # ASSUMPTIONS
    # ------------------------------------------------------

    with st.expander(
        "Comparable Company Analysis Assumptions"
    ):

        assumptions = report.get("assumptions", {})

        if isinstance(assumptions, dict):

            for key, value in assumptions.items():

                st.write(f"**{key}:** {value}")

        elif isinstance(assumptions, (list, tuple)):

            for assumption in assumptions:

                st.write(f"- {assumption}")

        else:

            st.write(assumptions)

    st.info(
        "Important: Comparable Company Analysis is most useful when "
        "the target and peers operate in similar industries and have "
        "similar business models, growth profiles and financial risks. "
        "A low valuation multiple alone does not mean a stock is "
        "undervalued."
    )


# ==========================================================
# 3. FINANCIAL STATEMENT DISPLAY
# ==========================================================

def display_statement(statement):

    if statement is None or statement.empty:

        st.info(
            "This financial statement is unavailable."
        )
        return

    display_data = statement.copy()

    display_data.columns = [
        column.strftime("%d %b %Y")
        if isinstance(column, pd.Timestamp)
        else str(column)
        for column in display_data.columns
    ]

    display_data = display_data.reset_index()

    display_data.rename(
        columns={
            display_data.columns[0]: "Financial Metric"
        },
        inplace=True
    )

    st.dataframe(
        display_data,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Financial statement values are shown in the units supplied "
        "by the data provider. No crore or million conversion has "
        "been assumed."
    )


# ==========================================================
# 4. FINANCIAL TREND CHART
# ==========================================================

def render_financial_trend(income_statement, currency):

    if income_statement is None or income_statement.empty:

        st.info(
            "Historical income statement data is unavailable."
        )
        return

    normalized_index = {
        str(index).strip().lower(): index
        for index in income_statement.index
    }

    revenue_names = [
        "Total Revenue",
        "Operating Revenue",
        "Revenue"
    ]

    profit_names = [
        "Net Income",
        "Net Income Common Stockholders",
        "Net Income From Continuing Operation Net Minority Interest"
    ]

    revenue_row = None
    profit_row = None

    for name in revenue_names:

        if name.lower() in normalized_index:

            revenue_row = normalized_index[name.lower()]
            break

    for name in profit_names:

        if name.lower() in normalized_index:

            profit_row = normalized_index[name.lower()]
            break

    if revenue_row is None:

        st.info(
            "Revenue history is unavailable for this company."
        )
        return

    dates = pd.to_datetime(
        income_statement.columns,
        errors="coerce"
    )

    revenue_values = pd.to_numeric(
        income_statement.loc[revenue_row],
        errors="coerce"
    )

    chart_data = pd.DataFrame({
        "Date": dates,
        "Revenue": revenue_values.values
    })

    if profit_row is not None:

        profit_values = pd.to_numeric(
            income_statement.loc[profit_row],
            errors="coerce"
        )

        chart_data["Net Income"] = profit_values.values

    chart_data = chart_data.dropna(
        subset=["Date", "Revenue"]
    ).sort_values("Date")

    if chart_data.empty:

        st.info(
            "Insufficient historical financial data."
        )
        return

    symbol = get_currency_symbol(currency)

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=chart_data["Date"],
            y=chart_data["Revenue"],
            name="Revenue",
            marker_color="#1976D2",
            hovertemplate=(
                "Year: %{x|%Y}<br>"
                f"Revenue: {symbol}%{{y:,.2f}}"
                "<extra></extra>"
            )
        )
    )

    if "Net Income" in chart_data.columns:

        fig.add_trace(
            go.Scatter(
                x=chart_data["Date"],
                y=chart_data["Net Income"],
                name="Net Income",
                mode="lines+markers",
                line=dict(
                    color="#16A085",
                    width=3
                ),
                hovertemplate=(
                    "Year: %{x|%Y}<br>"
                    f"Net Income: {symbol}%{{y:,.2f}}"
                    "<extra></extra>"
                )
            )
        )

    fig.update_layout(
        title="Annual Revenue and Net Income",
        height=400,
        template="plotly_white",
        hovermode="x unified",
        xaxis_title="Financial Year",
        yaxis_title=f"Amount ({currency})",
        yaxis=dict(
            tickprefix=symbol,
            separatethousands=True
        ),
        margin=dict(
            l=20,
            r=20,
            t=55,
            b=20
        ),
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


# ==========================================================
# 5. FINANCIAL STATEMENT VALUE EXTRACTION
# ==========================================================

def get_statement_value(statement, possible_names):

    if statement is None or statement.empty:
        return None

    normalized_rows = {
        str(index).strip().lower(): index
        for index in statement.index
    }

    matched_row = None

    for name in possible_names:

        normalized_name = name.strip().lower()

        if normalized_name in normalized_rows:

            matched_row = normalized_rows[normalized_name]
            break

    if matched_row is None:
        return None

    values = pd.to_numeric(
        statement.loc[matched_row],
        errors="coerce"
    )

    values = values.dropna()

    if values.empty:
        return None

    return float(values.iloc[0])


def get_statement_value_from_components(
    statement,
    component_names
):

    values = []

    for names in component_names:

        value = get_statement_value(
            statement,
            names
        )

        if value is None:
            return None

        values.append(value)

    return float(sum(values))


# ==========================================================
# 6. HISTORICAL STATEMENT VALUE EXTRACTION
# ==========================================================

def get_statement_value_for_period(
    statement,
    possible_names,
    period
):

    if statement is None or statement.empty:
        return None

    normalized_rows = {
        str(index).strip().lower(): index
        for index in statement.index
    }

    matched_row = None

    for name in possible_names:

        normalized_name = name.strip().lower()

        if normalized_name in normalized_rows:

            matched_row = normalized_rows[normalized_name]
            break

    if matched_row is None:
        return None

    selected_column = None

    for column in statement.columns:

        if column == period:

            selected_column = column
            break

    if selected_column is None:

        try:
            target_year = pd.Timestamp(period).year

        except Exception:
            target_year = None

        if target_year is not None:

            for column in statement.columns:

                try:
                    column_year = pd.Timestamp(column).year

                    if column_year == target_year:

                        selected_column = column
                        break

                except Exception:
                    continue

    if selected_column is None:
        return None

    value = pd.to_numeric(
        pd.Series([
            statement.loc[matched_row, selected_column]
        ]),
        errors="coerce"
    ).iloc[0]

    if pd.isna(value):
        return None

    return float(value)


def get_historical_component_sum(
    statement,
    component_names,
    period
):

    values = []

    for names in component_names:

        value = get_statement_value_for_period(
            statement,
            names,
            period
        )

        if value is None:
            return None

        values.append(value)

    return float(sum(values))


# ==========================================================
# 7. BUILD CREDIT RISK INPUTS
# ==========================================================

def build_credit_risk_inputs(result):

    balance_sheet = result.get("balance_sheet")
    income_statement = result.get("income_statement")
    cash_flow = result.get("cash_flow")

    financial_data = {

        "total_debt": get_statement_value(
            balance_sheet,
            [
                "Total Debt",
                "Total Debt And Capital Lease Obligation"
            ]
        ),

        "total_assets": get_statement_value(
            balance_sheet,
            ["Total Assets"]
        ),

        "total_equity": get_statement_value(
            balance_sheet,
            [
                "Total Equity Gross Minority Interest",
                "Stockholders Equity",
                "Total Stockholder Equity",
                "Common Stock Equity",
                "Total Equity"
            ]
        ),

        "current_assets": get_statement_value(
            balance_sheet,
            [
                "Current Assets",
                "Total Current Assets"
            ]
        ),

        "current_liabilities": get_statement_value(
            balance_sheet,
            [
                "Current Liabilities",
                "Total Current Liabilities"
            ]
        ),

        "ebit": get_statement_value(
            income_statement,
            [
                "EBIT",
                "Operating Income"
            ]
        ),

        "interest_expense": get_statement_value(
            income_statement,
            [
                "Interest Expense Non Operating",
                "Interest Expense",
                "Interest Expense Non Operating Net"
            ]
        ),

        "operating_cash_flow": get_statement_value(
            cash_flow,
            [
                "Operating Cash Flow",
                "Cash Flow From Continuing Operating Activities",
                "Total Cash From Operating Activities"
            ]
        )
    }

    if financial_data["total_debt"] is None:

        financial_data["total_debt"] = (
            get_statement_value_from_components(
                balance_sheet,
                [
                    [
                        "Long Term Debt",
                        "Long Term Debt And Capital Lease Obligation"
                    ],
                    [
                        "Current Debt",
                        "Current Debt And Capital Lease Obligation"
                    ]
                ]
            )
        )

    if financial_data["ebit"] is None:

        financial_data["ebit"] = get_statement_value(
            income_statement,
            ["Operating Income"]
        )

    if financial_data["interest_expense"] is not None:

        financial_data["interest_expense"] = abs(
            financial_data["interest_expense"]
        )

    return financial_data


# ==========================================================
# 8. BUILD HISTORICAL CREDIT RISK INPUTS
# ==========================================================

def build_historical_credit_risk_inputs(result):

    balance_sheet = result.get("balance_sheet")
    income_statement = result.get("income_statement")
    cash_flow = result.get("cash_flow")

    if (
        balance_sheet is None
        or balance_sheet.empty
        or income_statement is None
        or income_statement.empty
        or cash_flow is None
        or cash_flow.empty
    ):

        return {}, [
            {
                "Year": "N/A",
                "Missing Inputs": (
                    "One or more historical financial statements "
                    "are unavailable."
                )
            }
        ]

    historical_data = {}
    skipped_periods = []

    for period in balance_sheet.columns:

        try:
            year = pd.Timestamp(period).year

        except Exception:
            continue

        year_label = f"FY{year}"

        financial_data = {

            "total_debt": get_statement_value_for_period(
                balance_sheet,
                [
                    "Total Debt",
                    "Total Debt And Capital Lease Obligation"
                ],
                period
            ),

            "total_assets": get_statement_value_for_period(
                balance_sheet,
                ["Total Assets"],
                period
            ),

            "total_equity": get_statement_value_for_period(
                balance_sheet,
                [
                    "Total Equity Gross Minority Interest",
                    "Stockholders Equity",
                    "Total Stockholder Equity",
                    "Common Stock Equity",
                    "Total Equity"
                ],
                period
            ),

            "current_assets": get_statement_value_for_period(
                balance_sheet,
                [
                    "Current Assets",
                    "Total Current Assets"
                ],
                period
            ),

            "current_liabilities": get_statement_value_for_period(
                balance_sheet,
                [
                    "Current Liabilities",
                    "Total Current Liabilities"
                ],
                period
            ),

            "ebit": get_statement_value_for_period(
                income_statement,
                [
                    "EBIT",
                    "Operating Income"
                ],
                period
            ),

            "interest_expense": get_statement_value_for_period(
                income_statement,
                [
                    "Interest Expense Non Operating",
                    "Interest Expense",
                    "Interest Expense Non Operating Net"
                ],
                period
            ),

            "operating_cash_flow": get_statement_value_for_period(
                cash_flow,
                [
                    "Operating Cash Flow",
                    "Cash Flow From Continuing Operating Activities",
                    "Total Cash From Operating Activities"
                ],
                period
            )
        }

        if financial_data["total_debt"] is None:

            financial_data["total_debt"] = (
                get_historical_component_sum(
                    balance_sheet,
                    [
                        [
                            "Long Term Debt",
                            "Long Term Debt And Capital Lease Obligation"
                        ],
                        [
                            "Current Debt",
                            "Current Debt And Capital Lease Obligation"
                        ]
                    ],
                    period
                )
            )

        if financial_data["ebit"] is None:

            financial_data["ebit"] = (
                get_statement_value_for_period(
                    income_statement,
                    ["Operating Income"],
                    period
                )
            )

        if financial_data["interest_expense"] is not None:

            financial_data["interest_expense"] = abs(
                financial_data["interest_expense"]
            )

        missing_fields = [
            field
            for field, value in financial_data.items()
            if value is None
        ]

        if missing_fields:

            skipped_periods.append({
                "Year": year_label,
                "Missing Inputs": ", ".join(missing_fields)
            })

            continue

        historical_data[year_label] = financial_data

    return historical_data, skipped_periods


# ==========================================================
# 9. FINANCIAL QUALITY COMPARISON DASHBOARD
# ==========================================================

def render_financial_quality_comparison(stock_master):

    st.divider()

    st.header("Financial Quality Comparison")

    st.caption(
        "Compare financial strength, leverage, liquidity, "
        "interest coverage and operating cash flow across "
        "multiple NSE-listed companies."
    )

    stock_options = sorted(
        stock_master["SYMBOL"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    default_symbols = [
        symbol
        for symbol in ["RELIANCE", "TCS", "INFY"]
        if symbol in stock_options
    ]

    if len(default_symbols) < 2:
        default_symbols = stock_options[:3]

    selected_companies = st.multiselect(
        "Select companies to compare",
        options=stock_options,
        default=default_symbols,
        help="Select at least two NSE companies."
    )

    st.caption(
        f"{len(selected_companies)} companies selected. "
        "At least two companies are required."
    )

    compare_button = st.button(
        "Generate Financial Quality Comparison",
        type="primary",
        width="stretch",
        key="generate_financial_quality_comparison"
    )

    if compare_button:

        if len(selected_companies) < 2:

            st.error(
                "Please select at least two companies."
            )

            st.session_state.pop(
                "financial_quality_comparison",
                None
            )

        else:

            companies_data = {}
            failed_companies = []
            currencies = {}

            progress = st.progress(0)

            with st.spinner(
                "Retrieving financial statements and calculating "
                "financial quality scores..."
            ):

                for index, symbol in enumerate(selected_companies):

                    try:

                        company_result = get_fundamental_analysis(
                            symbol
                        )

                        financial_data = build_credit_risk_inputs(
                            company_result
                        )

                        required_fields = [
                            "total_debt",
                            "total_assets",
                            "total_equity",
                            "current_assets",
                            "current_liabilities",
                            "ebit",
                            "interest_expense",
                            "operating_cash_flow"
                        ]

                        missing_fields = [
                            field
                            for field in required_fields
                            if financial_data.get(field) is None
                        ]

                        if missing_fields:

                            failed_companies.append({
                                "Company": symbol,
                                "Reason": (
                                    "Missing financial inputs: "
                                    + ", ".join(missing_fields)
                                )
                            })

                        else:

                            companies_data[symbol] = financial_data

                            ratios = company_result.get(
                                "ratios",
                                {}
                            )

                            currencies[symbol] = (
                                ratios.get("currency") or "INR"
                            )

                    except Exception as error:

                        failed_companies.append({
                            "Company": symbol,
                            "Reason": str(error)
                        })

                    progress.progress(
                        (index + 1) / len(selected_companies)
                    )

            progress.empty()

            if len(companies_data) < 2:

                st.error(
                    "Comparison could not be generated. "
                    "At least two selected companies must have "
                    "complete financial data."
                )

                st.session_state.pop(
                    "financial_quality_comparison",
                    None
                )

            else:

                try:

                    comparison_report = (
                        generate_credit_risk_comparison_report(
                            companies_data
                        )
                    )

                    st.session_state[
                        "financial_quality_comparison"
                    ] = {
                        "report": comparison_report,
                        "companies": selected_companies,
                        "failed": failed_companies,
                        "currencies": currencies
                    }

                except Exception as error:

                    st.error(
                        f"Comparison engine error: {error}"
                    )

                    st.session_state.pop(
                        "financial_quality_comparison",
                        None
                    )

    comparison_state = st.session_state.get(
        "financial_quality_comparison"
    )

    if not comparison_state:
        return

    if comparison_state["companies"] != selected_companies:

        st.info(
            "The company selection has changed. Click Generate "
            "Financial Quality Comparison to refresh the results."
        )

        return

    report = comparison_state["report"]

    comparison_table = report["comparison_table"].copy()

    failed_companies = comparison_state["failed"]
    currencies = comparison_state["currencies"]

    st.divider()

    st.subheader("Comparison Results")

    summary = report["summary"]

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "Companies Compared",
        summary["Companies Analysed"]
    )

    metric2.metric(
        "Highest Score",
        f'{summary["Highest Score"]}/100'
    )

    metric3.metric(
        "Lowest Score",
        f'{summary["Lowest Score"]}/100'
    )

    metric4.metric(
        "Score Difference",
        summary["Score Difference"]
    )

    st.write(
        f'**Highest-scoring company:** '
        f'{summary["Best Financial Quality"]}'
    )

    st.write(
        f'**Lowest-scoring company:** '
        f'{summary["Lowest Financial Quality"]}'
    )

    st.caption(
        f'Average financial quality score: '
        f'{summary["Average Financial Quality Score"]}/100'
    )

    st.markdown("### Company Financial Quality Ranking")

    ranking_display = comparison_table.copy()

    ratio_columns = [
        "Debt-to-Equity",
        "Interest Coverage",
        "Current Ratio",
        "Debt-to-Assets",
        "Cash Flow to Debt"
    ]

    for column in ratio_columns:

        ranking_display[column] = (
            ranking_display[column].apply(
                format_comparison_ratio
            )
        )

    st.dataframe(
        ranking_display,
        width="stretch",
        hide_index=True
    )

    st.markdown("### Financial Quality Score Comparison")

    score_chart = comparison_table.sort_values(
        "Financial Quality Score",
        ascending=True
    )

    score_fig = go.Figure()

    score_fig.add_trace(
        go.Bar(
            x=score_chart["Financial Quality Score"],
            y=score_chart["Company"],
            orientation="h",
            text=[
                f"{score}/100"
                for score in score_chart[
                    "Financial Quality Score"
                ]
            ],
            textposition="outside",
            cliponaxis=False,
            marker=dict(
                color=score_chart["Financial Quality Score"],
                colorscale=[
                    [0, "#D64545"],
                    [0.4, "#F2B84B"],
                    [0.7, "#1976D2"],
                    [1, "#16A085"]
                ],
                cmin=0,
                cmax=100
            ),
            hovertemplate=(
                "Company: %{y}<br>"
                "Financial Quality Score: %{x}/100"
                "<extra></extra>"
            )
        )
    )

    score_fig.update_layout(
        height=max(350, len(score_chart) * 65),
        template="plotly_white",
        xaxis=dict(
            title="Financial Quality Score",
            range=[0, 112],
            dtick=20
        ),
        yaxis_title="Company",
        margin=dict(
            l=20,
            r=60,
            t=35,
            b=40
        ),
        showlegend=False
    )

    st.plotly_chart(
        score_fig,
        width="stretch",
        config={"displayModeBar": False}
    )

    st.markdown("### Financial Metric Score Comparison")

    component_data = report[
        "component_scores_table"
    ].copy()

    component_fig = go.Figure()

    for company in component_data["Company"].unique():

        company_data = component_data[
            component_data["Company"] == company
        ]

        component_fig.add_trace(
            go.Bar(
                name=company,
                x=company_data["Financial Metric"],
                y=company_data["Score"],
                hovertemplate=(
                    "Metric: %{x}<br>"
                    "Score: %{y}/20"
                    "<extra></extra>"
                )
            )
        )

    component_fig.update_layout(
        barmode="group",
        height=450,
        template="plotly_white",
        xaxis_title="Financial Metric",
        yaxis_title="Score out of 20",
        yaxis=dict(
            range=[0, 22],
            dtick=5
        ),
        legend_title="Company",
        margin=dict(
            l=20,
            r=20,
            t=35,
            b=100
        )
    )

    st.plotly_chart(
        component_fig,
        width="stretch"
    )

    st.markdown("### Financial Ratio Comparison")

    selected_metric = st.selectbox(
        "Select financial ratio",
        options=ratio_columns,
        key="comparison_selected_ratio"
    )

    ratio_chart_data = comparison_table[
        ["Company", selected_metric]
    ].copy()

    ratio_chart_data[selected_metric] = pd.to_numeric(
        ratio_chart_data[selected_metric],
        errors="coerce"
    )

    finite_data = ratio_chart_data[
        np.isfinite(ratio_chart_data[selected_metric])
    ]

    infinite_data = ratio_chart_data[
        ~np.isfinite(ratio_chart_data[selected_metric])
    ]

    if not finite_data.empty:

        ratio_fig = go.Figure()

        ratio_fig.add_trace(
            go.Bar(
                x=finite_data["Company"],
                y=finite_data[selected_metric],
                text=[
                    format_comparison_ratio(value)
                    for value in finite_data[selected_metric]
                ],
                textposition="outside",
                marker_color="#1976D2",
                hovertemplate=(
                    "Company: %{x}<br>"
                    "Value: %{y:.3f}x"
                    "<extra></extra>"
                )
            )
        )

        maximum_value = finite_data[
            selected_metric
        ].max()

        ratio_fig.update_layout(
            title=selected_metric,
            height=380,
            template="plotly_white",
            xaxis_title="Company",
            yaxis_title="Ratio (x)",
            yaxis=dict(
                rangemode="tozero",
                range=[
                    0,
                    maximum_value * 1.25
                    if maximum_value > 0
                    else 1
                ]
            ),
            showlegend=False
        )

        st.plotly_chart(
            ratio_fig,
            width="stretch"
        )

    if not infinite_data.empty:

        st.caption(
            "Infinite values are shown separately because the "
            "relevant denominator is zero or non-positive."
        )

        st.write(
            "Infinite ratio values:",
            ", ".join(
                infinite_data["Company"].astype(str).tolist()
            )
        )

    st.markdown("### Detailed Financial Metric Comparison")

    detailed_metrics = report[
        "metric_comparison_table"
    ].copy()

    detailed_metrics["Value"] = (
        detailed_metrics["Value"].apply(
            format_comparison_ratio
        )
    )

    st.dataframe(
        detailed_metrics,
        width="stretch",
        hide_index=True
    )

    if failed_companies:

        st.warning(
            "Some companies could not be included because "
            "their financial data was incomplete or unavailable."
        )

        st.dataframe(
            pd.DataFrame(failed_companies),
            width="stretch",
            hide_index=True
        )

    unique_currencies = sorted(
        set(currencies.values())
    )

    st.caption(
        "Financial ratios are dimensionless and can be compared "
        "across reporting currencies when the underlying accounting "
        "definitions are consistent."
    )

    if len(unique_currencies) > 1:

        st.warning(
            "The selected companies report financial statements "
            "in different currencies: "
            + ", ".join(unique_currencies)
            + ". The comparison uses ratios, not absolute financial "
            "amounts. No currency conversion has been performed."
        )

    csv_data = comparison_table.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Financial Quality Comparison CSV",
        data=csv_data,
        file_name="tradesphere_financial_quality_comparison.csv",
        mime="text/csv",
        width="stretch"
    )

    with st.expander(
        "Financial Quality Comparison Model Assumptions"
    ):

        for key, value in report["assumptions"].items():
            st.write(f"**{key}:** {value}")

    st.caption(
        "A higher score means stronger performance against the "
        "model's fixed screening thresholds. It does not establish "
        "that a company is a better investment. The model is not "
        "industry-adjusted and should not be used to rank banks, "
        "NBFCs and non-financial companies as though their balance "
        "sheets were directly comparable."
    )


# ==========================================================
# 10. HISTORICAL CREDIT RISK CHART
# ==========================================================

def render_historical_metric_chart(
    historical_data,
    metric,
    title,
    y_axis_title,
    lower_is_better=None
):

    if (
        historical_data is None
        or historical_data.empty
        or metric not in historical_data.columns
    ):

        st.info(
            f"Historical {metric} data is unavailable."
        )
        return

    chart_data = historical_data[
        ["Year", metric]
    ].copy()

    chart_data[metric] = pd.to_numeric(
        chart_data[metric],
        errors="coerce"
    )

    chart_data = chart_data.dropna(
        subset=[metric]
    )

    if chart_data.empty:

        st.info(
            f"No usable historical values are available for {title}."
        )
        return

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=chart_data["Year"],
            y=chart_data[metric],
            mode="lines+markers",
            line=dict(
                color="#1976D2",
                width=3
            ),
            marker=dict(
                size=9,
                color="#16A085",
                line=dict(
                    color="white",
                    width=1
                )
            ),
            name=metric,
            hovertemplate=(
                "Year: %{x}<br>"
                f"{metric}: %{{y:.3f}}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title=title,
        height=320,
        template="plotly_white",
        hovermode="x unified",
        xaxis_title="Financial Year",
        yaxis_title=y_axis_title,
        margin=dict(
            l=20,
            r=20,
            t=55,
            b=20
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False}
    )

    if lower_is_better is True:

        st.caption(
            "Generally, a declining ratio can indicate lower leverage. "
            "Interpret alongside profitability and cash flow."
        )

    elif lower_is_better is False:

        st.caption(
            "Generally, a rising ratio can indicate stronger coverage "
            "or liquidity. Interpret alongside the company's business model."
        )


# ==========================================================
# 11. HISTORICAL FINANCIAL QUALITY SCORE CHART
# ==========================================================

def render_historical_score_chart(score_trend):

    if score_trend is None or score_trend.empty:

        st.info(
            "Historical financial quality scores are unavailable."
        )
        return

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=score_trend["Year"],
            y=score_trend["Financial Quality Score"],
            mode="lines+markers+text",
            text=score_trend["Financial Quality Score"],
            textposition="top center",
            line=dict(
                color="#1976D2",
                width=4
            ),
            marker=dict(
                size=11,
                color="#16A085",
                line=dict(
                    color="white",
                    width=2
                )
            ),
            name="Financial Quality Score",
            hovertemplate=(
                "Year: %{x}<br>"
                "Score: %{y}/100"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title="Historical Financial Quality Score",
        height=380,
        template="plotly_white",
        xaxis_title="Financial Year",
        yaxis_title="Score",
        yaxis=dict(
            range=[0, 110],
            dtick=20
        ),
        hovermode="x unified",
        margin=dict(
            l=20,
            r=20,
            t=55,
            b=20
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    fig.add_hrect(
        y0=80,
        y1=100,
        fillcolor="#16A085",
        opacity=0.07,
        line_width=0
    )

    fig.add_hrect(
        y0=60,
        y1=80,
        fillcolor="#1976D2",
        opacity=0.06,
        line_width=0
    )

    fig.add_hrect(
        y0=40,
        y1=60,
        fillcolor="#F39C12",
        opacity=0.06,
        line_width=0
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False}
    )


# ==========================================================
# 12. HISTORICAL COMPONENT SCORE CHART
# ==========================================================

def render_component_score_trend(component_score_trend):

    if (
        component_score_trend is None
        or component_score_trend.empty
    ):

        st.info(
            "Historical component scores are unavailable."
        )
        return

    pivot_data = component_score_trend.pivot(
        index="Year",
        columns="Financial Metric",
        values="Score"
    )

    fig = go.Figure()

    for metric in pivot_data.columns:

        fig.add_trace(
            go.Scatter(
                x=pivot_data.index,
                y=pivot_data[metric],
                mode="lines+markers",
                name=metric
            )
        )

    fig.update_layout(
        title="Historical Credit Metric Score Comparison",
        height=420,
        template="plotly_white",
        xaxis_title="Financial Year",
        yaxis_title="Score out of 20",
        yaxis=dict(
            range=[0, 22],
            dtick=5
        ),
        hovermode="x unified",
        margin=dict(
            l=20,
            r=20,
            t=55,
            b=20
        ),
        legend=dict(
            orientation="h",
            y=-0.25
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


# ==========================================================
# 13. HISTORICAL CREDIT RISK ANALYSIS
# ==========================================================

def render_historical_credit_risk_analysis(result):

    st.divider()

    st.subheader("Historical Financial Health Analysis")

    st.caption(
        "Tracks changes in leverage, debt servicing, liquidity, "
        "cash flow and financial quality across available annual "
        "financial statement periods."
    )

    historical_data, skipped_periods = (
        build_historical_credit_risk_inputs(result)
    )

    if len(historical_data) < 2:

        st.warning(
            "Historical credit risk analysis requires at least "
            "two complete annual financial periods. The provider "
            "may not have supplied enough matching statement data."
        )

        if skipped_periods:

            with st.expander(
                "Historical periods excluded from analysis"
            ):

                st.dataframe(
                    pd.DataFrame(skipped_periods),
                    width="stretch",
                    hide_index=True
                )

        return

    try:

        report = generate_historical_credit_risk_report(
            historical_data
        )

    except Exception as error:

        st.error(
            f"Unable to generate historical credit risk analysis: {error}"
        )
        return

    summary = report["summary"]

    st.markdown("### Historical Financial Health Summary")

    summary1, summary2, summary3, summary4 = st.columns(4)

    summary1.metric(
        "Years Analysed",
        summary["Number of Years Analysed"]
    )

    summary2.metric(
        "Latest Quality Score",
        f'{summary["Latest Year Score"]}/100'
    )

    summary3.metric(
        "Score Change",
        f'{summary["Score Change"]:+d}',
        delta=f'{summary["Score Change"]:+d}'
    )

    summary4.metric(
        "Overall Direction",
        summary["Overall Direction"]
    )

    st.write(
        f'**Latest financial year:** {summary["Latest Year"]}'
    )

    st.write(
        f'**Latest classification:** {summary["Latest Classification"]}'
    )

    st.markdown("### Financial Quality Score Trend")

    render_historical_score_chart(
        report["score_trend"]
    )

    st.markdown("### Historical Credit Risk Ratios")

    chart1, chart2 = st.columns(2)

    with chart1:

        render_historical_metric_chart(
            report["metric_trends"],
            "Debt-to-Equity",
            "Debt-to-Equity Trend",
            "Ratio (x)",
            lower_is_better=True
        )

    with chart2:

        render_historical_metric_chart(
            report["metric_trends"],
            "Interest Coverage",
            "Interest Coverage Trend",
            "Coverage (x)",
            lower_is_better=False
        )

    chart3, chart4 = st.columns(2)

    with chart3:

        render_historical_metric_chart(
            report["metric_trends"],
            "Current Ratio",
            "Current Ratio Trend",
            "Ratio (x)",
            lower_is_better=False
        )

    with chart4:

        render_historical_metric_chart(
            report["metric_trends"],
            "Debt-to-Assets",
            "Debt-to-Assets Trend",
            "Ratio (x)",
            lower_is_better=True
        )

    st.markdown("### Operating Cash Flow Strength")

    render_historical_metric_chart(
        report["metric_trends"],
        "Cash Flow to Debt",
        "Operating Cash Flow to Debt Trend",
        "Ratio (x)",
        lower_is_better=False
    )

    st.markdown("### Historical Component Score Comparison")

    render_component_score_trend(
        report["component_score_trend"]
    )

    st.markdown("### Historical Financial Risk Table")

    historical_table = report["historical_data"].copy()

    ratio_columns = [
        "Debt-to-Equity",
        "Interest Coverage",
        "Current Ratio",
        "Debt-to-Assets",
        "Cash Flow to Debt"
    ]

    for column in ratio_columns:

        historical_table[column] = (
            historical_table[column].apply(
                lambda value: (
                    "∞"
                    if isinstance(
                        value,
                        (int, float, np.number)
                    ) and np.isinf(value)
                    else round(float(value), 3)
                )
            )
        )

    st.dataframe(
        historical_table,
        width="stretch",
        hide_index=True
    )

    st.markdown("### Financial Risk Classification History")

    st.dataframe(
        report["classification_history"],
        width="stretch",
        hide_index=True
    )

    if skipped_periods:

        with st.expander(
            "View periods excluded due to missing financial data"
        ):

            st.dataframe(
                pd.DataFrame(skipped_periods),
                width="stretch",
                hide_index=True
            )

            st.caption(
                "Incomplete periods are excluded rather than "
                "replacing missing financial values with zero."
            )

    csv_data = report["historical_data"].to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Historical Credit Risk CSV",
        data=csv_data,
        file_name="tradesphere_historical_credit_risk.csv",
        mime="text/csv",
        width="stretch"
    )

    with st.expander(
        "Historical Credit Risk Model Assumptions"
    ):

        for key, value in report["assumptions"].items():
            st.write(f"**{key}:** {value}")

    st.caption(
        "Historical scores are calculated using the same rule-based "
        "thresholds for every available year. Changes in accounting "
        "classification, reporting standards and industry conditions "
        "may affect comparisons. This analysis is not a formal credit "
        "rating or investment recommendation."
    )


# ==========================================================
# 14. CREDIT RISK AND FINANCIAL QUALITY
# ==========================================================

def render_credit_risk_analysis(result):

    st.divider()

    st.subheader("Credit Risk & Financial Quality")

    st.caption(
        "Evaluates leverage, debt coverage, liquidity and "
        "operating cash flow using the available financial statements."
    )

    financial_data = build_credit_risk_inputs(result)

    required_fields = [
        "total_debt",
        "total_assets",
        "total_equity",
        "current_assets",
        "current_liabilities",
        "ebit",
        "interest_expense",
        "operating_cash_flow"
    ]

    missing_fields = [
        field
        for field in required_fields
        if financial_data.get(field) is None
    ]

    if missing_fields:

        st.warning(
            "Credit risk analysis cannot be calculated because "
            "some required financial statement values are unavailable."
        )

        field_labels = {
            "total_debt": "Total Debt",
            "total_assets": "Total Assets",
            "total_equity": "Total Equity",
            "current_assets": "Current Assets",
            "current_liabilities": "Current Liabilities",
            "ebit": "EBIT / Operating Income",
            "interest_expense": "Interest Expense",
            "operating_cash_flow": "Operating Cash Flow"
        }

        st.write("**Missing financial inputs:**")

        for field in missing_fields:
            st.write(f"- {field_labels[field]}")

        st.info(
            "The analysis will become available when the data provider "
            "supplies these values. Missing values are not replaced "
            "with estimates or assumed to be zero."
        )

        return

    try:

        report = generate_credit_risk_report(
            financial_data
        )

    except Exception as error:

        st.error(
            f"Unable to generate credit risk report: {error}"
        )
        return

    st.markdown("### Financial Quality Score")

    score = int(report.get("score", 0))

    classification = report.get(
        "classification",
        "Not Classified"
    )

    if score >= 80:

        gauge_color = "#16A085"
        classification_color = "#16A085"

    elif score >= 60:

        gauge_color = "#1976D2"
        classification_color = "#1976D2"

    elif score >= 40:

        gauge_color = "#F39C12"
        classification_color = "#F39C12"

    else:

        gauge_color = "#D64545"
        classification_color = "#D64545"

    gauge_col, classification_col = st.columns([1.15, 1])

    with gauge_col:

        gauge_fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=score,
                number={
                    "suffix": " / 100",
                    "font": {
                        "size": 34,
                        "color": "#17324D"
                    }
                },
                title={
                    "text": "Financial Quality Score",
                    "font": {
                        "size": 17,
                        "color": "#17324D"
                    }
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickwidth": 1,
                        "tickcolor": "#8AA4BA"
                    },
                    "bar": {
                        "color": gauge_color,
                        "thickness": 0.28
                    },
                    "bgcolor": "white",
                    "borderwidth": 1,
                    "bordercolor": "#D7E4EF",
                    "steps": [
                        {
                            "range": [0, 40],
                            "color": "#FCE8E6"
                        },
                        {
                            "range": [40, 60],
                            "color": "#FFF2D8"
                        },
                        {
                            "range": [60, 80],
                            "color": "#E6F1FC"
                        },
                        {
                            "range": [80, 100],
                            "color": "#E3F5EF"
                        }
                    ],
                    "threshold": {
                        "line": {
                            "color": "#17324D",
                            "width": 3
                        },
                        "thickness": 0.8,
                        "value": score
                    }
                }
            )
        )

        gauge_fig.update_layout(
            height=285,
            margin=dict(
                l=25,
                r=25,
                t=55,
                b=15
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(
                family="Arial",
                color="#17324D"
            )
        )

        st.plotly_chart(
            gauge_fig,
            width="stretch",
            config={"displayModeBar": False}
        )

    with classification_col:

        st.markdown("#### Risk Classification")

        with st.container(border=True):

            st.caption("MODEL CLASSIFICATION")

            st.markdown(
                f"""
                <div style="
                    color: {classification_color};
                    font-size: 23px;
                    font-weight: 700;
                    padding-top: 8px;
                    padding-bottom: 8px;
                ">
                    {classification}
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption(
                f"Score: {score} out of 100"
            )

        st.caption(
            "The classification is generated by TradeSphere's "
            "rule-based screening thresholds."
        )

    if score >= 80:

        st.success(
            "The company falls within the Strong Financial Quality "
            "category according to the screening model."
        )

    elif score >= 60:

        st.info(
            "The company falls within the Moderate Financial Quality "
            "category according to the screening model."
        )

    elif score >= 40:

        st.warning(
            "The company shows Elevated Financial Risk according "
            "to the screening model."
        )

    else:

        st.error(
            "The company falls within the High Financial Risk "
            "category according to the screening model."
        )

    st.markdown("### Credit Metric Score Breakdown")

    component_scores = report.get(
        "component_scores",
        {}
    )

    if component_scores:

        score_data = pd.DataFrame([
            {
                "Financial Metric": metric,
                "Score": float(metric_score),
                "Maximum Score": 20
            }
            for metric, metric_score in component_scores.items()
        ])

        score_data = score_data.sort_values(
            "Score",
            ascending=True
        )

        score_fig = go.Figure()

        score_fig.add_trace(
            go.Bar(
                x=score_data["Score"],
                y=score_data["Financial Metric"],
                orientation="h",
                marker=dict(
                    color=score_data["Score"],
                    colorscale=[
                        [0, "#D64545"],
                        [0.5, "#F2B84B"],
                        [1, "#16A085"]
                    ],
                    cmin=0,
                    cmax=20,
                    line=dict(
                        color="#FFFFFF",
                        width=1
                    )
                ),
                text=[
                    f"{value:.0f}/20"
                    for value in score_data["Score"]
                ],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "%{y}<br>"
                    "Score: %{x:.0f}/20"
                    "<extra></extra>"
                )
            )
        )

        score_fig.update_layout(
            height=340,
            template="plotly_white",
            xaxis=dict(
                title="Points Earned",
                range=[0, 23],
                dtick=5,
                showgrid=True,
                gridcolor="#E5EDF4"
            ),
            yaxis=dict(
                title="",
                automargin=True
            ),
            margin=dict(
                l=20,
                r=45,
                t=20,
                b=45
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False
        )

        st.plotly_chart(
            score_fig,
            width="stretch",
            config={"displayModeBar": False}
        )

        component_table = report.get(
            "component_scores_table"
        )

        if isinstance(component_table, pd.DataFrame):

            st.dataframe(
                component_table,
                width="stretch",
                hide_index=True
            )

    else:

        st.info(
            "Individual metric scores are not available in this report."
        )

    st.markdown("### Credit Risk Metrics")

    metrics_table = report.get("metrics_table")

    if isinstance(metrics_table, pd.DataFrame):

        display_metrics = metrics_table.copy()

        if "Value" in display_metrics.columns:

            display_metrics["Value"] = (
                display_metrics["Value"].apply(
                    lambda value: (
                        "∞"
                        if isinstance(
                            value,
                            (int, float, np.number)
                        ) and np.isinf(value)
                        else value
                    )
                )
            )

        st.dataframe(
            display_metrics,
            width="stretch",
            hide_index=True
        )

    elif isinstance(metrics_table, list):

        st.dataframe(
            pd.DataFrame(metrics_table),
            width="stretch",
            hide_index=True
        )

    else:

        st.json(
            report.get("metrics", {})
        )

    st.markdown("### Risk Warnings")

    warnings = report.get("warnings", [])

    if warnings:

        for warning in warnings:
            st.warning(str(warning))

    else:

        st.success(
            "No warning conditions were triggered by the screening model."
        )

    with st.expander(
        "Credit Risk Model Assumptions"
    ):

        assumptions = report.get("assumptions", {})

        if isinstance(assumptions, dict):

            for key, value in assumptions.items():
                st.write(f"**{key}:** {value}")

        elif isinstance(assumptions, (list, tuple)):

            for assumption in assumptions:
                st.write(f"- {assumption}")

        else:

            st.write(assumptions)

    st.caption(
        "This is a preliminary financial screening model, not a "
        "formal credit rating. Its thresholds are not industry-adjusted. "
        "Banks and NBFCs require different financial risk metrics. "
        "Verify inputs against official company filings."
    )

    render_historical_credit_risk_analysis(result)


# ==========================================================
# 15. EQUITY RESEARCH PAGE
# ==========================================================

def render_equity_research_page():

    st.title("Equity Research")

    st.caption(
        "Fundamental analysis, financial statement research, "
        "relative valuation and intrinsic valuation for NSE-listed companies."
    )

    # ------------------------------------------------------
    # LOAD NSE STOCK DIRECTORY
    # ------------------------------------------------------

    try:

        stock_master = load_nse_stock_master()

    except Exception as error:

        st.error(
            f"Unable to load NSE stock directory: {error}"
        )
        return

    if stock_master is None or stock_master.empty:

        st.warning(
            "NSE stock directory is empty."
        )
        return

    # ------------------------------------------------------
    # FINANCIAL QUALITY COMPARISON
    # ------------------------------------------------------

    render_financial_quality_comparison(
        stock_master
    )

    # ------------------------------------------------------
    # COMPANY SELECTION
    # ------------------------------------------------------

    st.divider()

    st.subheader("Company Research Terminal")

    stock_options = (
        stock_master["SYMBOL"]
        .dropna()
        .astype(str)
        .sort_values()
        .unique()
        .tolist()
    )

    if not stock_options:

        st.warning(
            "No company symbols are available."
        )
        return

    default_symbol = (
        "RELIANCE"
        if "RELIANCE" in stock_options
        else stock_options[0]
    )

    def format_stock_option(symbol):

        company_rows = stock_master[
            stock_master["SYMBOL"].astype(str) == str(symbol)
        ]

        if not company_rows.empty:

            company_name = company_rows.iloc[0].get(
                "COMPANY_NAME",
                symbol
            )

            return f"{symbol} | {company_name}"

        return str(symbol)

    selected_symbol = st.selectbox(
        "Select NSE Company",
        stock_options,
        index=stock_options.index(default_symbol),
        format_func=format_stock_option
    )

    load_button = st.button(
        "Load Fundamental Analysis",
        type="primary",
        width="stretch"
    )

    # ------------------------------------------------------
    # FETCH FUNDAMENTAL DATA
    # ------------------------------------------------------

    if load_button:

        try:

            with st.spinner(
                f"Analysing {selected_symbol} financial data..."
            ):

                result = get_fundamental_analysis(
                    selected_symbol
                )

                st.session_state[
                    "equity_research_result"
                ] = result

                st.session_state[
                    "equity_research_symbol"
                ] = selected_symbol

        except Exception as error:

            st.error(
                f"Unable to retrieve company financials: {error}"
            )

            st.session_state.pop(
                "equity_research_result",
                None
            )

            st.session_state.pop(
                "equity_research_symbol",
                None
            )

    # ------------------------------------------------------
    # DISPLAY RESULTS
    # ------------------------------------------------------

    if (
        st.session_state.get("equity_research_symbol")
        == selected_symbol
        and "equity_research_result" in st.session_state
    ):

        result = st.session_state[
            "equity_research_result"
        ]

        ratios = result["ratios"]

        currency = ratios.get("currency") or "INR"

        st.divider()

        st.subheader(
            ratios.get("company_name", selected_symbol)
        )

        profile1, profile2, profile3 = st.columns(3)

        profile1.metric(
            "Stock Symbol",
            ratios["symbol"]
        )

        profile2.metric(
            "Sector",
            ratios.get("sector", "N/A")
        )

        profile3.metric(
            "Industry",
            ratios.get("industry", "N/A")
        )

        st.caption(
            f"Reporting currency: {currency} | "
            f"Data provider: {result['source']}"
        )

        if currency.upper() != "INR":

            st.warning(
                f"The data provider reports financial figures in "
                f"{currency}, not INR. Values are shown in their "
                "reported currency and have not been converted."
            )

        # --------------------------------------------------
        # COMPANY VALUATION
        # --------------------------------------------------

        st.divider()

        st.subheader("Company Valuation")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Market Capitalisation",
            format_currency(
                ratios.get("market_cap"),
                currency
            )
        )

        col2.metric(
            "P/E Ratio",
            format_ratio(
                ratios.get("pe_ratio")
            )
        )

        col3.metric(
            "P/B Ratio",
            format_ratio(
                ratios.get("pb_ratio")
            )
        )

        # --------------------------------------------------
        # DCF INTRINSIC VALUATION
        # --------------------------------------------------

        render_dcf_valuation(
            result=result,
            symbol=selected_symbol,
            currency=currency
        )

        # --------------------------------------------------
        # COMPARABLE COMPANY ANALYSIS
        # --------------------------------------------------

        render_comparable_company_analysis(
            stock_master=stock_master,
            selected_symbol=selected_symbol
        )

        # --------------------------------------------------
        # PROFITABILITY
        # --------------------------------------------------

        st.divider()

        st.subheader("Profitability Analysis")

        p1, p2, p3, p4 = st.columns(4)

        p1.metric(
            "Revenue",
            format_currency(
                ratios.get("revenue"),
                currency
            )
        )

        p2.metric(
            "EBITDA",
            format_currency(
                ratios.get("ebitda"),
                currency
            )
        )

        p3.metric(
            "Operating Income",
            format_currency(
                ratios.get("operating_income"),
                currency
            )
        )

        p4.metric(
            "Net Income",
            format_currency(
                ratios.get("net_income"),
                currency
            )
        )

        # --------------------------------------------------
        # PROFITABILITY MARGINS
        # --------------------------------------------------

        st.subheader("Profitability Margins")

        margin1, margin2, margin3 = st.columns(3)

        margin1.metric(
            "EBITDA Margin",
            format_percentage(
                ratios.get("ebitda_margin")
            )
        )

        margin2.metric(
            "Operating Margin",
            format_percentage(
                ratios.get("operating_margin")
            )
        )

        margin3.metric(
            "Net Profit Margin",
            format_percentage(
                ratios.get("net_profit_margin")
            )
        )

        # --------------------------------------------------
        # FINANCIAL HEALTH
        # --------------------------------------------------

        st.divider()

        st.subheader("Financial Health")

        health1, health2, health3 = st.columns(3)

        health1.metric(
            "Debt-to-Equity",
            format_ratio(
                ratios.get("debt_to_equity")
            )
        )

        health2.metric(
            "Current Ratio",
            format_ratio(
                ratios.get("current_ratio")
            )
        )

        health3.metric(
            "Earnings Per Share",
            format_currency(
                ratios.get("eps"),
                currency
            )
        )

        # --------------------------------------------------
        # CREDIT RISK & HISTORICAL FINANCIAL QUALITY
        # --------------------------------------------------

        render_credit_risk_analysis(result)

        # --------------------------------------------------
        # GROWTH ANALYSIS
        # --------------------------------------------------

        st.divider()

        st.subheader("Growth Analysis")

        growth1, growth2 = st.columns(2)

        growth1.metric(
            "Revenue Growth",
            format_percentage(
                ratios.get("revenue_growth")
            )
        )

        growth2.metric(
            "Net Profit Growth",
            format_percentage(
                ratios.get("profit_growth")
            )
        )

        st.caption(
            "Growth rates compare the two latest available annual "
            "financial statement periods. Negative base values "
            "require additional interpretation."
        )

        # --------------------------------------------------
        # FINANCIAL TREND CHART
        # --------------------------------------------------

        st.divider()

        st.subheader("Financial Performance Trends")

        render_financial_trend(
            result.get("income_statement"),
            currency
        )

        # --------------------------------------------------
        # FINANCIAL STATEMENTS
        # --------------------------------------------------

        st.divider()

        st.subheader("Financial Statements")

        with st.expander(
            "Income Statement",
            expanded=True
        ):

            display_statement(
                result.get("income_statement")
            )

        with st.expander("Balance Sheet"):

            display_statement(
                result.get("balance_sheet")
            )

        with st.expander("Cash Flow Statement"):

            display_statement(
                result.get("cash_flow")
            )

        # --------------------------------------------------
        # DATA INFORMATION
        # --------------------------------------------------

        st.divider()

        st.subheader("Data Information")

        st.write(
            f"**Data Source:** {result['source']}"
        )

        st.write(
            f"**Reporting Currency:** {currency}"
        )

        st.write(
            f"**Retrieved At:** {result['retrieved_at']}"
        )

        st.info(
            "Financial figures and ratios depend on the availability "
            "and classification of the data provider. Missing values "
            "are displayed as N/A. Verify financial statements against "
            "official company filings before using them in investment "
            "research."
        )

    else:

        st.info(
            "Select an NSE company and click "
            "'Load Fundamental Analysis' to begin."
        )
