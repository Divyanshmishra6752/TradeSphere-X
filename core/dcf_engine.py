
import math
import pandas as pd


# ==========================================================
# 1. VALIDATION HELPERS
# ==========================================================

def _to_finite_float(value, field_name):

    if isinstance(value, bool):
        raise ValueError(
            f"{field_name} must be numeric, not boolean."
        )

    try:
        value = float(value)

    except (TypeError, ValueError, OverflowError):
        raise ValueError(
            f"{field_name} must be numeric."
        )

    if not math.isfinite(value):
        raise ValueError(
            f"{field_name} must be a finite number."
        )

    return value


def _validate_dcf_result(value, field_name):

    if not math.isfinite(value):
        raise ValueError(
            f"DCF calculation produced an invalid {field_name}. "
            "Check your financial assumptions."
        )

    return float(value)


# ==========================================================
# 2. INPUT VALIDATION
# ==========================================================

def validate_dcf_inputs(inputs):

    if not isinstance(inputs, dict):
        raise ValueError(
            "DCF inputs must be provided as a dictionary."
        )

    required_fields = [
        "base_revenue",
        "revenue_growth_rates",
        "ebit_margin",
        "tax_rate",
        "da_percentage",
        "capex_percentage",
        "nwc_percentage",
        "wacc",
        "terminal_growth_rate",
        "net_debt",
        "shares_outstanding"
    ]

    for field in required_fields:

        if field not in inputs:
            raise ValueError(
                f"Missing DCF input: {field}"
            )

    numeric_fields = [
        "base_revenue",
        "ebit_margin",
        "tax_rate",
        "da_percentage",
        "capex_percentage",
        "nwc_percentage",
        "wacc",
        "terminal_growth_rate",
        "net_debt",
        "shares_outstanding"
    ]

    validated = {}

    for field in numeric_fields:

        validated[field] = _to_finite_float(
            inputs[field],
            field
        )

    growth_rates = inputs["revenue_growth_rates"]

    if not isinstance(growth_rates, (list, tuple)):
        raise ValueError(
            "Revenue growth rates must be a list or tuple."
        )

    if not growth_rates:
        raise ValueError(
            "At least one forecast year is required."
        )

    if len(growth_rates) > 10:
        raise ValueError(
            "Maximum forecast period is 10 years."
        )

    validated_growth_rates = []

    for growth in growth_rates:

        growth = _to_finite_float(
            growth,
            "Revenue growth rate"
        )

        if growth <= -1:
            raise ValueError(
                "Revenue growth cannot be -100% or lower."
            )

        validated_growth_rates.append(growth)

    if validated["base_revenue"] <= 0:
        raise ValueError(
            "Base revenue must be positive."
        )

    if validated["shares_outstanding"] <= 0:
        raise ValueError(
            "Shares outstanding must be positive."
        )

    if not 0 <= validated["tax_rate"] <= 1:
        raise ValueError(
            "Tax rate must be between 0 and 1."
        )

    if validated["da_percentage"] < 0:
        raise ValueError(
            "Depreciation percentage cannot be negative."
        )

    if validated["capex_percentage"] < 0:
        raise ValueError(
            "Capital expenditure percentage cannot be negative."
        )

    # Negative NWC as a percentage of revenue is permitted.
    # This can occur in businesses with negative working capital.

    if validated["wacc"] <= 0:
        raise ValueError(
            "WACC must be greater than zero."
        )

    if validated["terminal_growth_rate"] <= -1:
        raise ValueError(
            "Terminal growth rate must be greater than -100%."
        )

    if (
        validated["wacc"]
        <= validated["terminal_growth_rate"]
    ):
        raise ValueError(
            "WACC must be greater than terminal growth rate."
        )

    return True


# ==========================================================
# 3. PROJECT FREE CASH FLOW TO FIRM
# ==========================================================

def project_fcff(inputs):

    """
    Forecast Free Cash Flow to Firm.

    FCFF =
        EBIT * (1 - Tax Rate)
        + Depreciation & Amortisation
        - Capital Expenditure
        - Change in Net Working Capital

    All financial amounts must use consistent units.

    Percentage assumptions are supplied as decimals.

    Example:
        10% = 0.10
        15% = 0.15
    """

    validate_dcf_inputs(inputs)

    base_revenue = float(inputs["base_revenue"])
    growth_rates = inputs["revenue_growth_rates"]

    ebit_margin = float(inputs["ebit_margin"])
    tax_rate = float(inputs["tax_rate"])

    da_percentage = float(inputs["da_percentage"])
    capex_percentage = float(inputs["capex_percentage"])
    nwc_percentage = float(inputs["nwc_percentage"])

    projections = []

    previous_revenue = base_revenue

    for year, growth_rate in enumerate(
        growth_rates,
        start=1
    ):

        growth_rate = float(growth_rate)

        revenue = previous_revenue * (1 + growth_rate)

        ebit = revenue * ebit_margin

        nopat = ebit * (1 - tax_rate)

        depreciation = revenue * da_percentage

        capex = revenue * capex_percentage

        previous_nwc = previous_revenue * nwc_percentage

        current_nwc = revenue * nwc_percentage

        change_in_nwc = current_nwc - previous_nwc

        fcff = (
            nopat
            + depreciation
            - capex
            - change_in_nwc
        )

        values_to_check = {
            "Revenue": revenue,
            "EBIT": ebit,
            "NOPAT": nopat,
            "Depreciation": depreciation,
            "CapEx": capex,
            "Change in NWC": change_in_nwc,
            "FCFF": fcff
        }

        for name, value in values_to_check.items():

            _validate_dcf_result(
                value,
                name
            )

        projections.append({
            "Year": f"Year {year}",
            "Revenue": revenue,
            "Revenue Growth": growth_rate * 100,
            "EBIT": ebit,
            "NOPAT": nopat,
            "Depreciation & Amortisation": depreciation,
            "Capital Expenditure": capex,
            "Change in NWC": change_in_nwc,
            "Free Cash Flow to Firm": fcff,
            "FCFF": fcff
        })

        previous_revenue = revenue

    return pd.DataFrame(projections)


# ==========================================================
# 4. DCF VALUATION
# ==========================================================

def calculate_dcf_valuation(inputs):

    """
    Calculate:

    1. Forecast FCFF
    2. Present value of forecast cash flows
    3. Terminal value
    4. Present value of terminal value
    5. Enterprise value
    6. Equity value
    7. Intrinsic value per share

    Units must be consistent.

    Example:
        Revenue: INR crore
        Net debt: INR crore
        Shares outstanding: crore shares

    Result: INR per share.
    """

    validate_dcf_inputs(inputs)

    projections = project_fcff(inputs)

    wacc = float(inputs["wacc"])

    terminal_growth = float(
        inputs["terminal_growth_rate"]
    )

    net_debt = float(inputs["net_debt"])

    shares = float(inputs["shares_outstanding"])

    forecast_years = len(projections)

    # ------------------------------------------------------
    # PRESENT VALUE OF FORECAST CASH FLOWS
    # ------------------------------------------------------

    projections["Discount Period"] = range(
        1,
        forecast_years + 1
    )

    projections["Discount Factor"] = (
        1 /
        (
            (1 + wacc)
            ** projections["Discount Period"]
        )
    )

    projections["Present Value of FCFF"] = (
        projections["Free Cash Flow to Firm"]
        * projections["Discount Factor"]
    )

    pv_forecast_cash_flows = float(
        projections["Present Value of FCFF"].sum()
    )

    _validate_dcf_result(
        pv_forecast_cash_flows,
        "present value of forecast cash flows"
    )

    # ------------------------------------------------------
    # TERMINAL VALUE
    # ------------------------------------------------------

    final_fcff = float(
        projections["Free Cash Flow to Firm"].iloc[-1]
    )

    terminal_fcff = (
        final_fcff * (1 + terminal_growth)
    )

    terminal_value = (
        terminal_fcff /
        (wacc - terminal_growth)
    )

    terminal_discount_factor = (
        1 /
        ((1 + wacc) ** forecast_years)
    )

    present_value_terminal = (
        terminal_value *
        terminal_discount_factor
    )

    _validate_dcf_result(
        terminal_fcff,
        "terminal FCFF"
    )

    _validate_dcf_result(
        terminal_value,
        "terminal value"
    )

    _validate_dcf_result(
        terminal_discount_factor,
        "terminal discount factor"
    )

    _validate_dcf_result(
        present_value_terminal,
        "present value of terminal value"
    )

    # ------------------------------------------------------
    # ENTERPRISE VALUE
    # ------------------------------------------------------

    enterprise_value = (
        pv_forecast_cash_flows +
        present_value_terminal
    )

    _validate_dcf_result(
        enterprise_value,
        "enterprise value"
    )

    # ------------------------------------------------------
    # EQUITY VALUE
    # ------------------------------------------------------

    equity_value = enterprise_value - net_debt

    _validate_dcf_result(
        equity_value,
        "equity value"
    )

    # ------------------------------------------------------
    # INTRINSIC VALUE PER SHARE
    # ------------------------------------------------------

    intrinsic_value_per_share = (
        equity_value / shares
    )

    _validate_dcf_result(
        intrinsic_value_per_share,
        "intrinsic value per share"
    )

    # ------------------------------------------------------
    # TERMINAL VALUE CONTRIBUTION
    # ------------------------------------------------------

    if enterprise_value > 0:

        terminal_value_percentage = (
            present_value_terminal /
            enterprise_value * 100
        )

        _validate_dcf_result(
            terminal_value_percentage,
            "terminal value contribution"
        )

    else:
        terminal_value_percentage = None

    # ------------------------------------------------------
    # ASSUMPTIONS
    # ------------------------------------------------------

    assumptions = {

        "Base Revenue": float(
            inputs["base_revenue"]
        ),

        "Forecast Years": forecast_years,

        "EBIT Margin (%)": (
            float(inputs["ebit_margin"]) * 100
        ),

        "Tax Rate (%)": (
            float(inputs["tax_rate"]) * 100
        ),

        "D&A as % of Revenue": (
            float(inputs["da_percentage"]) * 100
        ),

        "CapEx as % of Revenue": (
            float(inputs["capex_percentage"]) * 100
        ),

        "NWC as % of Revenue": (
            float(inputs["nwc_percentage"]) * 100
        ),

        "WACC (%)": wacc * 100,

        "Terminal Growth Rate (%)": (
            terminal_growth * 100
        ),

        "Net Debt": net_debt,

        "Shares Outstanding": shares,

        "Forecast Method": (
            "Revenue-driven FCFF projection."
        ),

        "Terminal Value Method": (
            "Gordon Growth Perpetuity Method."
        ),

        "Discounting Convention": (
            "Year-end discounting convention."
        ),

        "NWC Treatment": (
            "Change in NWC is calculated using the "
            "assumed NWC percentage of revenue."
        ),

        "Limitations": (
            "The model assumes stable long-term economics. "
            "Actual results may differ due to business cycles, "
            "competition, capital requirements and market conditions."
        )
    }

    # ------------------------------------------------------
    # RETURN REPORT
    # ------------------------------------------------------

    return {

        "projections": projections,

        # Canonical keys

        "pv_forecast_cash_flows": float(
            pv_forecast_cash_flows
        ),

        "present_value_terminal": float(
            present_value_terminal
        ),

        # Compatibility keys

        "pv_forecast_fcff": float(
            pv_forecast_cash_flows
        ),

        "pv_terminal_value": float(
            present_value_terminal
        ),

        "terminal_fcff": float(
            terminal_fcff
        ),

        "terminal_value": float(
            terminal_value
        ),

        "terminal_discount_factor": float(
            terminal_discount_factor
        ),

        "enterprise_value": float(
            enterprise_value
        ),

        "net_debt": float(
            net_debt
        ),

        "equity_value": float(
            equity_value
        ),

        "intrinsic_value_per_share": float(
            intrinsic_value_per_share
        ),

        "terminal_value_percentage": (
            float(terminal_value_percentage)
            if terminal_value_percentage is not None
            else None
        ),

        "wacc": float(wacc),

        "terminal_growth_rate": float(
            terminal_growth
        ),

        "assumptions": assumptions
    }


# ==========================================================
# 5. DCF VALUATION SUMMARY
# ==========================================================

def generate_dcf_summary(report):

    if not isinstance(report, dict):
        raise ValueError(
            "DCF report must be provided as a dictionary."
        )

    required_fields = [
        "intrinsic_value_per_share",
        "enterprise_value",
        "equity_value",
        "pv_forecast_cash_flows",
        "present_value_terminal",
        "terminal_value_percentage",
        "wacc",
        "terminal_growth_rate"
    ]

    for field in required_fields:

        if field not in report:
            raise ValueError(
                f"DCF report is missing required field: {field}"
            )

    intrinsic_value = _to_finite_float(
        report["intrinsic_value_per_share"],
        "Intrinsic value per share"
    )

    enterprise_value = _to_finite_float(
        report["enterprise_value"],
        "Enterprise value"
    )

    equity_value = _to_finite_float(
        report["equity_value"],
        "Equity value"
    )

    pv_forecast = _to_finite_float(
        report["pv_forecast_cash_flows"],
        "PV of forecast cash flows"
    )

    pv_terminal = _to_finite_float(
        report["present_value_terminal"],
        "Present value of terminal value"
    )

    wacc = _to_finite_float(
        report["wacc"],
        "WACC"
    )

    terminal_growth = _to_finite_float(
        report["terminal_growth_rate"],
        "Terminal growth rate"
    )

    terminal_percentage = report[
        "terminal_value_percentage"
    ]

    if terminal_percentage is not None:

        terminal_percentage = _to_finite_float(
            terminal_percentage,
            "Terminal value contribution"
        )

    return {

        "Intrinsic Value Per Share": intrinsic_value,

        "Enterprise Value": enterprise_value,

        "Equity Value": equity_value,

        "PV of Forecast Cash Flows": pv_forecast,

        "Present Value of Terminal Value": pv_terminal,

        "Terminal Value Contribution (%)": terminal_percentage,

        "WACC (%)": wacc * 100,

        "Terminal Growth Rate (%)": (
            terminal_growth * 100
        )
    }
