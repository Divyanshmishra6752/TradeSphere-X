
import math
import pandas as pd

from core.dcf_engine import (
    validate_dcf_inputs,
    calculate_dcf_valuation
)


# ==========================================================
# 1. SAFE NUMERIC CONVERSION
# ==========================================================

def safe_float(value, field_name):

    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be numeric.")

    try:
        converted = float(value)

    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{field_name} must be numeric.")

    if not math.isfinite(converted):
        raise ValueError(
            f"{field_name} must be a finite number."
        )

    return converted


# ==========================================================
# 2. VALIDATE SENSITIVITY INPUTS
# ==========================================================

def validate_sensitivity_inputs(
    inputs,
    wacc_variations,
    terminal_growth_variations
):

    validate_dcf_inputs(inputs)

    if not isinstance(wacc_variations, (list, tuple)):
        raise ValueError(
            "WACC variations must be a list or tuple."
        )

    if not isinstance(
        terminal_growth_variations,
        (list, tuple)
    ):
        raise ValueError(
            "Terminal growth variations must be a list or tuple."
        )

    if not wacc_variations:
        raise ValueError(
            "At least one WACC variation is required."
        )

    if not terminal_growth_variations:
        raise ValueError(
            "At least one terminal growth variation is required."
        )

    if len(wacc_variations) > 15:
        raise ValueError(
            "Maximum 15 WACC sensitivity values allowed."
        )

    if len(terminal_growth_variations) > 15:
        raise ValueError(
            "Maximum 15 terminal growth sensitivity values allowed."
        )

    validated_wacc = [
        safe_float(value, "WACC variation")
        for value in wacc_variations
    ]

    validated_growth = [
        safe_float(value, "Terminal growth variation")
        for value in terminal_growth_variations
    ]

    if len(set(validated_wacc)) != len(validated_wacc):
        raise ValueError(
            "WACC variations must not contain duplicate values."
        )

    if len(set(validated_growth)) != len(validated_growth):
        raise ValueError(
            "Terminal growth variations must not contain duplicate values."
        )

    return True


# ==========================================================
# 3. GENERATE DCF SENSITIVITY MATRIX
# ==========================================================

def generate_dcf_sensitivity_matrix(
    inputs,
    wacc_variations=None,
    terminal_growth_variations=None
):

    """
    Generate a DCF sensitivity matrix.

    Sensitivity variations are additive decimal changes.

    Examples:
        -0.02 = decrease by 2 percentage points
         0.00 = no change
         0.02 = increase by 2 percentage points

    Rows:
        WACC

    Columns:
        Terminal growth rate

    Invalid combinations where:
        WACC <= 0
        Terminal growth <= -100%
        WACC <= terminal growth

    are represented as NaN.

    All financial inputs must use consistent units.
    """

    if wacc_variations is None:

        wacc_variations = [
            -0.02,
            -0.01,
            0.00,
            0.01,
            0.02
        ]

    if terminal_growth_variations is None:

        terminal_growth_variations = [
            -0.02,
            -0.01,
            0.00,
            0.01,
            0.02
        ]

    validate_sensitivity_inputs(
        inputs,
        wacc_variations,
        terminal_growth_variations
    )

    base_wacc = safe_float(
        inputs["wacc"],
        "Base WACC"
    )

    base_growth = safe_float(
        inputs["terminal_growth_rate"],
        "Base terminal growth rate"
    )

    wacc_changes = [
        safe_float(value, "WACC variation")
        for value in wacc_variations
    ]

    growth_changes = [
        safe_float(value, "Terminal growth variation")
        for value in terminal_growth_variations
    ]

    wacc_values = [
        base_wacc + change
        for change in wacc_changes
    ]

    growth_values = [
        base_growth + change
        for change in growth_changes
    ]

    if not all(math.isfinite(value) for value in wacc_values):
        raise ValueError(
            "WACC sensitivity scenarios contain invalid values."
        )

    if not all(math.isfinite(value) for value in growth_values):
        raise ValueError(
            "Terminal growth sensitivity scenarios contain invalid values."
        )

    matrix = []

    for wacc in wacc_values:

        row = []

        for growth in growth_values:

            # --------------------------------------------------
            # INVALID SCENARIO CHECK
            # --------------------------------------------------

            if (
                wacc <= 0
                or growth <= -1
                or wacc <= growth
            ):

                row.append(float("nan"))
                continue

            scenario_inputs = inputs.copy()

            scenario_inputs["wacc"] = wacc

            scenario_inputs["terminal_growth_rate"] = growth

            try:

                report = calculate_dcf_valuation(
                    scenario_inputs
                )

                intrinsic_value = safe_float(
                    report["intrinsic_value_per_share"],
                    "Scenario intrinsic value"
                )

                row.append(intrinsic_value)

            except (
                ValueError,
                TypeError,
                KeyError,
                ZeroDivisionError,
                OverflowError
            ):

                row.append(float("nan"))

        matrix.append(row)

    # --------------------------------------------------
    # LABEL GENERATION
    # --------------------------------------------------

    # Four decimal places in percentage terms help avoid
    # duplicate labels caused by ordinary two-decimal rounding.

    wacc_labels = [
        f"{value * 100:.4f}%"
        for value in wacc_values
    ]

    growth_labels = [
        f"{value * 100:.4f}%"
        for value in growth_values
    ]

    if len(set(wacc_labels)) != len(wacc_labels):
        raise ValueError(
            "WACC sensitivity labels are not unique. "
            "Use variations with greater separation."
        )

    if len(set(growth_labels)) != len(growth_labels):
        raise ValueError(
            "Terminal growth labels are not unique. "
            "Use variations with greater separation."
        )

    # --------------------------------------------------
    # DATAFRAME
    # --------------------------------------------------

    sensitivity_df = pd.DataFrame(
        matrix,
        index=wacc_labels,
        columns=growth_labels,
        dtype=float
    )

    sensitivity_df.index.name = "WACC"

    sensitivity_df.columns.name = "Terminal Growth Rate"

    return sensitivity_df


# ==========================================================
# 4. GENERATE COMPLETE SENSITIVITY REPORT
# ==========================================================

def generate_dcf_sensitivity_report(
    inputs,
    current_market_price=None,
    wacc_variations=None,
    terminal_growth_variations=None
):

    """
    Generate a complete DCF sensitivity report.

    Includes:

    1. Base DCF valuation
    2. WACC and terminal growth sensitivity matrix
    3. Best-case valid scenario
    4. Worst-case valid scenario
    5. Current market price comparison
    6. Upside/downside analysis

    Sensitivity results are model scenarios, not forecasts
    or guaranteed market outcomes.
    """

    validate_dcf_inputs(inputs)

    # --------------------------------------------------
    # MARKET PRICE VALIDATION
    # --------------------------------------------------

    if current_market_price is not None:

        current_market_price = safe_float(
            current_market_price,
            "Current market price"
        )

        if current_market_price <= 0:

            raise ValueError(
                "Current market price must be positive."
            )

    # --------------------------------------------------
    # BASE VALUATION
    # --------------------------------------------------

    base_report = calculate_dcf_valuation(inputs)

    base_intrinsic_value = safe_float(
        base_report["intrinsic_value_per_share"],
        "Base intrinsic value"
    )

    # --------------------------------------------------
    # SENSITIVITY MATRIX
    # --------------------------------------------------

    sensitivity_matrix = generate_dcf_sensitivity_matrix(
        inputs=inputs,
        wacc_variations=wacc_variations,
        terminal_growth_variations=terminal_growth_variations
    )

    # --------------------------------------------------
    # VALID SCENARIO EXTRACTION
    # --------------------------------------------------

    valid_values = sensitivity_matrix.to_numpy().flatten()

    valid_values = [
        float(value)
        for value in valid_values
        if math.isfinite(float(value))
    ]

    if not valid_values:

        raise ValueError(
            "No valid sensitivity scenarios could be calculated. "
            "Adjust WACC or terminal growth variations."
        )

    best_case_value = max(valid_values)

    worst_case_value = min(valid_values)

    sensitivity_range = (
        best_case_value - worst_case_value
    )

    # --------------------------------------------------
    # UPSIDE / DOWNSIDE
    # --------------------------------------------------

    upside_downside = None

    if current_market_price is not None:

        upside_downside = (
            (
                base_intrinsic_value
                - current_market_price
            )
            / current_market_price
        ) * 100

        if not math.isfinite(upside_downside):

            raise ValueError(
                "Upside/downside calculation produced an invalid result."
            )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    summary = {

        "Base Intrinsic Value Per Share": (
            base_intrinsic_value
        ),

        "Best Case Intrinsic Value": (
            best_case_value
        ),

        "Worst Case Intrinsic Value": (
            worst_case_value
        ),

        "Sensitivity Range": (
            sensitivity_range
        ),

        "Base WACC (%)": (
            float(inputs["wacc"]) * 100
        ),

        "Base Terminal Growth Rate (%)": (
            float(inputs["terminal_growth_rate"]) * 100
        ),

        "Current Market Price": (
            current_market_price
        ),

        "Upside / Downside (%)": (
            upside_downside
        )
    }

    # --------------------------------------------------
    # RETURN REPORT
    # --------------------------------------------------

    return {

        "base_report": base_report,

        "sensitivity_matrix": sensitivity_matrix,

        "summary": summary,

        "best_case_value": best_case_value,

        "worst_case_value": worst_case_value,

        "base_intrinsic_value": base_intrinsic_value,

        "current_market_price": current_market_price,

        "upside_downside_percentage": upside_downside
    }


# ==========================================================
# 5. EXPORT SENSITIVITY MATRIX
# ==========================================================

def export_dcf_sensitivity_csv(
    sensitivity_matrix,
    file_path="dcf_sensitivity_analysis.csv"
):

    """
    Export the DCF sensitivity matrix to CSV.

    Invalid scenarios represented by NaN remain blank
    in the exported CSV.
    """

    if not isinstance(sensitivity_matrix, pd.DataFrame):

        raise ValueError(
            "Sensitivity matrix must be a pandas DataFrame."
        )

    if sensitivity_matrix.empty:

        raise ValueError(
            "Cannot export an empty sensitivity matrix."
        )

    if not sensitivity_matrix.index.is_unique:

        raise ValueError(
            "Sensitivity matrix contains duplicate row labels."
        )

    if not sensitivity_matrix.columns.is_unique:

        raise ValueError(
            "Sensitivity matrix contains duplicate column labels."
        )

    if not isinstance(file_path, str) or not file_path.strip():

        raise ValueError(
            "A valid CSV file path must be provided."
        )

    try:

        numeric_matrix = sensitivity_matrix.astype(float)

    except (TypeError, ValueError):

        raise ValueError(
            "Sensitivity matrix must contain numeric values."
        )

    numeric_matrix.to_csv(file_path)

    return file_path
