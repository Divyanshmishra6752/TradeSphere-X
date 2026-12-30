
import numpy as np

from core.options_engine import calculate_option_greeks


# ==========================================================
# 1. INPUT VALIDATION
# ==========================================================

def validate_strategy_greeks_inputs(
    spot_price,
    time_to_expiry,
    risk_free_rate,
    volatility,
    legs
):

    values = [
        spot_price,
        time_to_expiry,
        risk_free_rate,
        volatility
    ]

    if not all(np.isfinite(value) for value in values):
        raise ValueError("All market inputs must be finite.")

    if spot_price <= 0:
        raise ValueError("Spot price must be positive.")

    if time_to_expiry <= 0:
        raise ValueError("Time to expiry must be positive.")

    if volatility <= 0:
        raise ValueError("Volatility must be positive.")

    if not isinstance(legs, (list, tuple)) or not legs:
        raise ValueError("At least one option leg is required.")

    for index, leg in enumerate(legs):

        required = [
            "strike",
            "option_type",
            "position",
            "quantity"
        ]

        for field in required:
            if field not in leg:
                raise ValueError(
                    f"Leg {index + 1} is missing {field}."
                )

        strike = float(leg["strike"])
        quantity = float(leg["quantity"])

        if not np.isfinite(strike) or strike <= 0:
            raise ValueError(
                f"Leg {index + 1} has an invalid strike."
            )

        if (
            not np.isfinite(quantity)
            or quantity <= 0
            or int(quantity) != quantity
        ):
            raise ValueError(
                f"Leg {index + 1} has an invalid quantity."
            )

        if str(leg["option_type"]).lower() not in ["call", "put"]:
            raise ValueError(
                f"Leg {index + 1} must be a call or put."
            )

        if str(leg["position"]).lower() not in ["long", "short"]:
            raise ValueError(
                f"Leg {index + 1} must be long or short."
            )


# ==========================================================
# 2. CALCULATE INDIVIDUAL LEG GREEKS
# ==========================================================

def calculate_individual_leg_greeks(
    spot_price,
    time_to_expiry,
    risk_free_rate,
    volatility,
    legs
):

    validate_strategy_greeks_inputs(
        spot_price,
        time_to_expiry,
        risk_free_rate,
        volatility,
        legs
    )

    results = []

    for index, leg in enumerate(legs):

        option_type = leg["option_type"].lower()
        position = leg["position"].lower()

        quantity = int(leg["quantity"])

        direction = 1 if position == "long" else -1

        greeks = calculate_option_greeks(
            spot_price=spot_price,
            strike_price=float(leg["strike"]),
            time_to_expiry=time_to_expiry,
            risk_free_rate=risk_free_rate,
            volatility=volatility,
            option_type=option_type
        )

        multiplier = direction * quantity

        results.append({
            "Leg": leg.get("name", f"Leg {index + 1}"),
            "Option Type": option_type.title(),
            "Position": position.title(),
            "Strike Price": float(leg["strike"]),
            "Quantity": quantity,
            "Delta": greeks["Delta"] * multiplier,
            "Gamma": greeks["Gamma"] * multiplier,
            "Theta": greeks["Theta"] * multiplier,
            "Vega": greeks["Vega"] * multiplier,
            "Rho": greeks["Rho"] * multiplier
        })

    return results


# ==========================================================
# 3. CALCULATE COMBINED STRATEGY GREEKS
# ==========================================================

def calculate_combined_strategy_greeks(
    spot_price,
    time_to_expiry,
    risk_free_rate,
    volatility,
    legs
):

    individual_results = calculate_individual_leg_greeks(
        spot_price=spot_price,
        time_to_expiry=time_to_expiry,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        legs=legs
    )

    greek_names = [
        "Delta",
        "Gamma",
        "Theta",
        "Vega",
        "Rho"
    ]

    combined = {}

    for greek in greek_names:

        combined[greek] = float(
            sum(
                leg[greek]
                for leg in individual_results
            )
        )

    return {
        "Combined Greeks": combined,
        "Individual Leg Greeks": individual_results
    }


# ==========================================================
# 4. GENERATE STRATEGY GREEKS REPORT
# ==========================================================

def generate_strategy_greeks_report(
    spot_price,
    time_to_expiry,
    risk_free_rate,
    volatility,
    legs
):

    result = calculate_combined_strategy_greeks(
        spot_price=spot_price,
        time_to_expiry=time_to_expiry,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        legs=legs
    )

    combined = result["Combined Greeks"]

    return {
        "Net Delta": combined["Delta"],
        "Net Gamma": combined["Gamma"],
        "Net Theta": combined["Theta"],
        "Net Vega": combined["Vega"],
        "Net Rho": combined["Rho"],
        "Individual Leg Greeks": result["Individual Leg Greeks"],
        "Units": {
            "Delta": "Underlying price sensitivity",
            "Gamma": "Delta change per ₹1 underlying move",
            "Theta": "Premium change per calendar day",
            "Vega": "Premium change per 1 percentage-point volatility move",
            "Rho": "Premium change per 1 percentage-point rate move"
        }
    }
