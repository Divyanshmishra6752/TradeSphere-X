
import numpy as np
import pandas as pd
from scipy.stats import norm


# ==========================================================
# 1. INPUT VALIDATION
# ==========================================================

def validate_scenario_inputs(
    legs,
    spot_price,
    time_to_expiry,
    risk_free_rate,
    volatility
):

    if not isinstance(legs, list) or not legs:
        raise ValueError("At least one strategy leg is required.")

    if not np.isfinite(spot_price) or spot_price <= 0:
        raise ValueError("Spot price must be positive.")

    if not np.isfinite(time_to_expiry) or time_to_expiry < 0:
        raise ValueError("Time to expiry cannot be negative.")

    if not np.isfinite(risk_free_rate):
        raise ValueError("Risk-free rate must be finite.")

    if not np.isfinite(volatility) or volatility <= 0:
        raise ValueError("Volatility must be positive.")

    required_columns = [
        "strike",
        "premium",
        "option_type",
        "position",
        "quantity"
    ]

    for index, leg in enumerate(legs):

        if not isinstance(leg, dict):
            raise TypeError(f"Leg {index + 1} must be a dictionary.")

        for column in required_columns:

            if column not in leg:
                raise ValueError(
                    f"Leg {index + 1} is missing {column}."
                )

        if not np.isfinite(leg["strike"]) or leg["strike"] <= 0:
            raise ValueError("Strike prices must be positive.")

        if not np.isfinite(leg["premium"]) or leg["premium"] < 0:
            raise ValueError("Premium cannot be negative.")

        if leg["option_type"].lower() not in ["call", "put"]:
            raise ValueError("Option type must be call or put.")

        if leg["position"].lower() not in ["long", "short"]:
            raise ValueError("Position must be long or short.")

        if (
            not isinstance(leg["quantity"], (int, np.integer))
            or leg["quantity"] <= 0
        ):
            raise ValueError("Quantity must be a positive integer.")


# ==========================================================
# 2. BLACK-SCHOLES OPTION PRICING
# ==========================================================

def calculate_scenario_option_price(
    spot_price,
    strike_price,
    time_to_expiry,
    risk_free_rate,
    volatility,
    option_type
):

    if time_to_expiry <= 0:

        if option_type == "call":
            return max(spot_price - strike_price, 0)

        return max(strike_price - spot_price, 0)

    if volatility <= 0:

        discounted_strike = (
            strike_price *
            np.exp(-risk_free_rate * time_to_expiry)
        )

        if option_type == "call":
            return max(spot_price - discounted_strike, 0)

        return max(discounted_strike - spot_price, 0)

    sqrt_time = np.sqrt(time_to_expiry)

    d1 = (
        np.log(spot_price / strike_price)
        + (
            risk_free_rate
            + 0.5 * volatility ** 2
        ) * time_to_expiry
    ) / (volatility * sqrt_time)

    d2 = d1 - volatility * sqrt_time

    if option_type == "call":

        price = (
            spot_price * norm.cdf(d1)
            - strike_price
            * np.exp(-risk_free_rate * time_to_expiry)
            * norm.cdf(d2)
        )

    else:

        price = (
            strike_price
            * np.exp(-risk_free_rate * time_to_expiry)
            * norm.cdf(-d2)
            - spot_price * norm.cdf(-d1)
        )

    return max(float(price), 0.0)


# ==========================================================
# 3. CALCULATE STRATEGY VALUE
# ==========================================================

def calculate_strategy_scenario_value(
    legs,
    spot_price,
    time_to_expiry,
    risk_free_rate,
    volatility
):

    total_value = 0.0
    total_pnl = 0.0

    for leg in legs:

        option_type = leg["option_type"].lower()
        position = leg["position"].lower()

        option_price = calculate_scenario_option_price(
            spot_price=spot_price,
            strike_price=leg["strike"],
            time_to_expiry=time_to_expiry,
            risk_free_rate=risk_free_rate,
            volatility=volatility,
            option_type=option_type
        )

        quantity = leg["quantity"]

        direction = 1 if position == "long" else -1

        leg_value = direction * option_price * quantity

        leg_pnl = (
            direction
            * (option_price - leg["premium"])
            * quantity
        )

        total_value += leg_value
        total_pnl += leg_pnl

    return {
        "Strategy Value": total_value,
        "Strategy P&L": total_pnl
    }


# ==========================================================
# 4. GENERATE SCENARIO GRID
# ==========================================================

def generate_scenario_grid(
    legs,
    spot_price,
    time_to_expiry,
    risk_free_rate,
    volatility,
    spot_changes=None,
    volatility_changes=None,
    days_forward=None
):

    if spot_changes is None:
        spot_changes = [-20, -15, -10, -5, 0, 5, 10, 15, 20]

    if volatility_changes is None:
        volatility_changes = [-20, -10, 0, 10, 20]

    if days_forward is None:
        days_forward = [0, 7, 14, 30, 60]

    for value in spot_changes + volatility_changes:
        if not np.isfinite(value):
            raise ValueError("Scenario changes must be finite.")

    for days in days_forward:
        if (
            not isinstance(days, (int, np.integer))
            or days < 0
        ):
            raise ValueError(
                "Days forward must be non-negative integers."
            )

    if any(change <= -100 for change in spot_changes):
        raise ValueError("Spot price cannot fall to zero or below.")

    if any(change <= -100 for change in volatility_changes):
        raise ValueError("Volatility cannot fall to zero or below.")

    results = []

    for spot_change in spot_changes:

        scenario_spot = (
            spot_price * (1 + spot_change / 100)
        )

        for volatility_change in volatility_changes:

            scenario_volatility = (
                volatility + volatility_change / 100
            )

            if scenario_volatility <= 0:
                continue

            for days in days_forward:

                scenario_time = max(
                    time_to_expiry - days / 365,
                    0
                )

                result = calculate_strategy_scenario_value(
                    legs=legs,
                    spot_price=scenario_spot,
                    time_to_expiry=scenario_time,
                    risk_free_rate=risk_free_rate,
                    volatility=scenario_volatility
                )

                results.append({

                    "Spot Change (%)": spot_change,

                    "Scenario Spot": scenario_spot,

                    "Volatility Change (pp)": volatility_change,

                    "Scenario Volatility (%)":
                        scenario_volatility * 100,

                    "Days Forward": days,

                    "Remaining Days":
                        scenario_time * 365,

                    "Strategy Value":
                        result["Strategy Value"],

                    "Strategy P&L":
                        result["Strategy P&L"]

                })

    if not results:
        raise ValueError("No valid scenarios could be generated.")

    return pd.DataFrame(results)


# ==========================================================
# 5. GENERATE OPTIONS SCENARIO REPORT
# ==========================================================

def generate_options_scenario_report(
    legs,
    spot_price,
    time_to_expiry,
    risk_free_rate,
    volatility,
    spot_changes=None,
    volatility_changes=None,
    days_forward=None
):

    validate_scenario_inputs(
        legs=legs,
        spot_price=spot_price,
        time_to_expiry=time_to_expiry,
        risk_free_rate=risk_free_rate,
        volatility=volatility
    )

    scenarios = generate_scenario_grid(
        legs=legs,
        spot_price=spot_price,
        time_to_expiry=time_to_expiry,
        risk_free_rate=risk_free_rate,
        volatility=volatility,
        spot_changes=spot_changes,
        volatility_changes=volatility_changes,
        days_forward=days_forward
    )

    best_scenario = scenarios.loc[
        scenarios["Strategy P&L"].idxmax()
    ]

    worst_scenario = scenarios.loc[
        scenarios["Strategy P&L"].idxmin()
    ]

    summary = {
        "Total Scenarios": len(scenarios),

        "Best Scenario P&L":
            float(best_scenario["Strategy P&L"]),

        "Worst Scenario P&L":
            float(worst_scenario["Strategy P&L"]),

        "Average Scenario P&L":
            float(scenarios["Strategy P&L"].mean()),

        "Profitable Scenarios (%)":
            float(
                (scenarios["Strategy P&L"] > 0).mean() * 100
            ),

        "Loss Scenarios (%)":
            float(
                (scenarios["Strategy P&L"] < 0).mean() * 100
            )
    }

    return {
        "summary": summary,
        "scenarios": scenarios,
        "best_scenario": best_scenario.to_dict(),
        "worst_scenario": worst_scenario.to_dict()
    }
