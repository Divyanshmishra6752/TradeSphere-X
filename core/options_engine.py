
import numpy as np
import pandas as pd
from scipy.stats import norm


# ==========================================================
# 1. INPUT VALIDATION
# ==========================================================

def validate_option_inputs(
    spot_price,
    strike_price,
    time_to_expiry,
    risk_free_rate,
    volatility
):
    values = [
        spot_price,
        strike_price,
        time_to_expiry,
        risk_free_rate,
        volatility
    ]

    if not all(np.isfinite(v) for v in values):
        raise ValueError("All inputs must be finite numbers.")

    if spot_price <= 0:
        raise ValueError("Spot price must be positive.")

    if strike_price <= 0:
        raise ValueError("Strike price must be positive.")

    if time_to_expiry <= 0:
        raise ValueError("Time to expiry must be positive.")

    if volatility <= 0:
        raise ValueError("Volatility must be positive.")


# ==========================================================
# 2. BLACK-SCHOLES CALCULATION
# ==========================================================

def calculate_d1_d2(
    spot_price,
    strike_price,
    time_to_expiry,
    risk_free_rate,
    volatility
):

    validate_option_inputs(
        spot_price,
        strike_price,
        time_to_expiry,
        risk_free_rate,
        volatility
    )

    d1 = (
        np.log(spot_price / strike_price)
        + (
            risk_free_rate
            + 0.5 * volatility ** 2
        ) * time_to_expiry
    ) / (
        volatility * np.sqrt(time_to_expiry)
    )

    d2 = d1 - volatility * np.sqrt(time_to_expiry)

    return d1, d2


def calculate_option_price(
    spot_price,
    strike_price,
    time_to_expiry,
    risk_free_rate,
    volatility,
    option_type="call"
):

    option_type = option_type.lower()

    if option_type not in ["call", "put"]:
        raise ValueError("Option type must be call or put.")

    d1, d2 = calculate_d1_d2(
        spot_price,
        strike_price,
        time_to_expiry,
        risk_free_rate,
        volatility
    )

    discounted_strike = (
        strike_price
        * np.exp(-risk_free_rate * time_to_expiry)
    )

    if option_type == "call":

        price = (
            spot_price * norm.cdf(d1)
            - discounted_strike * norm.cdf(d2)
        )

    else:

        price = (
            discounted_strike * norm.cdf(-d2)
            - spot_price * norm.cdf(-d1)
        )

    return float(price)


# ==========================================================
# 3. OPTION GREEKS
# ==========================================================

def calculate_option_greeks(
    spot_price,
    strike_price,
    time_to_expiry,
    risk_free_rate,
    volatility,
    option_type="call"
):

    option_type = option_type.lower()

    if option_type not in ["call", "put"]:
        raise ValueError("Option type must be call or put.")

    d1, d2 = calculate_d1_d2(
        spot_price,
        strike_price,
        time_to_expiry,
        risk_free_rate,
        volatility
    )

    pdf_d1 = norm.pdf(d1)

    gamma = (
        pdf_d1
        / (
            spot_price
            * volatility
            * np.sqrt(time_to_expiry)
        )
    )

    vega = (
        spot_price
        * pdf_d1
        * np.sqrt(time_to_expiry)
    ) / 100

    if option_type == "call":

        delta = norm.cdf(d1)

        theta = (
            -(
                spot_price
                * pdf_d1
                * volatility
            ) / (2 * np.sqrt(time_to_expiry))
            - risk_free_rate
            * strike_price
            * np.exp(-risk_free_rate * time_to_expiry)
            * norm.cdf(d2)
        ) / 365

        rho = (
            strike_price
            * time_to_expiry
            * np.exp(-risk_free_rate * time_to_expiry)
            * norm.cdf(d2)
        ) / 100

    else:

        delta = norm.cdf(d1) - 1

        theta = (
            -(
                spot_price
                * pdf_d1
                * volatility
            ) / (2 * np.sqrt(time_to_expiry))
            + risk_free_rate
            * strike_price
            * np.exp(-risk_free_rate * time_to_expiry)
            * norm.cdf(-d2)
        ) / 365

        rho = (
            -strike_price
            * time_to_expiry
            * np.exp(-risk_free_rate * time_to_expiry)
            * norm.cdf(-d2)
        ) / 100

    return {
        "Delta": float(delta),
        "Gamma": float(gamma),
        "Theta": float(theta),
        "Vega": float(vega),
        "Rho": float(rho)
    }


# ==========================================================
# 4. OPTION PAYOFF AT EXPIRY
# ==========================================================

def calculate_option_payoff(
    spot_prices,
    strike_price,
    premium,
    option_type="call",
    position="long",
    lot_size=1
):

    spot_prices = np.asarray(spot_prices, dtype=float)

    if (
        not np.all(np.isfinite(spot_prices))
        or np.any(spot_prices < 0)
    ):
        raise ValueError(
            "Spot prices must be finite and non-negative."
        )

    if (
        not np.isfinite(strike_price)
        or not np.isfinite(premium)
        or not np.isfinite(lot_size)
        or strike_price <= 0
        or premium < 0
        or lot_size <= 0
        or int(lot_size) != lot_size
    ):
        raise ValueError(
            "Invalid strike, premium or lot size."
        )

    option_type = option_type.lower()
    position = position.lower()

    if option_type == "call":

        intrinsic_value = np.maximum(
            spot_prices - strike_price,
            0
        )

    elif option_type == "put":

        intrinsic_value = np.maximum(
            strike_price - spot_prices,
            0
        )

    else:
        raise ValueError("Option type must be call or put.")

    if position == "long":

        pnl = (intrinsic_value - premium) * lot_size

    elif position == "short":

        pnl = (premium - intrinsic_value) * lot_size

    else:
        raise ValueError("Position must be long or short.")

    return pnl


# ==========================================================
# 5. MULTI-LEG STRATEGY VALIDATION
# ==========================================================

def validate_strategy_legs(legs):

    if not isinstance(legs, (list, tuple)) or len(legs) == 0:
        raise ValueError("At least one option leg is required.")

    required_fields = [
        "strike",
        "premium",
        "option_type",
        "position",
        "quantity"
    ]

    for index, leg in enumerate(legs):

        if not isinstance(leg, dict):
            raise TypeError(
                f"Option leg {index + 1} must be a dictionary."
            )

        missing = [
            field for field in required_fields
            if field not in leg
        ]

        if missing:
            raise ValueError(
                f"Option leg {index + 1} is missing: {missing}"
            )

        strike = float(leg["strike"])
        premium = float(leg["premium"])
        quantity = float(leg["quantity"])

        option_type = str(leg["option_type"]).lower()
        position = str(leg["position"]).lower()

        if not np.all(np.isfinite([
            strike,
            premium,
            quantity
        ])):
            raise ValueError(
                f"Option leg {index + 1} contains non-finite values."
            )

        if strike <= 0 or premium < 0:
            raise ValueError(
                f"Option leg {index + 1} has an invalid strike or premium."
            )

        if quantity <= 0 or int(quantity) != quantity:
            raise ValueError(
                f"Option leg {index + 1} quantity must be a positive integer."
            )

        if option_type not in ["call", "put"]:
            raise ValueError(
                f"Option leg {index + 1} must be a call or put."
            )

        if position not in ["long", "short"]:
            raise ValueError(
                f"Option leg {index + 1} must be long or short."
            )


# ==========================================================
# 6. MULTI-LEG STRATEGY PAYOFF
# ==========================================================

def calculate_strategy_payoff(
    spot_prices,
    legs
):

    spot_prices = np.asarray(spot_prices, dtype=float)

    if (
        not np.all(np.isfinite(spot_prices))
        or np.any(spot_prices < 0)
    ):
        raise ValueError(
            "Spot prices must be finite and non-negative."
        )

    validate_strategy_legs(legs)

    total_payoff = np.zeros(len(spot_prices))

    for leg in legs:

        leg_payoff = calculate_option_payoff(
            spot_prices=spot_prices,
            strike_price=float(leg["strike"]),
            premium=float(leg["premium"]),
            option_type=leg["option_type"],
            position=leg["position"],
            lot_size=int(leg["quantity"])
        )

        total_payoff += leg_payoff

    return total_payoff


# ==========================================================
# 7. PAYOFF SUMMARY
# ==========================================================

def generate_payoff_summary(
    spot_prices,
    pnl
):

    spot_prices = np.asarray(spot_prices, dtype=float)
    pnl = np.asarray(pnl, dtype=float)

    if (
        len(spot_prices) != len(pnl)
        or len(pnl) == 0
        or not np.all(np.isfinite(spot_prices))
        or not np.all(np.isfinite(pnl))
        or np.any(spot_prices < 0)
    ):
        raise ValueError("Invalid payoff data.")

    if len(spot_prices) > 1 and np.any(np.diff(spot_prices) <= 0):
        raise ValueError(
            "Spot prices must be strictly increasing."
        )

    best_profit = float(np.max(pnl))
    worst_loss = float(np.min(pnl))

    profitable = pnl > 0

    breakeven_points = []

    for i in range(len(pnl) - 1):

        if pnl[i] == 0:
            breakeven_points.append(float(spot_prices[i]))

        elif pnl[i] * pnl[i + 1] < 0:

            x1, x2 = spot_prices[i], spot_prices[i + 1]
            y1, y2 = pnl[i], pnl[i + 1]

            breakeven = (
                x1 - y1 * (x2 - x1) / (y2 - y1)
            )

            breakeven_points.append(float(breakeven))

    if pnl[-1] == 0:
        breakeven_points.append(float(spot_prices[-1]))

    breakeven_points = sorted(set(breakeven_points))

    return {
        "Maximum Profit": best_profit,
        "Maximum Loss": worst_loss,
        "Profitable Scenarios (%)": float(
            np.mean(profitable) * 100
        ),
        "Breakeven Points": breakeven_points
    }


# ==========================================================
# 8. ANALYTICAL STRATEGY SLOPE
# ==========================================================

def calculate_strategy_upper_tail_slope(legs):

    """
    Calculates the slope of combined strategy P&L when
    the underlying price approaches infinity.

    Only call options contribute to this slope.
    """

    slope = 0.0

    for leg in legs:

        if leg["option_type"].lower() != "call":
            continue

        quantity = int(leg["quantity"])

        if leg["position"].lower() == "long":
            slope += quantity
        else:
            slope -= quantity

    return float(slope)


# ==========================================================
# 9. ANALYTICAL BREAKEVEN CALCULATION
# ==========================================================

def calculate_strategy_breakevens(legs):

    """
    Calculates breakeven prices by examining every
    piecewise-linear interval created by the option strikes.

    The result is not restricted to a chart's selected range.
    """

    validate_strategy_legs(legs)

    strikes = sorted(
        set(float(leg["strike"]) for leg in legs)
    )

    breakpoints = [0.0] + strikes

    values = calculate_strategy_payoff(
        np.asarray(breakpoints, dtype=float),
        legs
    )

    breakevens = []

    tolerance = 1e-9

    # Check exact zeros at breakpoints
    for price, pnl in zip(breakpoints, values):

        if abs(pnl) <= tolerance:
            breakevens.append(float(price))

    # Check roots between adjacent breakpoints
    for i in range(len(breakpoints) - 1):

        x1 = breakpoints[i]
        x2 = breakpoints[i + 1]

        y1 = values[i]
        y2 = values[i + 1]

        if y1 * y2 < 0:

            root = x1 - y1 * (x2 - x1) / (y2 - y1)

            breakevens.append(float(root))

    # Check the final unbounded interval
    last_strike = breakpoints[-1]
    last_pnl = values[-1]

    tail_slope = calculate_strategy_upper_tail_slope(legs)

    if abs(tail_slope) > tolerance:

        tail_root = last_strike - last_pnl / tail_slope

        if tail_root > last_strike + tolerance:
            breakevens.append(float(tail_root))

    return sorted(
        set(
            round(value, 10)
            for value in breakevens
            if value >= 0 and np.isfinite(value)
        )
    )


# ==========================================================
# 10. ANALYTICAL MAXIMUM PROFIT AND LOSS
# ==========================================================

def calculate_strategy_extreme_values(legs):

    """
    Calculates global expiry payoff extremes over all
    possible non-negative underlying prices.

    Returns infinity when the payoff is mathematically unbounded.
    """

    validate_strategy_legs(legs)

    strikes = sorted(
        set(float(leg["strike"]) for leg in legs)
    )

    candidate_prices = [0.0] + strikes

    candidate_payoffs = calculate_strategy_payoff(
        np.asarray(candidate_prices, dtype=float),
        legs
    )

    finite_maximum = float(np.max(candidate_payoffs))
    finite_minimum = float(np.min(candidate_payoffs))

    tail_slope = calculate_strategy_upper_tail_slope(legs)

    tolerance = 1e-10

    if tail_slope > tolerance:
        maximum_profit = float("inf")
    else:
        maximum_profit = finite_maximum

    if tail_slope < -tolerance:
        maximum_loss = float("-inf")
    else:
        maximum_loss = finite_minimum

    return {
        "Maximum Profit": maximum_profit,
        "Maximum Loss": maximum_loss,
        "Upper Tail Slope": tail_slope
    }


# ==========================================================
# 11. STRATEGY RISK CLASSIFICATION
# ==========================================================

def classify_strategy_risk(legs):

    extremes = calculate_strategy_extreme_values(legs)

    maximum_profit = extremes["Maximum Profit"]
    maximum_loss = extremes["Maximum Loss"]

    profit_is_finite = np.isfinite(maximum_profit)
    loss_is_finite = np.isfinite(maximum_loss)

    if profit_is_finite and loss_is_finite:

        classification = "Defined Risk and Defined Reward"

    elif not loss_is_finite:

        classification = "Potentially Unlimited Loss"

    elif not profit_is_finite:

        classification = "Potentially Unlimited Profit"

    else:

        classification = "Unbounded Risk and Reward"

    return {
        "Risk Classification": classification,
        "Maximum Profit": maximum_profit,
        "Maximum Loss": maximum_loss,
        "Is Defined Risk": bool(loss_is_finite),
        "Is Defined Reward": bool(profit_is_finite)
    }


# ==========================================================
# 12. RISK-REWARD RATIO
# ==========================================================

def calculate_strategy_risk_reward(legs):

    extremes = calculate_strategy_extreme_values(legs)

    maximum_profit = extremes["Maximum Profit"]
    maximum_loss = extremes["Maximum Loss"]

    if not np.isfinite(maximum_profit):
        return {
            "Risk Reward Ratio": None,
            "Risk Reward Status": "Unlimited maximum profit"
        }

    if not np.isfinite(maximum_loss):
        return {
            "Risk Reward Ratio": None,
            "Risk Reward Status": "Unlimited maximum loss"
        }

    risk_amount = abs(minimum_loss := maximum_loss)

    if risk_amount == 0:

        return {
            "Risk Reward Ratio": None,
            "Risk Reward Status": "Zero maximum loss"
        }

    if maximum_profit <= 0:

        return {
            "Risk Reward Ratio": 0.0,
            "Risk Reward Status": "No positive maximum profit"
        }

    ratio = maximum_profit / risk_amount

    return {
        "Risk Reward Ratio": float(ratio),
        "Risk Reward Status": "Calculated"
    }


# ==========================================================
# 13. PROBABILITY OF PROFIT
# ==========================================================

def calculate_probability_of_profit(
    legs,
    spot_price,
    time_to_expiry,
    risk_free_rate,
    volatility
):

    """
    Estimates the probability that expiry P&L is positive.

    Assumption:
    The underlying follows a lognormal distribution with
    risk-neutral drift equal to the risk-free rate.

    This is a model-based probability, not a real-world
    statistical forecast.
    """

    validate_option_inputs(
        spot_price,
        spot_price,
        time_to_expiry,
        risk_free_rate,
        volatility
    )

    validate_strategy_legs(legs)

    breakevens = calculate_strategy_breakevens(legs)

    boundaries = [0.0] + breakevens + [float("inf")]

    boundaries = sorted(set(boundaries))

    log_mean = (
        np.log(spot_price)
        + (
            risk_free_rate
            - 0.5 * volatility ** 2
        ) * time_to_expiry
    )

    log_std = volatility * np.sqrt(time_to_expiry)

    def terminal_cdf(price):

        if price <= 0:
            return 0.0

        if np.isinf(price):
            return 1.0

        z = (np.log(price) - log_mean) / log_std

        return float(norm.cdf(z))

    probability = 0.0

    for i in range(len(boundaries) - 1):

        lower = boundaries[i]
        upper = boundaries[i + 1]

        if np.isinf(upper):

            test_price = lower + max(
                spot_price,
                lower,
                1.0
            )

        elif lower == 0:

            test_price = upper / 2

        else:

            test_price = np.sqrt(lower * upper)

        test_pnl = calculate_strategy_payoff(
            np.asarray([test_price]),
            legs
        )[0]

        if test_pnl > 0:

            interval_probability = (
                terminal_cdf(upper)
                - terminal_cdf(lower)
            )

            probability += interval_probability

    probability = float(np.clip(probability, 0, 1))

    return {
        "Probability of Profit (%)": probability * 100,
        "Probability of Loss (%)": (1 - probability) * 100,
        "Probability Model": "Risk-neutral lognormal distribution"
    }


# ==========================================================
# 14. COMPLETE STRATEGY RISK REPORT
# ==========================================================

def generate_strategy_risk_report(
    legs,
    spot_price,
    time_to_expiry,
    risk_free_rate,
    volatility
):

    """
    Generates a complete analytical expiry risk report
    for a multi-leg options strategy.
    """

    validate_option_inputs(
        spot_price,
        spot_price,
        time_to_expiry,
        risk_free_rate,
        volatility
    )

    validate_strategy_legs(legs)

    extremes = calculate_strategy_extreme_values(legs)

    classification = classify_strategy_risk(legs)

    risk_reward = calculate_strategy_risk_reward(legs)

    probability = calculate_probability_of_profit(
        legs=legs,
        spot_price=spot_price,
        time_to_expiry=time_to_expiry,
        risk_free_rate=risk_free_rate,
        volatility=volatility
    )

    breakevens = calculate_strategy_breakevens(legs)

    net_premium_cash_flow = 0.0

    for leg in legs:

        premium = float(leg["premium"])
        quantity = int(leg["quantity"])

        if leg["position"].lower() == "long":

            net_premium_cash_flow -= premium * quantity

        else:

            net_premium_cash_flow += premium * quantity

    return {
        "Spot Price": float(spot_price),
        "Time to Expiry (Years)": float(time_to_expiry),
        "Maximum Profit": extremes["Maximum Profit"],
        "Maximum Loss": extremes["Maximum Loss"],
        "Breakeven Points": breakevens,
        "Risk Reward Ratio": risk_reward["Risk Reward Ratio"],
        "Risk Reward Status": risk_reward["Risk Reward Status"],
        "Risk Classification": classification["Risk Classification"],
        "Is Defined Risk": classification["Is Defined Risk"],
        "Is Defined Reward": classification["Is Defined Reward"],
        "Probability of Profit (%)": probability["Probability of Profit (%)"],
        "Probability of Loss (%)": probability["Probability of Loss (%)"],
        "Probability Model": probability["Probability Model"],
        "Net Premium Cash Flow": float(net_premium_cash_flow)
    }


# ==========================================================
# 15. IMPLIED VOLATILITY
# ==========================================================

def calculate_implied_volatility(
    market_option_price,
    spot_price,
    strike_price,
    time_to_expiry,
    risk_free_rate,
    option_type="call",
    tolerance=1e-7,
    max_iterations=200
):

    if (
        not np.isfinite(market_option_price)
        or market_option_price <= 0
    ):
        raise ValueError("Market option price must be positive.")

    if time_to_expiry <= 0:
        raise ValueError("Time to expiry must be positive.")

    option_type = option_type.lower()

    if option_type not in ["call", "put"]:
        raise ValueError("Option type must be call or put.")

    if spot_price <= 0 or strike_price <= 0:
        raise ValueError("Spot and strike prices must be positive.")

    if not np.isfinite(risk_free_rate):
        raise ValueError("Risk-free rate must be finite.")

    if (
        not np.isfinite(tolerance)
        or tolerance <= 0
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations <= 0
    ):
        raise ValueError("Invalid solver tolerance or iteration count.")

    if option_type == "call":

        lower_bound = max(
            spot_price
            - strike_price * np.exp(-risk_free_rate * time_to_expiry),
            0
        )

        upper_bound = spot_price

    else:

        lower_bound = max(
            strike_price * np.exp(-risk_free_rate * time_to_expiry)
            - spot_price,
            0
        )

        upper_bound = (
            strike_price * np.exp(-risk_free_rate * time_to_expiry)
        )

    if not lower_bound <= market_option_price <= upper_bound:

        raise ValueError(
            "Market option price violates theoretical no-arbitrage bounds."
        )

    low_vol = 1e-6
    high_vol = 5.0

    for _ in range(max_iterations):

        mid_vol = (low_vol + high_vol) / 2

        theoretical_price = calculate_option_price(
            spot_price,
            strike_price,
            time_to_expiry,
            risk_free_rate,
            mid_vol,
            option_type
        )

        difference = theoretical_price - market_option_price

        if abs(difference) < tolerance:
            return float(mid_vol)

        if difference > 0:
            high_vol = mid_vol
        else:
            low_vol = mid_vol

    raise ValueError("Implied volatility did not converge.")


# ==========================================================
# 16. OPTION ANALYSIS REPORT
# ==========================================================

def generate_option_analysis_report(
    spot_price,
    strike_price,
    time_to_expiry,
    risk_free_rate,
    volatility,
    option_type="call"
):

    option_type = option_type.lower()

    if option_type not in ["call", "put"]:
        raise ValueError("Option type must be call or put.")

    option_price = calculate_option_price(
        spot_price,
        strike_price,
        time_to_expiry,
        risk_free_rate,
        volatility,
        option_type
    )

    greeks = calculate_option_greeks(
        spot_price,
        strike_price,
        time_to_expiry,
        risk_free_rate,
        volatility,
        option_type
    )

    if option_type == "call":

        intrinsic_value = max(
            spot_price - strike_price,
            0
        )

    else:

        intrinsic_value = max(
            strike_price - spot_price,
            0
        )

    time_value = option_price - intrinsic_value

    return {
        "Spot Price": float(spot_price),
        "Strike Price": float(strike_price),
        "Option Type": option_type.title(),
        "Theoretical Premium": option_price,
        "Intrinsic Value": float(intrinsic_value),
        "Time Value": float(time_value),
        "Greeks": greeks
    }
