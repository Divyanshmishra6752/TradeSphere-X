
import numpy as np
import pandas as pd


# ==========================================================
# 1. INPUT VALIDATION
# ==========================================================

def validate_optimization_inputs(
    spot_price,
    strike_interval,
    strike_steps,
    risk_free_rate,
    volatility,
    time_to_expiry,
    lot_size
):

    values = [
        spot_price,
        strike_interval,
        risk_free_rate,
        volatility,
        time_to_expiry
    ]

    if not all(np.isfinite(value) for value in values):
        raise ValueError("All numerical inputs must be finite.")

    if spot_price <= 0:
        raise ValueError("Spot price must be positive.")

    if strike_interval <= 0:
        raise ValueError("Strike interval must be positive.")

    if not isinstance(strike_steps, (int, np.integer)):
        raise ValueError("Strike steps must be an integer.")

    if strike_steps < 1:
        raise ValueError("Strike steps must be positive.")

    if volatility <= 0:
        raise ValueError("Volatility must be positive.")

    if time_to_expiry <= 0:
        raise ValueError("Time to expiry must be positive.")

    if not isinstance(lot_size, (int, np.integer)):
        raise ValueError("Lot size must be an integer.")

    if lot_size < 1:
        raise ValueError("Lot size must be positive.")

    if risk_free_rate < 0:
        raise ValueError("Risk-free rate cannot be negative.")


# ==========================================================
# 2. NORMAL DISTRIBUTION CDF
# ==========================================================

def normal_cdf(value):

    from math import erf, sqrt

    return 0.5 * (1 + erf(value / sqrt(2)))


# ==========================================================
# 3. BLACK-SCHOLES OPTION PRICING
# ==========================================================

def calculate_theoretical_option_premium(
    spot_price,
    strike_price,
    time_to_expiry,
    risk_free_rate,
    volatility,
    option_type
):

    if option_type not in ["call", "put"]:
        raise ValueError("Option type must be call or put.")

    if spot_price <= 0 or strike_price <= 0:
        raise ValueError("Spot and strike prices must be positive.")

    if volatility <= 0:
        raise ValueError("Volatility must be positive.")

    if time_to_expiry <= 0:

        if option_type == "call":
            return max(spot_price - strike_price, 0)

        return max(strike_price - spot_price, 0)

    sqrt_t = np.sqrt(time_to_expiry)

    d1 = (
        np.log(spot_price / strike_price)
        + (
            risk_free_rate
            + 0.5 * volatility ** 2
        ) * time_to_expiry
    ) / (volatility * sqrt_t)

    d2 = d1 - volatility * sqrt_t

    if option_type == "call":

        premium = (
            spot_price * normal_cdf(d1)
            - strike_price
            * np.exp(-risk_free_rate * time_to_expiry)
            * normal_cdf(d2)
        )

    else:

        premium = (
            strike_price
            * np.exp(-risk_free_rate * time_to_expiry)
            * normal_cdf(-d2)
            - spot_price * normal_cdf(-d1)
        )

    return float(max(premium, 0))


# ==========================================================
# 4. VERTICAL SPREAD METRICS
# ==========================================================

def calculate_vertical_spread_metrics(
    long_strike,
    short_strike,
    long_premium,
    short_premium,
    option_type,
    lot_size
):

    if option_type not in ["call", "put"]:
        raise ValueError("Invalid option type.")

    if long_strike <= 0 or short_strike <= 0:
        raise ValueError("Strike prices must be positive.")

    if long_premium < 0 or short_premium < 0:
        raise ValueError("Premiums cannot be negative.")

    if option_type == "call":

        if long_strike >= short_strike:
            raise ValueError(
                "Bull call spread requires long strike "
                "below short strike."
            )

    else:

        if long_strike <= short_strike:
            raise ValueError(
                "Bear put spread requires long strike "
                "above short strike."
            )

    net_debit = long_premium - short_premium

    spread_width = abs(long_strike - short_strike)

    # Debit spread
    if net_debit >= 0:

        maximum_loss = net_debit * lot_size

        maximum_profit = (
            spread_width - net_debit
        ) * lot_size

    # Credit spread
    else:

        maximum_profit = abs(net_debit) * lot_size

        maximum_loss = (
            spread_width - abs(net_debit)
        ) * lot_size

    if maximum_profit < -1e-8 or maximum_loss < -1e-8:
        return None

    maximum_profit = max(maximum_profit, 0)

    maximum_loss = max(maximum_loss, 0)

    net_premium = net_debit * lot_size

    if option_type == "call":

        breakeven = long_strike + net_debit

    else:

        breakeven = long_strike - net_debit

    if maximum_loss <= 1e-10:

        risk_reward = np.inf

    elif maximum_profit <= 1e-10:

        risk_reward = 0

    else:

        risk_reward = maximum_profit / maximum_loss

    return {

        "Maximum Profit": maximum_profit,

        "Maximum Loss": maximum_loss,

        "Breakeven": breakeven,

        "Risk Reward Ratio": risk_reward,

        "Net Premium": net_premium

    }


# ==========================================================
# 5. GENERATE CANDIDATE STRATEGIES
# ==========================================================

def generate_candidate_strategies(
    spot_price,
    strike_interval,
    strike_steps,
    risk_free_rate,
    volatility,
    time_to_expiry,
    lot_size
):

    strikes = sorted(set(

        round(
            spot_price + step * strike_interval,
            2
        )

        for step in range(
            -strike_steps,
            strike_steps + 1
        )

        if spot_price + step * strike_interval > 0

    ))

    candidates = []

    for option_type in ["call", "put"]:

        for long_strike in strikes:

            for short_strike in strikes:

                if long_strike == short_strike:
                    continue

                if (
                    option_type == "call"
                    and long_strike >= short_strike
                ):
                    continue

                if (
                    option_type == "put"
                    and long_strike <= short_strike
                ):
                    continue

                long_premium = calculate_theoretical_option_premium(

                    spot_price,
                    long_strike,
                    time_to_expiry,
                    risk_free_rate,
                    volatility,
                    option_type

                )

                short_premium = calculate_theoretical_option_premium(

                    spot_price,
                    short_strike,
                    time_to_expiry,
                    risk_free_rate,
                    volatility,
                    option_type

                )

                metrics = calculate_vertical_spread_metrics(

                    long_strike,
                    short_strike,
                    long_premium,
                    short_premium,
                    option_type,
                    lot_size

                )

                if metrics is None:
                    continue

                if option_type == "call":

                    strategy_name = "Bull Call Spread"

                else:

                    strategy_name = "Bear Put Spread"

                candidates.append({

                    "Strategy": strategy_name,

                    "Option Type": option_type.title(),

                    "Long Strike": long_strike,

                    "Short Strike": short_strike,

                    "Long Premium": long_premium,

                    "Short Premium": short_premium,

                    **metrics

                })

    return pd.DataFrame(candidates)


# ==========================================================
# 6. RANK STRATEGIES
# ==========================================================

def rank_candidate_strategies(
    strategies,
    ranking_criteria="Risk Reward"
):

    if not isinstance(strategies, pd.DataFrame):
        raise TypeError("Strategies must be a DataFrame.")

    if strategies.empty:
        raise ValueError("No valid candidate strategies found.")

    valid_criteria = [

        "Risk Reward",

        "Maximum Profit",

        "Lowest Maximum Loss",

        "Lowest Net Premium"

    ]

    if ranking_criteria not in valid_criteria:
        raise ValueError("Invalid ranking criteria.")

    result = strategies.copy()

    if ranking_criteria == "Risk Reward":

        result = result.sort_values(

            "Risk Reward Ratio",

            ascending=False

        )

    elif ranking_criteria == "Maximum Profit":

        result = result.sort_values(

            "Maximum Profit",

            ascending=False

        )

    elif ranking_criteria == "Lowest Maximum Loss":

        result = result.sort_values(

            "Maximum Loss",

            ascending=True

        )

    elif ranking_criteria == "Lowest Net Premium":

        result = result.sort_values(

            "Net Premium",

            ascending=True

        )

    result = result.reset_index(drop=True)

    result.insert(

        0,

        "Rank",

        range(1, len(result) + 1)

    )

    return result


# ==========================================================
# 7. GENERATE OPTIMIZATION REPORT
# ==========================================================

def generate_options_optimization_report(
    spot_price,
    strike_interval=100,
    strike_steps=5,
    risk_free_rate=0.065,
    volatility=0.20,
    time_to_expiry=30 / 365,
    lot_size=1,
    ranking_criteria="Risk Reward"
):

    validate_optimization_inputs(

        spot_price,

        strike_interval,

        strike_steps,

        risk_free_rate,

        volatility,

        time_to_expiry,

        lot_size

    )

    candidates = generate_candidate_strategies(

        spot_price,

        strike_interval,

        strike_steps,

        risk_free_rate,

        volatility,

        time_to_expiry,

        lot_size

    )

    if candidates.empty:

        raise ValueError(
            "No valid strategies could be generated."
        )

    ranked = rank_candidate_strategies(

        candidates,

        ranking_criteria

    )

    return {

        "summary": {

            "Spot Price": spot_price,

            "Total Candidates": len(candidates),

            "Ranking Criteria": ranking_criteria,

            "Best Strategy": ranked.iloc[0]["Strategy"],

            "Best Risk Reward": ranked.iloc[0]["Risk Reward Ratio"]

        },

        "ranked_strategies": ranked,

        "candidate_strategies": candidates,

        "assumptions": {

            "Pricing Model": "Black-Scholes",

            "Risk-Free Rate": risk_free_rate,

            "Volatility": volatility,

            "Time to Expiry (Years)": time_to_expiry,

            "Lot Size": lot_size,

            "Dividend Yield": 0,

            "Execution Costs": "Not included"

        }

    }
