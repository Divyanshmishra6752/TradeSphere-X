
import numpy as np
import pandas as pd

from scipy.stats import norm


# ==================================================
# 1. VALIDATION
# ==================================================

def validate_returns(returns):

    if isinstance(returns, pd.DataFrame):
        if returns.empty:
            raise ValueError("Returns data is empty.")

        if returns.shape[1] != 1:
            raise ValueError(
                "Provide portfolio returns as a Series "
                "or a one-column DataFrame."
            )

        returns = returns.iloc[:, 0]

    if not isinstance(returns, pd.Series):
        returns = pd.Series(returns)

    returns = pd.to_numeric(
        returns,
        errors="coerce"
    ).dropna()

    if len(returns) < 2:
        raise ValueError(
            "At least two valid return observations are required."
        )

    if not np.isfinite(returns).all():
        raise ValueError("Returns contain invalid values.")

    if (returns <= -1).any():
        raise ValueError(
            "Returns must be greater than -100%."
        )

    return returns.astype(float)


def validate_portfolio_value(portfolio_value):

    value = float(portfolio_value)

    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            "Portfolio value must be a positive finite number."
        )

    return value


def validate_confidence_level(confidence_level):

    confidence_level = float(confidence_level)

    if confidence_level not in (0.95, 0.99):
        raise ValueError(
            "Confidence level must be 0.95 or 0.99."
        )

    return confidence_level


# ==================================================
# 2. HISTORICAL VALUE AT RISK
# ==================================================

def calculate_historical_var(
    returns,
    portfolio_value,
    confidence_level=0.95
):

    returns = validate_returns(returns)
    portfolio_value = validate_portfolio_value(
        portfolio_value
    )
    confidence_level = validate_confidence_level(
        confidence_level
    )

    percentile = (1 - confidence_level) * 100

    return_threshold = np.percentile(
        returns,
        percentile
    )

    var_amount = max(
        0.0,
        -return_threshold * portfolio_value
    )

    return {
        "method": "Historical VaR",
        "confidence_level": confidence_level,
        "confidence_percent": confidence_level * 100,
        "var_amount": float(var_amount),
        "var_percent": float(
            var_amount / portfolio_value * 100
        ),
        "return_threshold": float(return_threshold),
        "portfolio_value": portfolio_value,
        "observations": len(returns),
        "horizon_days": 1
    }


# ==================================================
# 3. PARAMETRIC VALUE AT RISK
# ==================================================

def calculate_parametric_var(
    returns,
    portfolio_value,
    confidence_level=0.95
):

    returns = validate_returns(returns)
    portfolio_value = validate_portfolio_value(
        portfolio_value
    )
    confidence_level = validate_confidence_level(
        confidence_level
    )

    mean_return = float(returns.mean())

    volatility = float(
        returns.std(ddof=1)
    )

    z_score = float(
        norm.ppf(confidence_level)
    )

    loss_threshold = (
        -mean_return + z_score * volatility
    )

    var_amount = max(
        0.0,
        loss_threshold * portfolio_value
    )

    return {
        "method": "Parametric VaR",
        "confidence_level": confidence_level,
        "confidence_percent": confidence_level * 100,
        "var_amount": float(var_amount),
        "var_percent": float(
            var_amount / portfolio_value * 100
        ),
        "mean_daily_return": mean_return,
        "daily_volatility": volatility,
        "z_score": z_score,
        "portfolio_value": portfolio_value,
        "observations": len(returns),
        "horizon_days": 1
    }


# ==================================================
# 4. MONTE CARLO VALUE AT RISK
# ==================================================

def calculate_monte_carlo_var(
    returns,
    portfolio_value,
    confidence_level=0.95,
    simulations=10000,
    random_seed=42
):

    returns = validate_returns(returns)
    portfolio_value = validate_portfolio_value(
        portfolio_value
    )
    confidence_level = validate_confidence_level(
        confidence_level
    )

    simulations = int(simulations)

    if simulations < 1000:
        raise ValueError(
            "Use at least 1,000 Monte Carlo simulations."
        )

    if simulations > 1000000:
        raise ValueError(
            "Maximum supported simulations is 1,000,000."
        )

    mean_return = float(returns.mean())

    volatility = float(
        returns.std(ddof=1)
    )

    rng = np.random.default_rng(random_seed)

    simulated_returns = rng.normal(
        loc=mean_return,
        scale=volatility,
        size=simulations
    )

    simulated_losses = (
        -simulated_returns * portfolio_value
    )

    var_amount = max(
        0.0,
        float(
            np.percentile(
                simulated_losses,
                confidence_level * 100
            )
        )
    )

    return {
        "method": "Monte Carlo VaR",
        "confidence_level": confidence_level,
        "confidence_percent": confidence_level * 100,
        "var_amount": var_amount,
        "var_percent": float(
            var_amount / portfolio_value * 100
        ),
        "mean_daily_return": mean_return,
        "daily_volatility": volatility,
        "portfolio_value": portfolio_value,
        "observations": len(returns),
        "simulations": simulations,
        "horizon_days": 1,
        "simulated_returns": simulated_returns,
        "simulated_losses": simulated_losses
    }


# ==================================================
# 5. COMBINED VAR REPORT
# ==================================================

def generate_var_report(
    returns,
    portfolio_value,
    confidence_level=0.95,
    simulations=10000,
    random_seed=42
):

    returns = validate_returns(returns)

    portfolio_value = validate_portfolio_value(
        portfolio_value
    )

    confidence_level = validate_confidence_level(
        confidence_level
    )

    historical = calculate_historical_var(
        returns,
        portfolio_value,
        confidence_level
    )

    parametric = calculate_parametric_var(
        returns,
        portfolio_value,
        confidence_level
    )

    monte_carlo = calculate_monte_carlo_var(
        returns,
        portfolio_value,
        confidence_level,
        simulations,
        random_seed
    )

    comparison = pd.DataFrame([
        {
            "Method": historical["method"],
            "VaR Amount": historical["var_amount"],
            "VaR Percentage": historical["var_percent"]
        },
        {
            "Method": parametric["method"],
            "VaR Amount": parametric["var_amount"],
            "VaR Percentage": parametric["var_percent"]
        },
        {
            "Method": monte_carlo["method"],
            "VaR Amount": monte_carlo["var_amount"],
            "VaR Percentage": monte_carlo["var_percent"]
        }
    ])

    return {
        "portfolio_value": portfolio_value,
        "confidence_level": confidence_level,
        "historical_var": historical,
        "parametric_var": parametric,
        "monte_carlo_var": monte_carlo,
        "comparison": comparison
    }
