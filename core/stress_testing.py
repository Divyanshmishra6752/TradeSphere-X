
import numpy as np
import pandas as pd


# ==========================================================
# 1. VALIDATION
# ==========================================================

def validate_market_values(market_values):
    """Accept and validate a dictionary or Pandas Series."""

    if isinstance(market_values, dict):
        values = pd.Series(market_values, dtype=float)
    elif isinstance(market_values, pd.Series):
        values = market_values.astype(float).copy()
    else:
        raise ValueError(
            "Portfolio market values must be a dictionary or Pandas Series."
        )

    if values.empty:
        raise ValueError("Portfolio market values cannot be empty.")

    if values.index.has_duplicates:
        raise ValueError("Duplicate asset symbols are not allowed.")

    if values.isna().any() or not np.isfinite(values).all():
        raise ValueError("Market values must contain finite numeric values.")

    if (values <= 0).any():
        raise ValueError("All portfolio market values must be positive.")

    return values


def validate_shocks(shocks):
    """Validate asset-specific percentage shocks."""

    if not isinstance(shocks, dict) or not shocks:
        raise ValueError("Stress shocks must be a non-empty dictionary.")

    validated = {}

    for symbol, shock in shocks.items():

        try:
            shock = float(shock)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid shock value for {symbol}.")

        if not np.isfinite(shock):
            raise ValueError(f"Shock for {symbol} must be finite.")

        if shock < -100:
            raise ValueError(
                f"Shock for {symbol} cannot be below -100%."
            )

        validated[str(symbol)] = shock

    return validated


# ==========================================================
# 2. PORTFOLIO STRESS CALCULATION
# ==========================================================

def calculate_stressed_portfolio(
    market_values,
    shocks,
    portfolio_name="Custom Scenario"
):
    """Calculate portfolio impact under asset-specific shocks."""

    values = validate_market_values(market_values)
    shocks = validate_shocks(shocks)

    unknown_assets = set(shocks) - set(values.index)

    if unknown_assets:
        raise ValueError(
            "Unknown portfolio assets: "
            + ", ".join(sorted(unknown_assets))
        )

    shock_series = pd.Series(0.0, index=values.index)

    for symbol, shock in shocks.items():
        shock_series.loc[symbol] = shock

    impact = values * shock_series / 100
    stressed_values = values + impact

    initial_value = float(values.sum())
    stressed_value = float(stressed_values.sum())
    total_pnl = stressed_value - initial_value

    total_loss = max(0.0, -total_pnl)

    total_return_pct = total_pnl / initial_value * 100
    loss_pct = total_loss / initial_value * 100

    result = pd.DataFrame({
        "symbol": values.index,
        "current_value": values.values,
        "shock_pct": shock_series.values,
        "estimated_pnl": impact.values,
        "stressed_value": stressed_values.values
    })

    result["weight_pct"] = (
        result["current_value"] / initial_value
    ) * 100

    return {
        "scenario_name": portfolio_name,
        "initial_portfolio_value": initial_value,
        "stressed_portfolio_value": stressed_value,
        "portfolio_pnl": total_pnl,
        "portfolio_loss": total_loss,
        "portfolio_return_pct": total_return_pct,
        "portfolio_loss_pct": loss_pct,
        "asset_results": result,
        "shocks": shock_series
    }


# ==========================================================
# 3. MARKET-WIDE STRESS SCENARIOS
# ==========================================================

def generate_market_scenarios(
    market_values,
    shock_levels=None
):
    """Apply identical percentage shocks to every holding."""

    values = validate_market_values(market_values)

    if shock_levels is None:
        shock_levels = [-5, -10, -20, -30]

    if not isinstance(shock_levels, (list, tuple, np.ndarray)):
        raise ValueError("Shock levels must be a list or array.")

    scenarios = []

    for shock in shock_levels:

        shock = float(shock)

        result = calculate_stressed_portfolio(
            market_values=values,
            shocks={
                symbol: shock
                for symbol in values.index
            },
            portfolio_name=f"Market Shock {shock:.1f}%"
        )

        scenarios.append({
            "scenario": result["scenario_name"],
            "market_shock_pct": shock,
            "initial_value": result["initial_portfolio_value"],
            "stressed_value": result["stressed_portfolio_value"],
            "portfolio_pnl": result["portfolio_pnl"],
            "loss_amount": result["portfolio_loss"],
            "loss_pct": result["portfolio_loss_pct"]
        })

    return pd.DataFrame(scenarios)


# ==========================================================
# 4. CUSTOM PORTFOLIO SCENARIO
# ==========================================================

def run_custom_stress_scenario(
    market_values,
    asset_shocks
):
    """Apply different shocks to individual portfolio assets."""

    return calculate_stressed_portfolio(
        market_values=market_values,
        shocks=asset_shocks,
        portfolio_name="Custom Asset Stress Scenario"
    )


# ==========================================================
# 5. REVERSE STRESS TESTING
# ==========================================================

def calculate_reverse_stress(
    market_values,
    target_loss_pct
):
    """Calculate the uniform decline corresponding to a target loss."""

    values = validate_market_values(market_values)

    target_loss_pct = float(target_loss_pct)

    if not np.isfinite(target_loss_pct):
        raise ValueError("Target loss must be finite.")

    if target_loss_pct < 0 or target_loss_pct > 100:
        raise ValueError("Target loss must be between 0% and 100%.")

    initial_value = float(values.sum())
    target_loss = initial_value * target_loss_pct / 100

    return {
        "initial_portfolio_value": initial_value,
        "target_loss_pct": target_loss_pct,
        "target_loss_amount": target_loss,
        "target_stressed_value": initial_value - target_loss,
        "required_uniform_market_shock_pct": -target_loss_pct
    }


# ==========================================================
# 6. SCENARIO COMPARISON
# ==========================================================

def compare_stress_scenarios(
    market_values,
    scenarios
):
    """Compare multiple named custom scenarios."""

    if not isinstance(scenarios, dict) or not scenarios:
        raise ValueError("Provide at least one named scenario.")

    results = []

    for scenario_name, shocks in scenarios.items():

        report = calculate_stressed_portfolio(
            market_values=market_values,
            shocks=shocks,
            portfolio_name=scenario_name
        )

        results.append({
            "scenario": scenario_name,
            "initial_value": report["initial_portfolio_value"],
            "stressed_value": report["stressed_portfolio_value"],
            "portfolio_pnl": report["portfolio_pnl"],
            "loss_amount": report["portfolio_loss"],
            "return_pct": report["portfolio_return_pct"]
        })

    return pd.DataFrame(results)


# ==========================================================
# 7. HISTORICAL RETURN SHOCK SCENARIOS
# ==========================================================

def calculate_historical_stress(
    market_values,
    asset_returns,
    lookback_days=252
):
    """Apply each asset's worst observed daily return as a shock."""

    values = validate_market_values(market_values)

    if not isinstance(asset_returns, pd.DataFrame):
        raise ValueError("Asset returns must be a Pandas DataFrame.")

    if asset_returns.empty:
        raise ValueError("Historical asset returns are empty.")

    missing_assets = set(values.index) - set(asset_returns.columns)

    if missing_assets:
        raise ValueError(
            "Missing historical returns for: "
            + ", ".join(sorted(missing_assets))
        )

    if not isinstance(lookback_days, int) or lookback_days < 1:
        raise ValueError("Lookback days must be a positive integer.")

    returns = asset_returns.loc[:, values.index].tail(lookback_days)

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna(how="any")

    if returns.empty:
        raise ValueError(
            "No complete historical return observations remain."
        )

    worst_returns = returns.min()

    shocks = {
        symbol: float(worst_returns[symbol] * 100)
        for symbol in values.index
    }

    report = calculate_stressed_portfolio(
        market_values=values,
        shocks=shocks,
        portfolio_name="Historical Worst Single-Day Asset Shock"
    )

    report["lookback_observations"] = len(returns)

    return report


# ==========================================================
# 8. COMPLETE STRESS TEST REPORT
# ==========================================================

def generate_stress_test_report(
    market_values,
    custom_scenarios=None,
    historical_returns=None,
    lookback_days=252
):
    """Generate a combined portfolio stress testing report."""

    values = validate_market_values(market_values)

    market_scenarios = generate_market_scenarios(values)

    custom_results = None

    if custom_scenarios:

        custom_results = compare_stress_scenarios(
            market_values=values,
            scenarios=custom_scenarios
        )

    historical_result = None

    if historical_returns is not None:

        historical_result = calculate_historical_stress(
            market_values=values,
            asset_returns=historical_returns,
            lookback_days=lookback_days
        )

    return {
        "portfolio_value": float(values.sum()),
        "market_scenarios": market_scenarios,
        "custom_scenarios": custom_results,
        "historical_stress": historical_result
    }
