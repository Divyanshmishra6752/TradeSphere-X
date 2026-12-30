
import numpy as np
import pandas as pd


# ==========================================================
# 1. VALIDATION
# ==========================================================

def validate_portfolio_data(price_data):

    if not isinstance(price_data, pd.DataFrame):
        raise TypeError("Price data must be a pandas DataFrame.")

    if price_data.empty:
        raise ValueError("Price data cannot be empty.")

    if price_data.shape[1] < 2:
        raise ValueError("At least two assets are required.")

    prices = price_data.copy()

    if not prices.columns.is_unique:
        raise ValueError("Asset names must be unique.")

    prices = prices.apply(pd.to_numeric, errors="coerce")
    prices = prices.replace([np.inf, -np.inf], np.nan)
    prices = prices.dropna(how="any")

    if len(prices) < 31:
        raise ValueError(
            "At least 31 complete price observations are required."
        )

    if (prices <= 0).any().any():
        raise ValueError("All prices must be positive.")

    returns = prices.pct_change().dropna()

    if returns.empty:
        raise ValueError("Unable to calculate historical returns.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Historical returns contain invalid values.")

    if (returns <= -1).any().any():
        raise ValueError("Returns cannot be less than or equal to -100%.")

    return prices, returns


# ==========================================================
# 2. PORTFOLIO WEIGHT VALIDATION
# ==========================================================

def validate_portfolio_weights(weights, asset_names):

    if isinstance(weights, dict):
        weights = pd.Series(weights, dtype=float)

    elif isinstance(weights, pd.Series):
        weights = weights.astype(float).copy()

    else:
        raise TypeError(
            "Weights must be provided as a dictionary or pandas Series."
        )

    if weights.empty:
        raise ValueError("Portfolio weights cannot be empty.")

    if not weights.index.is_unique:
        raise ValueError("Weight asset names must be unique.")

    missing_assets = set(asset_names) - set(weights.index)
    extra_assets = set(weights.index) - set(asset_names)

    if missing_assets:
        raise ValueError(
            f"Missing weights for assets: {sorted(missing_assets)}"
        )

    if extra_assets:
        raise ValueError(
            f"Weights contain unknown assets: {sorted(extra_assets)}"
        )

    weights = weights.reindex(asset_names)

    if not np.isfinite(weights.to_numpy()).all():
        raise ValueError("Weights must contain finite values.")

    if (weights < 0).any():
        raise ValueError(
            "Negative weights are not supported. "
            "This engine currently supports long-only portfolios."
        )

    if not np.isclose(weights.sum(), 1.0, atol=0.0001):
        raise ValueError("Portfolio weights must add up to 100%.")

    return weights


# ==========================================================
# 3. SIMULATION INPUT VALIDATION
# ==========================================================

def validate_simulation_inputs(
    initial_capital,
    simulations,
    trading_days
):

    if (
        not np.isfinite(initial_capital)
        or initial_capital <= 0
    ):
        raise ValueError("Initial capital must be positive.")

    if (
        not isinstance(simulations, (int, np.integer))
        or isinstance(simulations, (bool, np.bool_))
    ):
        raise ValueError("Simulations must be an integer.")

    if simulations < 100 or simulations > 10000:
        raise ValueError(
            "Simulations must be between 100 and 10,000."
        )

    if (
        not isinstance(trading_days, (int, np.integer))
        or isinstance(trading_days, (bool, np.bool_))
    ):
        raise ValueError("Trading days must be an integer.")

    if trading_days < 1 or trading_days > 2520:
        raise ValueError(
            "Trading days must be between 1 and 2,520."
        )

    return True


# ==========================================================
# 4. GENERATE CORRELATED MARKET RETURN PATHS
# ==========================================================

def generate_correlated_return_paths(
    historical_returns,
    simulations=5000,
    trading_days=252,
    random_seed=42
):

    if not isinstance(historical_returns, pd.DataFrame):
        raise TypeError("Historical returns must be a DataFrame.")

    rng = np.random.default_rng(random_seed)

    historical_array = historical_returns.to_numpy(
        dtype=float
    )

    historical_observations = len(historical_array)
    number_of_assets = historical_array.shape[1]

    # Each sampled row contains returns of ALL assets.
    # This preserves the historical cross-asset relationship.

    sampled_indices = rng.integers(
        low=0,
        high=historical_observations,
        size=(simulations, trading_days)
    )

    return sampled_indices, historical_array, number_of_assets


# ==========================================================
# 5. CALCULATE PORTFOLIO EQUITY PATHS
# ==========================================================

def calculate_portfolio_equity_paths(
    sampled_indices,
    historical_returns,
    weights,
    initial_capital
):

    simulations, trading_days = sampled_indices.shape
    number_of_assets = len(weights)

    equity_paths = np.zeros(
        (simulations, trading_days + 1),
        dtype=float
    )

    equity_paths[:, 0] = initial_capital

    # Initial buy-and-hold allocation.
    asset_values = (
        initial_capital * weights.to_numpy(dtype=float)
    )

    asset_values = np.tile(
        asset_values,
        (simulations, 1)
    )

    for day in range(trading_days):

        indices = sampled_indices[:, day]

        daily_asset_returns = historical_returns[indices]

        # Update individual asset values.
        asset_values *= (1 + daily_asset_returns)

        # Calculate total portfolio value.
        portfolio_values = asset_values.sum(axis=1)

        equity_paths[:, day + 1] = portfolio_values

    return equity_paths


# ==========================================================
# 6. CALCULATE PORTFOLIO DRAWDOWNS
# ==========================================================

def calculate_portfolio_drawdowns(equity_paths):

    running_peaks = np.maximum.accumulate(
        equity_paths,
        axis=1
    )

    drawdowns = (
        equity_paths / running_peaks - 1
    ) * 100

    maximum_drawdowns = np.min(
        drawdowns,
        axis=1
    )

    return drawdowns, maximum_drawdowns


# ==========================================================
# 7. TERMINAL PORTFOLIO STATISTICS
# ==========================================================

def calculate_portfolio_statistics(
    equity_paths,
    initial_capital
):

    final_values = equity_paths[:, -1]

    returns = (
        final_values / initial_capital - 1
    ) * 100

    statistics = {

        "Initial Capital": float(initial_capital),

        "Mean Final Capital": float(
            np.mean(final_values)
        ),

        "Median Final Capital": float(
            np.median(final_values)
        ),

        "Best Final Capital": float(
            np.max(final_values)
        ),

        "Worst Final Capital": float(
            np.min(final_values)
        ),

        "Mean Return (%)": float(
            np.mean(returns)
        ),

        "Median Return (%)": float(
            np.median(returns)
        ),

        "Best Return (%)": float(
            np.max(returns)
        ),

        "Worst Return (%)": float(
            np.min(returns)
        ),

        "Probability of Profit (%)": float(
            np.mean(final_values > initial_capital) * 100
        ),

        "Probability of Loss (%)": float(
            np.mean(final_values < initial_capital) * 100
        ),

        "Probability of Capital Preservation (%)": float(
            np.mean(final_values >= initial_capital) * 100
        ),

        "5th Percentile Capital": float(
            np.percentile(final_values, 5)
        ),

        "25th Percentile Capital": float(
            np.percentile(final_values, 25)
        ),

        "75th Percentile Capital": float(
            np.percentile(final_values, 75)
        ),

        "95th Percentile Capital": float(
            np.percentile(final_values, 95)
        )
    }

    return statistics


# ==========================================================
# 8. DRAWDOWN STATISTICS
# ==========================================================

def calculate_drawdown_statistics(maximum_drawdowns):

    return {

        "Average Maximum Drawdown (%)": float(
            np.mean(maximum_drawdowns)
        ),

        "Median Maximum Drawdown (%)": float(
            np.median(maximum_drawdowns)
        ),

        "Worst Maximum Drawdown (%)": float(
            np.min(maximum_drawdowns)
        ),

        "5th Percentile Drawdown (%)": float(
            np.percentile(maximum_drawdowns, 5)
        ),

        "95th Percentile Drawdown (%)": float(
            np.percentile(maximum_drawdowns, 95)
        ),

        "Probability of Drawdown Beyond 10% (%)": float(
            np.mean(maximum_drawdowns <= -10) * 100
        ),

        "Probability of Drawdown Beyond 20% (%)": float(
            np.mean(maximum_drawdowns <= -20) * 100
        )
    }


# ==========================================================
# 9. PATH PERCENTILES
# ==========================================================

def calculate_portfolio_path_percentiles(equity_paths):

    percentiles = np.percentile(
        equity_paths,
        [5, 25, 50, 75, 95],
        axis=0
    )

    return pd.DataFrame({

        "Trading Day": np.arange(equity_paths.shape[1]),

        "5th Percentile": percentiles[0],

        "25th Percentile": percentiles[1],

        "Median": percentiles[2],

        "75th Percentile": percentiles[3],

        "95th Percentile": percentiles[4]
    })


# ==========================================================
# 10. GENERATE SIMULATION SUMMARY
# ==========================================================

def generate_portfolio_simulation_summary(
    equity_paths,
    maximum_drawdowns,
    initial_capital
):

    final_values = equity_paths[:, -1]

    returns = (
        final_values / initial_capital - 1
    ) * 100

    return pd.DataFrame({

        "Final Capital": final_values,

        "Return (%)": returns,

        "Maximum Drawdown (%)": maximum_drawdowns
    })


# ==========================================================
# 11. MAIN PORTFOLIO MONTE CARLO REPORT
# ==========================================================

def generate_portfolio_monte_carlo_report(
    price_data,
    weights,
    initial_capital=100000,
    simulations=5000,
    trading_days=252,
    random_seed=42
):

    # Validate inputs.
    validate_simulation_inputs(
        initial_capital,
        simulations,
        trading_days
    )

    prices, historical_returns = validate_portfolio_data(
        price_data
    )

    validated_weights = validate_portfolio_weights(
        weights,
        prices.columns
    )

    # Generate correlated return samples.
    sampled_indices, historical_array, number_of_assets = (
        generate_correlated_return_paths(
            historical_returns,
            simulations,
            trading_days,
            random_seed
        )
    )

    # Generate portfolio equity paths.
    equity_paths = calculate_portfolio_equity_paths(
        sampled_indices,
        historical_array,
        validated_weights,
        initial_capital
    )

    # Calculate drawdowns.
    drawdowns, maximum_drawdowns = (
        calculate_portfolio_drawdowns(equity_paths)
    )

    # Calculate statistics.
    statistics = calculate_portfolio_statistics(
        equity_paths,
        initial_capital
    )

    drawdown_statistics = calculate_drawdown_statistics(
        maximum_drawdowns
    )

    path_percentiles = calculate_portfolio_path_percentiles(
        equity_paths
    )

    simulation_summary = generate_portfolio_simulation_summary(
        equity_paths,
        maximum_drawdowns,
        initial_capital
    )

    # Portfolio allocation information.
    allocation_summary = pd.DataFrame({

        "Asset": validated_weights.index,

        "Weight (%)": validated_weights.values * 100,

        "Initial Allocation": (
            validated_weights.values * initial_capital
        )
    })

    return {

        "statistics": statistics,

        "drawdown_statistics": drawdown_statistics,

        "simulation_summary": simulation_summary,

        "path_percentiles": path_percentiles,

        "equity_paths": equity_paths,

        "drawdowns": drawdowns,

        "maximum_drawdowns": maximum_drawdowns,

        "allocation_summary": allocation_summary,

        "historical_returns": historical_returns,

        "assumptions": {

            "Simulation Method": (
                "Correlated Historical Bootstrap"
            ),

            "Portfolio Method": "Buy and Hold",

            "Rebalancing": "No daily rebalancing",

            "Initial Capital": float(initial_capital),

            "Number of Simulations": int(simulations),

            "Trading Days": int(trading_days),

            "Historical Observations": int(
                len(historical_returns)
            ),

            "Number of Assets": int(number_of_assets),

            "Random Seed": int(random_seed),

            "Correlation Preservation": (
                "Complete historical daily return rows "
                "are sampled together."
            ),

            "Limitations": [
                "Historical returns may not represent future returns.",
                "Daily returns are sampled independently over time.",
                "Historical cross-asset relationships are preserved "
                "within each sampled day.",
                "The model does not guarantee future performance.",
                "Transaction costs, taxes and slippage are excluded.",
                "Liquidity constraints are not modelled.",
                "Portfolio weights drift during simulations.",
                "The model assumes historical return distributions "
                "remain relevant."
            ]
        }
    }
