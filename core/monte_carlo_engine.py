
import numpy as np
import pandas as pd


# ==========================================================
# 1. VALIDATION
# ==========================================================

def validate_returns_data(asset_returns):

    if not isinstance(asset_returns, pd.DataFrame):
        raise TypeError("Asset returns must be a pandas DataFrame.")

    if asset_returns.empty:
        raise ValueError("Asset returns cannot be empty.")

    if asset_returns.shape[1] < 1:
        raise ValueError("At least one asset is required.")

    if asset_returns.shape[0] < 30:
        raise ValueError(
            "At least 30 historical observations are required."
        )

    returns = asset_returns.copy()

    returns = returns.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if len(returns) < 30:
        raise ValueError(
            "Insufficient valid historical observations."
        )

    if not np.isfinite(returns.values).all():
        raise ValueError("Returns contain invalid numerical values.")

    return returns


def validate_portfolio_value(portfolio_value):

    if not isinstance(portfolio_value, (int, float, np.number)):
        raise TypeError("Portfolio value must be numeric.")

    if not np.isfinite(portfolio_value) or portfolio_value <= 0:
        raise ValueError("Portfolio value must be positive and finite.")

    return float(portfolio_value)


def validate_simulation_inputs(
    simulations,
    trading_days,
    confidence_levels
):

    if not isinstance(simulations, int) or simulations < 100:
        raise ValueError("At least 100 simulations are required.")

    if not isinstance(trading_days, int) or trading_days < 1:
        raise ValueError("Trading days must be at least 1.")

    for level in confidence_levels:

        if not 0 < level < 1:
            raise ValueError(
                "Confidence levels must be between 0 and 1."
            )


# ==========================================================
# 2. PORTFOLIO WEIGHTS
# ==========================================================

def prepare_portfolio_weights(
    asset_returns,
    weights=None
):

    symbols = list(asset_returns.columns)

    if weights is None:

        weight_array = np.ones(
            len(symbols)
        ) / len(symbols)

    else:

        if not isinstance(weights, dict):
            raise TypeError("Weights must be supplied as a dictionary.")

        if set(weights.keys()) != set(symbols):
            raise ValueError(
                "Weight symbols must match the return columns."
            )

        weight_array = np.array(
            [weights[symbol] for symbol in symbols],
            dtype=float
        )

        if not np.isfinite(weight_array).all():
            raise ValueError("Weights contain invalid values.")

        if np.any(weight_array < 0):
            raise ValueError(
                "Negative weights are not supported."
            )

        total = weight_array.sum()

        if total <= 0:
            raise ValueError("Total portfolio weight must be positive.")

        weight_array = weight_array / total

    return dict(zip(symbols, weight_array))


# ==========================================================
# 3. HISTORICAL MODEL ESTIMATION
# ==========================================================

def estimate_return_parameters(asset_returns):

    returns = validate_returns_data(asset_returns)

    mean_returns = returns.mean().values

    covariance_matrix = returns.cov().values

    covariance_matrix = (
        covariance_matrix + covariance_matrix.T
    ) / 2

    if not np.isfinite(mean_returns).all():
        raise ValueError("Invalid estimated mean returns.")

    if not np.isfinite(covariance_matrix).all():
        raise ValueError("Invalid covariance matrix.")

    # Remove small numerical negative eigenvalues.
    eigenvalues, eigenvectors = np.linalg.eigh(
        covariance_matrix
    )

    eigenvalues = np.maximum(
        eigenvalues,
        0
    )

    covariance_matrix = (
        eigenvectors
        @ np.diag(eigenvalues)
        @ eigenvectors.T
    )

    return {
        "mean_returns": mean_returns,
        "covariance_matrix": covariance_matrix,
        "symbols": list(returns.columns),
        "observations": len(returns)
    }


# ==========================================================
# 4. CORRELATED ASSET SIMULATION
# ==========================================================

def simulate_asset_returns(
    asset_returns,
    simulations=10000,
    trading_days=252,
    seed=42
):

    returns = validate_returns_data(asset_returns)

    validate_simulation_inputs(
        simulations,
        trading_days,
        [0.90, 0.95, 0.99]
    )

    parameters = estimate_return_parameters(returns)

    rng = np.random.default_rng(seed)

    simulated_returns = rng.multivariate_normal(
        mean=parameters["mean_returns"],
        cov=parameters["covariance_matrix"],
        size=(simulations, trading_days),
        check_valid="raise"
    )

    return {
        "simulated_returns": simulated_returns,
        "mean_returns": parameters["mean_returns"],
        "covariance_matrix": parameters["covariance_matrix"],
        "symbols": parameters["symbols"],
        "observations": parameters["observations"]
    }


# ==========================================================
# 5. PORTFOLIO VALUE PATHS
# ==========================================================

def calculate_portfolio_paths(
    simulated_returns,
    initial_portfolio_value,
    weights
):

    initial_value = validate_portfolio_value(
        initial_portfolio_value
    )

    simulated_returns = np.asarray(
        simulated_returns,
        dtype=float
    )

    if simulated_returns.ndim != 3:
        raise ValueError(
            "Simulated returns must have three dimensions."
        )

    simulations, trading_days, asset_count = (
        simulated_returns.shape
    )

    weight_array = np.asarray(
        weights,
        dtype=float
    )

    if len(weight_array) != asset_count:
        raise ValueError("Weight count does not match asset count.")

    if not np.isfinite(weight_array).all():
        raise ValueError("Weights contain invalid values.")

    if np.any(weight_array < 0):
        raise ValueError("Negative weights are not supported.")

    if weight_array.sum() <= 0:
        raise ValueError("Portfolio weights must have a positive sum.")

    weight_array = weight_array / weight_array.sum()

    # Daily portfolio returns using fixed target weights.
    portfolio_returns = np.einsum(
        "std,d->st",
        simulated_returns,
        weight_array
    )

    # Prevent impossible losses below -100%.
    portfolio_returns = np.maximum(
        portfolio_returns,
        -1.0
    )

    # Compound daily returns.
    growth_factors = 1 + portfolio_returns

    portfolio_paths = initial_value * np.cumprod(
        growth_factors,
        axis=1
    )

    # Include initial portfolio value as day zero.
    portfolio_paths = np.column_stack([
        np.full(simulations, initial_value),
        portfolio_paths
    ])

    return {
        "portfolio_paths": portfolio_paths,
        "portfolio_returns": portfolio_returns,
        "initial_value": initial_value
    }


# ==========================================================
# 6. TERMINAL VALUE STATISTICS
# ==========================================================

def calculate_terminal_statistics(
    portfolio_paths,
    confidence_levels=(0.90, 0.95, 0.99)
):

    paths = np.asarray(
        portfolio_paths,
        dtype=float
    )

    if paths.ndim != 2 or paths.shape[0] < 1:
        raise ValueError("Invalid portfolio simulation paths.")

    if not np.isfinite(paths).all():
        raise ValueError("Simulation paths contain invalid values.")

    terminal_values = paths[:, -1]

    initial_value = paths[0, 0]

    terminal_returns = (
        terminal_values / initial_value - 1
    ) * 100

    results = {
        "mean_terminal_value": float(np.mean(terminal_values)),
        "median_terminal_value": float(np.median(terminal_values)),
        "minimum_terminal_value": float(np.min(terminal_values)),
        "maximum_terminal_value": float(np.max(terminal_values)),
        "standard_deviation": float(np.std(terminal_values)),
        "probability_of_profit": float(
            np.mean(terminal_values > initial_value) * 100
        ),
        "probability_of_loss": float(
            np.mean(terminal_values < initial_value) * 100
        ),
        "mean_terminal_return": float(np.mean(terminal_returns)),
        "median_terminal_return": float(np.median(terminal_returns)),
        "confidence_intervals": {}
    }

    for level in confidence_levels:

        lower_percentile = (1 - level) / 2 * 100
        upper_percentile = (1 + level) / 2 * 100

        lower_value = np.percentile(
            terminal_values,
            lower_percentile
        )

        upper_value = np.percentile(
            terminal_values,
            upper_percentile
        )

        results["confidence_intervals"][
            f"{level:.0%}"
        ] = {
            "lower": float(lower_value),
            "upper": float(upper_value)
        }

    return results


# ==========================================================
# 7. DRAWDOWN ANALYSIS
# ==========================================================

def calculate_simulated_drawdowns(portfolio_paths):

    paths = np.asarray(
        portfolio_paths,
        dtype=float
    )

    if paths.ndim != 2:
        raise ValueError("Portfolio paths must be two-dimensional.")

    running_peaks = np.maximum.accumulate(
        paths,
        axis=1
    )

    drawdowns = (
        paths / running_peaks - 1
    ) * 100

    maximum_drawdowns = np.min(
        drawdowns,
        axis=1
    )

    return {
        "drawdown_paths": drawdowns,
        "maximum_drawdowns": maximum_drawdowns,
        "average_maximum_drawdown": float(
            np.mean(maximum_drawdowns)
        ),
        "median_maximum_drawdown": float(
            np.median(maximum_drawdowns)
        ),
        "worst_maximum_drawdown": float(
            np.min(maximum_drawdowns)
        )
    }


# ==========================================================
# 8. COMPLETE MONTE CARLO REPORT
# ==========================================================

def generate_monte_carlo_report(
    asset_returns,
    portfolio_value,
    weights=None,
    simulations=10000,
    trading_days=252,
    confidence_levels=(0.90, 0.95, 0.99),
    seed=42
):

    returns = validate_returns_data(
        asset_returns
    )

    initial_value = validate_portfolio_value(
        portfolio_value
    )

    validate_simulation_inputs(
        simulations,
        trading_days,
        confidence_levels
    )

    portfolio_weights = prepare_portfolio_weights(
        returns,
        weights
    )

    simulation_result = simulate_asset_returns(
        asset_returns=returns,
        simulations=simulations,
        trading_days=trading_days,
        seed=seed
    )

    weight_array = np.array([
        portfolio_weights[symbol]
        for symbol in simulation_result["symbols"]
    ])

    path_result = calculate_portfolio_paths(
        simulated_returns=simulation_result["simulated_returns"],
        initial_portfolio_value=initial_value,
        weights=weight_array
    )

    terminal_statistics = calculate_terminal_statistics(
        portfolio_paths=path_result["portfolio_paths"],
        confidence_levels=confidence_levels
    )

    drawdown_statistics = calculate_simulated_drawdowns(
        path_result["portfolio_paths"]
    )

    # Build a summary of terminal portfolio values.
    terminal_values = (
        path_result["portfolio_paths"][:, -1]
    )

    terminal_returns = (
        terminal_values / initial_value - 1
    ) * 100

    simulation_summary = pd.DataFrame({
        "Simulation": np.arange(1, simulations + 1),
        "Terminal Value": terminal_values,
        "Terminal Return (%)": terminal_returns,
        "Maximum Drawdown (%)": (
            drawdown_statistics["maximum_drawdowns"]
        )
    })

    # Daily median and confidence bands.
    path_percentiles = pd.DataFrame({
        "Day": np.arange(trading_days + 1),
        "5th Percentile": np.percentile(
            path_result["portfolio_paths"],
            5,
            axis=0
        ),
        "25th Percentile": np.percentile(
            path_result["portfolio_paths"],
            25,
            axis=0
        ),
        "Median": np.percentile(
            path_result["portfolio_paths"],
            50,
            axis=0
        ),
        "75th Percentile": np.percentile(
            path_result["portfolio_paths"],
            75,
            axis=0
        ),
        "95th Percentile": np.percentile(
            path_result["portfolio_paths"],
            95,
            axis=0
        )
    })

    return {
        "portfolio_value": initial_value,
        "simulations": simulations,
        "trading_days": trading_days,
        "weights": portfolio_weights,
        "symbols": simulation_result["symbols"],
        "historical_observations": simulation_result["observations"],
        "terminal_statistics": terminal_statistics,
        "drawdown_statistics": drawdown_statistics,
        "simulation_summary": simulation_summary,
        "path_percentiles": path_percentiles,
        "portfolio_paths": path_result["portfolio_paths"],
        "portfolio_returns": path_result["portfolio_returns"],
        "simulated_asset_returns": simulation_result["simulated_returns"],
        "assumptions": {
            "model": "Multivariate normal Monte Carlo simulation",
            "distribution": "Multivariate normal daily asset returns",
            "rebalancing": "Fixed target portfolio weights each day",
            "trading_days_per_year": 252,
            "seed": seed
        }
    }
