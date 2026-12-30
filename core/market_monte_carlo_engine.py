
import numpy as np
import pandas as pd


# ==========================================================
# 1. VALIDATION
# ==========================================================

def validate_market_data(price_data):

    if isinstance(price_data, pd.Series):
        close_prices = price_data.copy()

    elif isinstance(price_data, pd.DataFrame):

        if "Close" in price_data.columns:
            close_prices = price_data["Close"].copy()

        elif price_data.shape[1] == 1:
            close_prices = price_data.iloc[:, 0].copy()

        else:
            raise ValueError(
                "Price data must contain a 'Close' column."
            )

    else:
        raise TypeError(
            "Price data must be a pandas Series or DataFrame."
        )

    close_prices = pd.to_numeric(
        close_prices,
        errors="coerce"
    )

    close_prices = close_prices.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if len(close_prices) < 30:
        raise ValueError(
            "At least 30 valid historical closing prices are required."
        )

    if (close_prices <= 0).any():
        raise ValueError(
            "Closing prices must be positive."
        )

    close_prices = close_prices.sort_index()

    returns = close_prices.pct_change().dropna()

    if returns.empty:
        raise ValueError(
            "Unable to calculate historical daily returns."
        )

    if not np.isfinite(returns).all():
        raise ValueError(
            "Historical returns contain invalid values."
        )

    if (returns <= -1).any():
        raise ValueError(
            "Historical returns contain an invalid loss of 100% or more."
        )

    return close_prices, returns


# ==========================================================
# 2. INPUT VALIDATION
# ==========================================================

def validate_simulation_inputs(
    initial_capital,
    simulations,
    trading_days
):

    if not np.isfinite(initial_capital):
        raise ValueError(
            "Initial capital must be a finite number."
        )

    if initial_capital <= 0:
        raise ValueError(
            "Initial capital must be greater than zero."
        )

    if not isinstance(simulations, (int, np.integer)):
        raise ValueError(
            "Number of simulations must be an integer."
        )

    if simulations < 100:
        raise ValueError(
            "At least 100 simulations are required."
        )

    if simulations > 50000:
        raise ValueError(
            "Maximum supported simulations are 50,000."
        )

    if not isinstance(trading_days, (int, np.integer)):
        raise ValueError(
            "Trading days must be an integer."
        )

    if trading_days < 1:
        raise ValueError(
            "Trading days must be at least 1."
        )

    if trading_days > 2520:
        raise ValueError(
            "Maximum supported horizon is 2520 trading days."
        )


# ==========================================================
# 3. GENERATE SIMULATED MARKET RETURNS
# ==========================================================

def generate_market_return_paths(
    historical_returns,
    simulations=5000,
    trading_days=252,
    seed=42
):

    rng = np.random.default_rng(seed)

    historical_values = historical_returns.to_numpy(
        dtype=float
    )

    sampled_indices = rng.integers(
        low=0,
        high=len(historical_values),
        size=(simulations, trading_days)
    )

    simulated_returns = historical_values[
        sampled_indices
    ]

    return simulated_returns


# ==========================================================
# 4. CALCULATE SIMULATED EQUITY PATHS
# ==========================================================

def calculate_equity_paths(
    initial_capital,
    simulated_returns
):

    growth_factors = 1 + simulated_returns

    equity_values = initial_capital * np.cumprod(
        growth_factors,
        axis=1
    )

    initial_column = np.full(
        (equity_values.shape[0], 1),
        initial_capital
    )

    equity_paths = np.concatenate(
        [initial_column, equity_values],
        axis=1
    )

    return equity_paths


# ==========================================================
# 5. CALCULATE MAXIMUM DRAWDOWN
# ==========================================================

def calculate_maximum_drawdowns(equity_paths):

    running_peaks = np.maximum.accumulate(
        equity_paths,
        axis=1
    )

    drawdowns = (
        equity_paths / running_peaks
    ) - 1

    maximum_drawdowns = np.min(
        drawdowns,
        axis=1
    ) * 100

    return maximum_drawdowns


# ==========================================================
# 6. TERMINAL CAPITAL STATISTICS
# ==========================================================

def calculate_terminal_statistics(
    final_capitals,
    initial_capital
):

    returns = (
        (final_capitals / initial_capital) - 1
    ) * 100

    percentiles = np.percentile(
        final_capitals,
        [1, 5, 10, 25, 50, 75, 90, 95, 99]
    )

    statistics = {

        "mean_final_capital": float(
            np.mean(final_capitals)
        ),

        "median_final_capital": float(
            np.median(final_capitals)
        ),

        "best_final_capital": float(
            np.max(final_capitals)
        ),

        "worst_final_capital": float(
            np.min(final_capitals)
        ),

        "mean_return_pct": float(
            np.mean(returns)
        ),

        "median_return_pct": float(
            np.median(returns)
        ),

        "best_return_pct": float(
            np.max(returns)
        ),

        "worst_return_pct": float(
            np.min(returns)
        ),

        "probability_of_profit_pct": float(
            np.mean(final_capitals > initial_capital) * 100
        ),

        "probability_of_loss_pct": float(
            np.mean(final_capitals < initial_capital) * 100
        ),

        "probability_of_capital_preservation_pct": float(
            np.mean(final_capitals >= initial_capital) * 100
        ),

        "final_capital_percentiles": {

            "1st": float(percentiles[0]),
            "5th": float(percentiles[1]),
            "10th": float(percentiles[2]),
            "25th": float(percentiles[3]),
            "50th": float(percentiles[4]),
            "75th": float(percentiles[5]),
            "90th": float(percentiles[6]),
            "95th": float(percentiles[7]),
            "99th": float(percentiles[8])

        }

    }

    return statistics


# ==========================================================
# 7. DRAWDOWN STATISTICS
# ==========================================================

def calculate_drawdown_statistics(maximum_drawdowns):

    return {

        "average_maximum_drawdown_pct": float(
            np.mean(maximum_drawdowns)
        ),

        "median_maximum_drawdown_pct": float(
            np.median(maximum_drawdowns)
        ),

        "worst_maximum_drawdown_pct": float(
            np.min(maximum_drawdowns)
        ),

        "best_maximum_drawdown_pct": float(
            np.max(maximum_drawdowns)
        ),

        "95th_percentile_drawdown_pct": float(
            np.percentile(maximum_drawdowns, 5)
        )

    }


# ==========================================================
# 8. EQUITY PATH PERCENTILES
# ==========================================================

def calculate_path_percentiles(equity_paths):

    percentiles = np.percentile(
        equity_paths,
        [5, 25, 50, 75, 95],
        axis=0
    )

    return pd.DataFrame({

        "Day": np.arange(
            equity_paths.shape[1]
        ),

        "5th Percentile": percentiles[0],
        "25th Percentile": percentiles[1],
        "Median": percentiles[2],
        "75th Percentile": percentiles[3],
        "95th Percentile": percentiles[4]

    })


# ==========================================================
# 9. SIMULATION SUMMARY
# ==========================================================

def generate_simulation_summary(
    equity_paths,
    initial_capital,
    maximum_drawdowns
):

    final_capitals = equity_paths[:, -1]

    returns = (
        (final_capitals / initial_capital) - 1
    ) * 100

    return pd.DataFrame({

        "Simulation": np.arange(
            1,
            len(final_capitals) + 1
        ),

        "Final Capital": final_capitals,

        "Return (%)": returns,

        "Maximum Drawdown (%)": maximum_drawdowns

    })


# ==========================================================
# 10. MAIN MARKET MONTE CARLO REPORT
# ==========================================================

def generate_market_monte_carlo_report(
    price_data,
    initial_capital=100000,
    simulations=5000,
    trading_days=252,
    seed=42
):

    # Validate historical prices
    close_prices, historical_returns = validate_market_data(
        price_data
    )

    # Validate simulation inputs
    validate_simulation_inputs(
        initial_capital,
        simulations,
        trading_days
    )

    # Generate simulated daily returns
    simulated_returns = generate_market_return_paths(
        historical_returns,
        simulations,
        trading_days,
        seed
    )

    # Calculate future equity paths
    equity_paths = calculate_equity_paths(
        initial_capital,
        simulated_returns
    )

    # Calculate final capital
    final_capitals = equity_paths[:, -1]

    # Calculate maximum drawdowns
    maximum_drawdowns = calculate_maximum_drawdowns(
        equity_paths
    )

    # Calculate statistics
    statistics = calculate_terminal_statistics(
        final_capitals,
        initial_capital
    )

    drawdown_statistics = calculate_drawdown_statistics(
        maximum_drawdowns
    )

    # Generate output tables
    simulation_summary = generate_simulation_summary(
        equity_paths,
        initial_capital,
        maximum_drawdowns
    )

    path_percentiles = calculate_path_percentiles(
        equity_paths
    )

    return {

        "initial_capital": float(initial_capital),

        "simulations": int(simulations),

        "trading_days": int(trading_days),

        "historical_observations": int(
            len(historical_returns)
        ),

        "statistics": statistics,

        "drawdown_statistics": drawdown_statistics,

        "simulation_summary": simulation_summary,

        "path_percentiles": path_percentiles,

        "equity_paths": equity_paths,

        "simulated_returns": simulated_returns,

        "assumptions": [

            "Historical daily returns are resampled with replacement.",

            "Each simulated day is sampled independently.",

            "Future returns are assumed to follow a distribution similar to historical returns.",

            "The simulation does not guarantee future performance.",

            "Transaction costs, taxes, slippage and liquidity constraints are not included.",

            "Market regime changes and extreme events may not be fully represented."

        ]

    }
