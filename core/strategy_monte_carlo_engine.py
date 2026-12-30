
import numpy as np
import pandas as pd


# ==========================================================
# 1. VALIDATION
# ==========================================================

def validate_trade_log(trades):

    if not isinstance(trades, pd.DataFrame):
        raise TypeError("Trades must be a pandas DataFrame.")

    if trades.empty:
        raise ValueError("No completed trades are available.")

    required_columns = ["net_profit", "return_pct"]

    for column in required_columns:
        if column not in trades.columns:
            raise ValueError(
                f"Trade log is missing required column: {column}"
            )

    df = trades.copy()

    df["net_profit"] = pd.to_numeric(
        df["net_profit"],
        errors="coerce"
    )

    df["return_pct"] = pd.to_numeric(
        df["return_pct"],
        errors="coerce"
    )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna(
        subset=["net_profit", "return_pct"]
    )

    if df.empty:
        raise ValueError("No valid completed trades found.")

    if len(df) < 5:
        raise ValueError(
            "At least 5 completed trades are required."
        )

    return df.reset_index(drop=True)


def validate_simulation_inputs(
    initial_capital,
    simulations,
    trades_per_simulation
):

    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("Initial capital must be positive.")

    if not isinstance(simulations, int) or simulations < 100:
        raise ValueError("At least 100 simulations are required.")

    if (
        not isinstance(trades_per_simulation, int)
        or trades_per_simulation < 1
    ):
        raise ValueError(
            "Trades per simulation must be at least 1."
        )


# ==========================================================
# 2. BOOTSTRAP TRADE SEQUENCES
# ==========================================================

def generate_trade_sequences(
    trade_profits,
    simulations=10000,
    trades_per_simulation=None,
    seed=42
):

    trade_profits = np.asarray(
        trade_profits,
        dtype=float
    )

    if trade_profits.ndim != 1:
        raise ValueError(
            "Trade profits must be a one-dimensional array."
        )

    if len(trade_profits) < 5:
        raise ValueError(
            "Insufficient historical trades for simulation."
        )

    if not np.isfinite(trade_profits).all():
        raise ValueError(
            "Trade profits contain invalid values."
        )

    if trades_per_simulation is None:
        trades_per_simulation = len(trade_profits)

    rng = np.random.default_rng(seed)

    # Random sampling with replacement.
    indices = rng.integers(
        low=0,
        high=len(trade_profits),
        size=(simulations, trades_per_simulation)
    )

    return trade_profits[indices]


# ==========================================================
# 3. SIMULATE EQUITY CURVES
# ==========================================================

def calculate_simulated_equity_curves(
    simulated_trade_profits,
    initial_capital
):

    profits = np.asarray(
        simulated_trade_profits,
        dtype=float
    )

    if profits.ndim != 2:
        raise ValueError(
            "Simulated trade profits must be two-dimensional."
        )

    cumulative_profits = np.cumsum(
        profits,
        axis=1
    )

    equity_curves = (
        initial_capital + cumulative_profits
    )

    initial_column = np.full(
        (profits.shape[0], 1),
        initial_capital
    )

    equity_curves = np.column_stack([
        initial_column,
        equity_curves
    ])

    return equity_curves


# ==========================================================
# 4. DRAWDOWN ANALYSIS
# ==========================================================

def calculate_strategy_drawdowns(equity_curves):

    curves = np.asarray(
        equity_curves,
        dtype=float
    )

    if curves.ndim != 2:
        raise ValueError(
            "Equity curves must be two-dimensional."
        )

    running_peaks = np.maximum.accumulate(
        curves,
        axis=1
    )

    safe_peaks = np.where(
        running_peaks > 0,
        running_peaks,
        np.nan
    )

    drawdowns = (
        curves / safe_peaks - 1
    ) * 100

    drawdowns = np.nan_to_num(
        drawdowns,
        nan=-100.0
    )

    maximum_drawdowns = np.min(
        drawdowns,
        axis=1
    )

    return {
        "drawdown_curves": drawdowns,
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
# 5. TERMINAL CAPITAL STATISTICS
# ==========================================================

def calculate_strategy_monte_carlo_statistics(
    equity_curves,
    initial_capital
):

    terminal_values = equity_curves[:, -1]

    terminal_returns = (
        terminal_values / initial_capital - 1
    ) * 100

    percentiles = {
        "1st": float(np.percentile(terminal_values, 1)),
        "5th": float(np.percentile(terminal_values, 5)),
        "10th": float(np.percentile(terminal_values, 10)),
        "25th": float(np.percentile(terminal_values, 25)),
        "50th": float(np.percentile(terminal_values, 50)),
        "75th": float(np.percentile(terminal_values, 75)),
        "90th": float(np.percentile(terminal_values, 90)),
        "95th": float(np.percentile(terminal_values, 95)),
        "99th": float(np.percentile(terminal_values, 99))
    }

    return {
        "mean_terminal_capital": float(
            np.mean(terminal_values)
        ),
        "median_terminal_capital": float(
            np.median(terminal_values)
        ),
        "best_terminal_capital": float(
            np.max(terminal_values)
        ),
        "worst_terminal_capital": float(
            np.min(terminal_values)
        ),
        "standard_deviation": float(
            np.std(terminal_values)
        ),
        "mean_return_pct": float(
            np.mean(terminal_returns)
        ),
        "median_return_pct": float(
            np.median(terminal_returns)
        ),
        "probability_of_profit_pct": float(
            np.mean(terminal_values > initial_capital) * 100
        ),
        "probability_of_loss_pct": float(
            np.mean(terminal_values < initial_capital) * 100
        ),
        "probability_of_capital_loss_pct": float(
            np.mean(terminal_values <= 0) * 100
        ),
        "percentiles": percentiles
    }


# ==========================================================
# 6. COMPLETE STRATEGY MONTE CARLO REPORT
# ==========================================================

def generate_strategy_monte_carlo_report(
    trades,
    initial_capital=100000,
    simulations=10000,
    trades_per_simulation=None,
    seed=42
):

    df = validate_trade_log(trades)

    if trades_per_simulation is None:
        trades_per_simulation = len(df)

    validate_simulation_inputs(
        initial_capital,
        simulations,
        trades_per_simulation
    )

    historical_profits = df[
        "net_profit"
    ].to_numpy(dtype=float)

    simulated_profits = generate_trade_sequences(
        trade_profits=historical_profits,
        simulations=simulations,
        trades_per_simulation=trades_per_simulation,
        seed=seed
    )

    equity_curves = calculate_simulated_equity_curves(
        simulated_trade_profits=simulated_profits,
        initial_capital=initial_capital
    )

    statistics = calculate_strategy_monte_carlo_statistics(
        equity_curves=equity_curves,
        initial_capital=initial_capital
    )

    drawdown_statistics = calculate_strategy_drawdowns(
        equity_curves
    )

    terminal_values = equity_curves[:, -1]

    terminal_returns = (
        terminal_values / initial_capital - 1
    ) * 100

    simulation_summary = pd.DataFrame({
        "Simulation": np.arange(1, simulations + 1),
        "Final Capital": terminal_values,
        "Return (%)": terminal_returns,
        "Maximum Drawdown (%)": (
            drawdown_statistics["maximum_drawdowns"]
        )
    })

    path_percentiles = pd.DataFrame({
        "Trade Number": np.arange(
            trades_per_simulation + 1
        ),
        "5th Percentile": np.percentile(
            equity_curves, 5, axis=0
        ),
        "25th Percentile": np.percentile(
            equity_curves, 25, axis=0
        ),
        "Median": np.percentile(
            equity_curves, 50, axis=0
        ),
        "75th Percentile": np.percentile(
            equity_curves, 75, axis=0
        ),
        "95th Percentile": np.percentile(
            equity_curves, 95, axis=0
        )
    })

    return {
        "initial_capital": float(initial_capital),
        "simulations": simulations,
        "historical_trade_count": len(df),
        "trades_per_simulation": trades_per_simulation,
        "statistics": statistics,
        "drawdown_statistics": drawdown_statistics,
        "simulation_summary": simulation_summary,
        "path_percentiles": path_percentiles,
        "equity_curves": equity_curves,
        "simulated_trade_profits": simulated_profits,
        "assumptions": {
            "model": "Historical trade bootstrap simulation",
            "sampling": "Random sampling with replacement",
            "profit_method": "Historical net profit/loss in INR",
            "position_sizing": (
                "Historical rupee P&L amounts are resampled; "
                "dynamic position resizing is not modeled."
            ),
            "seed": seed
        }
    }

