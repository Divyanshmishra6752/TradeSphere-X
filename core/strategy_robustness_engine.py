import numpy as np
import pandas as pd

from core.advanced_strategy_engine import run_advanced_backtest


# ==========================================================
# 1. VALIDATE HISTORICAL DATA
# ==========================================================

def validate_robustness_data(data, minimum_rows=60):

    if data is None or data.empty:
        raise ValueError("Historical data is empty.")

    df = data.copy()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [
            str(column[0]).strip().title()
            for column in df.columns
        ]
    else:
        df.columns = [
            str(column).strip().title()
            for column in df.columns
        ]

    if "Close" not in df.columns:
        raise ValueError("Historical data must contain Close prices.")

    df["Close"] = pd.to_numeric(
        df["Close"],
        errors="coerce"
    )

    df = df.dropna(subset=["Close"])
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    if len(df) < minimum_rows:
        raise ValueError(
            f"At least {minimum_rows} observations are required. "
            f"Available observations: {len(df)}."
        )

    return df


# ==========================================================
# 2. SPLIT HISTORICAL DATA
# ==========================================================

def split_historical_data(
    data,
    in_sample_pct=70,
    minimum_test_rows=20
):
    """
    Split historical data chronologically.

    Earlier observations:
        In-sample period.

    Later observations:
        Out-of-sample period.

    No random shuffling is performed.
    """

    df = validate_robustness_data(
        data,
        minimum_rows=minimum_test_rows + 30
    )

    if not 50 <= in_sample_pct <= 90:
        raise ValueError(
            "In-sample percentage must be between 50 and 90."
        )

    split_index = int(
        len(df) * in_sample_pct / 100
    )

    in_sample = df.iloc[:split_index].copy()
    out_sample = df.iloc[split_index:].copy()

    if len(out_sample) < minimum_test_rows:
        raise ValueError(
            "Out-of-sample period has insufficient observations."
        )

    return {
        "in_sample": in_sample,
        "out_of_sample": out_sample,
        "split_index": split_index,
        "in_sample_rows": len(in_sample),
        "out_of_sample_rows": len(out_sample)
    }


# ==========================================================
# 3. RUN A SINGLE STRATEGY TEST
# ==========================================================

def run_single_robustness_test(
    data,
    strategy_config
):
    """
    Execute an existing strategy configuration
    on a specified historical period.
    """

    result = run_advanced_backtest(
        data=data,
        entry_conditions=strategy_config["entry_conditions"],
        exit_conditions=strategy_config["exit_conditions"],
        initial_capital=strategy_config.get(
            "initial_capital",
            100000
        ),
        stop_loss_pct=strategy_config.get(
            "stop_loss_pct",
            5.0
        ),
        take_profit_pct=strategy_config.get(
            "take_profit_pct",
            10.0
        ),
        transaction_cost_pct=strategy_config.get(
            "transaction_cost_pct",
            0.10
        ),
        position_sizing=strategy_config.get(
            "position_sizing",
            "risk_based"
        ),
        risk_per_trade_pct=strategy_config.get(
            "risk_per_trade_pct",
            1.0
        ),
        allocation_pct=strategy_config.get(
            "allocation_pct",
            100.0
        ),
        entry_logic=strategy_config.get(
            "entry_logic",
            "AND"
        ),
        exit_logic=strategy_config.get(
            "exit_logic",
            "OR"
        ),
        sma_periods=strategy_config.get(
            "sma_periods",
            [20, 50]
        ),
        ema_periods=strategy_config.get(
            "ema_periods",
            [9, 21]
        ),
        rsi_period=strategy_config.get(
            "rsi_period",
            14
        ),
        macd_fast=strategy_config.get(
            "macd_fast",
            12
        ),
        macd_slow=strategy_config.get(
            "macd_slow",
            26
        ),
        macd_signal=strategy_config.get(
            "macd_signal",
            9
        )
    )

    return result


# ==========================================================
# 4. IN-SAMPLE AND OUT-OF-SAMPLE TESTING
# ==========================================================

def run_in_sample_out_sample_test(
    data,
    strategy_config,
    in_sample_pct=70
):
    """
    Evaluate the same fixed strategy configuration
    on two chronological periods.

    Note:
        The out-of-sample period must not be used
        to select or tune strategy parameters.
    """

    split = split_historical_data(
        data,
        in_sample_pct=in_sample_pct
    )

    in_sample_result = run_single_robustness_test(
        split["in_sample"],
        strategy_config
    )

    out_sample_result = run_single_robustness_test(
        split["out_of_sample"],
        strategy_config
    )

    in_metrics = in_sample_result["metrics"]
    out_metrics = out_sample_result["metrics"]

    comparison = pd.DataFrame([
        {
            "Period": "In-Sample",
            "Observations": split["in_sample_rows"],
            "Return (%)": in_metrics["total_return_pct"],
            "Sharpe Ratio": in_metrics["sharpe_ratio"],
            "Maximum Drawdown (%)": in_metrics["max_drawdown_pct"],
            "Win Rate (%)": in_metrics["win_rate_pct"],
            "Total Trades": in_metrics["total_trades"]
        },
        {
            "Period": "Out-of-Sample",
            "Observations": split["out_of_sample_rows"],
            "Return (%)": out_metrics["total_return_pct"],
            "Sharpe Ratio": out_metrics["sharpe_ratio"],
            "Maximum Drawdown (%)": out_metrics["max_drawdown_pct"],
            "Win Rate (%)": out_metrics["win_rate_pct"],
            "Total Trades": out_metrics["total_trades"]
        }
    ])

    return {
        "in_sample": in_sample_result,
        "out_of_sample": out_sample_result,
        "comparison": comparison,
        "split_information": {
            "in_sample_rows": split["in_sample_rows"],
            "out_of_sample_rows": split["out_of_sample_rows"],
            "in_sample_pct": in_sample_pct
        }
    }


# ==========================================================
# 5. WALK-FORWARD ANALYSIS
# ==========================================================

def run_walk_forward_analysis(
    data,
    strategy_config,
    train_pct=60,
    test_pct=20,
    step_pct=20
):
    """
    Evaluate a fixed strategy across successive
    chronological test windows.

    This is fixed-parameter walk-forward evaluation.
    It does not automatically optimize parameters.
    """

    df = validate_robustness_data(
        data,
        minimum_rows=60
    )

    if not 40 <= train_pct <= 80:
        raise ValueError(
            "Training percentage must be between 40 and 80."
        )

    if not 10 <= test_pct <= 30:
        raise ValueError(
            "Testing percentage must be between 10 and 30."
        )

    if not 5 <= step_pct <= 30:
        raise ValueError(
            "Step percentage must be between 5 and 30."
        )

    total_rows = len(df)

    train_size = max(
        30,
        int(total_rows * train_pct / 100)
    )

    test_size = max(
        20,
        int(total_rows * test_pct / 100)
    )

    step_size = max(
        10,
        int(total_rows * step_pct / 100)
    )

    windows = []
    start = train_size
    window_number = 1

    while start + test_size <= total_rows:

        train_data = df.iloc[:start].copy()

        test_data = df.iloc[
            start:start + test_size
        ].copy()

        try:

            result = run_single_robustness_test(
                test_data,
                strategy_config
            )

            metrics = result["metrics"]

            windows.append({
                "Window": window_number,
                "Training Observations": len(train_data),
                "Testing Observations": len(test_data),
                "Test Start": str(test_data.index[0]),
                "Test End": str(test_data.index[-1]),
                "Return (%)": metrics["total_return_pct"],
                "Sharpe Ratio": metrics["sharpe_ratio"],
                "Maximum Drawdown (%)": metrics["max_drawdown_pct"],
                "Win Rate (%)": metrics["win_rate_pct"],
                "Total Trades": metrics["total_trades"]
            })

            window_number += 1

        except (ValueError, KeyError, ZeroDivisionError):
            pass

        start += step_size

    if not windows:
        raise ValueError(
            "Unable to generate walk-forward testing windows. "
            "Try using a longer historical period."
        )

    results = pd.DataFrame(windows)

    return {
        "windows": results,
        "average_return_pct": float(
            results["Return (%)"].mean()
        ),
        "median_return_pct": float(
            results["Return (%)"].median()
        ),
        "positive_window_pct": float(
            (results["Return (%)"] > 0).mean() * 100
        ),
        "average_sharpe": float(
            results["Sharpe Ratio"].mean()
        ),
        "average_drawdown_pct": float(
            results["Maximum Drawdown (%)"].mean()
        ),
        "total_windows": len(results)
    }


# ==========================================================
# 6. PARAMETER SENSITIVITY ANALYSIS
# ==========================================================

def run_parameter_sensitivity(
    data,
    strategy_config,
    parameter_name,
    parameter_values
):
    """
    Test how performance changes when one
    indicator parameter is modified.

    Supported:
        rsi_period
        macd_fast
        macd_slow
        macd_signal
    """

    supported_parameters = [
        "rsi_period",
        "macd_fast",
        "macd_slow",
        "macd_signal"
    ]

    if parameter_name not in supported_parameters:
        raise ValueError(
            f"Unsupported parameter: {parameter_name}"
        )

    if not parameter_values:
        raise ValueError(
            "Provide at least one parameter value."
        )

    records = []

    for value in parameter_values:

        config = strategy_config.copy()
        config[parameter_name] = int(value)

        try:

            result = run_single_robustness_test(
                data,
                config
            )

            metrics = result["metrics"]

            records.append({
                "Parameter": parameter_name,
                "Value": int(value),
                "Return (%)": metrics["total_return_pct"],
                "Sharpe Ratio": metrics["sharpe_ratio"],
                "Maximum Drawdown (%)": metrics["max_drawdown_pct"],
                "Win Rate (%)": metrics["win_rate_pct"],
                "Total Trades": metrics["total_trades"]
            })

        except (ValueError, KeyError) as error:

            records.append({
                "Parameter": parameter_name,
                "Value": int(value),
                "Return (%)": np.nan,
                "Sharpe Ratio": np.nan,
                "Maximum Drawdown (%)": np.nan,
                "Win Rate (%)": np.nan,
                "Total Trades": 0,
                "Error": str(error)
            })

    return pd.DataFrame(records)


# ==========================================================
# 7. ROBUSTNESS SUMMARY
# ==========================================================

def generate_robustness_summary(
    in_sample_result,
    out_sample_result,
    walk_forward_result=None
):
    """
    Generate a descriptive robustness assessment.

    This score is an educational consistency indicator,
    not a statistically validated probability of success.
    """

    in_metrics = in_sample_result["metrics"]
    out_metrics = out_sample_result["metrics"]

    in_return = in_metrics["total_return_pct"]
    out_return = out_metrics["total_return_pct"]

    in_sharpe = in_metrics["sharpe_ratio"]
    out_sharpe = out_metrics["sharpe_ratio"]

    in_trades = in_metrics["total_trades"]
    out_trades = out_metrics["total_trades"]

    score = 0
    observations = []

    # Return consistency
    if in_return > 0 and out_return > 0:
        score += 25
        observations.append(
            "Both in-sample and out-of-sample returns are positive."
        )

    elif out_return > 0:
        score += 15
        observations.append(
            "Out-of-sample performance is positive."
        )

    else:
        observations.append(
            "Out-of-sample performance is not positive."
        )

    # Sharpe consistency
    if in_sharpe > 0 and out_sharpe > 0:
        score += 20
        observations.append(
            "Risk-adjusted returns are positive in both periods."
        )

    elif out_sharpe > 0:
        score += 10

    else:
        observations.append(
            "Out-of-sample Sharpe ratio is not positive."
        )

    # Return degradation
    if in_return > 0:

        degradation = (
            (in_return - out_return) /
            abs(in_return)
        ) * 100

        if degradation <= 25:
            score += 20

        elif degradation <= 50:
            score += 10

        observations.append(
            f"Out-of-sample return degradation: {degradation:.2f}%."
        )

    else:
        degradation = np.nan

    # Trade sample size
    if out_trades >= 20:
        score += 15

    elif out_trades >= 10:
        score += 10

    elif out_trades >= 5:
        score += 5

    else:
        observations.append(
            "Out-of-sample trade count is small."
        )

    # Walk-forward consistency
    if walk_forward_result is not None:

        positive_pct = walk_forward_result[
            "positive_window_pct"
        ]

        if positive_pct >= 70:
            score += 20

        elif positive_pct >= 50:
            score += 10

        observations.append(
            f"{positive_pct:.1f}% of walk-forward windows "
            "had positive returns."
        )

    else:
        observations.append(
            "Walk-forward results were not included."
        )

    score = min(score, 100)

    if score >= 80:
        classification = "Relatively Consistent"

    elif score >= 60:
        classification = "Moderately Consistent"

    elif score >= 40:
        classification = "Weak Consistency"

    else:
        classification = "Low Consistency"

    return {
        "robustness_score": int(score),
        "classification": classification,
        "return_degradation_pct": (
            float(degradation)
            if pd.notna(degradation)
            else None
        ),
        "observations": observations,
        "warning": (
            "Historical robustness does not guarantee future "
            "performance. This score is not a probability "
            "of profitability."
        )
    }