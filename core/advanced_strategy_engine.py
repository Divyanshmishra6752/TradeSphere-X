
import numpy as np
import pandas as pd


# ==========================================================
# 1. VALIDATION HELPERS
# ==========================================================

def _validate_positive_number(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be a valid number.")

    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite.")

    return value


def _validate_period(period, name):
    if isinstance(period, bool):
        raise ValueError(f"{name} must be an integer of at least 2.")

    try:
        period = int(period)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be an integer of at least 2.")

    if period < 2:
        raise ValueError(f"{name} must be at least 2.")

    return period


# ==========================================================
# 2. DATA VALIDATION
# ==========================================================

def prepare_strategy_data(data):
    """
    Validate and prepare historical OHLC data.

    Required:
        Close

    Optional:
        Open, High, Low, Volume
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Historical market data must be a DataFrame.")

    if data.empty:
        raise ValueError("Historical market data is empty.")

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

    if df.columns.duplicated().any():
        raise ValueError(
            "Historical data contains duplicate column names."
        )

    if "Close" not in df.columns:
        raise ValueError(
            "Historical data must contain a Close column."
        )

    for column in ["Open", "High", "Low", "Close", "Volume"]:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            df[column] = df[column].replace(
                [np.inf, -np.inf],
                np.nan
            )

    df = df.dropna(subset=["Close"])
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    for column in ["Open", "High", "Low", "Close"]:
        if column in df.columns:
            invalid = df[column].notna() & (df[column] <= 0)

            if invalid.any():
                raise ValueError(
                    f"{column} contains non-positive prices."
                )

    if "Volume" in df.columns:
        invalid_volume = (
            df["Volume"].notna() &
            (df["Volume"] < 0)
        )

        if invalid_volume.any():
            raise ValueError("Volume cannot be negative.")

    if {"Open", "High", "Low", "Close"}.issubset(df.columns):

        invalid_high = (
            df["High"].notna() &
            (df["High"] < df[["Open", "Low", "Close"]].max(axis=1))
        )

        invalid_low = (
            df["Low"].notna() &
            (df["Low"] > df[["Open", "High", "Close"]].min(axis=1))
        )

        if invalid_high.any() or invalid_low.any():
            raise ValueError(
                "OHLC data contains inconsistent High or Low values."
            )

    if len(df) < 30:
        raise ValueError(
            "At least 30 historical observations are required."
        )

    return df


# ==========================================================
# 3. TECHNICAL INDICATORS
# ==========================================================

def calculate_rsi(prices, period=14):

    period = _validate_period(period, "RSI period")

    delta = prices.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = losses.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100
    )

    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss > 0),
        0
    )

    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss == 0),
        50
    )

    return rsi


def calculate_advanced_indicators(
    data,
    sma_periods=None,
    ema_periods=None,
    rsi_period=14,
    macd_fast=12,
    macd_slow=26,
    macd_signal=9
):

    df = prepare_strategy_data(data)

    sma_periods = [20, 50] if sma_periods is None else sma_periods
    ema_periods = [9, 21] if ema_periods is None else ema_periods

    if not isinstance(sma_periods, (list, tuple)):
        raise ValueError("SMA periods must be a list or tuple.")

    if not isinstance(ema_periods, (list, tuple)):
        raise ValueError("EMA periods must be a list or tuple.")

    sma_periods = [
        _validate_period(p, "SMA period")
        for p in sma_periods
    ]

    ema_periods = [
        _validate_period(p, "EMA period")
        for p in ema_periods
    ]

    rsi_period = _validate_period(rsi_period, "RSI period")
    macd_fast = _validate_period(macd_fast, "MACD fast period")
    macd_slow = _validate_period(macd_slow, "MACD slow period")
    macd_signal = _validate_period(macd_signal, "MACD signal period")

    if macd_fast >= macd_slow:
        raise ValueError(
            "MACD fast period must be smaller than slow period."
        )

    for period in sma_periods:
        df[f"SMA_{period}"] = (
            df["Close"].rolling(period).mean()
        )

    for period in ema_periods:
        df[f"EMA_{period}"] = (
            df["Close"].ewm(
                span=period,
                adjust=False
            ).mean()
        )

    df[f"RSI_{rsi_period}"] = calculate_rsi(
        df["Close"],
        rsi_period
    )

    fast_ema = df["Close"].ewm(
        span=macd_fast,
        adjust=False
    ).mean()

    slow_ema = df["Close"].ewm(
        span=macd_slow,
        adjust=False
    ).mean()

    df["MACD"] = fast_ema - slow_ema

    df["MACD_SIGNAL"] = df["MACD"].ewm(
        span=macd_signal,
        adjust=False
    ).mean()

    df["MACD_HISTOGRAM"] = (
        df["MACD"] - df["MACD_SIGNAL"]
    )

    return df


# ==========================================================
# 4. CONDITION EVALUATION
# ==========================================================

def evaluate_condition(df, condition):

    if not isinstance(condition, dict):
        raise TypeError("Each strategy condition must be a dictionary.")

    required = ["left", "operator", "right"]

    for key in required:
        if key not in condition:
            raise ValueError(
                f"Condition is missing required field: {key}"
            )

    left_name = condition["left"]
    operator = condition["operator"]
    right_value = condition["right"]

    if not isinstance(left_name, str) or left_name not in df.columns:
        raise ValueError(
            f"Indicator or column not found: {left_name}"
        )

    left = df[left_name]

    if isinstance(right_value, str):

        if right_value not in df.columns:
            raise ValueError(
                f"Right-side indicator not found: {right_value}"
            )

        right = df[right_value]

    else:

        try:
            numeric_value = float(right_value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "Right-side condition must be a column name or number."
            )

        if not np.isfinite(numeric_value):
            raise ValueError(
                "Right-side numerical value must be finite."
            )

        right = pd.Series(
            numeric_value,
            index=df.index,
            dtype=float
        )

    if operator == "greater_than":
        result = left > right

    elif operator == "less_than":
        result = left < right

    elif operator == "greater_equal":
        result = left >= right

    elif operator == "less_equal":
        result = left <= right

    elif operator == "equal":
        result = left == right

    elif operator == "crosses_above":
        result = (
            (left > right) &
            (left.shift(1) <= right.shift(1))
        )

    elif operator == "crosses_below":
        result = (
            (left < right) &
            (left.shift(1) >= right.shift(1))
        )

    else:
        raise ValueError(
            f"Unsupported condition operator: {operator}"
        )

    return result.fillna(False).astype(bool)


# ==========================================================
# 5. MULTIPLE CONDITION COMBINATION
# ==========================================================

def combine_conditions(df, conditions, logic="AND"):

    if conditions is None:
        conditions = []

    if not isinstance(conditions, (list, tuple)):
        raise ValueError("Conditions must be a list or tuple.")

    if not conditions:
        return pd.Series(False, index=df.index)

    logic = str(logic).upper()

    if logic not in ["AND", "OR"]:
        raise ValueError("Logic must be AND or OR.")

    results = [
        evaluate_condition(df, condition)
        for condition in conditions
    ]

    combined = results[0].copy()

    for result in results[1:]:

        if logic == "AND":
            combined &= result
        else:
            combined |= result

    return combined.fillna(False).astype(bool)


# ==========================================================
# 6. GENERATE STRATEGY SIGNALS
# ==========================================================

def generate_advanced_signals(
    data,
    entry_conditions,
    exit_conditions,
    entry_logic="AND",
    exit_logic="OR",
    sma_periods=None,
    ema_periods=None,
    rsi_period=14,
    macd_fast=12,
    macd_slow=26,
    macd_signal=9
):

    df = calculate_advanced_indicators(
        data,
        sma_periods=sma_periods,
        ema_periods=ema_periods,
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal
    )

    entry_signal = combine_conditions(
        df,
        entry_conditions,
        entry_logic
    )

    exit_signal = combine_conditions(
        df,
        exit_conditions,
        exit_logic
    )

    df["ENTRY_SIGNAL"] = entry_signal
    df["EXIT_SIGNAL"] = exit_signal

    return df


# ==========================================================
# 7. POSITION SIZING
# ==========================================================

def calculate_position_size(
    available_capital,
    entry_price,
    stop_loss_pct,
    position_sizing="risk_based",
    risk_per_trade_pct=1.0,
    allocation_pct=100.0,
    transaction_cost_pct=0.0
):

    available_capital = _validate_positive_number(
        available_capital,
        "Available capital"
    )

    entry_price = _validate_positive_number(
        entry_price,
        "Entry price"
    )

    stop_loss_pct = float(stop_loss_pct)
    transaction_cost_pct = float(transaction_cost_pct)

    if not np.isfinite(stop_loss_pct) or not 0 < stop_loss_pct < 100:
        raise ValueError(
            "Stop-loss percentage must be between 0 and 100."
        )

    if (
        not np.isfinite(transaction_cost_pct)
        or not 0 <= transaction_cost_pct < 100
    ):
        raise ValueError(
            "Transaction cost must be between 0 and 100."
        )

    cost_rate = transaction_cost_pct / 100

    if position_sizing == "risk_based":

        risk_per_trade_pct = float(risk_per_trade_pct)

        if (
            not np.isfinite(risk_per_trade_pct)
            or not 0 < risk_per_trade_pct <= 100
        ):
            raise ValueError(
                "Risk per trade must be above 0 and at most 100."
            )

        risk_amount = (
            available_capital *
            risk_per_trade_pct / 100
        )

        stop_distance = (
            entry_price * stop_loss_pct / 100
        )

        risk_quantity = int(
            risk_amount / stop_distance
        )

        capital_quantity = int(
            available_capital /
            (entry_price * (1 + cost_rate))
        )

        quantity = min(
            risk_quantity,
            capital_quantity
        )

    elif position_sizing == "capital_based":

        allocation_pct = float(allocation_pct)

        if (
            not np.isfinite(allocation_pct)
            or not 0 < allocation_pct <= 100
        ):
            raise ValueError(
                "Allocation percentage must be above 0 and at most 100."
            )

        allocation_amount = (
            available_capital *
            allocation_pct / 100
        )

        quantity = int(
            allocation_amount /
            (entry_price * (1 + cost_rate))
        )

    else:
        raise ValueError(
            "Position sizing must be risk_based or capital_based."
        )

    position_value = quantity * entry_price
    entry_cost = position_value * cost_rate

    actual_risk = (
        quantity *
        entry_price *
        stop_loss_pct / 100
    )

    return {
        "quantity": int(quantity),
        "position_value": float(position_value),
        "risk_amount": float(actual_risk),
        "capital_used": float(position_value + entry_cost)
    }


# ==========================================================
# 8. BACKTEST METRICS
# ==========================================================

def calculate_backtest_metrics(
    equity_curve,
    trades,
    initial_capital
):

    initial_capital = _validate_positive_number(
        initial_capital,
        "Initial capital"
    )

    equity = pd.to_numeric(
        pd.Series(equity_curve),
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    if equity.empty:
        return {}

    if (equity <= 0).any():
        raise ValueError(
            "Equity curve contains zero or negative values."
        )

    returns = equity.pct_change().replace(
        [np.inf, -np.inf],
        np.nan
    ).dropna()

    total_return = (
        equity.iloc[-1] / initial_capital - 1
    ) * 100

    running_max = equity.cummax()

    drawdown = (
        equity / running_max - 1
    )

    max_drawdown = drawdown.min() * 100

    if len(returns) > 1 and returns.std() > 0:
        sharpe_ratio = (
            returns.mean() /
            returns.std()
        ) * np.sqrt(252)
    else:
        sharpe_ratio = 0.0

    if isinstance(trades, pd.DataFrame):
        trade_records = trades.to_dict("records")
    else:
        trade_records = list(trades)

    net_profits = []

    for trade in trade_records:
        try:
            value = float(trade["net_profit"])
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError(
                "Every trade must contain a valid net_profit value."
            )

        if not np.isfinite(value):
            raise ValueError("Trade profits must be finite.")

        net_profits.append(value)

    winning_profits = [
        value for value in net_profits if value > 0
    ]

    losing_profits = [
        value for value in net_profits if value < 0
    ]

    total_trades = len(net_profits)

    win_rate = (
        len(winning_profits) / total_trades * 100
        if total_trades > 0
        else 0.0
    )

    average_trade_return = (
        float(np.mean([
            float(trade["return_pct"])
            for trade in trade_records
        ]))
        if total_trades > 0
        else 0.0
    )

    gross_profit = sum(winning_profits)
    gross_loss = abs(sum(losing_profits))

    if gross_loss > 0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    return {
        "total_return_pct": float(total_return),
        "max_drawdown_pct": float(max_drawdown),
        "sharpe_ratio": float(sharpe_ratio),
        "total_trades": total_trades,
        "winning_trades": len(winning_profits),
        "losing_trades": len(losing_profits),
        "win_rate_pct": float(win_rate),
        "average_trade_return_pct": float(average_trade_return),
        "profit_factor": float(profit_factor),
        "final_equity": float(equity.iloc[-1])
    }


# ==========================================================
# 9. ADVANCED STRATEGY BACKTEST
# ==========================================================

def run_advanced_backtest(
    data,
    entry_conditions,
    exit_conditions,
    initial_capital=100000,
    stop_loss_pct=5.0,
    take_profit_pct=10.0,
    transaction_cost_pct=0.10,
    position_sizing="risk_based",
    risk_per_trade_pct=1.0,
    allocation_pct=100.0,
    entry_logic="AND",
    exit_logic="OR",
    sma_periods=None,
    ema_periods=None,
    rsi_period=14,
    macd_fast=12,
    macd_slow=26,
    macd_signal=9
):
    """
    Long-only strategy backtester.

    Signals are evaluated at the previous bar's close
    and executed at the current bar's open when available.

    If both stop-loss and target are reached in the same
    bar, the stop-loss is assumed to occur first.

    The backtest does not model slippage, taxes, market impact,
    liquidity constraints or corporate actions.
    """

    initial_capital = _validate_positive_number(
        initial_capital,
        "Initial capital"
    )

    stop_loss_pct = float(stop_loss_pct)
    take_profit_pct = float(take_profit_pct)
    transaction_cost_pct = float(transaction_cost_pct)

    if not np.isfinite(stop_loss_pct) or not 0 < stop_loss_pct < 100:
        raise ValueError(
            "Stop-loss percentage must be between 0 and 100."
        )

    if not np.isfinite(take_profit_pct) or take_profit_pct <= 0:
        raise ValueError(
            "Take-profit percentage must be positive."
        )

    if (
        not np.isfinite(transaction_cost_pct)
        or not 0 <= transaction_cost_pct < 100
    ):
        raise ValueError(
            "Transaction cost must be between 0 and 100."
        )

    df = generate_advanced_signals(
        data=data,
        entry_conditions=entry_conditions,
        exit_conditions=exit_conditions,
        entry_logic=entry_logic,
        exit_logic=exit_logic,
        sma_periods=sma_periods,
        ema_periods=ema_periods,
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal
    )

    cash = float(initial_capital)

    quantity = 0
    entry_price = None
    entry_date = None
    entry_cost = 0.0
    entry_quantity = 0

    trades = []
    equity_values = []
    position_values = []
    cash_values = []

    cost_rate = transaction_cost_pct / 100

    def get_execution_price(row, fallback="Close"):

        if "Open" in df.columns:

            value = row.get("Open", np.nan)

            if pd.notna(value) and value > 0:
                return float(value)

        value = row.get(fallback, np.nan)

        if pd.isna(value) or value <= 0:
            return None

        return float(value)

    def close_position(exit_price, date, reason):

        nonlocal cash
        nonlocal quantity
        nonlocal entry_price
        nonlocal entry_date
        nonlocal entry_cost
        nonlocal entry_quantity

        gross_value = quantity * exit_price
        exit_cost = gross_value * cost_rate
        net_proceeds = gross_value - exit_cost

        total_entry_cost = (
            entry_price * entry_quantity +
            entry_cost
        )

        net_profit = net_proceeds - total_entry_cost

        return_pct = (
            net_profit / total_entry_cost * 100
            if total_entry_cost > 0
            else 0.0
        )

        trades.append({
            "entry_date": entry_date,
            "exit_date": date,
            "entry_price": float(entry_price),
            "exit_price": float(exit_price),
            "quantity": int(entry_quantity),
            "entry_cost": float(entry_cost),
            "exit_cost": float(exit_cost),
            "gross_profit": float(
                (exit_price - entry_price) * entry_quantity
            ),
            "net_profit": float(net_profit),
            "return_pct": float(return_pct),
            "exit_reason": reason
        })

        cash += net_proceeds

        quantity = 0
        entry_price = None
        entry_date = None
        entry_cost = 0.0
        entry_quantity = 0

    # ------------------------------------------------------
    # Main simulation
    # ------------------------------------------------------

    for i in range(len(df)):

        row = df.iloc[i]
        date = df.index[i]

        close_price = float(row["Close"])

        previous_entry_signal = (
            bool(df["ENTRY_SIGNAL"].iloc[i - 1])
            if i > 0 else False
        )

        previous_exit_signal = (
            bool(df["EXIT_SIGNAL"].iloc[i - 1])
            if i > 0 else False
        )

        # --------------------------------------------------
        # 1. Exit existing position on a previous-bar signal
        # --------------------------------------------------

        if quantity > 0 and previous_exit_signal:

            execution_price = get_execution_price(row)

            if execution_price is not None:
                close_position(
                    execution_price,
                    date,
                    "Exit Signal"
                )

        # --------------------------------------------------
        # 2. Enter a new position
        # --------------------------------------------------

        if (
            quantity == 0
            and previous_entry_signal
            and not previous_exit_signal
        ):

            execution_price = get_execution_price(row)

            if execution_price is not None:

                sizing = calculate_position_size(
                    available_capital=cash,
                    entry_price=execution_price,
                    stop_loss_pct=stop_loss_pct,
                    position_sizing=position_sizing,
                    risk_per_trade_pct=risk_per_trade_pct,
                    allocation_pct=allocation_pct,
                    transaction_cost_pct=transaction_cost_pct
                )

                new_quantity = sizing["quantity"]

                if new_quantity > 0:

                    purchase_value = (
                        new_quantity * execution_price
                    )

                    purchase_cost = purchase_value * cost_rate

                    total_purchase_cost = (
                        purchase_value + purchase_cost
                    )

                    if total_purchase_cost <= cash:

                        cash -= total_purchase_cost

                        quantity = new_quantity
                        entry_quantity = new_quantity
                        entry_price = execution_price
                        entry_date = date
                        entry_cost = purchase_cost

        # --------------------------------------------------
        # 3. Check intraday stop-loss and target
        # --------------------------------------------------

        if quantity > 0:

            stop_price = (
                entry_price *
                (1 - stop_loss_pct / 100)
            )

            target_price = (
                entry_price *
                (1 + take_profit_pct / 100)
            )

            low_price = float(
                row.get("Low", close_price)
                if pd.notna(row.get("Low", np.nan))
                else close_price
            )

            high_price = float(
                row.get("High", close_price)
                if pd.notna(row.get("High", np.nan))
                else close_price
            )

            open_price = get_execution_price(row)

            stop_hit = low_price <= stop_price
            target_hit = high_price >= target_price

            if stop_hit:

                # A gap below the stop results in execution
                # at the opening price, not the stop price.
                if open_price is not None and open_price < stop_price:
                    exit_price = open_price
                else:
                    exit_price = stop_price

                close_position(
                    exit_price,
                    date,
                    "Stop Loss"
                )

            elif target_hit:

                close_position(
                    target_price,
                    date,
                    "Take Profit"
                )

        # --------------------------------------------------
        # 4. Record portfolio value
        # --------------------------------------------------

        current_position_value = quantity * close_price

        current_equity = cash + current_position_value

        equity_values.append(current_equity)
        position_values.append(current_position_value)
        cash_values.append(cash)

    # ------------------------------------------------------
    # 5. Close remaining position at final close
    # ------------------------------------------------------

    if quantity > 0:

        final_date = df.index[-1]
        final_price = float(df["Close"].iloc[-1])

        close_position(
            final_price,
            final_date,
            "End of Backtest"
        )

        equity_values[-1] = cash
        position_values[-1] = 0.0
        cash_values[-1] = cash

    # ------------------------------------------------------
    # 6. Build result data
    # ------------------------------------------------------

    result = df.copy()

    result["Strategy_Equity"] = equity_values
    result["Position_Value"] = position_values
    result["Cash"] = cash_values

    result["Strategy_Return"] = (
        result["Strategy_Equity"].pct_change()
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    result["Strategy_Drawdown"] = (
        result["Strategy_Equity"] /
        result["Strategy_Equity"].cummax() - 1
    ) * 100

    # ------------------------------------------------------
    # 7. Buy and Hold benchmark
    # ------------------------------------------------------

    first_price = float(df["Close"].iloc[0])

    benchmark_quantity = int(
        initial_capital / first_price
    )

    benchmark_cash = (
        initial_capital -
        benchmark_quantity * first_price
    )

    benchmark_equity = (
        benchmark_cash +
        benchmark_quantity * df["Close"]
    )

    result["Buy_Hold_Equity"] = benchmark_equity

    result["Buy_Hold_Return"] = (
        benchmark_equity.pct_change()
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    # ------------------------------------------------------
    # 8. Metrics
    # ------------------------------------------------------

    strategy_metrics = calculate_backtest_metrics(
        result["Strategy_Equity"],
        trades,
        initial_capital
    )

    benchmark_return = (
        benchmark_equity.iloc[-1] /
        initial_capital - 1
    ) * 100

    strategy_metrics["benchmark_return_pct"] = float(
        benchmark_return
    )

    strategy_metrics["outperformance_pct"] = float(
        strategy_metrics["total_return_pct"] -
        benchmark_return
    )

    strategy_metrics["risk_reward_ratio"] = float(
        take_profit_pct / stop_loss_pct
    )

    strategy_metrics["initial_capital"] = float(
        initial_capital
    )

    strategy_metrics["transaction_cost_pct"] = float(
        transaction_cost_pct
    )

    strategy_metrics["benchmark_transaction_cost_included"] = False

    trade_log = pd.DataFrame(trades)

    if not trade_log.empty:

        trade_log["entry_date"] = pd.to_datetime(
            trade_log["entry_date"]
        )

        trade_log["exit_date"] = pd.to_datetime(
            trade_log["exit_date"]
        )

    return {
        "data": result,
        "trades": trade_log,
        "metrics": strategy_metrics,
        "signals": result[
            ["ENTRY_SIGNAL", "EXIT_SIGNAL"]
        ].copy(),
        "equity_curve": result[
            ["Strategy_Equity", "Buy_Hold_Equity"]
        ].copy(),
        "drawdown": result[
            ["Strategy_Drawdown"]
        ].copy()
    }


# ==========================================================
# 10. STRATEGY CONFIGURATION EXAMPLES
# ==========================================================

def get_example_strategy_conditions():

    return {
        "Moving Average Crossover": {
            "entry_conditions": [
                {
                    "left": "SMA_20",
                    "operator": "crosses_above",
                    "right": "SMA_50"
                }
            ],
            "exit_conditions": [
                {
                    "left": "SMA_20",
                    "operator": "crosses_below",
                    "right": "SMA_50"
                }
            ],
            "entry_logic": "AND",
            "exit_logic": "OR"
        },

        "RSI Reversal": {
            "entry_conditions": [
                {
                    "left": "RSI_14",
                    "operator": "crosses_above",
                    "right": 30
                }
            ],
            "exit_conditions": [
                {
                    "left": "RSI_14",
                    "operator": "crosses_above",
                    "right": 70
                }
            ],
            "entry_logic": "AND",
            "exit_logic": "OR"
        },

        "MACD Crossover": {
            "entry_conditions": [
                {
                    "left": "MACD",
                    "operator": "crosses_above",
                    "right": "MACD_SIGNAL"
                }
            ],
            "exit_conditions": [
                {
                    "left": "MACD",
                    "operator": "crosses_below",
                    "right": "MACD_SIGNAL"
                }
            ],
            "entry_logic": "AND",
            "exit_logic": "OR"
        }
    }
