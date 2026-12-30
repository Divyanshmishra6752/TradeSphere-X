
import numpy as np
import pandas as pd


# ==================================================
# 1. DATA VALIDATION
# ==================================================

def prepare_ohlc_data(data):

    if data is None or data.empty:
        raise ValueError("Hourly market data is empty.")

    df = data.copy()

    df.columns = [
        str(column).strip().title()
        for column in df.columns
    ]

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing OHLC columns: {', '.join(missing)}"
        )

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce"
        )
        df = df.set_index("Date")

    elif "Datetime" in df.columns:
        df["Datetime"] = pd.to_datetime(
            df["Datetime"],
            errors="coerce"
        )
        df = df.set_index("Datetime")

    df.index = pd.to_datetime(
        df.index,
        errors="coerce"
    )

    df = df[~df.index.isna()].copy()

    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=required_columns
    )

    valid_ohlc = (
        (df["High"] >= df["Low"]) &
        (df["High"] >= df["Open"]) &
        (df["High"] >= df["Close"]) &
        (df["Low"] <= df["Open"]) &
        (df["Low"] <= df["Close"]) &
        (df["Low"] > 0)
    )

    df = df[valid_ohlc].copy()

    df = df.sort_index()

    df = df[
        ~df.index.duplicated(keep="last")
    ]

    if df.empty:
        raise ValueError(
            "No valid OHLC records are available."
        )

    return df


# ==================================================
# 2. IDENTIFY CONFIRMED SWING POINTS
# ==================================================

def identify_swing_points(
    data,
    left_bars=3,
    right_bars=3
):

    df = data.copy()

    if left_bars < 1 or right_bars < 1:
        raise ValueError(
            "Swing detection periods must be positive."
        )

    swing_highs = []
    swing_lows = []

    for i in range(
        left_bars,
        len(df) - right_bars
    ):

        high = float(df["High"].iloc[i])
        low = float(df["Low"].iloc[i])

        previous_highs = df["High"].iloc[
            i - left_bars:i
        ]

        next_highs = df["High"].iloc[
            i + 1:i + right_bars + 1
        ]

        previous_lows = df["Low"].iloc[
            i - left_bars:i
        ]

        next_lows = df["Low"].iloc[
            i + 1:i + right_bars + 1
        ]

        if (
            high > previous_highs.max()
            and high >= next_highs.max()
        ):

            swing_highs.append({
                "index": i,
                "date": df.index[i],
                "price": high
            })

        if (
            low < previous_lows.min()
            and low <= next_lows.min()
        ):

            swing_lows.append({
                "index": i,
                "date": df.index[i],
                "price": low
            })

    return swing_highs, swing_lows


# ==================================================
# 3. CLUSTER REPEATED PRICE REACTIONS
# ==================================================

def cluster_price_levels(
    swing_points,
    tolerance_percent=0.5,
    minimum_touches=3,
    minimum_separation=3
):

    if not swing_points:
        return []

    if tolerance_percent <= 0:
        raise ValueError(
            "Zone tolerance must be positive."
        )

    if minimum_touches < 2:
        raise ValueError(
            "Minimum touches must be at least 2."
        )

    if minimum_separation < 1:
        raise ValueError(
            "Minimum separation must be at least 1."
        )

    points = sorted(
        swing_points,
        key=lambda point: point["price"]
    )

    clusters = []

    for point in points:

        price = float(point["price"])

        matched_cluster = None

        for cluster in clusters:

            center = float(
                np.median(cluster["prices"])
            )

            distance_percent = (
                abs(price - center) / center
            ) * 100 if center > 0 else np.inf

            if distance_percent <= tolerance_percent:

                matched_cluster = cluster
                break

        if matched_cluster is None:

            clusters.append({
                "prices": [price],
                "dates": [point["date"]],
                "indices": [point["index"]]
            })

        else:

            matched_cluster["prices"].append(price)

            matched_cluster["dates"].append(
                point["date"]
            )

            matched_cluster["indices"].append(
                point["index"]
            )

    confirmed_levels = []

    for cluster in clusters:

        ordered_points = sorted(
            zip(
                cluster["indices"],
                cluster["prices"],
                cluster["dates"]
            ),
            key=lambda item: item[0]
        )

        separated_points = []

        last_index = -minimum_separation

        for index, price, date in ordered_points:

            if index - last_index >= minimum_separation:

                separated_points.append(
                    (index, price, date)
                )

                last_index = index

        if len(separated_points) < minimum_touches:
            continue

        prices = [
            item[1]
            for item in separated_points
        ]

        dates = [
            item[2]
            for item in separated_points
        ]

        center = float(
            np.median(prices)
        )

        zone_tolerance = center * (
            tolerance_percent / 100
        )

        confirmed_levels.append({

            "level": center,

            "lower": center - zone_tolerance,

            "upper": center + zone_tolerance,

            "touches": len(separated_points),

            "dates": dates,

            "prices": prices

        })

    confirmed_levels.sort(
        key=lambda item: item["level"]
    )

    return confirmed_levels


# ==================================================
# 4. DETECT SUPPORT AND RESISTANCE
# ==================================================

def detect_support_resistance(
    hourly_data,
    tolerance_percent=0.5,
    minimum_touches=3,
    left_bars=3,
    right_bars=3,
    minimum_separation=3
):

    df = prepare_ohlc_data(hourly_data)

    if len(df) < 20:
        raise ValueError(
            "At least 20 hourly candles are required."
        )

    if tolerance_percent <= 0:
        raise ValueError(
            "Tolerance must be greater than zero."
        )

    if minimum_touches < 2:
        raise ValueError(
            "Minimum touches must be at least 2."
        )

    swing_highs, swing_lows = identify_swing_points(
        df,
        left_bars=left_bars,
        right_bars=right_bars
    )

    confirmed_end = len(df) - right_bars

    confirmed_highs = [
        point for point in swing_highs
        if point["index"] < confirmed_end
    ]

    confirmed_lows = [
        point for point in swing_lows
        if point["index"] < confirmed_end
    ]

    resistances = cluster_price_levels(
        confirmed_highs,
        tolerance_percent=tolerance_percent,
        minimum_touches=minimum_touches,
        minimum_separation=minimum_separation
    )

    supports = cluster_price_levels(
        confirmed_lows,
        tolerance_percent=tolerance_percent,
        minimum_touches=minimum_touches,
        minimum_separation=minimum_separation
    )

    latest_price = float(
        df["Close"].iloc[-1]
    )

    supports = [
        level for level in supports
        if level["lower"] <= latest_price
    ]

    resistances = [
        level for level in resistances
        if level["upper"] >= latest_price
    ]

    nearest_support = (
        max(
            supports,
            key=lambda item: item["upper"]
        )
        if supports else None
    )

    nearest_resistance = (
        min(
            resistances,
            key=lambda item: item["lower"]
        )
        if resistances else None
    )

    return {

        "data": df,

        "supports": supports,

        "resistances": resistances,

        "nearest_support": nearest_support,

        "nearest_resistance": nearest_resistance,

        "swing_highs": confirmed_highs,

        "swing_lows": confirmed_lows

    }


# ==================================================
# 5. PRICE ACTION SIGNAL DETECTION
# ==================================================

def detect_price_action_signals(
    hourly_data,
    support,
    resistance,
    rejection_wick_ratio=1.5
):

    df = prepare_ohlc_data(hourly_data)

    if len(df) < 2:
        return []

    if rejection_wick_ratio <= 0:
        raise ValueError(
            "Rejection wick ratio must be positive."
        )

    latest = df.iloc[-1]
    previous = df.iloc[-2]

    close = float(latest["Close"])
    open_price = float(latest["Open"])
    high = float(latest["High"])
    low = float(latest["Low"])

    previous_close = float(
        previous["Close"]
    )

    candle_range = high - low

    body = abs(close - open_price)

    lower_wick = (
        min(open_price, close) - low
    )

    upper_wick = (
        high - max(open_price, close)
    )

    if candle_range <= 0:
        return []

    if body == 0:
        body = max(
            candle_range * 0.05,
            0.000001
        )

    signals = []

    # Support rejection = BUY

    if support is not None:

        support_touched = (
            low <= support["upper"]
            and close >= support["lower"]
        )

        bullish_candle = (
            close > open_price
        )

        strong_lower_wick = (
            lower_wick / body >= rejection_wick_ratio
        )

        if (
            support_touched
            and bullish_candle
            and strong_lower_wick
        ):

            signals.append({

                "signal": "BUY",

                "reason": "Support rejection",

                "price": close,

                "level": support["level"],

                "touches": support["touches"],

                "confirmation": "Confirmed candle close"

            })

    # Resistance rejection = SELL

    if resistance is not None:

        resistance_touched = (
            high >= resistance["lower"]
            and close <= resistance["upper"]
        )

        bearish_candle = (
            close < open_price
        )

        strong_upper_wick = (
            upper_wick / body >= rejection_wick_ratio
        )

        if (
            resistance_touched
            and bearish_candle
            and strong_upper_wick
        ):

            signals.append({

                "signal": "SELL",

                "reason": "Resistance rejection",

                "price": close,

                "level": resistance["level"],

                "touches": resistance["touches"],

                "confirmation": "Confirmed candle close"

            })

    # Support breakdown = SELL

    if support is not None:

        if (
            previous_close >= support["lower"]
            and close < support["lower"]
        ):

            signals.append({

                "signal": "SELL",

                "reason": "Support breakdown",

                "price": close,

                "level": support["level"],

                "touches": support["touches"],

                "confirmation": "Confirmed candle close"

            })

    # Resistance breakout = BUY

    if resistance is not None:

        if (
            previous_close <= resistance["upper"]
            and close > resistance["upper"]
        ):

            signals.append({

                "signal": "BUY",

                "reason": "Resistance breakout",

                "price": close,

                "level": resistance["level"],

                "touches": resistance["touches"],

                "confirmation": "Confirmed candle close"

            })

    return signals


# ==================================================
# 6. SUPPORT AND RESISTANCE SUMMARY
# ==================================================

def get_support_resistance_summary(result):

    supports = result["supports"]
    resistances = result["resistances"]

    rows = []

    for level in supports:

        rows.append({

            "Type": "Support",

            "Price Zone": (
                f'{level["lower"]:.2f} - '
                f'{level["upper"]:.2f}'
            ),

            "Centre Price": level["level"],

            "Touches": level["touches"]

        })

    for level in resistances:

        rows.append({

            "Type": "Resistance",

            "Price Zone": (
                f'{level["lower"]:.2f} - '
                f'{level["upper"]:.2f}'
            ),

            "Centre Price": level["level"],

            "Touches": level["touches"]

        })

    return pd.DataFrame(rows)


# ==================================================
# 7. WALK-FORWARD SIGNAL GENERATION
# ==================================================

def generate_walk_forward_signals(
    hourly_data,
    tolerance_percent=0.5,
    minimum_touches=3,
    left_bars=3,
    right_bars=3,
    minimum_separation=3,
    rejection_wick_ratio=1.5,
    lookback_bars=200
):

    df = prepare_ohlc_data(hourly_data)

    if lookback_bars < 20:
        raise ValueError(
            "Lookback must be at least 20 candles."
        )

    signals = []

    # The signal candle is never used to calculate
    # the support/resistance zones for that signal.

    for i in range(20, len(df)):

        history_start = max(
            0,
            i - lookback_bars
        )

        historical_data = df.iloc[
            history_start:i
        ].copy()

        if len(historical_data) < 20:
            continue

        try:

            levels = detect_support_resistance(
                historical_data,
                tolerance_percent=tolerance_percent,
                minimum_touches=minimum_touches,
                left_bars=left_bars,
                right_bars=right_bars,
                minimum_separation=minimum_separation
            )

        except ValueError:
            continue

        # Only the final historical candle and the
        # current signal candle are needed for
        # price-action confirmation.

        signal_window = pd.concat([
            historical_data.iloc[-1:],
            df.iloc[i:i + 1]
        ])

        candle_signals = detect_price_action_signals(
            signal_window,
            levels["nearest_support"],
            levels["nearest_resistance"],
            rejection_wick_ratio=rejection_wick_ratio
        )

        if not candle_signals:
            continue

        # If multiple signals occur on the same candle,
        # use the first detected signal.
        selected_signal = candle_signals[0]

        signals.append({

            "signal_index": i,

            "signal_date": df.index[i],

            "signal": selected_signal["signal"],

            "reason": selected_signal["reason"],

            "signal_price": float(
                selected_signal["price"]
            ),

            "level": float(
                selected_signal["level"]
            ),

            "touches": int(
                selected_signal["touches"]
            )

        })

    return pd.DataFrame(signals)


# ==================================================
# 8. WALK-FORWARD BACKTEST ENGINE
# ==================================================

def run_support_resistance_backtest(
    hourly_data,
    initial_capital=100000,
    position_size_pct=100,
    stop_loss_pct=1.0,
    target_pct=2.0,
    transaction_cost_pct=0.05,
    slippage_pct=0.02,
    tolerance_percent=0.5,
    minimum_touches=3,
    left_bars=3,
    right_bars=3,
    minimum_separation=3,
    rejection_wick_ratio=1.5,
    lookback_bars=200
):

    df = prepare_ohlc_data(hourly_data)

    # --------------------------------------------------
    # VALIDATION
    # --------------------------------------------------

    if initial_capital <= 0:
        raise ValueError(
            "Initial capital must be positive."
        )

    if not 0 < position_size_pct <= 100:
        raise ValueError(
            "Position size must be between 0 and 100."
        )

    if stop_loss_pct <= 0 or target_pct <= 0:
        raise ValueError(
            "Stop-loss and target percentages must be positive."
        )

    if transaction_cost_pct < 0 or slippage_pct < 0:
        raise ValueError(
            "Transaction costs and slippage cannot be negative."
        )

    if len(df) < 25:
        raise ValueError(
            "At least 25 candles are required for backtesting."
        )

    # --------------------------------------------------
    # GENERATE CAUSAL SIGNALS
    # --------------------------------------------------

    signals_df = generate_walk_forward_signals(
        df,
        tolerance_percent=tolerance_percent,
        minimum_touches=minimum_touches,
        left_bars=left_bars,
        right_bars=right_bars,
        minimum_separation=minimum_separation,
        rejection_wick_ratio=rejection_wick_ratio,
        lookback_bars=lookback_bars
    )

    signals_by_index = {}

    if not signals_df.empty:

        for _, signal in signals_df.iterrows():

            signals_by_index[
                int(signal["signal_index"])
            ] = signal.to_dict()

    # --------------------------------------------------
    # BACKTEST SETTINGS
    # --------------------------------------------------

    cash = float(initial_capital)

    cost_rate = transaction_cost_pct / 100
    slippage_rate = slippage_pct / 100

    stop_rate = stop_loss_pct / 100
    target_rate = target_pct / 100

    position = None

    trades = []
    equity_records = []

    # --------------------------------------------------
    # HELPER: CLOSE OPEN POSITION
    # --------------------------------------------------

    def close_position(
        exit_price,
        exit_date,
        reason,
        exit_index
    ):

        nonlocal cash, position

        if position is None:
            return

        direction = position["direction"]
        entry_price = position["entry_price"]
        quantity = position["quantity"]

        # Apply adverse exit slippage.
        if direction == "LONG":

            execution_price = (
                exit_price * (1 - slippage_rate)
            )

            gross_pnl = (
                execution_price - entry_price
            ) * quantity

        else:

            execution_price = (
                exit_price * (1 + slippage_rate)
            )

            gross_pnl = (
                entry_price - execution_price
            ) * quantity

        exit_fee = (
            abs(execution_price * quantity)
            * cost_rate
        )

        # Entry fee was deducted when the position opened.
        # Add realized price P&L and subtract exit fee.
        cash += gross_pnl - exit_fee

        total_fees = (
            position["entry_fee"] + exit_fee
        )

        net_pnl = gross_pnl - total_fees

        entry_notional = (
            position["entry_price"] * quantity
        )

        trade_return = (
            net_pnl / entry_notional
        ) * 100 if entry_notional > 0 else 0

        trades.append({

            "Entry Date": position["entry_date"],

            "Exit Date": exit_date,

            "Direction": direction,

            "Signal": position["signal"],

            "Reason": position["signal_reason"],

            "Entry Price": entry_price,

            "Exit Price": execution_price,

            "Quantity": quantity,

            "Gross P&L": gross_pnl,

            "Total Costs": total_fees,

            "Net P&L": net_pnl,

            "Return (%)": trade_return,

            "Exit Reason": reason,

            "Holding Bars": (
                exit_index - position["entry_index"]
            )

        })

        position = None

    # --------------------------------------------------
    # HELPER: OPEN POSITION
    # --------------------------------------------------

    def open_position(
        signal,
        candle_open,
        candle_date,
        candle_index
    ):

        nonlocal cash, position

        if cash <= 0:
            return

        direction = (
            "LONG"
            if signal["signal"] == "BUY"
            else "SHORT"
        )

        if direction == "LONG":

            entry_price = (
                candle_open * (1 + slippage_rate)
            )

            stop_price = (
                entry_price * (1 - stop_rate)
            )

            target_price = (
                entry_price * (1 + target_rate)
            )

        else:

            entry_price = (
                candle_open * (1 - slippage_rate)
            )

            stop_price = (
                entry_price * (1 + stop_rate)
            )

            target_price = (
                entry_price * (1 - target_rate)
            )

        allocation = (
            cash * position_size_pct / 100
        )

        quantity = allocation / entry_price

        entry_fee = (
            entry_price * quantity * cost_rate
        )

        # Deduct entry transaction cost immediately.
        cash -= entry_fee

        position = {

            "direction": direction,

            "signal": signal["signal"],

            "signal_reason": signal["reason"],

            "entry_date": candle_date,

            "entry_index": candle_index,

            "entry_price": entry_price,

            "quantity": quantity,

            "stop_price": stop_price,

            "target_price": target_price,

            "entry_fee": entry_fee

        }

    # --------------------------------------------------
    # MAIN WALK-FORWARD SIMULATION
    # --------------------------------------------------

    for i in range(1, len(df)):

        candle = df.iloc[i]

        candle_open = float(candle["Open"])
        candle_high = float(candle["High"])
        candle_low = float(candle["Low"])
        candle_close = float(candle["Close"])

        candle_date = df.index[i]

        position_existed_at_open = (
            position is not None
        )

        # ----------------------------------------------
        # 1. CHECK EXISTING POSITION
        # ----------------------------------------------

        if position is not None:

            direction = position["direction"]

            stop_price = position["stop_price"]
            target_price = position["target_price"]

            exit_price = None
            exit_reason = None

            if direction == "LONG":

                # Handle opening gaps first.
                if candle_open <= stop_price:

                    exit_price = candle_open
                    exit_reason = "Stop Loss Gap"

                elif candle_open >= target_price:

                    exit_price = candle_open
                    exit_reason = "Target Gap"

                # If both levels are touched during
                # the candle, assume stop loss first.
                elif candle_low <= stop_price:

                    exit_price = stop_price
                    exit_reason = "Stop Loss"

                elif candle_high >= target_price:

                    exit_price = target_price
                    exit_reason = "Target"

            else:

                if candle_open >= stop_price:

                    exit_price = candle_open
                    exit_reason = "Stop Loss Gap"

                elif candle_open <= target_price:

                    exit_price = candle_open
                    exit_reason = "Target Gap"

                elif candle_high >= stop_price:

                    exit_price = stop_price
                    exit_reason = "Stop Loss"

                elif candle_low <= target_price:

                    exit_price = target_price
                    exit_reason = "Target"

            if exit_price is not None:

                close_position(
                    exit_price,
                    candle_date,
                    exit_reason,
                    i
                )

        # ----------------------------------------------
        # 2. ENTER ON NEXT CANDLE OPEN
        # ----------------------------------------------

        # Do not re-enter on the same candle in which
        # an earlier position was closed.
        if (
            position is None
            and not position_existed_at_open
            and i - 1 in signals_by_index
        ):

            signal = signals_by_index[i - 1]

            open_position(
                signal,
                candle_open,
                candle_date,
                i
            )

            # The new position can also hit its stop
            # or target within this entry candle.

            if position is not None:

                direction = position["direction"]

                stop_price = position["stop_price"]
                target_price = position["target_price"]

                exit_price = None
                exit_reason = None

                if direction == "LONG":

                    if candle_low <= stop_price:

                        exit_price = stop_price
                        exit_reason = "Stop Loss"

                    elif candle_high >= target_price:

                        exit_price = target_price
                        exit_reason = "Target"

                else:

                    if candle_high >= stop_price:

                        exit_price = stop_price
                        exit_reason = "Stop Loss"

                    elif candle_low <= target_price:

                        exit_price = target_price
                        exit_reason = "Target"

                if exit_price is not None:

                    close_position(
                        exit_price,
                        candle_date,
                        exit_reason,
                        i
                    )

        # ----------------------------------------------
        # 3. CALCULATE EQUITY
        # ----------------------------------------------

        equity = cash

        if position is not None:

            direction = position["direction"]

            entry_price = position["entry_price"]
            quantity = position["quantity"]

            if direction == "LONG":

                unrealized_pnl = (
                    candle_close - entry_price
                ) * quantity

            else:

                unrealized_pnl = (
                    entry_price - candle_close
                ) * quantity

            # Include estimated exit transaction cost
            # in marked-to-market equity.
            estimated_exit_fee = (
                candle_close * quantity * cost_rate
            )

            equity += (
                unrealized_pnl - estimated_exit_fee
            )

        equity_records.append({

            "Date": candle_date,

            "Equity": equity,

            "Cash": cash,

            "Position": (
                position["direction"]
                if position is not None
                else "FLAT"
            )

        })

    # --------------------------------------------------
    # CLOSE ANY REMAINING POSITION AT FINAL CLOSE
    # --------------------------------------------------

    if position is not None:

        final_close = float(
            df["Close"].iloc[-1]
        )

        close_position(
            final_close,
            df.index[-1],
            "End of Backtest",
            len(df) - 1
        )

        if equity_records:

            equity_records[-1]["Equity"] = cash
            equity_records[-1]["Cash"] = cash
            equity_records[-1]["Position"] = "FLAT"

    # --------------------------------------------------
    # EQUITY CURVE
    # --------------------------------------------------

    equity_df = pd.DataFrame(
        equity_records
    )

    if not equity_df.empty:

        equity_df["Peak"] = (
            equity_df["Equity"].cummax()
        )

        equity_df["Drawdown (%)"] = np.where(
            equity_df["Peak"] > 0,
            (
                equity_df["Equity"]
                - equity_df["Peak"]
            ) / equity_df["Peak"] * 100,
            0
        )

        equity_df["Return (%)"] = (
            equity_df["Equity"]
            / initial_capital - 1
        ) * 100

        max_drawdown = abs(
            float(
                equity_df["Drawdown (%)"].min()
            )
        )

        final_equity = float(
            equity_df["Equity"].iloc[-1]
        )

    else:

        max_drawdown = 0
        final_equity = float(initial_capital)

    # --------------------------------------------------
    # TRADE HISTORY
    # --------------------------------------------------

    trades_df = pd.DataFrame(trades)

    if not trades_df.empty:

        winning_trades = trades_df[
            trades_df["Net P&L"] > 0
        ]

        losing_trades = trades_df[
            trades_df["Net P&L"] < 0
        ]

        total_trades = len(trades_df)

        win_rate = (
            len(winning_trades) / total_trades
        ) * 100

        gross_profit = float(
            winning_trades["Net P&L"].sum()
        )

        gross_loss = abs(
            float(losing_trades["Net P&L"].sum())
        )

        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else np.inf if gross_profit > 0 else 0
        )

        average_trade = float(
            trades_df["Net P&L"].mean()
        )

        total_fees = float(
            trades_df["Total Costs"].sum()
        )

    else:

        total_trades = 0
        win_rate = 0
        profit_factor = 0
        average_trade = 0
        total_fees = 0

    total_return = (
        (final_equity / initial_capital) - 1
    ) * 100

    net_profit = (
        final_equity - initial_capital
    )

    # --------------------------------------------------
    # RESULT
    # --------------------------------------------------

    metrics = {

        "Initial Capital": float(initial_capital),

        "Final Equity": float(final_equity),

        "Net Profit": float(net_profit),

        "Total Return (%)": float(total_return),

        "Total Trades": int(total_trades),

        "Winning Trades": int(
            len(trades_df[trades_df["Net P&L"] > 0])
            if not trades_df.empty else 0
        ),

        "Losing Trades": int(
            len(trades_df[trades_df["Net P&L"] < 0])
            if not trades_df.empty else 0
        ),

        "Win Rate (%)": float(win_rate),

        "Profit Factor": float(profit_factor),

        "Average Trade P&L": float(average_trade),

        "Maximum Drawdown (%)": float(max_drawdown),

        "Total Transaction Costs": float(total_fees),

        "Generated Signals": int(len(signals_df))

    }

    return {

        "metrics": metrics,

        "equity_curve": equity_df,

        "trades": trades_df,

        "signals": signals_df,

        "data": df

    }
