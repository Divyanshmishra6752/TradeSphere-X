
"""
TradeSphere X - Financial Market Feature Engineering

Converts historical OHLCV data into numerical features
for machine-learning models.

Features:
1. Daily and logarithmic returns.
2. Moving averages.
3. RSI.
4. MACD.
5. ATR and ATR percentage.
6. Momentum.
7. Historical volatility.
8. Bollinger Bands.
9. Volume analysis.
10. High-low price range.
11. Future return and future volatility targets.

Important:
- Historical features use information available at or before that date.
- Future targets are kept separate from model input features.
- Date remains a regular DataFrame column.
- This module does not provide trading recommendations.
"""

import numpy as np
import pandas as pd


# ------------------------------------------------------
# 1. PARAMETER VALIDATION
# ------------------------------------------------------

def _validate_parameters(target_horizon):

    if (
        not isinstance(target_horizon, (int, np.integer))
        or isinstance(target_horizon, (bool, np.bool_))
        or target_horizon < 1
    ):
        raise ValueError(
            "target_horizon must be a positive integer."
        )


# ------------------------------------------------------
# 2. PREPARE OHLCV DATA
# ------------------------------------------------------

def _prepare_ohlcv(data):

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input data must be a pandas DataFrame."
        )

    if data.empty:
        raise ValueError(
            "Input data cannot be empty."
        )

    df = data.copy()

    if "Date" in df.columns:

        df["Date"] = pd.to_datetime(
            df["Date"],
            errors="coerce"
        )

    elif isinstance(df.index, pd.DatetimeIndex):

        df["Date"] = pd.to_datetime(
            df.index,
            errors="coerce"
        )

    else:
        raise ValueError(
            "Input must contain a Date column or DatetimeIndex."
        )

    if df["Date"].isna().any():
        raise ValueError(
            "Date column contains invalid dates."
        )

    if df["Date"].duplicated().any():
        raise ValueError(
            "Duplicate dates are not supported."
        )

    df = df.sort_values(
        "Date"
    ).reset_index(drop=True)

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required OHLCV columns: {missing}"
        )

    for column in required_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=required_columns
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No valid OHLCV observations remain."
        )

    for column in ["Open", "High", "Low", "Close"]:

        if (df[column] <= 0).any():
            raise ValueError(
                f"{column} prices must be positive."
            )

    if (df["Volume"] < 0).any():
        raise ValueError(
            "Volume cannot be negative."
        )

    if (df["High"] < df["Low"]).any():
        raise ValueError(
            "High prices cannot be below Low prices."
        )

    if (
        (df["High"] < df[["Open", "Close"]].max(axis=1)).any()
        or
        (df["Low"] > df[["Open", "Close"]].min(axis=1)).any()
    ):
        raise ValueError(
            "OHLC data contains inconsistent High or Low values."
        )

    return df


# ------------------------------------------------------
# 3. FEATURE ENGINEERING
# ------------------------------------------------------

def create_market_features(
    data,
    include_target=True,
    target_horizon=5,
):
    """
    Generate financial market features from OHLCV data.

    Future targets are generated only when include_target=True.
    """

    _validate_parameters(target_horizon)

    if not isinstance(include_target, (bool, np.bool_)):
        raise ValueError(
            "include_target must be True or False."
        )

    df = _prepare_ohlcv(data)

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    # --------------------------------------------------
    # 4. RETURNS
    # --------------------------------------------------

    df["Daily_Return"] = close.pct_change()

    df["Log_Return"] = np.log(
        close / close.shift(1)
    )

    # --------------------------------------------------
    # 5. MOVING AVERAGES
    # --------------------------------------------------

    for window in [20, 50, 200]:

        df[f"SMA_{window}"] = close.rolling(
            window=window,
            min_periods=window
        ).mean()

    df["Price_to_SMA20"] = (
        close / df["SMA_20"]
    )

    df["Price_to_SMA50"] = (
        close / df["SMA_50"]
    )

    df["SMA20_to_SMA50"] = (
        df["SMA_20"] / df["SMA_50"]
    )

    # --------------------------------------------------
    # 6. RSI 14
    # --------------------------------------------------

    price_change = close.diff()

    gains = price_change.clip(lower=0)
    losses = -price_change.clip(upper=0)

    average_gain = gains.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    average_loss = losses.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    relative_strength = (
        average_gain / average_loss
    )

    rsi = 100 - (
        100 / (1 + relative_strength)
    )

    rsi = rsi.mask(
        (average_loss == 0) & (average_gain > 0),
        100
    )

    rsi = rsi.mask(
        (average_loss == 0) & (average_gain == 0),
        50
    )

    df["RSI_14"] = rsi

    # --------------------------------------------------
    # 7. MACD
    # --------------------------------------------------

    ema_12 = close.ewm(
        span=12,
        adjust=False,
        min_periods=12
    ).mean()

    ema_26 = close.ewm(
        span=26,
        adjust=False,
        min_periods=26
    ).mean()

    df["MACD"] = ema_12 - ema_26

    df["MACD_Signal"] = df["MACD"].ewm(
        span=9,
        adjust=False,
        min_periods=9
    ).mean()

    df["MACD_Histogram"] = (
        df["MACD"] - df["MACD_Signal"]
    )

    # --------------------------------------------------
    # 8. ATR AND TRUE RANGE
    # --------------------------------------------------

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1
    ).max(axis=1)

    df["ATR_14"] = true_range.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    df["ATR_Percentage"] = (
        df["ATR_14"] / close
    ) * 100

    # --------------------------------------------------
    # 9. MOMENTUM
    # --------------------------------------------------

    for window in [5, 10, 20, 60]:

        df[f"Momentum_{window}"] = (
            close.pct_change(window) * 100
        )

    # --------------------------------------------------
    # 10. HISTORICAL VOLATILITY
    # --------------------------------------------------

    for window in [5, 10, 20]:

        df[f"Volatility_{window}"] = (
            df["Log_Return"]
            .rolling(
                window=window,
                min_periods=window
            )
            .std()
            * np.sqrt(252)
            * 100
        )

    # --------------------------------------------------
    # 11. BOLLINGER BANDS
    # --------------------------------------------------

    bb_middle = close.rolling(
        window=20,
        min_periods=20
    ).mean()

    bb_std = close.rolling(
        window=20,
        min_periods=20
    ).std()

    df["BB_Upper"] = (
        bb_middle + (2 * bb_std)
    )

    df["BB_Lower"] = (
        bb_middle - (2 * bb_std)
    )

    df["BB_Width"] = (
        (df["BB_Upper"] - df["BB_Lower"])
        / bb_middle
    )

    bb_range = (
        df["BB_Upper"] - df["BB_Lower"]
    )

    df["BB_Position"] = (
        (close - df["BB_Lower"])
        / bb_range.replace(0, np.nan)
    )

    # --------------------------------------------------
    # 12. VOLUME ANALYSIS
    # --------------------------------------------------

    df["Volume_SMA_20"] = volume.rolling(
        window=20,
        min_periods=20
    ).mean()

    df["Volume_Ratio"] = (
        volume / df["Volume_SMA_20"]
    )

    # --------------------------------------------------
    # 13. HIGH-LOW RANGE
    # --------------------------------------------------

    df["High_Low_Range"] = (
        (high - low) / close
    ) * 100

    # --------------------------------------------------
    # 14. FUTURE TARGETS
    # --------------------------------------------------

    if include_target:

        future_close = close.shift(
            -target_horizon
        )

        df["Future_Return"] = (
            (future_close / close) - 1
        ) * 100

        future_returns = pd.concat(
            [
                df["Log_Return"].shift(-step)
                for step in range(1, target_horizon + 1)
            ],
            axis=1
        )

        future_volatility = (
            future_returns.std(
                axis=1,
                ddof=1
            )
            * np.sqrt(252)
            * 100
        )

        future_volatility = future_volatility.where(
            future_returns.notna().all(axis=1)
        )

        df["Future_Volatility"] = future_volatility

    # --------------------------------------------------
    # 15. CLEAN INVALID VALUES
    # --------------------------------------------------

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df.reset_index(drop=True)


# ------------------------------------------------------
# 16. STANDARD MODEL FEATURE LIST
# ------------------------------------------------------

def get_feature_columns():

    return [
        "Daily_Return",
        "Log_Return",
        "SMA_20",
        "SMA_50",
        "SMA_200",
        "Price_to_SMA20",
        "Price_to_SMA50",
        "SMA20_to_SMA50",
        "RSI_14",
        "MACD",
        "MACD_Signal",
        "MACD_Histogram",
        "ATR_14",
        "ATR_Percentage",
        "Momentum_5",
        "Momentum_10",
        "Momentum_20",
        "Momentum_60",
        "Volatility_5",
        "Volatility_10",
        "Volatility_20",
        "BB_Width",
        "BB_Position",
        "Volume_Ratio",
        "High_Low_Range",
    ]
