
"""
TradeSphere X
ML Data Preparation Engine

Prepares historical NSE stock OHLCV data for machine learning.

Expected input:
Date, Open, High, Low, Close, Volume

This module does not download data. It accepts DataFrames
from the existing core.market_data.get_stock_history() function.

Features:
1. Handles normal and yfinance MultiIndex columns.
2. Normalizes OHLCV column names.
3. Preserves daily market calendar dates.
4. Validates OHLCV observations.
5. Removes invalid and duplicate observations.
6. Generates a data quality report.
"""

import numpy as np
import pandas as pd


# ------------------------------------------------------
# 1. CONSTANTS
# ------------------------------------------------------

REQUIRED_COLUMNS = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
]

PRICE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
]


# ------------------------------------------------------
# 2. PARAMETER VALIDATION
# ------------------------------------------------------

def _validate_minimum_rows(minimum_rows):

    if (
        not isinstance(minimum_rows, (int, np.integer))
        or isinstance(minimum_rows, (bool, np.bool_))
    ):
        raise TypeError(
            "minimum_rows must be a positive integer."
        )

    if minimum_rows < 1:
        raise ValueError(
            "minimum_rows must be at least 1."
        )


# ------------------------------------------------------
# 3. COLUMN NORMALIZATION
# ------------------------------------------------------

def _normalize_columns(data: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names and handle common yfinance
    MultiIndex column formats.
    """

    df = data.copy()

    aliases = {
        "datetime": "Date",
        "date": "Date",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
    }

    if isinstance(df.columns, pd.MultiIndex):

        normalized = {}

        for column in df.columns:

            parts = [
                str(part).strip()
                for part in column
                if str(part).strip()
            ]

            matched = next(
                (
                    part
                    for part in parts
                    if part.lower() in aliases
                ),
                None,
            )

            if matched is not None:
                normalized[column] = aliases[
                    matched.lower()
                ]

        df = df.rename(columns=normalized)

        if df.columns.duplicated().any():
            df = df.loc[
                :,
                ~df.columns.duplicated()
            ]

    else:

        df.columns = [
            str(column).strip()
            for column in df.columns
        ]

        df = df.rename(
            columns={
                column: aliases[column.lower()]
                for column in df.columns
                if column.lower() in aliases
            }
        )

    return df


# ------------------------------------------------------
# 4. DATE NORMALIZATION
# ------------------------------------------------------

def _normalize_dates(date_series):
    """
    Convert dates into timezone-naive timestamps.

    For timezone-aware values, preserve the original
    local calendar date rather than converting the
    timestamp to UTC and potentially shifting the day.
    """

    def normalize_single_date(value):

        try:
            timestamp = pd.Timestamp(value)

            if pd.isna(timestamp):
                return pd.NaT

            if timestamp.tzinfo is not None:
                timestamp = timestamp.tz_localize(None)

            return timestamp

        except (TypeError, ValueError, OverflowError):
            return pd.NaT

    return pd.to_datetime(
        date_series.map(normalize_single_date),
        errors="coerce",
    )


# ------------------------------------------------------
# 5. PREPARE OHLCV DATA
# ------------------------------------------------------

def prepare_ohlcv_data(
    data: pd.DataFrame,
    minimum_rows: int = 30,
) -> pd.DataFrame:
    """
    Clean and validate historical OHLCV market data.

    Parameters
    ----------
    data : pandas.DataFrame
        Historical stock data from TradeSphere X market engine.

    minimum_rows : int
        Minimum valid observations required.

    Returns
    -------
    pandas.DataFrame
        Cleaned OHLCV DataFrame with a Date column.

    Raises
    ------
    TypeError
        If input or minimum_rows has an invalid type.

    ValueError
        If input data is empty, invalid, or insufficient.
    """

    # 1. Validate parameters.

    _validate_minimum_rows(
        minimum_rows
    )

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if data.empty:
        raise ValueError(
            "Market data is empty."
        )

    # 2. Normalize columns.

    df = _normalize_columns(data)

    # 3. Use index as Date when required.

    if "Date" not in df.columns:

        if isinstance(
            df.index,
            (pd.DatetimeIndex, pd.PeriodIndex),
        ):

            df = df.reset_index()

            df = df.rename(
                columns={
                    df.columns[0]: "Date"
                }
            )

        else:

            raise ValueError(
                "Date column or DatetimeIndex is required."
            )

    # 4. Check required columns.

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required OHLCV columns: {missing_columns}"
        )

    # 5. Select required columns.

    df = df[
        REQUIRED_COLUMNS
    ].copy()

    # 6. Normalize dates.

    df["Date"] = _normalize_dates(
        df["Date"]
    )

    # 7. Convert market values to numeric.

    for column in PRICE_COLUMNS + ["Volume"]:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # 8. Replace infinite values.

    df = df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # 9. Remove incomplete observations.

    df = df.dropna(
        subset=REQUIRED_COLUMNS
    ).copy()

    # 10. Validate prices and volume.

    valid_prices = (
        (df[PRICE_COLUMNS] > 0).all(axis=1)
    )

    valid_volume = (
        df["Volume"] >= 0
    )

    df = df.loc[
        valid_prices & valid_volume
    ].copy()

    # 11. Validate OHLC relationships.

    valid_ohlc = (
        (df["High"] >= df["Low"])
        & (df["High"] >= df["Open"])
        & (df["High"] >= df["Close"])
        & (df["Low"] <= df["Open"])
        & (df["Low"] <= df["Close"])
    )

    df = df.loc[
        valid_ohlc
    ].copy()

    # 12. Sort chronologically.

    df = df.sort_values(
        by="Date"
    )

    # 13. Remove duplicate dates.

    df = df.drop_duplicates(
        subset=["Date"],
        keep="last",
    )

    # 14. Reset index.

    df = df.reset_index(
        drop=True
    )

    # 15. Validate minimum observations.

    if len(df) < minimum_rows:

        raise ValueError(
            f"Insufficient valid observations. "
            f"Required: {minimum_rows}, "
            f"Available: {len(df)}"
        )

    return df


# ------------------------------------------------------
# 6. DATA QUALITY REPORT
# ------------------------------------------------------

def get_data_quality_report(
    data: pd.DataFrame,
) -> dict:
    """
    Generate a basic data quality report.

    Reports:
    - Total input rows.
    - Missing values.
    - Duplicate dates.
    - Invalid dates.
    - Date coverage.

    This report describes the input before cleaning.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if data.empty:
        raise ValueError(
            "Cannot generate a report for empty data."
        )

    df = _normalize_columns(data)

    # Recover dates from a datetime index.

    if "Date" not in df.columns:

        if isinstance(
            df.index,
            (pd.DatetimeIndex, pd.PeriodIndex),
        ):

            df = df.reset_index()

            df = df.rename(
                columns={
                    df.columns[0]: "Date"
                }
            )

        else:

            raise ValueError(
                "Date column or DatetimeIndex is required."
            )

    dates = _normalize_dates(
        df["Date"]
    )

    valid_dates = dates.dropna()

    return {
        "total_rows": int(len(df)),

        "missing_values": {
            str(column): int(count)
            for column, count in df.isna().sum().items()
        },

        "duplicate_dates": int(
            valid_dates.duplicated().sum()
        ),

        "invalid_dates": int(
            dates.isna().sum()
        ),

        "start_date": (
            str(valid_dates.min())
            if not valid_dates.empty
            else None
        ),

        "end_date": (
            str(valid_dates.max())
            if not valid_dates.empty
            else None
        ),
    }
