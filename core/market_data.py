"""
TradeSphere X - Market Data Engine

Provides:
1. NSE equity directory download and local storage.
2. NSE company and symbol search.
3. Historical NSE stock price data.
4. Latest available stock prices.
5. Indian market index data.
6. Market-data source status.

Performance:
- Historical stock data is cached for 3 minutes.
- Market index data is cached for 1 minute.
- Local NSE stock-directory reads are cached for 1 hour.
- Streamlit cache_data returns isolated copies of cached data.

Data source:
- NSE for the listed-equity directory.
- Yahoo Finance for historical prices and market indices.

Note:
Market prices are the latest data returned by Yahoo Finance.
They are not guaranteed to be real-time exchange prices.
"""

import io
import logging

import pandas as pd
import requests
import streamlit as st
import yfinance as yf

from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo


# ==================================================
# 1. PROJECT PATHS AND SETTINGS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

STOCK_MASTER_FILE = DATA_DIR / "nse_stock_master.csv"

IST = ZoneInfo("Asia/Kolkata")

logger = logging.getLogger(__name__)

NSE_EQUITY_URL = (
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
)


# ==================================================
# 2. CACHE SETTINGS
# ==================================================

# Repeated historical-data requests for the same symbol,
# period and interval reuse the cached result.
STOCK_HISTORY_CACHE_TTL = 180

# Market indices are refreshed more frequently.
MARKET_INDEX_CACHE_TTL = 60

# The NSE equity directory changes much less frequently.
STOCK_MASTER_CACHE_TTL = 3600


# ==================================================
# 3. NSE REQUEST HEADERS
# ==================================================

NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "text/csv,application/octet-stream,*/*",
    "Referer": "https://www.nseindia.com/"
}


# ==================================================
# 4. INDIAN MARKET INDEX CONFIGURATION
# ==================================================

MARKET_INDICES = {
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",
    "BANK NIFTY": "^NSEBANK",
    "NIFTY IT": "^CNXIT"
}


# ==================================================
# 5. DOWNLOAD NSE EQUITY STOCK DIRECTORY
# ==================================================

def download_nse_stock_master():
    """
    Download NSE's equity security master CSV.

    Returns:
        pandas.DataFrame:
            Standardized NSE equity directory.
    """

    try:

        response = requests.get(
            NSE_EQUITY_URL,
            headers=NSE_HEADERS,
            timeout=30
        )

        response.raise_for_status()

        df = pd.read_csv(
            io.BytesIO(response.content)
        )

        df.columns = [
            str(column).strip().upper()
            for column in df.columns
        ]

        required_columns = [
            "SYMBOL",
            "NAME OF COMPANY",
            "SERIES"
        ]

        for column in required_columns:

            if column not in df.columns:

                raise ValueError(
                    f"Expected NSE column missing: {column}"
                )

        df["SERIES"] = (
            df["SERIES"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        # Keep only regular equity series.
        df = df[
            df["SERIES"] == "EQ"
        ].copy()

        df["SYMBOL"] = (
            df["SYMBOL"]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        df["COMPANY_NAME"] = (
            df["NAME OF COMPANY"]
            .astype(str)
            .str.strip()
        )

        df["YAHOO_TICKER"] = (
            df["SYMBOL"] + ".NS"
        )

        df["EXCHANGE"] = "NSE"
        df["ASSET_TYPE"] = "EQUITY"

        df = df[
            [
                "SYMBOL",
                "COMPANY_NAME",
                "YAHOO_TICKER",
                "EXCHANGE",
                "ASSET_TYPE",
                "SERIES"
            ]
        ]

        df = df.drop_duplicates(
            subset=["SYMBOL"]
        )

        df = df.sort_values(
            "SYMBOL"
        ).reset_index(drop=True)

        if df.empty:

            raise ValueError(
                "No NSE equity records were found."
            )

        # Store the latest downloaded directory locally.
        df.to_csv(
            STOCK_MASTER_FILE,
            index=False
        )

        logger.info(
            "Downloaded NSE stock directory: %s records",
            len(df)
        )

        return df

    except Exception as error:

        logger.exception(
            "Unable to download NSE stock directory."
        )

        raise RuntimeError(
            f"Unable to download NSE stock directory: {error}"
        ) from error


# ==================================================
# 6. CACHED LOCAL STOCK DIRECTORY READER
# ==================================================

@st.cache_data(
    ttl=STOCK_MASTER_CACHE_TTL,
    show_spinner=False
)
def _read_stock_master_file(
    file_path,
    modified_timestamp
):
    """
    Read the local NSE directory.

    The modification timestamp is part of the cache key.
    When the CSV is replaced, a new cache entry is created.
    """

    return pd.read_csv(file_path)


# ==================================================
# 7. LOAD NSE STOCK DIRECTORY
# ==================================================

def load_nse_stock_master(force_refresh=False):
    """
    Load the local NSE stock directory.

    Downloads a new directory when:
    - force_refresh=True
    - No local directory exists.

    Otherwise, reads the locally stored directory.
    """

    if (
        force_refresh
        or not STOCK_MASTER_FILE.exists()
    ):

        return download_nse_stock_master()

    try:

        modified_timestamp = (
            STOCK_MASTER_FILE.stat().st_mtime_ns
        )

        return _read_stock_master_file(
            str(STOCK_MASTER_FILE),
            modified_timestamp
        )

    except Exception as error:

        logger.exception(
            "Unable to read local NSE stock directory."
        )

        raise RuntimeError(
            f"Unable to read NSE stock directory: {error}"
        ) from error


# ==================================================
# 8. SEARCH NSE STOCKS
# ==================================================

def search_nse_stocks(
    search_text,
    limit=20
):
    """
    Search NSE stocks by symbol or company name.

    Examples:
        RELIANCE
        TCS
        INFOSYS
    """

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit <= 0
    ):

        raise ValueError(
            "Limit must be a positive integer."
        )

    df = load_nse_stock_master()

    search_text = (
        str(search_text)
        .strip()
        .upper()
    )

    if not search_text:

        return df.head(limit).reset_index(
            drop=True
        )

    results = df[
        df["SYMBOL"].str.contains(
            search_text,
            case=False,
            na=False,
            regex=False
        )
        |
        df["COMPANY_NAME"].str.contains(
            search_text,
            case=False,
            na=False,
            regex=False
        )
    ]

    return results.head(
        limit
    ).reset_index(drop=True)


# ==================================================
# 9. FETCH HISTORICAL STOCK DATA
# ==================================================

@st.cache_data(
    ttl=STOCK_HISTORY_CACHE_TTL,
    show_spinner=False
)
def get_stock_history(
    symbol,
    period="1y",
    interval="1d"
):
    """
    Fetch historical stock prices from Yahoo Finance.

    Historical data is cached for 3 minutes.

    Cache key:
        symbol + period + interval

    Examples:
        get_stock_history("RELIANCE")
        get_stock_history("TCS", "1y", "1d")
        get_stock_history("INFY", "1mo", "1h")

    NSE symbols are automatically converted to Yahoo
    Finance ticker format.

    Example:
        RELIANCE -> RELIANCE.NS

    Returns:
        pandas.DataFrame
    """

    symbol = (
        str(symbol)
        .strip()
        .upper()
    )

    if not symbol:

        raise ValueError(
            "Stock symbol cannot be empty."
        )

    ticker = (
        symbol
        if symbol.endswith(".NS")
        else f"{symbol}.NS"
    )

    try:

        stock = yf.Ticker(ticker)

        history = stock.history(
            period=period,
            interval=interval,
            auto_adjust=True
        )

        if history is None or history.empty:

            raise ValueError(
                f"No historical data available for {ticker}."
            )

        history = history.reset_index()

        logger.info(
            "Retrieved historical data for %s (%s, %s)",
            ticker,
            period,
            interval
        )

        return history

    except Exception as error:

        logger.exception(
            "Unable to fetch historical data for %s.",
            ticker
        )

        raise RuntimeError(
            f"Unable to fetch data for {ticker}: {error}"
        ) from error


# ==================================================
# 10. FETCH LATEST AVAILABLE STOCK PRICE
# ==================================================

def get_latest_stock_price(symbol):
    """
    Fetch the latest available daily closing price.

    Uses cached historical data when available.

    This is not guaranteed to be a real-time price.
    """

    history = get_stock_history(
        symbol,
        period="5d",
        interval="1d"
    )

    if history.empty:

        raise ValueError(
            "No price data available."
        )

    latest = history.iloc[-1]

    price = float(
        latest["Close"]
    )

    if not pd.notna(price) or price <= 0:

        raise ValueError(
            "Invalid latest stock price returned."
        )

    return {
        "symbol": str(symbol).upper(),
        "price": price,
        "date": str(latest["Date"]),
        "source": "Yahoo Finance",
        "retrieved_at": datetime.now(IST).isoformat()
    }


# ==================================================
# 11. FETCH MARKET INDEX DATA
# ==================================================

@st.cache_data(
    ttl=MARKET_INDEX_CACHE_TTL,
    show_spinner=False
)
def get_market_index_data(
    index_name,
    ticker
):
    """
    Fetch the latest available daily index value.

    Index data is cached for 60 seconds.

    Returns:
        name
        ticker
        value
        previous_close
        change
        change_percent
        positive
        date
        source
        retrieved_at
        status
        error
    """

    retrieved_at = datetime.now(IST).isoformat()

    result = {
        "name": index_name,
        "ticker": ticker,
        "value": None,
        "previous_close": None,
        "change": None,
        "change_percent": None,
        "positive": None,
        "date": None,
        "source": "Yahoo Finance",
        "retrieved_at": retrieved_at,
        "status": "Unavailable",
        "error": None
    }

    try:

        history = yf.Ticker(ticker).history(
            period="5d",
            interval="1d",
            auto_adjust=False
        )

        if history is None or history.empty:

            raise ValueError(
                f"No historical data returned for {ticker}."
            )

        if "Close" not in history.columns:

            raise ValueError(
                f"Closing price unavailable for {ticker}."
            )

        closes = pd.to_numeric(
            history["Close"],
            errors="coerce"
        ).dropna()

        if len(closes) < 2:

            raise ValueError(
                f"Insufficient closing-price data for {ticker}."
            )

        latest_close = float(
            closes.iloc[-1]
        )

        previous_close = float(
            closes.iloc[-2]
        )

        if (
            latest_close <= 0
            or previous_close <= 0
        ):

            raise ValueError(
                f"Invalid index price returned for {ticker}."
            )

        change = (
            latest_close - previous_close
        )

        change_percent = (
            change / previous_close
        ) * 100

        latest_date = history.index[-1]

        result.update(
            {
                "value": latest_close,
                "previous_close": previous_close,
                "change": change,
                "change_percent": change_percent,
                "positive": change >= 0,
                "date": str(latest_date),
                "status": "Available",
                "error": None
            }
        )

    except Exception as error:

        logger.warning(
            "Unable to retrieve index %s: %s",
            ticker,
            error
        )

        result["error"] = str(error)

    return result


# ==================================================
# 12. FETCH COMPLETE INDIAN MARKET SNAPSHOT
# ==================================================

def get_market_index_snapshot():
    """
    Fetch latest available daily data for configured
    Indian market indices.

    Each index uses its own 60-second cache.

    Individual index failures do not prevent other
    available indices from being returned.
    """

    snapshot = []

    for index_name, ticker in MARKET_INDICES.items():

        index_data = get_market_index_data(
            index_name=index_name,
            ticker=ticker
        )

        snapshot.append(index_data)

    return snapshot


# ==================================================
# 13. DATA SOURCE INFORMATION
# ==================================================

def get_market_data_status():
    """
    Return information about the local NSE directory.
    """

    exists = STOCK_MASTER_FILE.exists()

    return {
        "source": "NSE Equity Directory + Yahoo Finance",
        "stock_master_available": exists,
        "stock_master_path": str(STOCK_MASTER_FILE),
        "retrieved_at": datetime.now(IST).isoformat()
    }