
import io
import time
import requests
import pandas as pd
import yfinance as yf

from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo


# --------------------------------------------------
# PROJECT PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

STOCK_MASTER_FILE = DATA_DIR / "nse_stock_master.csv"

IST = ZoneInfo("Asia/Kolkata")

NSE_EQUITY_URL = (
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
)

NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "text/csv,application/octet-stream,*/*",
    "Referer": "https://www.nseindia.com/"
}


# --------------------------------------------------
# DOWNLOAD NSE EQUITY STOCK DIRECTORY
# --------------------------------------------------

def download_nse_stock_master():
    """
    Download NSE's equity security master CSV.

    Returns a standardized stock directory.
    """

    try:
        response = requests.get(
            NSE_EQUITY_URL,
            headers=NSE_HEADERS,
            timeout=30
        )

        response.raise_for_status()

        df = pd.read_csv(io.BytesIO(response.content))

        df.columns = [
            column.strip().upper()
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

        # Keep equity shares, excluding ETFs and other
        # non-equity instruments where identifiable.
        df["SERIES"] = df["SERIES"].astype(str).str.strip()

        df = df[df["SERIES"] == "EQ"].copy()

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

        df["YAHOO_TICKER"] = df["SYMBOL"] + ".NS"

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

        df = df.sort_values("SYMBOL").reset_index(drop=True)

        if df.empty:
            raise ValueError(
                "No NSE equity records were found."
            )

        df.to_csv(
            STOCK_MASTER_FILE,
            index=False
        )

        return df

    except Exception as error:
        raise RuntimeError(
            f"Unable to download NSE stock directory: {error}"
        ) from error


# --------------------------------------------------
# LOAD NSE STOCK DIRECTORY
# --------------------------------------------------

def load_nse_stock_master(force_refresh=False):
    """
    Load the local stock directory.
    Download a fresh copy when requested or unavailable.
    """

    if force_refresh or not STOCK_MASTER_FILE.exists():
        return download_nse_stock_master()

    return pd.read_csv(STOCK_MASTER_FILE)


# --------------------------------------------------
# SEARCH NSE STOCKS
# --------------------------------------------------

def search_nse_stocks(search_text, limit=20):
    """
    Search by NSE symbol or company name.
    """

    df = load_nse_stock_master()

    search_text = str(search_text).strip().upper()

    if not search_text:
        return df.head(limit)

    results = df[
        df["SYMBOL"].str.contains(
            search_text,
            case=False,
            na=False
        )
        |
        df["COMPANY_NAME"].str.contains(
            search_text,
            case=False,
            na=False
        )
    ]

    return results.head(limit).reset_index(drop=True)


# --------------------------------------------------
# FETCH HISTORICAL STOCK DATA
# --------------------------------------------------

def get_stock_history(
    symbol,
    period="1y",
    interval="1d"
):
    """
    Fetch historical prices from Yahoo Finance.

    Example:
        RELIANCE -> RELIANCE.NS
    """

    symbol = str(symbol).strip().upper()

    if not symbol:
        raise ValueError("Stock symbol cannot be empty.")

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

        if history.empty:
            raise ValueError(
                f"No historical data available for {ticker}."
            )

        history = history.reset_index()

        return history

    except Exception as error:
        raise RuntimeError(
            f"Unable to fetch data for {ticker}: {error}"
        ) from error


# --------------------------------------------------
# FETCH LATEST AVAILABLE PRICE
# --------------------------------------------------

def get_latest_stock_price(symbol):
    """
    Fetch the latest available daily closing price.
    This is not guaranteed to be real-time.
    """

    history = get_stock_history(
        symbol,
        period="5d",
        interval="1d"
    )

    if history.empty:
        raise ValueError("No price data available.")

    latest = history.iloc[-1]

    price = float(latest["Close"])

    return {
        "symbol": symbol.upper(),
        "price": price,
        "date": str(latest["Date"]),
        "source": "Yahoo Finance",
        "retrieved_at": datetime.now(IST).isoformat()
    }


# --------------------------------------------------
# DATA SOURCE INFORMATION
# --------------------------------------------------

def get_market_data_status():
    """
    Return information about the local stock directory.
    """

    exists = STOCK_MASTER_FILE.exists()

    return {
        "source": "NSE Equity Directory + Yahoo Finance",
        "stock_master_available": exists,
        "stock_master_path": str(STOCK_MASTER_FILE),
        "retrieved_at": datetime.now(IST).isoformat()
    }
