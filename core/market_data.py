
import io
import requests
import pandas as pd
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

NSE_EQUITY_URL = (
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
)

NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "text/csv,application/octet-stream,*/*",
    "Referer": "https://www.nseindia.com/"
}


# ==================================================
# 2. INDIAN MARKET INDEX CONFIGURATION
# ==================================================

MARKET_INDICES = {
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",
    "BANK NIFTY": "^NSEBANK",
    "NIFTY IT": "^CNXIT"
}


# ==================================================
# 3. DOWNLOAD NSE EQUITY STOCK DIRECTORY
# ==================================================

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

        df["SERIES"] = (
            df["SERIES"]
            .astype(str)
            .str.strip()
        )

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

        df = df.sort_values(
            "SYMBOL"
        ).reset_index(drop=True)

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


# ==================================================
# 4. LOAD NSE STOCK DIRECTORY
# ==================================================

def load_nse_stock_master(force_refresh=False):
    """
    Load the local stock directory.
    Download a fresh copy when requested or unavailable.
    """

    if force_refresh or not STOCK_MASTER_FILE.exists():

        return download_nse_stock_master()

    return pd.read_csv(STOCK_MASTER_FILE)


# ==================================================
# 5. SEARCH NSE STOCKS
# ==================================================

def search_nse_stocks(search_text, limit=20):
    """
    Search by NSE symbol or company name.
    """

    if not isinstance(limit, int) or limit <= 0:
        raise ValueError("Limit must be a positive integer.")

    df = load_nse_stock_master()

    search_text = str(search_text).strip().upper()

    if not search_text:
        return df.head(limit)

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

    return results.head(limit).reset_index(drop=True)


# ==================================================
# 6. FETCH HISTORICAL STOCK DATA
# ==================================================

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


# ==================================================
# 7. FETCH LATEST AVAILABLE STOCK PRICE
# ==================================================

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


# ==================================================
# 8. FETCH MARKET INDEX DATA
# ==================================================

def get_market_index_data(index_name, ticker):
    """
    Fetch the latest available daily index value.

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

        if history.empty:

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

        latest_close = float(closes.iloc[-1])
        previous_close = float(closes.iloc[-2])

        if latest_close <= 0 or previous_close <= 0:

            raise ValueError(
                f"Invalid index price returned for {ticker}."
            )

        change = latest_close - previous_close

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

        result["error"] = str(error)

    return result


# ==================================================
# 9. FETCH COMPLETE INDIAN MARKET SNAPSHOT
# ==================================================

def get_market_index_snapshot():
    """
    Fetch the latest available daily data for all
    configured Indian market indices.

    Individual index failures do not stop other
    indices from being returned.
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
# 10. DATA SOURCE INFORMATION
# ==================================================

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
