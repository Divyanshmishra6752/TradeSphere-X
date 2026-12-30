
from pathlib import Path
from zoneinfo import ZoneInfo
import math


# ==================================================
# 1. APPLICATION SETTINGS
# ==================================================

APP_NAME = "TradeSphere X"

APP_TAGLINE = "Financial Intelligence & Portfolio Risk Analytics"

APP_VERSION = "1.0.0"

BASE_DIR = Path(__file__).resolve().parent.parent


# ==================================================
# 2. CURRENCY CONFIGURATION
# ==================================================

DEFAULT_CURRENCY = "INR"

DEFAULT_CURRENCY_SYMBOL = "₹"

DEFAULT_CURRENCY_NAME = "Indian Rupee"

CURRENCY_FORMAT = {
    "code": "INR",
    "symbol": "₹",
    "name": "Indian Rupee",
    "decimal_places": 2,
    "number_format": "indian"
}

SUPPORTED_CURRENCIES = {
    "INR": {
        "symbol": "₹",
        "name": "Indian Rupee"
    },
    "USD": {
        "symbol": "$",
        "name": "US Dollar"
    },
    "EUR": {
        "symbol": "€",
        "name": "Euro"
    },
    "GBP": {
        "symbol": "£",
        "name": "British Pound"
    },
    "JPY": {
        "symbol": "¥",
        "name": "Japanese Yen"
    }
}


# ==================================================
# 3. NUMBER VALIDATION
# ==================================================

def validate_numeric_value(value):
    """
    Convert a value into a finite float.

    Returns None for invalid, missing or infinite values.
    """

    if value is None:
        return None

    try:
        numeric_value = float(value)

    except (ValueError, TypeError, OverflowError):
        return None

    if not math.isfinite(numeric_value):
        return None

    return numeric_value


# ==================================================
# 4. INDIAN NUMBER FORMATTING
# ==================================================

def format_indian_number(value, decimals=2):
    """
    Format numbers using Indian digit grouping.

    Examples:
    1250000.50 -> 12,50,000.50
    10000000   -> 1,00,00,000.00
    """

    value = validate_numeric_value(value)

    if value is None:
        return "N/A"

    try:
        decimals = int(decimals)

    except (ValueError, TypeError):
        decimals = 2

    decimals = max(0, min(decimals, 10))

    negative = value < 0

    value = abs(value)

    formatted = f"{value:.{decimals}f}"

    if decimals > 0:

        integer_part, decimal_part = formatted.split(".")

    else:

        integer_part = formatted
        decimal_part = ""

    if len(integer_part) > 3:

        last_three = integer_part[-3:]

        remaining = integer_part[:-3]

        groups = []

        while remaining:

            groups.insert(
                0,
                remaining[-2:]
            )

            remaining = remaining[:-2]

        integer_part = ",".join(
            groups + [last_three]
        )

    if decimals > 0:

        result = integer_part + "." + decimal_part

    else:

        result = integer_part

    return f"-{result}" if negative else result


# ==================================================
# 5. CURRENCY FORMATTING
# ==================================================

def get_currency_symbol(currency="INR"):
    """
    Return the symbol for a supported currency.

    Unknown currency codes are displayed as text
    rather than being incorrectly treated as INR.
    """

    currency = str(
        currency or DEFAULT_CURRENCY
    ).strip().upper()

    currency_details = SUPPORTED_CURRENCIES.get(
        currency
    )

    if currency_details:

        return currency_details["symbol"]

    return currency + " "


def format_currency(
    value,
    currency=DEFAULT_CURRENCY,
    decimals=2
):
    """
    Format a monetary value using the requested currency.

    The number uses Indian digit grouping.
    No currency conversion is performed.
    """

    value = validate_numeric_value(value)

    if value is None:
        return "N/A"

    currency = str(
        currency or DEFAULT_CURRENCY
    ).strip().upper()

    symbol = get_currency_symbol(currency)

    formatted_value = format_indian_number(
        value,
        decimals
    )

    return f"{symbol}{formatted_value}"


def format_inr(value, decimals=2):
    """
    Format a monetary value in Indian Rupees.
    """

    return format_currency(
        value,
        currency="INR",
        decimals=decimals
    )


# ==================================================
# 6. COMPACT INR FORMATTING
# ==================================================

def format_inr_compact(value):
    """
    Display INR values in crore, lakh or thousand.

    IMPORTANT:
    Input must be in actual rupees.

    Examples:
    15000000 -> ₹1.50 Cr
    250000   -> ₹2.50 Lakh
    5000     -> ₹5.00 K
    """

    value = validate_numeric_value(value)

    if value is None:
        return "N/A"

    absolute_value = abs(value)

    if absolute_value >= 10000000:

        return f"₹{value / 10000000:,.2f} Cr"

    if absolute_value >= 100000:

        return f"₹{value / 100000:,.2f} Lakh"

    if absolute_value >= 1000:

        return f"₹{value / 1000:,.2f} K"

    return format_inr(value)


# ==================================================
# 7. MARKET CONFIGURATION
# ==================================================

DEFAULT_EXCHANGE = "NSE"

SUPPORTED_EXCHANGES = [
    "NSE",
    "BSE"
]

DEFAULT_MARKET = "INDIA"

DEFAULT_BENCHMARKS = [
    "NIFTY 50",
    "NIFTY BANK",
    "SENSEX",
    "NIFTY IT"
]


# ==================================================
# 8. TIME CONFIGURATION
# ==================================================

TIMEZONE = ZoneInfo("Asia/Kolkata")

TIMEZONE_NAME = "Asia/Kolkata"

DATE_FORMAT = "%d-%m-%Y"

DATETIME_FORMAT = "%d-%m-%Y %I:%M:%S %p"


# ==================================================
# 9. RISK CONFIGURATION
# ==================================================

DEFAULT_CONFIDENCE_LEVELS = [
    0.95,
    0.99
]

DEFAULT_RISK_FREE_RATE = 0.065

DEFAULT_TRADING_DAYS = 252


# ==================================================
# 10. DISPLAY CONFIGURATION
# ==================================================

THEME = {
    "primary": "#2589D8",
    "secondary": "#64B5F6",
    "background": "#F4F9FF",
    "surface": "#FFFFFF",
    "text": "#17365D",
    "muted": "#718096",
    "success": "#16A085",
    "danger": "#E05260",
    "border": "#DCEAF7"
}
