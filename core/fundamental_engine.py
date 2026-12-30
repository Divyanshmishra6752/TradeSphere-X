
import pandas as pd
import yfinance as yf

from datetime import datetime
from zoneinfo import ZoneInfo


# ==================================================
# 1. SETTINGS
# ==================================================

IST = ZoneInfo("Asia/Kolkata")


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def get_yahoo_ticker(symbol):

    symbol = str(symbol).strip().upper()

    if not symbol:
        raise ValueError("Stock symbol cannot be empty.")

    if symbol.endswith(".NS"):
        return symbol

    return f"{symbol}.NS"


def get_statement_value(statement, possible_names):

    """
    Find the latest available value for a financial
    statement row using alternative row names.
    """

    if statement is None or statement.empty:
        return None

    normalized_index = {
        str(index).strip().lower(): index
        for index in statement.index
    }

    for name in possible_names:

        actual_name = normalized_index.get(
            name.lower()
        )

        if actual_name is not None:

            values = pd.to_numeric(
                statement.loc[actual_name],
                errors="coerce"
            ).dropna()

            if not values.empty:
                return float(values.iloc[0])

    return None


def calculate_growth(statement, possible_names):

    """
    Calculate year-over-year growth using the two
    latest available annual statement values.
    """

    if statement is None or statement.empty:
        return None

    normalized_index = {
        str(index).strip().lower(): index
        for index in statement.index
    }

    actual_name = None

    for name in possible_names:

        if name.lower() in normalized_index:
            actual_name = normalized_index[name.lower()]
            break

    if actual_name is None:
        return None

    values = pd.to_numeric(
        statement.loc[actual_name],
        errors="coerce"
    ).dropna()

    if len(values) < 2:
        return None

    latest_value = float(values.iloc[0])
    previous_value = float(values.iloc[1])

    if previous_value == 0:
        return None

    return (
        (latest_value - previous_value)
        / abs(previous_value)
    ) * 100


def safe_divide(numerator, denominator):

    if numerator is None or denominator is None:
        return None

    if denominator == 0:
        return None

    return numerator / denominator


# ==================================================
# 3. FETCH COMPANY FINANCIAL STATEMENTS
# ==================================================

def get_company_financials(symbol):

    """
    Retrieve annual financial statements from Yahoo Finance.

    Returns:
        Company information
        Income statement
        Balance sheet
        Cash flow statement
    """

    ticker_symbol = get_yahoo_ticker(symbol)

    try:

        ticker = yf.Ticker(ticker_symbol)

        company_info = ticker.info

        income_statement = ticker.financials
        balance_sheet = ticker.balance_sheet
        cash_flow = ticker.cashflow

        return {
            "symbol": symbol.upper(),
            "ticker": ticker_symbol,
            "company_info": company_info,
            "income_statement": income_statement,
            "balance_sheet": balance_sheet,
            "cash_flow": cash_flow,
            "source": "Yahoo Finance",
            "retrieved_at": datetime.now(IST).isoformat()
        }

    except Exception as error:

        raise RuntimeError(
            f"Unable to retrieve financial data for "
            f"{ticker_symbol}: {error}"
        ) from error


# ==================================================
# 4. FUNDAMENTAL RATIO CALCULATIONS
# ==================================================

def calculate_fundamental_ratios(financial_data):

    info = financial_data["company_info"]

    income = financial_data["income_statement"]
    balance = financial_data["balance_sheet"]

    # --------------------------------------------------
    # INCOME STATEMENT VALUES
    # --------------------------------------------------

    revenue = get_statement_value(
        income,
        [
            "Total Revenue",
            "Operating Revenue",
            "Revenue"
        ]
    )

    ebitda = get_statement_value(
        income,
        [
            "EBITDA",
            "Normalized EBITDA"
        ]
    )

    operating_income = get_statement_value(
        income,
        [
            "Operating Income",
            "EBIT"
        ]
    )

    net_income = get_statement_value(
        income,
        [
            "Net Income",
            "Net Income Common Stockholders"
        ]
    )

    eps = get_statement_value(
        income,
        [
            "Basic EPS",
            "Diluted EPS"
        ]
    )

    # --------------------------------------------------
    # BALANCE SHEET VALUES
    # --------------------------------------------------

    total_debt = get_statement_value(
        balance,
        [
            "Total Debt"
        ]
    )

    if total_debt is None:

        long_term_debt = get_statement_value(
            balance,
            ["Long Term Debt"]
        )

        short_term_debt = get_statement_value(
            balance,
            [
                "Current Debt",
                "Short Term Debt"
            ]
        )

        if (
            long_term_debt is not None
            or short_term_debt is not None
        ):

            total_debt = (
                (long_term_debt or 0)
                + (short_term_debt or 0)
            )

    equity = get_statement_value(
        balance,
        [
            "Stockholders Equity",
            "Total Equity Gross Minority Interest",
            "Total Stockholder Equity"
        ]
    )

    current_assets = get_statement_value(
        balance,
        [
            "Current Assets"
        ]
    )

    current_liabilities = get_statement_value(
        balance,
        [
            "Current Liabilities"
        ]
    )

    # --------------------------------------------------
    # PROFITABILITY RATIOS
    # --------------------------------------------------

    ebitda_margin = safe_divide(
        ebitda,
        revenue
    )

    operating_margin = safe_divide(
        operating_income,
        revenue
    )

    net_profit_margin = safe_divide(
        net_income,
        revenue
    )

    # --------------------------------------------------
    # FINANCIAL HEALTH RATIOS
    # --------------------------------------------------

    debt_to_equity = safe_divide(
        total_debt,
        equity
    )

    current_ratio = safe_divide(
        current_assets,
        current_liabilities
    )

    # --------------------------------------------------
    # VALUATION RATIOS
    # --------------------------------------------------

    pe_ratio = info.get("trailingPE")
    pb_ratio = info.get("priceToBook")

    trailing_eps = info.get("trailingEps")

    if trailing_eps is None:
        trailing_eps = eps

    market_cap = info.get("marketCap")

    # --------------------------------------------------
    # GROWTH
    # --------------------------------------------------

    revenue_growth = calculate_growth(
        income,
        [
            "Total Revenue",
            "Operating Revenue",
            "Revenue"
        ]
    )

    profit_growth = calculate_growth(
        income,
        [
            "Net Income",
            "Net Income Common Stockholders"
        ]
    )

    # --------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------

    return {

        "symbol": financial_data["symbol"],

        "company_name": info.get(
            "longName",
            financial_data["symbol"]
        ),

        "sector": info.get("sector", "Unavailable"),

        "industry": info.get("industry", "Unavailable"),

        "currency": info.get("financialCurrency", "Unavailable"),

        "market_cap": market_cap,

        "revenue": revenue,

        "ebitda": ebitda,

        "operating_income": operating_income,

        "net_income": net_income,

        "eps": trailing_eps,

        "pe_ratio": pe_ratio,

        "pb_ratio": pb_ratio,

        "ebitda_margin": (
            ebitda_margin * 100
            if ebitda_margin is not None else None
        ),

        "operating_margin": (
            operating_margin * 100
            if operating_margin is not None else None
        ),

        "net_profit_margin": (
            net_profit_margin * 100
            if net_profit_margin is not None else None
        ),

        "debt_to_equity": debt_to_equity,

        "current_ratio": current_ratio,

        "revenue_growth": revenue_growth,

        "profit_growth": profit_growth,

        "source": financial_data["source"],

        "retrieved_at": financial_data["retrieved_at"]
    }


# ==================================================
# 5. COMPLETE FUNDAMENTAL ANALYSIS
# ==================================================

def get_fundamental_analysis(symbol):

    """
    Main function used by the TradeSphere X application.
    """

    financial_data = get_company_financials(symbol)

    ratios = calculate_fundamental_ratios(
        financial_data
    )

    return {
        "ratios": ratios,
        "income_statement": financial_data["income_statement"],
        "balance_sheet": financial_data["balance_sheet"],
        "cash_flow": financial_data["cash_flow"],
        "company_info": financial_data["company_info"],
        "source": financial_data["source"],
        "retrieved_at": financial_data["retrieved_at"]
    }
