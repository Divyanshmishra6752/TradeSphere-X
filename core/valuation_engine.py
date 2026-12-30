
import math
import pandas as pd
import numpy as np

from core.fundamental_engine import get_fundamental_analysis


# ==========================================================
# 1. VALIDATION AND HELPER FUNCTIONS
# ==========================================================

def safe_float(value):

    try:

        if value is None:
            return None

        value = float(value)

        if not math.isfinite(value):
            return None

        return value

    except (TypeError, ValueError, OverflowError):
        return None


def safe_divide(numerator, denominator):

    numerator = safe_float(numerator)
    denominator = safe_float(denominator)

    if numerator is None or denominator is None:
        return None

    if denominator == 0:
        return None

    return numerator / denominator


def get_statement_value(statement, possible_names):

    if not isinstance(statement, pd.DataFrame):
        return None

    if statement.empty:
        return None

    normalized_rows = {
        str(index).strip().lower(): index
        for index in statement.index
    }

    for name in possible_names:

        actual_name = normalized_rows.get(
            str(name).strip().lower()
        )

        if actual_name is None:
            continue

        values = pd.to_numeric(
            statement.loc[actual_name],
            errors="coerce"
        ).dropna()

        if not values.empty:

            for value in values:

                number = safe_float(value)

                if number is not None:
                    return number

    return None


def normalize_symbol(symbol):

    if symbol is None:
        return ""

    return str(symbol).strip().upper()


# ==========================================================
# 2. EXTRACT COMPANY VALUATION DATA
# ==========================================================

def extract_company_valuation_data(symbol):

    symbol = normalize_symbol(symbol)

    if not symbol:
        raise ValueError("A valid company symbol is required.")

    result = get_fundamental_analysis(symbol)

    if not isinstance(result, dict):
        raise ValueError(
            f"Fundamental data for {symbol} is unavailable."
        )

    ratios = result.get("ratios", {})
    info = result.get("company_info", {})
    balance_sheet = result.get("balance_sheet")

    if not isinstance(ratios, dict):
        ratios = {}

    if not isinstance(info, dict):
        info = {}

    # ------------------------------------------------------
    # MARKET DATA
    # ------------------------------------------------------

    market_cap = safe_float(
        info.get("marketCap")
    )

    current_price = safe_float(
        info.get("currentPrice")
    )

    if current_price is None:

        current_price = safe_float(
            info.get("regularMarketPrice")
        )

    eps = safe_float(
        info.get("trailingEps")
    )

    if eps is None:
        eps = safe_float(ratios.get("eps"))

    book_value_per_share = safe_float(
        info.get("bookValue")
    )

    shares_outstanding = safe_float(
        info.get("sharesOutstanding")
    )

    revenue = safe_float(
        ratios.get("revenue")
    )

    ebitda = safe_float(
        ratios.get("ebitda")
    )

    # ------------------------------------------------------
    # DEBT AND CASH
    # ------------------------------------------------------

    total_debt = get_statement_value(
        balance_sheet,
        [
            "Total Debt",
            "Total Debt And Capital Lease Obligation"
        ]
    )

    if total_debt is None:

        long_term_debt = get_statement_value(
            balance_sheet,
            [
                "Long Term Debt",
                "Long Term Debt And Capital Lease Obligation"
            ]
        )

        current_debt = get_statement_value(
            balance_sheet,
            [
                "Current Debt",
                "Current Debt And Capital Lease Obligation"
            ]
        )

        if (
            long_term_debt is not None
            or current_debt is not None
        ):

            total_debt = (
                (long_term_debt or 0)
                + (current_debt or 0)
            )

    cash = get_statement_value(
        balance_sheet,
        [
            "Cash Cash Equivalents And Short Term Investments",
            "Cash And Cash Equivalents",
            "Cash Financial"
        ]
    )

    enterprise_value = safe_float(
        info.get("enterpriseValue")
    )

    # ------------------------------------------------------
    # NET DEBT
    # ------------------------------------------------------

    net_debt = None

    # Preferred calculation: total debt minus cash.
    # Both components must be available.

    if total_debt is not None and cash is not None:

        net_debt = total_debt - cash

    # Fallback: EV minus market capitalisation.
    # This is only used when both values are available.

    elif (
        enterprise_value is not None
        and market_cap is not None
    ):

        net_debt = enterprise_value - market_cap

    # Do not assume missing cash is zero.

    # ------------------------------------------------------
    # ENTERPRISE VALUE
    # ------------------------------------------------------

    if enterprise_value is None:

        if (
            market_cap is not None
            and net_debt is not None
        ):

            enterprise_value = market_cap + net_debt

    # ------------------------------------------------------
    # VALUATION MULTIPLES
    # ------------------------------------------------------

    pe_ratio = safe_float(
        info.get("trailingPE")
    )

    pb_ratio = safe_float(
        info.get("priceToBook")
    )

    ev_ebitda = safe_float(
        info.get("enterpriseToEbitda")
    )

    ev_revenue = safe_float(
        info.get("enterpriseToRevenue")
    )

    # Calculate missing multiples where possible.

    if pe_ratio is None:

        pe_ratio = safe_divide(
            current_price,
            eps
        )

    if pb_ratio is None:

        pb_ratio = safe_divide(
            current_price,
            book_value_per_share
        )

    if ev_ebitda is None:

        ev_ebitda = safe_divide(
            enterprise_value,
            ebitda
        )

    if ev_revenue is None:

        ev_revenue = safe_divide(
            enterprise_value,
            revenue
        )

    # ------------------------------------------------------
    # COMPANY INFORMATION
    # ------------------------------------------------------

    company_name = ratios.get(
        "company_name",
        info.get("longName", symbol)
    )

    sector = ratios.get(
        "sector",
        info.get("sector", "Unavailable")
    )

    industry = ratios.get(
        "industry",
        info.get("industry", "Unavailable")
    )

    currency = ratios.get(
        "currency",
        info.get("currency", "INR")
    )

    return {

        "symbol": symbol,

        "company_name": company_name,

        "sector": sector,

        "industry": industry,

        "currency": currency,

        "current_price": current_price,

        "market_cap": market_cap,

        "enterprise_value": enterprise_value,

        "revenue": revenue,

        "ebitda": ebitda,

        "net_debt": net_debt,

        "shares_outstanding": shares_outstanding,

        "eps": eps,

        "book_value_per_share": book_value_per_share,

        "pe_ratio": pe_ratio,

        "pb_ratio": pb_ratio,

        "ev_ebitda": ev_ebitda,

        "ev_revenue": ev_revenue,

        "source": result.get(
            "source",
            "Yahoo Finance"
        ),

        "retrieved_at": result.get("retrieved_at")
    }


# ==========================================================
# 3. VALIDATE VALUATION MULTIPLES
# ==========================================================

def is_valid_multiple(value):

    value = safe_float(value)

    return (
        value is not None
        and value > 0
        and value < 1000
    )


def calculate_peer_median(peer_data, metric):

    values = []

    for company in peer_data:

        value = company.get(metric)

        if is_valid_multiple(value):
            values.append(float(value))

    if not values:
        return None

    return float(np.median(values))


# ==========================================================
# 4. CALCULATE IMPLIED SHARE PRICE
# ==========================================================

def calculate_implied_share_prices(
    target_data,
    peer_medians
):

    implied_prices = {}

    # ------------------------------------------------------
    # P/E VALUATION
    # ------------------------------------------------------

    eps = safe_float(
        target_data.get("eps")
    )

    pe_median = safe_float(
        peer_medians.get("pe_ratio")
    )

    if (
        eps is not None
        and eps > 0
        and is_valid_multiple(pe_median)
    ):

        implied_prices["P/E"] = eps * pe_median

    else:

        implied_prices["P/E"] = None

    # ------------------------------------------------------
    # P/B VALUATION
    # ------------------------------------------------------

    book_value = safe_float(
        target_data.get("book_value_per_share")
    )

    pb_median = safe_float(
        peer_medians.get("pb_ratio")
    )

    if (
        book_value is not None
        and book_value > 0
        and is_valid_multiple(pb_median)
    ):

        implied_prices["P/B"] = (
            book_value * pb_median
        )

    else:

        implied_prices["P/B"] = None

    # ------------------------------------------------------
    # EV/EBITDA VALUATION
    # ------------------------------------------------------

    ebitda = safe_float(
        target_data.get("ebitda")
    )

    net_debt = safe_float(
        target_data.get("net_debt")
    )

    shares = safe_float(
        target_data.get("shares_outstanding")
    )

    ev_ebitda_median = safe_float(
        peer_medians.get("ev_ebitda")
    )

    if (
        ebitda is not None
        and ebitda > 0
        and net_debt is not None
        and shares is not None
        and shares > 0
        and is_valid_multiple(ev_ebitda_median)
    ):

        implied_enterprise_value = (
            ebitda * ev_ebitda_median
        )

        implied_equity_value = (
            implied_enterprise_value - net_debt
        )

        implied_price = safe_divide(
            implied_equity_value,
            shares
        )

        implied_prices["EV/EBITDA"] = implied_price

    else:

        implied_prices["EV/EBITDA"] = None

    # ------------------------------------------------------
    # EV/REVENUE VALUATION
    # ------------------------------------------------------

    revenue = safe_float(
        target_data.get("revenue")
    )

    ev_revenue_median = safe_float(
        peer_medians.get("ev_revenue")
    )

    if (
        revenue is not None
        and revenue > 0
        and net_debt is not None
        and shares is not None
        and shares > 0
        and is_valid_multiple(ev_revenue_median)
    ):

        implied_enterprise_value = (
            revenue * ev_revenue_median
        )

        implied_equity_value = (
            implied_enterprise_value - net_debt
        )

        implied_price = safe_divide(
            implied_equity_value,
            shares
        )

        implied_prices["EV/Revenue"] = implied_price

    else:

        implied_prices["EV/Revenue"] = None

    return implied_prices


# ==========================================================
# 5. VALUATION UPSIDE / DOWNSIDE
# ==========================================================

def calculate_upside_downside(
    implied_price,
    current_price
):

    implied_price = safe_float(implied_price)
    current_price = safe_float(current_price)

    if (
        implied_price is None
        or current_price is None
        or current_price <= 0
    ):

        return None

    return (
        (implied_price - current_price)
        / current_price
    ) * 100


# ==========================================================
# 6. GENERATE COMPARABLE COMPANY REPORT
# ==========================================================

def generate_comparable_company_report(
    target_symbol,
    peer_symbols
):

    target_symbol = normalize_symbol(target_symbol)

    if not target_symbol:
        raise ValueError(
            "Target company symbol is required."
        )

    if not isinstance(peer_symbols, (list, tuple)):
        raise ValueError(
            "Peer symbols must be provided as a list."
        )

    peer_symbols = [
        normalize_symbol(symbol)
        for symbol in peer_symbols
        if symbol is not None
        and normalize_symbol(symbol)
    ]

    peer_symbols = list(dict.fromkeys(peer_symbols))

    peer_symbols = [
        symbol
        for symbol in peer_symbols
        if symbol != target_symbol
    ]

    if not peer_symbols:
        raise ValueError(
            "Select at least one peer company other than the target."
        )

    # ------------------------------------------------------
    # TARGET COMPANY
    # ------------------------------------------------------

    target_data = extract_company_valuation_data(
        target_symbol
    )

    peer_data = []
    failed_peers = []

    # ------------------------------------------------------
    # PEER COMPANY DATA
    # ------------------------------------------------------

    for symbol in peer_symbols:

        try:

            company_data = extract_company_valuation_data(
                symbol
            )

            peer_data.append(company_data)

        except Exception as error:

            failed_peers.append({

                "Company": symbol,

                "Reason": str(error)

            })

    if not peer_data:

        raise ValueError(
            "No peer company financial data could be retrieved."
        )

    # ------------------------------------------------------
    # PEER MEDIAN MULTIPLES
    # ------------------------------------------------------

    multiple_mapping = {

        "P/E": "pe_ratio",

        "P/B": "pb_ratio",

        "EV/EBITDA": "ev_ebitda",

        "EV/Revenue": "ev_revenue"
    }

    peer_medians = {}

    for metric in multiple_mapping.values():

        peer_medians[metric] = calculate_peer_median(
            peer_data,
            metric
        )

    # ------------------------------------------------------
    # IMPLIED SHARE PRICE
    # ------------------------------------------------------

    implied_prices = calculate_implied_share_prices(
        target_data,
        peer_medians
    )

    # ------------------------------------------------------
    # COMPANY COMPARISON TABLE
    # ------------------------------------------------------

    comparison_rows = []

    all_companies = [target_data] + peer_data

    for company in all_companies:

        comparison_rows.append({

            "Company": company["company_name"],

            "Symbol": company["symbol"],

            "Role": (
                "Target"
                if company["symbol"] == target_symbol
                else "Peer"
            ),

            "P/E": company["pe_ratio"],

            "P/B": company["pb_ratio"],

            "EV/EBITDA": company["ev_ebitda"],

            "EV/Revenue": company["ev_revenue"],

            "Market Cap": company["market_cap"],

            "Enterprise Value": company["enterprise_value"],

            "Current Price": company["current_price"],

            "Currency": company["currency"]

        })

    comparison_table = pd.DataFrame(
        comparison_rows
    )

    # ------------------------------------------------------
    # PEER MEDIAN TABLE
    # ------------------------------------------------------

    median_rows = []

    for label, metric in multiple_mapping.items():

        median_rows.append({

            "Valuation Multiple": label,

            "Target Multiple": target_data.get(metric),

            "Peer Median": peer_medians.get(metric),

            "Implied Share Price": implied_prices.get(label)

        })

    median_table = pd.DataFrame(
        median_rows
    )

    # ------------------------------------------------------
    # UPSIDE / DOWNSIDE TABLE
    # ------------------------------------------------------

    current_price = target_data.get(
        "current_price"
    )

    valuation_rows = []

    for method, implied_price in implied_prices.items():

        valuation_rows.append({

            "Valuation Method": method,

            "Implied Share Price": implied_price,

            "Current Share Price": current_price,

            "Upside / Downside (%)": calculate_upside_downside(
                implied_price,
                current_price
            )

        })

    valuation_table = pd.DataFrame(
        valuation_rows
    )

    # ------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------

    valid_implied_prices = [

        safe_float(value)

        for value in implied_prices.values()

        if (
            safe_float(value) is not None
            and safe_float(value) > 0
        )

    ]

    average_implied_price = (
        float(np.mean(valid_implied_prices))
        if valid_implied_prices
        else None
    )

    median_implied_price = (
        float(np.median(valid_implied_prices))
        if valid_implied_prices
        else None
    )

    summary = {

        "Target Company": target_data["company_name"],

        "Target Symbol": target_symbol,

        "Peers Analysed": len(peer_data),

        "Failed Peers": len(failed_peers),

        "Current Share Price": current_price,

        "Average Implied Share Price": average_implied_price,

        "Median Implied Share Price": median_implied_price,

        "Average Upside / Downside": calculate_upside_downside(
            average_implied_price,
            current_price
        ),

        "Median Upside / Downside": calculate_upside_downside(
            median_implied_price,
            current_price
        )

    }

    # ------------------------------------------------------
    # ASSUMPTIONS AND METHODOLOGY
    # ------------------------------------------------------

    assumptions = {

        "Peer Median Method": (
            "Median of available positive peer valuation multiples. "
            "Invalid, missing and non-positive multiples are excluded."
        ),

        "P/E Valuation": (
            "Target EPS multiplied by peer median P/E. "
            "Only positive target EPS is used."
        ),

        "P/B Valuation": (
            "Target book value per share multiplied by peer median P/B. "
            "Only positive book value per share is used."
        ),

        "EV/EBITDA Valuation": (
            "Target EBITDA multiplied by peer median EV/EBITDA, "
            "less target net debt, divided by shares outstanding. "
            "This method requires a valid net debt estimate."
        ),

        "EV/Revenue Valuation": (
            "Target revenue multiplied by peer median EV/Revenue, "
            "less target net debt, divided by shares outstanding. "
            "This method requires a valid net debt estimate."
        ),

        "Net Debt Method": (
            "Net debt is calculated as total debt less cash when "
            "both are available. If either is unavailable, enterprise "
            "value less market capitalisation may be used when both "
            "are available. Missing cash is not automatically treated "
            "as zero."
        ),

        "Average Valuation": (
            "The average implied share price is the simple arithmetic "
            "mean of available positive valuation outputs. It is not "
            "a probability-weighted or quality-weighted estimate."
        ),

        "Median Valuation": (
            "The median implied share price is the median of available "
            "positive valuation outputs."
        ),

        "Currency": (
            "Implied share prices use the target company's reporting "
            "currency. Peer valuation multiples are dimensionless. "
            "Peer market capitalisations are displayed using the "
            "reported company currency."
        ),

        "Data Source": (
            "Yahoo Finance. Data availability and retrieval timing "
            "depend on the external provider."
        ),

        "Limitations": (
            "The model does not automatically ensure that selected "
            "peers have identical business models, accounting policies "
            "or fiscal periods. Peer selection requires analyst review. "
            "Missing financial data can make individual valuation "
            "methods unavailable."
        )

    }

    # ------------------------------------------------------
    # FINAL REPORT
    # ------------------------------------------------------

    return {

        "target": target_data,

        "peers": peer_data,

        "peer_medians": peer_medians,

        "implied_prices": implied_prices,

        "comparison_table": comparison_table,

        "median_table": median_table,

        "valuation_table": valuation_table,

        "summary": summary,

        "failed_peers": failed_peers,

        "assumptions": assumptions

    }


# ==========================================================
# 7. EXPORT COMPARABLE COMPANY REPORT
# ==========================================================

def export_comparable_company_csv(report):

    if not isinstance(report, dict):
        raise ValueError(
            "A valid comparable company report is required."
        )

    comparison_table = report.get(
        "comparison_table"
    )

    if not isinstance(comparison_table, pd.DataFrame):
        raise ValueError(
            "Comparison table is unavailable."
        )

    return comparison_table.to_csv(
        index=False
    ).encode("utf-8")
