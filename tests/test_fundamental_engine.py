import pandas as pd
import pytest

from unittest.mock import Mock, patch

from core.fundamental_engine import (
    get_yahoo_ticker,
    get_statement_value,
    calculate_growth,
    safe_divide,
    get_company_financials,
    calculate_fundamental_ratios,
    get_fundamental_analysis,
)


# --------------------------------------------------
# FIXTURES
# --------------------------------------------------

@pytest.fixture
def sample_income_statement():
    return pd.DataFrame(
        {
            "2026": [1500, 300, 200, 150, 15],
            "2025": [1200, 240, 160, 120, 12],
        },
        index=[
            "Total Revenue",
            "EBITDA",
            "Operating Income",
            "Net Income",
            "Basic EPS",
        ],
    )


@pytest.fixture
def sample_balance_sheet():
    return pd.DataFrame(
        {
            "2026": [500, 1000, 800, 400],
            "2025": [450, 900, 700, 350],
        },
        index=[
            "Total Debt",
            "Stockholders Equity",
            "Current Assets",
            "Current Liabilities",
        ],
    )


@pytest.fixture
def sample_financial_data(
    sample_income_statement,
    sample_balance_sheet,
):
    return {
        "symbol": "TEST",
        "ticker": "TEST.NS",
        "company_info": {
            "longName": "Test Industries Limited",
            "sector": "Industrials",
            "industry": "Engineering",
            "financialCurrency": "INR",
            "marketCap": 1000000000,
            "trailingPE": 20,
            "priceToBook": 3,
            "trailingEps": 15,
        },
        "income_statement": sample_income_statement,
        "balance_sheet": sample_balance_sheet,
        "cash_flow": pd.DataFrame(),
        "source": "Yahoo Finance",
        "retrieved_at": "2026-12-31T10:00:00+05:30",
    }


# --------------------------------------------------
# 1. YAHOO TICKER TESTS
# --------------------------------------------------

def test_yahoo_ticker_adds_nse_suffix():
    assert get_yahoo_ticker("reliance") == "RELIANCE.NS"


def test_yahoo_ticker_handles_existing_suffix():
    assert get_yahoo_ticker("RELIANCE.NS") == "RELIANCE.NS"


def test_yahoo_ticker_removes_extra_whitespace():
    assert get_yahoo_ticker("  tcs  ") == "TCS.NS"


def test_yahoo_ticker_rejects_empty_symbol():
    with pytest.raises(ValueError, match="cannot be empty"):
        get_yahoo_ticker("")


# --------------------------------------------------
# 2. FINANCIAL STATEMENT VALUE TESTS
# --------------------------------------------------

def test_statement_value_returns_latest_value(
    sample_income_statement,
):
    result = get_statement_value(
        sample_income_statement,
        ["Total Revenue"],
    )

    assert result == 1500.0


def test_statement_value_handles_alternative_names(
    sample_income_statement,
):
    result = get_statement_value(
        sample_income_statement,
        ["Revenue", "Total Revenue"],
    )

    assert result == 1500.0


def test_statement_value_handles_case_insensitive_names():
    statement = pd.DataFrame(
        {"2026": [250]},
        index=["TOTAL REVENUE"],
    )

    assert get_statement_value(
        statement,
        ["total revenue"],
    ) == 250.0


def test_statement_value_returns_none_for_missing_row(
    sample_income_statement,
):
    assert get_statement_value(
        sample_income_statement,
        ["Missing Revenue"],
    ) is None


def test_statement_value_returns_none_for_empty_statement():
    assert get_statement_value(
        pd.DataFrame(),
        ["Revenue"],
    ) is None


def test_statement_value_ignores_invalid_numeric_values():
    statement = pd.DataFrame(
        {"2026": ["invalid", 100]},
        index=["Revenue", "Other"],
    )

    assert get_statement_value(
        statement,
        ["Revenue"],
    ) is None


# --------------------------------------------------
# 3. GROWTH CALCULATION TESTS
# --------------------------------------------------

def test_calculate_growth_returns_correct_percentage(
    sample_income_statement,
):
    result = calculate_growth(
        sample_income_statement,
        ["Total Revenue"],
    )

    assert result == pytest.approx(25.0)


def test_calculate_growth_handles_profit_growth(
    sample_income_statement,
):
    result = calculate_growth(
        sample_income_statement,
        ["Net Income"],
    )

    assert result == pytest.approx(25.0)


def test_calculate_growth_returns_none_for_empty_statement():
    assert calculate_growth(
        pd.DataFrame(),
        ["Revenue"],
    ) is None


def test_calculate_growth_returns_none_for_missing_row():
    statement = pd.DataFrame(
        {"2026": [100], "2025": [80]},
        index=["Other"],
    )

    assert calculate_growth(
        statement,
        ["Revenue"],
    ) is None


def test_calculate_growth_returns_none_with_one_period():
    statement = pd.DataFrame(
        {"2026": [100]},
        index=["Revenue"],
    )

    assert calculate_growth(
        statement,
        ["Revenue"],
    ) is None


def test_calculate_growth_handles_zero_previous_value():
    statement = pd.DataFrame(
        {"2026": [100], "2025": [0]},
        index=["Revenue"],
    )

    assert calculate_growth(
        statement,
        ["Revenue"],
    ) is None


# --------------------------------------------------
# 4. SAFE DIVISION TESTS
# --------------------------------------------------

def test_safe_divide_returns_correct_result():
    assert safe_divide(100, 20) == 5


def test_safe_divide_returns_none_for_zero_denominator():
    assert safe_divide(100, 0) is None


def test_safe_divide_returns_none_for_missing_numerator():
    assert safe_divide(None, 20) is None


def test_safe_divide_returns_none_for_missing_denominator():
    assert safe_divide(100, None) is None


# --------------------------------------------------
# 5. COMPANY FINANCIAL DATA RETRIEVAL TESTS
# --------------------------------------------------

def test_get_company_financials_returns_expected_structure():
    fake_ticker = Mock()

    fake_ticker.info = {"longName": "Test Company"}
    fake_ticker.financials = pd.DataFrame({"2026": [100]})
    fake_ticker.balance_sheet = pd.DataFrame({"2026": [200]})
    fake_ticker.cashflow = pd.DataFrame({"2026": [50]})

    with patch(
        "core.fundamental_engine.yf.Ticker",
        return_value=fake_ticker,
    ):
        result = get_company_financials("TEST")

    assert result["symbol"] == "TEST"
    assert result["ticker"] == "TEST.NS"
    assert result["company_info"]["longName"] == "Test Company"
    assert isinstance(result["income_statement"], pd.DataFrame)
    assert isinstance(result["balance_sheet"], pd.DataFrame)
    assert isinstance(result["cash_flow"], pd.DataFrame)
    assert result["source"] == "Yahoo Finance"
    assert result["retrieved_at"]


def test_get_company_financials_wraps_api_errors():
    with patch(
        "core.fundamental_engine.yf.Ticker",
        side_effect=Exception("Connection failed"),
    ):
        with pytest.raises(
            RuntimeError,
            match="Unable to retrieve financial data",
        ):
            get_company_financials("TEST")


# --------------------------------------------------
# 6. FUNDAMENTAL RATIO TESTS
# --------------------------------------------------

def test_fundamental_ratios_calculate_correctly(
    sample_financial_data,
):
    result = calculate_fundamental_ratios(
        sample_financial_data
    )

    assert result["symbol"] == "TEST"
    assert result["company_name"] == "Test Industries Limited"
    assert result["currency"] == "INR"

    assert result["revenue"] == 1500.0
    assert result["ebitda"] == 300.0
    assert result["operating_income"] == 200.0
    assert result["net_income"] == 150.0

    assert result["market_cap"] == 1000000000
    assert result["pe_ratio"] == 20
    assert result["pb_ratio"] == 3

    assert result["ebitda_margin"] == pytest.approx(20.0)
    assert result["operating_margin"] == pytest.approx(13.333333)
    assert result["net_profit_margin"] == pytest.approx(10.0)

    assert result["debt_to_equity"] == pytest.approx(0.5)
    assert result["current_ratio"] == pytest.approx(2.0)

    assert result["revenue_growth"] == pytest.approx(25.0)
    assert result["profit_growth"] == pytest.approx(25.0)


def test_fundamental_ratios_use_statement_eps_fallback(
    sample_financial_data,
):
    sample_financial_data["company_info"]["trailingEps"] = None

    result = calculate_fundamental_ratios(
        sample_financial_data
    )

    assert result["eps"] == 15.0


def test_fundamental_ratios_calculate_debt_from_components(
    sample_financial_data,
):
    balance = sample_financial_data["balance_sheet"].drop(
        index="Total Debt"
    )

    balance.loc["Long Term Debt"] = [300, 250]
    balance.loc["Current Debt"] = [100, 80]

    sample_financial_data["balance_sheet"] = balance

    result = calculate_fundamental_ratios(
        sample_financial_data
    )

    assert result["debt_to_equity"] == pytest.approx(0.4)


def test_fundamental_ratios_handle_zero_revenue(
    sample_financial_data,
):
    sample_financial_data["income_statement"].loc[
        "Total Revenue"
    ] = [0, 0]

    result = calculate_fundamental_ratios(
        sample_financial_data
    )

    assert result["ebitda_margin"] is None
    assert result["operating_margin"] is None
    assert result["net_profit_margin"] is None


def test_fundamental_ratios_handle_zero_equity_and_liabilities(
    sample_financial_data,
):
    balance = sample_financial_data["balance_sheet"]

    balance.loc["Stockholders Equity"] = [0, 0]
    balance.loc["Current Liabilities"] = [0, 0]

    result = calculate_fundamental_ratios(
        sample_financial_data
    )

    assert result["debt_to_equity"] is None
    assert result["current_ratio"] is None


# --------------------------------------------------
# 7. COMPLETE FUNDAMENTAL ANALYSIS TESTS
# --------------------------------------------------

def test_get_fundamental_analysis_returns_expected_structure(
    sample_financial_data,
):
    with patch(
        "core.fundamental_engine.get_company_financials",
        return_value=sample_financial_data,
    ):
        result = get_fundamental_analysis("TEST")

    assert "ratios" in result
    assert "income_statement" in result
    assert "balance_sheet" in result
    assert "cash_flow" in result
    assert "company_info" in result
    assert "source" in result
    assert "retrieved_at" in result

    assert result["ratios"]["company_name"] == "Test Industries Limited"
    assert result["source"] == "Yahoo Finance"


def test_get_fundamental_analysis_propagates_retrieval_errors():
    with patch(
        "core.fundamental_engine.get_company_financials",
        side_effect=RuntimeError("Data unavailable"),
    ):
        with pytest.raises(RuntimeError, match="Data unavailable"):
            get_fundamental_analysis("TEST")
