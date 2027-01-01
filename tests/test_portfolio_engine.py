import pandas as pd
import pytest

from core.portfolio_engine import (
    create_empty_portfolio,
    add_transaction,
    calculate_portfolio_summary,
)


@pytest.fixture
def portfolio():
    return create_empty_portfolio()


@pytest.fixture
def funded_portfolio(portfolio):
    add_transaction(portfolio, "RELIANCE", "BUY", 10, 100)
    return portfolio


# --------------------------------------------------
# 1. EMPTY PORTFOLIO TESTS
# --------------------------------------------------

def test_create_empty_portfolio_structure():
    result = create_empty_portfolio()

    assert result == {
        "holdings": {},
        "transactions": [],
        "realized_pnl": 0.0,
    }


def test_create_empty_portfolio_returns_independent_objects():
    first = create_empty_portfolio()
    second = create_empty_portfolio()

    first["realized_pnl"] = 100

    assert second["realized_pnl"] == 0.0
    assert second["holdings"] == {}
    assert second["transactions"] == []


# --------------------------------------------------
# 2. BUY TRANSACTION TESTS
# --------------------------------------------------

def test_buy_transaction_creates_holding(portfolio):
    result = add_transaction(
        portfolio, "RELIANCE", "BUY", 10, 100
    )

    position = result["holdings"]["RELIANCE"]

    assert position["quantity"] == 10
    assert position["average_price"] == 100
    assert position["invested_value"] == 1000


def test_buy_transaction_records_transaction(portfolio):
    add_transaction(portfolio, "TCS", "BUY", 5, 200)

    transaction = portfolio["transactions"][0]

    assert transaction == {
        "symbol": "TCS",
        "type": "BUY",
        "quantity": 5,
        "price": 200,
        "value": 1000,
    }


def test_buy_transaction_normalizes_symbol(portfolio):
    add_transaction(portfolio, "  reliance ", "BUY", 2, 100)

    assert "RELIANCE" in portfolio["holdings"]
    assert portfolio["transactions"][0]["symbol"] == "RELIANCE"


def test_buy_transaction_normalizes_transaction_type(portfolio):
    add_transaction(portfolio, "TCS", " buy ", 2, 100)

    assert portfolio["transactions"][0]["type"] == "BUY"


def test_multiple_buys_calculate_weighted_average(portfolio):
    add_transaction(portfolio, "TCS", "BUY", 10, 100)
    add_transaction(portfolio, "TCS", "BUY", 10, 200)

    position = portfolio["holdings"]["TCS"]

    assert position["quantity"] == 20
    assert position["invested_value"] == 3000
    assert position["average_price"] == 150


def test_buy_transaction_supports_multiple_stocks(portfolio):
    add_transaction(portfolio, "TCS", "BUY", 5, 100)
    add_transaction(portfolio, "INFY", "BUY", 10, 200)

    assert len(portfolio["holdings"]) == 2
    assert portfolio["holdings"]["TCS"]["quantity"] == 5
    assert portfolio["holdings"]["INFY"]["quantity"] == 10


# --------------------------------------------------
# 3. TRANSACTION VALIDATION TESTS
# --------------------------------------------------

def test_rejects_empty_stock_symbol(portfolio):
    with pytest.raises(ValueError, match="cannot be empty"):
        add_transaction(portfolio, "", "BUY", 10, 100)


def test_rejects_invalid_transaction_type(portfolio):
    with pytest.raises(ValueError, match="BUY or SELL"):
        add_transaction(portfolio, "TCS", "HOLD", 10, 100)


@pytest.mark.parametrize("quantity", [0, -1, -10])
def test_rejects_non_positive_quantity(portfolio, quantity):
    with pytest.raises(ValueError, match="must be positive"):
        add_transaction(portfolio, "TCS", "BUY", quantity, 100)


@pytest.mark.parametrize("price", [0, -1, -100])
def test_rejects_non_positive_price(portfolio, price):
    with pytest.raises(ValueError, match="must be positive"):
        add_transaction(portfolio, "TCS", "BUY", 10, price)


def test_invalid_transaction_is_not_recorded(portfolio):
    with pytest.raises(ValueError):
        add_transaction(portfolio, "TCS", "BUY", 0, 100)

    assert portfolio["transactions"] == []


# --------------------------------------------------
# 4. SELL TRANSACTION TESTS
# --------------------------------------------------

def test_partial_sell_calculates_realized_profit(funded_portfolio):
    add_transaction(funded_portfolio, "RELIANCE", "SELL", 4, 150)

    assert funded_portfolio["realized_pnl"] == 200
    assert funded_portfolio["holdings"]["RELIANCE"]["quantity"] == 6


def test_partial_sell_preserves_average_price(funded_portfolio):
    add_transaction(funded_portfolio, "RELIANCE", "SELL", 4, 150)

    position = funded_portfolio["holdings"]["RELIANCE"]

    assert position["average_price"] == 100
    assert position["invested_value"] == 600


def test_full_sell_resets_position(funded_portfolio):
    add_transaction(funded_portfolio, "RELIANCE", "SELL", 10, 150)

    position = funded_portfolio["holdings"]["RELIANCE"]

    assert position["quantity"] == 0
    assert position["average_price"] == 0.0
    assert position["invested_value"] == 0.0
    assert funded_portfolio["realized_pnl"] == 500


def test_sell_at_average_price_generates_zero_realized_pnl(
    funded_portfolio,
):
    add_transaction(funded_portfolio, "RELIANCE", "SELL", 5, 100)

    assert funded_portfolio["realized_pnl"] == 0


def test_sell_at_loss_calculates_negative_realized_pnl(
    funded_portfolio,
):
    add_transaction(funded_portfolio, "RELIANCE", "SELL", 5, 80)

    assert funded_portfolio["realized_pnl"] == -100


def test_rejects_sell_above_available_quantity(funded_portfolio):
    with pytest.raises(ValueError, match="Available quantity"):
        add_transaction(
            funded_portfolio, "RELIANCE", "SELL", 20, 150
        )


def test_sell_transaction_is_recorded(funded_portfolio):
    add_transaction(funded_portfolio, "RELIANCE", "SELL", 2, 120)

    assert len(funded_portfolio["transactions"]) == 2
    assert funded_portfolio["transactions"][1]["type"] == "SELL"
    assert funded_portfolio["transactions"][1]["value"] == 240


# --------------------------------------------------
# 5. PORTFOLIO SUMMARY TESTS
# --------------------------------------------------

def test_empty_portfolio_summary(portfolio):
    result = calculate_portfolio_summary(portfolio, {})

    assert result["total_invested"] == 0
    assert result["market_value"] == 0
    assert result["unrealized_pnl"] == 0
    assert result["realized_pnl"] == 0
    assert result["total_pnl"] == 0
    assert isinstance(result["holdings"], pd.DataFrame)
    assert result["holdings"].empty


def test_portfolio_summary_calculates_market_value(
    funded_portfolio,
):
    result = calculate_portfolio_summary(
        funded_portfolio,
        {"RELIANCE": 120},
    )

    assert result["total_invested"] == 1000
    assert result["market_value"] == 1200
    assert result["unrealized_pnl"] == 200


def test_portfolio_summary_calculates_unrealized_loss(
    funded_portfolio,
):
    result = calculate_portfolio_summary(
        funded_portfolio,
        {"RELIANCE": 80},
    )

    assert result["unrealized_pnl"] == -200


def test_portfolio_summary_calculates_return_percentage(
    funded_portfolio,
):
    result = calculate_portfolio_summary(
        funded_portfolio,
        {"RELIANCE": 120},
    )

    holding = result["holdings"].iloc[0]

    assert holding["Return (%)"] == 20


def test_portfolio_summary_uses_average_price_when_price_missing(
    funded_portfolio,
):
    result = calculate_portfolio_summary(funded_portfolio, {})

    assert result["market_value"] == 1000
    assert result["unrealized_pnl"] == 0


def test_portfolio_summary_skips_zero_quantity_positions(
    funded_portfolio,
):
    add_transaction(funded_portfolio, "RELIANCE", "SELL", 10, 120)

    result = calculate_portfolio_summary(
        funded_portfolio,
        {"RELIANCE": 150},
    )

    assert result["holdings"].empty
    assert result["market_value"] == 0


def test_portfolio_summary_calculates_realized_and_unrealized_pnl(
    funded_portfolio,
):
    add_transaction(funded_portfolio, "RELIANCE", "SELL", 4, 150)

    result = calculate_portfolio_summary(
        funded_portfolio,
        {"RELIANCE": 120},
    )

    assert result["realized_pnl"] == 200
    assert result["unrealized_pnl"] == 120
    assert result["total_pnl"] == 320


def test_portfolio_summary_calculates_multiple_holdings(portfolio):
    add_transaction(portfolio, "TCS", "BUY", 10, 100)
    add_transaction(portfolio, "INFY", "BUY", 5, 200)

    result = calculate_portfolio_summary(
        portfolio,
        {"TCS": 120, "INFY": 180},
    )

    assert result["total_invested"] == 2000
    assert result["market_value"] == 2100
    assert result["unrealized_pnl"] == 100
    assert len(result["holdings"]) == 2


def test_portfolio_summary_contains_expected_columns(
    funded_portfolio,
):
    result = calculate_portfolio_summary(
        funded_portfolio,
        {"RELIANCE": 120},
    )

    expected_columns = [
        "Symbol",
        "Quantity",
        "Average Buy Price",
        "Current Price",
        "Invested Value",
        "Market Value",
        "Unrealized P&L",
        "Return (%)",
    ]

    assert list(result["holdings"].columns) == expected_columns


def test_portfolio_summary_preserves_transaction_history(
    funded_portfolio,
):
    result = calculate_portfolio_summary(
        funded_portfolio,
        {"RELIANCE": 120},
    )

    assert len(funded_portfolio["transactions"]) == 1
    assert result["total_invested"] == 1000
