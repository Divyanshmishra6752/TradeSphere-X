
import pandas as pd


def create_empty_portfolio():
    """Create an empty portfolio."""

    return {
        "holdings": {},
        "transactions": [],
        "realized_pnl": 0.0
    }


def add_transaction(portfolio, symbol, transaction_type,
                    quantity, price):
    """
    Record a BUY or SELL transaction.

    Uses the moving weighted-average cost method.
    """

    symbol = symbol.strip().upper()
    transaction_type = transaction_type.strip().upper()

    if not symbol:
        raise ValueError("Stock symbol cannot be empty.")

    if transaction_type not in ("BUY", "SELL"):
        raise ValueError("Transaction must be BUY or SELL.")

    if quantity <= 0 or price <= 0:
        raise ValueError("Quantity and price must be positive.")

    holdings = portfolio["holdings"]

    if symbol not in holdings:
        holdings[symbol] = {
            "quantity": 0,
            "average_price": 0.0,
            "invested_value": 0.0
        }

    position = holdings[symbol]

    if transaction_type == "BUY":

        old_quantity = position["quantity"]
        old_cost = position["invested_value"]

        new_quantity = old_quantity + quantity
        new_cost = old_cost + quantity * price

        position["quantity"] = new_quantity
        position["invested_value"] = new_cost
        position["average_price"] = new_cost / new_quantity

    else:

        if quantity > position["quantity"]:
            raise ValueError(
                f"Cannot sell {quantity} shares. "
                f"Available quantity: {position['quantity']}."
            )

        average_price = position["average_price"]

        realized_profit = (
            price - average_price
        ) * quantity

        portfolio["realized_pnl"] += realized_profit

        position["quantity"] -= quantity

        position["invested_value"] = (
            position["quantity"] * average_price
        )

        if position["quantity"] == 0:
            position["average_price"] = 0.0
            position["invested_value"] = 0.0

    portfolio["transactions"].append({
        "symbol": symbol,
        "type": transaction_type,
        "quantity": quantity,
        "price": price,
        "value": quantity * price
    })

    return portfolio


def calculate_portfolio_summary(portfolio, current_prices):
    """Calculate portfolio value and unrealized P&L."""

    total_invested = 0.0
    total_market_value = 0.0
    holdings_data = []

    for symbol, position in portfolio["holdings"].items():

        quantity = position["quantity"]

        if quantity <= 0:
            continue

        average_price = position["average_price"]
        current_price = float(
            current_prices.get(symbol, average_price)
        )

        invested = position["invested_value"]
        market_value = quantity * current_price

        unrealized_pnl = market_value - invested

        pnl_percentage = (
            (unrealized_pnl / invested) * 100
            if invested > 0 else 0.0
        )

        total_invested += invested
        total_market_value += market_value

        holdings_data.append({
            "Symbol": symbol,
            "Quantity": quantity,
            "Average Buy Price": average_price,
            "Current Price": current_price,
            "Invested Value": invested,
            "Market Value": market_value,
            "Unrealized P&L": unrealized_pnl,
            "Return (%)": pnl_percentage
        })

    unrealized_pnl = total_market_value - total_invested

    total_pnl = (
        unrealized_pnl + portfolio["realized_pnl"]
    )

    return {
        "total_invested": total_invested,
        "market_value": total_market_value,
        "unrealized_pnl": unrealized_pnl,
        "realized_pnl": portfolio["realized_pnl"],
        "total_pnl": total_pnl,
        "holdings": pd.DataFrame(holdings_data)
    }
