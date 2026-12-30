
import numpy as np
from sqlalchemy import select

from database.db import SessionLocal, init_db
from database.models import Portfolio, Transaction
from core.portfolio_engine import create_empty_portfolio, add_transaction


DEFAULT_PORTFOLIO_NAME = "My First Portfolio"


# ==========================================================
# 1. GET OR CREATE DEFAULT PORTFOLIO
# ==========================================================

def get_or_create_default_portfolio():
    """
    Return the database ID of the default portfolio.
    Create the portfolio if it does not already exist.
    """

    init_db()

    with SessionLocal() as db:

        portfolio = db.scalar(
            select(Portfolio).where(
                Portfolio.name == DEFAULT_PORTFOLIO_NAME
            )
        )

        if portfolio is None:

            portfolio = Portfolio(
                name=DEFAULT_PORTFOLIO_NAME,
                description="Default TradeSphere X investment portfolio"
            )

            db.add(portfolio)
            db.commit()
            db.refresh(portfolio)

        return portfolio.id


# ==========================================================
# 2. LOAD PORTFOLIO
# ==========================================================

def load_portfolio(portfolio_id):
    """
    Rebuild portfolio holdings from saved SQLite transactions.
    """

    if portfolio_id is None:
        raise ValueError("A valid portfolio ID is required.")

    portfolio_state = create_empty_portfolio()

    with SessionLocal() as db:

        transactions = db.scalars(
            select(Transaction)
            .where(
                Transaction.portfolio_id == portfolio_id
            )
            .order_by(
                Transaction.transaction_date,
                Transaction.id
            )
        ).all()

        for transaction in transactions:

            add_transaction(
                portfolio_state,
                transaction.symbol,
                transaction.transaction_type,
                transaction.quantity,
                transaction.price
            )

    return portfolio_state


# ==========================================================
# 3. SAVE TRANSACTION
# ==========================================================

def save_transaction(
    portfolio_id,
    symbol,
    transaction_type,
    quantity,
    price
):
    """
    Validate and save a BUY or SELL transaction.

    SELL transactions are validated against the actual
    saved portfolio holdings before database insertion.
    """

    if portfolio_id is None:
        raise ValueError("A valid portfolio ID is required.")

    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("A valid stock symbol is required.")

    symbol = symbol.strip().upper()

    transaction_type = str(
        transaction_type
    ).strip().upper()

    if transaction_type not in ("BUY", "SELL"):
        raise ValueError(
            "Transaction type must be BUY or SELL."
        )

    try:

        quantity = float(quantity)
        price = float(price)

    except (TypeError, ValueError):

        raise ValueError(
            "Quantity and price must be valid numbers."
        )

    if not np.isfinite(quantity) or quantity <= 0:

        raise ValueError(
            "Quantity must be a finite number greater than zero."
        )

    if not np.isfinite(price) or price <= 0:

        raise ValueError(
            "Price must be a finite number greater than zero."
        )

    # Rebuild the existing portfolio.
    portfolio_state = load_portfolio(portfolio_id)

    # Validate the transaction before saving.
    add_transaction(
        portfolio_state,
        symbol,
        transaction_type,
        quantity,
        price
    )

    # Save validated transaction.
    with SessionLocal() as db:

        transaction = Transaction(
            portfolio_id=portfolio_id,
            symbol=symbol,
            transaction_type=transaction_type,
            quantity=quantity,
            price=price
        )

        db.add(transaction)
        db.commit()

    return load_portfolio(portfolio_id)
