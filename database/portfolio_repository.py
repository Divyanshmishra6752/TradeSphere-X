"""
TradeSphere X - Secure Portfolio Repository

All portfolio operations require an authenticated user ID
and a portfolio ID owned by that user.
"""

import numpy as np

from sqlalchemy import select

from database.db import SessionLocal, init_db
from database.models import Portfolio, Transaction

from core.portfolio_engine import (
    create_empty_portfolio,
    add_transaction
)


DEFAULT_PORTFOLIO_NAME = "My First Portfolio"


# ==========================================================
# 1. VALIDATE PORTFOLIO OWNERSHIP
# ==========================================================

def _require_portfolio_owner(db, user_id, portfolio_id):
    """Reject access unless the portfolio belongs to the user."""

    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
        raise PermissionError("A valid authenticated user is required.")

    if not isinstance(portfolio_id, int) or isinstance(portfolio_id, bool) or portfolio_id <= 0:
        raise ValueError("A valid portfolio ID is required.")

    owned_portfolio = db.scalar(
        select(Portfolio.id).where(
            Portfolio.id == portfolio_id,
            Portfolio.user_id == user_id
        )
    )

    if owned_portfolio is None:
        raise PermissionError(
            "Access denied: this portfolio does not belong "
            "to the authenticated user."
        )

    return int(owned_portfolio)


# ==========================================================
# 2. GET OR CREATE DEFAULT PORTFOLIO
# ==========================================================

def get_or_create_default_portfolio(user_id):
    """
    Compatibility wrapper for authenticated portfolio creation.

    The authenticated user's identity is mandatory.
    """

    from database.user_repository import (
        get_or_create_default_portfolio as create_user_portfolio
    )

    return create_user_portfolio(user_id)


# ==========================================================
# 3. LOAD PORTFOLIO
# ==========================================================

def load_portfolio(user_id, portfolio_id):
    """
    Rebuild portfolio holdings from saved transactions.

    Ownership is verified before transactions are retrieved.
    """

    portfolio_state = create_empty_portfolio()

    with SessionLocal() as db:

        _require_portfolio_owner(
            db,
            user_id,
            portfolio_id
        )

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
# 4. SAVE TRANSACTION
# ==========================================================

def save_transaction(
    user_id,
    portfolio_id,
    symbol,
    transaction_type,
    quantity,
    price
):
    """
    Validate and save a BUY or SELL transaction.

    Ownership is checked before reading or writing records.
    SELL transactions are validated against saved holdings.
    """

    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("A valid stock symbol is required.")

    symbol = symbol.strip().upper()

    if len(symbol) > 30:
        raise ValueError("Stock symbol is too long.")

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

    if not quantity.is_integer():
        raise ValueError(
            "Quantity must be a whole number of shares."
        )

    if not np.isfinite(price) or price <= 0:
        raise ValueError(
            "Price must be a finite number greater than zero."
        )

    quantity = int(quantity)

    # Validate ownership and existing holdings.
    portfolio_state = load_portfolio(
        user_id,
        portfolio_id
    )

    # Validate BUY or SELL against existing holdings.
    add_transaction(
        portfolio_state,
        symbol,
        transaction_type,
        quantity,
        price
    )

    # Recheck ownership in the write session.
    with SessionLocal() as db:

        _require_portfolio_owner(
            db,
            user_id,
            portfolio_id
        )

        transaction = Transaction(
            portfolio_id=portfolio_id,
            symbol=symbol,
            transaction_type=transaction_type,
            quantity=quantity,
            price=price
        )

        db.add(transaction)
        db.commit()

    return load_portfolio(
        user_id,
        portfolio_id
    )
