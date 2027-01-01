"""
TradeSphere X - Secure Market Price Repository

Every saved market price belongs to a portfolio.
Every operation verifies the authenticated user's ownership.
"""

import math
from datetime import datetime

from sqlalchemy import select

from database.db import SessionLocal, init_db
from database.models import MarketPrice, Portfolio


# ==========================================================
# 1. VALIDATE PORTFOLIO OWNERSHIP
# ==========================================================

def _require_portfolio_owner(db, user_id, portfolio_id):
    """Ensure the portfolio belongs to the authenticated user."""

    if not isinstance(user_id, int) or isinstance(user_id, bool) or user_id <= 0:
        raise PermissionError(
            "A valid authenticated user is required."
        )

    if not isinstance(portfolio_id, int) or isinstance(portfolio_id, bool) or portfolio_id <= 0:
        raise ValueError(
            "A valid portfolio ID is required."
        )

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
# 2. LOAD MARKET PRICES
# ==========================================================

def load_market_prices(user_id, portfolio_id):
    """Load saved prices after verifying portfolio ownership."""

    init_db()

    with SessionLocal() as db:

        _require_portfolio_owner(
            db,
            user_id,
            portfolio_id
        )

        prices = db.scalars(
            select(MarketPrice).where(
                MarketPrice.portfolio_id == portfolio_id
            )
        ).all()

        return {
            item.symbol: item.current_price
            for item in prices
        }


# ==========================================================
# 3. SAVE MARKET PRICE
# ==========================================================

def save_market_price(
    user_id,
    portfolio_id,
    symbol,
    current_price
):
    """Save or update a market price after ownership validation."""

    init_db()

    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("Stock symbol cannot be empty.")

    symbol = symbol.strip().upper()

    if len(symbol) > 30:
        raise ValueError("Stock symbol is too long.")

    try:
        current_price = float(current_price)

    except (TypeError, ValueError):
        raise ValueError(
            "Market price must be a valid number."
        )

    if not math.isfinite(current_price) or current_price <= 0:
        raise ValueError(
            "Market price must be a finite number greater than zero."
        )

    with SessionLocal() as db:

        _require_portfolio_owner(
            db,
            user_id,
            portfolio_id
        )

        existing_price = db.scalar(
            select(MarketPrice).where(
                MarketPrice.portfolio_id == portfolio_id,
                MarketPrice.symbol == symbol
            )
        )

        if existing_price:

            existing_price.current_price = current_price
            existing_price.updated_at = datetime.utcnow()

        else:

            new_price = MarketPrice(
                portfolio_id=portfolio_id,
                symbol=symbol,
                current_price=current_price,
                updated_at=datetime.utcnow()
            )

            db.add(new_price)

        db.commit()

    return current_price
