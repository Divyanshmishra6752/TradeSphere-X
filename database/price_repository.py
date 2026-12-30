
from datetime import datetime

from sqlalchemy import select

from database.db import SessionLocal, init_db
from database.models import MarketPrice


def load_market_prices(portfolio_id):
    """Load all saved market prices for a portfolio."""

    init_db()

    with SessionLocal() as db:
        prices = db.scalars(
            select(MarketPrice).where(
                MarketPrice.portfolio_id == portfolio_id
            )
        ).all()

        return {
            item.symbol: item.current_price
            for item in prices
        }


def save_market_price(portfolio_id, symbol, current_price):
    """Save or update a stock's current market price."""

    init_db()

    symbol = symbol.strip().upper()
    current_price = float(current_price)

    if not symbol:
        raise ValueError("Stock symbol cannot be empty.")

    if current_price <= 0:
        raise ValueError("Market price must be greater than zero.")

    with SessionLocal() as db:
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
                current_price=current_price
            )
            db.add(new_price)

        db.commit()

    return current_price
