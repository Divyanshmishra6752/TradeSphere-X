"""
TradeSphere X - User Repository
"""

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from database.db import SessionLocal, init_db
from database.models import User, Portfolio


DEFAULT_PORTFOLIO_NAME = "My First Portfolio"


def get_or_create_user(
    provider_subject,
    email,
    display_name=None,
    provider="google"
):
    """Create or retrieve a user using their stable OIDC identity."""

    if not isinstance(provider_subject, str) or not provider_subject.strip():
        raise ValueError("A valid identity provider subject is required.")

    if not isinstance(email, str) or not email.strip():
        raise ValueError("A valid email address is required.")

    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("A valid identity provider is required.")

    provider = provider.strip().lower()
    provider_subject = provider_subject.strip()
    email = email.strip()

    if len(provider) > 30 or len(provider_subject) > 255 or len(email) > 320:
        raise ValueError("An identity field exceeds its allowed length.")

    if display_name is not None:
        display_name = str(display_name).strip()[:200] or None

    init_db()

    identity_query = select(User).where(
        User.provider == provider,
        User.provider_subject == provider_subject
    )

    with SessionLocal() as db:
        user = db.scalar(identity_query)

        if user is None:
            user = User(
                provider=provider,
                provider_subject=provider_subject,
                email=email,
                display_name=display_name,
                created_at=datetime.utcnow(),
                last_login_at=datetime.utcnow()
            )
            db.add(user)

            try:
                db.commit()
            except IntegrityError:
                db.rollback()
                user = db.scalar(identity_query)
                if user is None:
                    raise

        user.email = email
        user.display_name = display_name
        user.last_login_at = datetime.utcnow()

        db.commit()
        db.refresh(user)

        return int(user.id)


def get_or_create_default_portfolio(user_id):
    """Create or retrieve the authenticated user's private portfolio."""

    if not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("A valid authenticated user ID is required.")

    init_db()

    with SessionLocal() as db:
        user = db.get(User, user_id)

        if user is None:
            raise ValueError("Authenticated user does not exist.")

        portfolio = db.scalar(
            select(Portfolio).where(
                Portfolio.user_id == user_id,
                Portfolio.name == DEFAULT_PORTFOLIO_NAME
            )
        )

        if portfolio is None:
            portfolio = Portfolio(
                user_id=user_id,
                name=DEFAULT_PORTFOLIO_NAME,
                description="Personal TradeSphere X investment portfolio",
                created_at=datetime.utcnow()
            )
            db.add(portfolio)
            db.commit()
            db.refresh(portfolio)

        return int(portfolio.id)


def assert_portfolio_owner(user_id, portfolio_id):
    """Reject access unless the portfolio belongs to this user."""

    if not isinstance(user_id, int) or user_id <= 0:
        raise PermissionError("A valid authenticated user is required.")

    if not isinstance(portfolio_id, int) or portfolio_id <= 0:
        raise ValueError("A valid portfolio ID is required.")

    with SessionLocal() as db:
        owned_id = db.scalar(
            select(Portfolio.id).where(
                Portfolio.id == portfolio_id,
                Portfolio.user_id == user_id
            )
        )

        if owned_id is None:
            raise PermissionError(
                "Access denied: this portfolio does not belong to "
                "the authenticated user."
            )

        return int(owned_id)
