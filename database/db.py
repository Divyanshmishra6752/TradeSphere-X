"""
TradeSphere X - Database Configuration

SQLite is used for local development.
Production database configuration will be added separately.
"""

from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, DeclarativeBase


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATABASE_DIR = BASE_DIR / "data"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = DATABASE_DIR / "tradesphere.db"

DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"


# ==========================================================
# 2. DATABASE ENGINE
# ==========================================================

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False
)


# ==========================================================
# 3. SQLALCHEMY BASE
# ==========================================================

class Base(DeclarativeBase):
    pass


# ==========================================================
# 4. DATABASE SESSION
# ==========================================================

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False
)


# ==========================================================
# 5. PORTFOLIO OWNERSHIP MIGRATION
# ==========================================================

def migrate_portfolio_ownership_column():
    """
    Add a nullable user_id column to existing portfolios.

    Existing portfolio records remain unassigned.
    Existing transactions and market prices are preserved.
    """

    inspector = inspect(engine)

    if "portfolios" not in inspector.get_table_names():
        return

    existing_columns = {
        column["name"]
        for column in inspector.get_columns("portfolios")
    }

    if "user_id" not in existing_columns:

        with engine.begin() as connection:

            connection.execute(
                text(
                    """
                    ALTER TABLE portfolios
                    ADD COLUMN user_id INTEGER
                    REFERENCES users(id)
                    """
                )
            )

    # Create ownership lookup index.

    with engine.begin() as connection:

        connection.execute(
            text(
                """
                CREATE INDEX IF NOT EXISTS ix_portfolios_user_id
                ON portfolios (user_id)
                """
            )
        )


# ==========================================================
# 6. DATABASE INITIALIZATION
# ==========================================================

def init_db():
    """
    Create missing tables and apply safe schema migration.
    """

    import database.models

    # Creates the users table and any missing tables.
    # Existing tables are not overwritten.

    Base.metadata.create_all(bind=engine)

    # SQLite existing tables need an explicit migration.

    migrate_portfolio_ownership_column()


# ==========================================================
# 7. DATABASE SESSION GENERATOR
# ==========================================================

def get_db():

    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()
