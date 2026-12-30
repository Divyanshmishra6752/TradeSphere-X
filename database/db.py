
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Database location
DATABASE_DIR = BASE_DIR / "data"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = DATABASE_DIR / "tradesphere.db"

DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

# Database engine
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False
)


# Base class for database models
class Base(DeclarativeBase):
    pass


# Database session
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False
)


# Initialize database tables
def init_db():
    import database.models

    Base.metadata.create_all(bind=engine)


# Get database session
def get_db():
    db = SessionLocal()

    try:
        yield db

    finally:
        db.close()
