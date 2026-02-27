"""
Database setup using SQLAlchemy.
Uses SQLite locally, PostgreSQL in production.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from pathlib import Path

# SQLite for local development — swap this one line for PostgreSQL
DATABASE_URL = "sqlite:///data/predictions.db"

engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(bind=engine)


class Base(DeclarativeBase):
    pass


def get_db():
    """Dependency that provides a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create all tables."""
    Path("data").mkdir(exist_ok=True)
    Base.metadata.create_all(bind=engine)
    print("Database initialized.")