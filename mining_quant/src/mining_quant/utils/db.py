"""
SQLite database connection and schema management.

A thin SQLAlchemy Core wrapper. The ORM is deliberately not used to keep
the dependency footprint minimal and queries explicit.
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    text,
)
from sqlalchemy.engine import Engine


_AUDIT_LOG_TABLE = "audit_log"
_UNIVERSE_SNAPSHOT_TABLE = "universe_snapshot"


def get_engine(db_path: Path) -> Engine:
    """Create and return a SQLAlchemy engine for the SQLite database.

    Parameters
    ----------
    db_path : Path
        Path to the ``.db`` file. Parent directories must exist.

    Returns
    -------
    Engine
        Connected SQLAlchemy engine with WAL journal mode for better
        concurrent read performance.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"sqlite:///{db_path}"
    engine = create_engine(url, connect_args={"check_same_thread": False})

    # Enable WAL mode for better read concurrency.
    with engine.connect() as conn:
        conn.execute(text("PRAGMA journal_mode=WAL;"))
        conn.commit()

    return engine


def create_schema(engine: Engine) -> None:
    """Create all application tables if they do not already exist.

    Parameters
    ----------
    engine : Engine
        Connected SQLAlchemy engine.

    Notes
    -----
    This function is idempotent — calling it multiple times is safe.
    """
    metadata = MetaData()

    Table(
        _AUDIT_LOG_TABLE,
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("timestamp", DateTime, nullable=False),
        Column("module", String(128), nullable=False),
        Column("function", String(128), nullable=False),
        Column("as_of_date", String(10)),         # ISO-8601 date string
        Column("input_hash", String(64)),          # SHA-256 hex
        Column("output_hash", String(64)),
        Column("params_json", String(4096)),
        Column("row_count", Integer),
        Column("notes", String(512)),
    )

    Table(
        _UNIVERSE_SNAPSHOT_TABLE,
        metadata,
        Column("id", Integer, primary_key=True, autoincrement=True),
        Column("snapshot_date", String(10), nullable=False),
        Column("ticker", String(32), nullable=False),
        Column("name", String(256)),
        Column("primary_commodity", String(64)),
        Column("domicile", String(4)),
        Column("active", Integer, nullable=False, default=1),
    )

    metadata.create_all(engine)
