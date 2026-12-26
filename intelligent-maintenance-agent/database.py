"""SQLite persistence layer for industrial maintenance complaints."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from models import (
    VALID_CATEGORIES,
    VALID_PRIORITIES,
    MaintenanceComplaint,
    utc_now_iso,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "database" / "maintenance.db"
TABLE_NAME = "maintenance_complaints"


class DatabaseError(RuntimeError):
    """Raised when an SQLite database operation fails."""


@contextmanager
def _managed_connection(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Generator[sqlite3.Connection, None, None]:
    """Yield an SQLite connection that commits/rolls back and always closes."""
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(str(db_path))
        connection.row_factory = sqlite3.Row
        yield connection
        connection.commit()
    except sqlite3.Error as exc:
        if connection is not None:
            connection.rollback()
        raise DatabaseError(f"SQLite error on '{db_path}': {exc}") from exc
    except Exception:
        if connection is not None:
            connection.rollback()
        raise
    finally:
        if connection is not None:
            connection.close()


def _row_to_complaint(row: sqlite3.Row) -> MaintenanceComplaint:
    """Convert a database row into a validated `MaintenanceComplaint` model."""
    return MaintenanceComplaint(
        id=int(row["id"]),
        complaint=str(row["complaint"]),
        category=str(row["category"]),  # type: ignore[arg-type]
        priority=str(row["priority"]),  # type: ignore[arg-type]
        created_at=str(row["created_at"]),
    )


def create_database(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """Create the database directory, SQLite file, and complaints table if absent."""
    resolved_path = Path(db_path)
    try:
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DatabaseError(
            f"Unable to create database directory '{resolved_path.parent}': {exc}"
        ) from exc

    create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            complaint TEXT NOT NULL CHECK (length(trim(complaint)) > 0),
            category TEXT NOT NULL CHECK (
                category IN ('Electrical', 'Mechanical', 'Sensor', 'Unknown')
            ),
            priority TEXT NOT NULL CHECK (
                priority IN ('Low', 'Medium', 'High')
            ),
            created_at DATETIME NOT NULL
        )
    """
    create_category_index_sql = (
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_category "
        f"ON {TABLE_NAME}(category)"
    )
    create_priority_index_sql = (
        f"CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_priority "
        f"ON {TABLE_NAME}(priority)"
    )

    with _managed_connection(resolved_path) as connection:
        connection.execute(create_table_sql)
        connection.execute(create_category_index_sql)
        connection.execute(create_priority_index_sql)

    return resolved_path


def save_complaint(
    record: MaintenanceComplaint,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert a validated complaint record and return its generated record ID."""
    if not isinstance(record, MaintenanceComplaint):
        raise TypeError("record must be a MaintenanceComplaint instance.")

    created_at = record.created_at or utc_now_iso()
    insert_sql = f"""
        INSERT INTO {TABLE_NAME} (complaint, category, priority, created_at)
        VALUES (?, ?, ?, ?)
    """
    with _managed_connection(db_path) as connection:
        cursor = connection.execute(
            insert_sql,
            (record.complaint, record.category, record.priority, created_at),
        )
        if cursor.lastrowid is None:
            raise DatabaseError("Database insertion succeeded without returning a row ID.")
        return int(cursor.lastrowid)


def get_all_complaints(
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[MaintenanceComplaint]:
    """Retrieve all stored maintenance complaints ordered by ascending ID."""
    select_sql = f"""
        SELECT id, complaint, category, priority, created_at
        FROM {TABLE_NAME}
        ORDER BY id ASC
    """
    with _managed_connection(db_path) as connection:
        rows = connection.execute(select_sql).fetchall()
    return [_row_to_complaint(row) for row in rows]


def get_complaint_by_id(
    complaint_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> MaintenanceComplaint | None:
    """Retrieve a single complaint by its integer ID, or None if not found."""
    if isinstance(complaint_id, bool) or not isinstance(complaint_id, int) or complaint_id < 1:
        raise ValueError("complaint_id must be a positive integer.")

    select_sql = f"""
        SELECT id, complaint, category, priority, created_at
        FROM {TABLE_NAME}
        WHERE id = ?
    """
    with _managed_connection(db_path) as connection:
        row = connection.execute(select_sql, (complaint_id,)).fetchone()
    return _row_to_complaint(row) if row is not None else None


def get_complaints_by_priority(
    priority: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[MaintenanceComplaint]:
    """Retrieve all complaints matching a strict priority value."""
    if priority not in VALID_PRIORITIES:
        allowed = ", ".join(VALID_PRIORITIES)
        raise ValueError(f"Invalid priority '{priority}'. Allowed values: {allowed}.")

    select_sql = f"""
        SELECT id, complaint, category, priority, created_at
        FROM {TABLE_NAME}
        WHERE priority = ?
        ORDER BY id ASC
    """
    with _managed_connection(db_path) as connection:
        rows = connection.execute(select_sql, (priority,)).fetchall()
    return [_row_to_complaint(row) for row in rows]


def get_complaints_by_category(
    category: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[MaintenanceComplaint]:
    """Retrieve all complaints matching a strict category value."""
    if category not in VALID_CATEGORIES:
        allowed = ", ".join(VALID_CATEGORIES)
        raise ValueError(f"Invalid category '{category}'. Allowed values: {allowed}.")

    select_sql = f"""
        SELECT id, complaint, category, priority, created_at
        FROM {TABLE_NAME}
        WHERE category = ?
        ORDER BY id ASC
    """
    with _managed_connection(db_path) as connection:
        rows = connection.execute(select_sql, (category,)).fetchall()
    return [_row_to_complaint(row) for row in rows]
