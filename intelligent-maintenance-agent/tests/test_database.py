"""Automated tests for SQLite persistence using isolated temporary databases."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from database import (
    TABLE_NAME,
    DatabaseError,
    create_database,
    get_all_complaints,
    get_complaint_by_id,
    get_complaints_by_category,
    get_complaints_by_priority,
    save_complaint,
)
from main import process_complaint
from models import MaintenanceComplaint


@pytest.fixture()
def temp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "nested_db_dir" / "maintenance.db"
    create_database(db_file)
    return db_file


def test_create_database_creates_directory_and_schema(temp_db: Path) -> None:
    assert temp_db.exists()
    conn = sqlite3.connect(str(temp_db))
    try:
        columns = conn.execute(f"PRAGMA table_info({TABLE_NAME})").fetchall()
    finally:
        conn.close()
    col_names = [col[1] for col in columns]
    assert col_names == ["id", "complaint", "category", "priority", "created_at"]


def test_save_and_retrieve_complaints_persist_across_calls(temp_db: Path) -> None:
    first_id = save_complaint(
        MaintenanceComplaint(
            complaint="The electrical wiring is damaged and sparks are visible.",
            category="Electrical",
            priority="High",
        ),
        db_path=temp_db,
    )
    second_id = save_complaint(
        MaintenanceComplaint(
            complaint="The conveyor belt is producing unusual noise.",
            category="Mechanical",
            priority="Medium",
        ),
        db_path=temp_db,
    )
    assert first_id == 1
    assert second_id == 2

    # Re-running create_database must never wipe existing records.
    create_database(temp_db)

    all_records = get_all_complaints(db_path=temp_db)
    assert len(all_records) == 2
    assert all_records[0].id == 1
    assert all_records[1].id == 2

    fetched = get_complaint_by_id(first_id, db_path=temp_db)
    assert fetched is not None
    assert fetched.category == "Electrical"
    assert fetched.priority == "High"
    assert fetched.created_at is not None

    assert get_complaint_by_id(999, db_path=temp_db) is None


def test_filter_by_category_and_priority(temp_db: Path) -> None:
    samples = [
        ("Damaged electrical wiring in cabinet.", "Electrical", "High"),
        ("Conveyor belt is making unusual noise.", "Mechanical", "Medium"),
        ("Minor rattling noise from frame.", "Mechanical", "Low"),
        ("Temperature sensor not displaying readings.", "Sensor", "Medium"),
        ("Something is wrong with the machine.", "Unknown", "Low"),
    ]
    for text, cat, prio in samples:
        save_complaint(
            MaintenanceComplaint(complaint=text, category=cat, priority=prio),  # type: ignore[arg-type]
            db_path=temp_db,
        )

    mechanical = get_complaints_by_category("Mechanical", db_path=temp_db)
    assert len(mechanical) == 2
    assert all(item.category == "Mechanical" for item in mechanical)

    high = get_complaints_by_priority("High", db_path=temp_db)
    assert len(high) == 1
    assert high[0].category == "Electrical"

    medium = get_complaints_by_priority("Medium", db_path=temp_db)
    assert len(medium) == 2

    low = get_complaints_by_priority("Low", db_path=temp_db)
    assert len(low) == 2

    unknown = get_complaints_by_category("Unknown", db_path=temp_db)
    assert len(unknown) == 1


def test_sql_injection_string_is_stored_safely_as_data(temp_db: Path) -> None:
    payload = "Broken belt'; DROP TABLE maintenance_complaints; --"
    record_id = save_complaint(
        MaintenanceComplaint(
            complaint=payload,
            category="Mechanical",
            priority="Medium",
        ),
        db_path=temp_db,
    )
    retrieved = get_complaint_by_id(record_id, db_path=temp_db)
    assert retrieved is not None
    assert retrieved.complaint == payload
    assert len(get_all_complaints(db_path=temp_db)) == 1


def test_invalid_filter_and_id_inputs_raise_value_error(temp_db: Path) -> None:
    with pytest.raises(ValueError):
        get_complaint_by_id(0, db_path=temp_db)
    with pytest.raises(ValueError):
        get_complaint_by_id(True, db_path=temp_db)
    with pytest.raises(ValueError):
        get_complaints_by_category("Hydraulic", db_path=temp_db)
    with pytest.raises(ValueError):
        get_complaints_by_priority("Critical", db_path=temp_db)


def test_database_error_raised_for_uninitialized_db(tmp_path: Path) -> None:
    missing_table_db = tmp_path / "empty.db"
    # Create an empty SQLite file without the maintenance_complaints table.
    conn = sqlite3.connect(str(missing_table_db))
    conn.close()
    with pytest.raises(DatabaseError):
        get_all_complaints(db_path=missing_table_db)


def test_process_complaint_end_to_end_writes_db_and_json(tmp_path: Path) -> None:
    db_file = tmp_path / "e2e.db"
    output_file = tmp_path / "sample_output.json"
    create_database(db_file)

    saved = process_complaint(
        "The pressure sensor readings are fluctuating.",
        db_path=db_file,
        output_path=output_file,
    )
    assert saved.id == 1
    assert saved.category == "Sensor"
    assert saved.priority == "Medium"
    assert output_file.exists()
    content = output_file.read_text(encoding="utf-8")
    assert '"category": "Sensor"' in content
    assert '"priority": "Medium"' in content
