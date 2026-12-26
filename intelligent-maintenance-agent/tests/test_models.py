"""Automated tests for Pydantic v2 models in models.py."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from models import ComplaintInput, MaintenanceComplaint


def test_valid_complaint_input_strips_whitespace() -> None:
    model = ComplaintInput(complaint="  The conveyor belt is slipping.  ")
    assert model.complaint == "The conveyor belt is slipping."


@pytest.mark.parametrize(
    "bad_input",
    ["", "   ", "\n\t  ", "???", "---!!!", "   ...   "],
)
def test_complaint_input_rejects_empty_and_punctuation_only(bad_input: str) -> None:
    with pytest.raises(ValidationError):
        ComplaintInput(complaint=bad_input)


def test_complaint_input_rejects_non_string_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ComplaintInput(complaint=123)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ComplaintInput(complaint="Valid complaint", extra_key="nope")  # type: ignore[call-arg]


def test_valid_maintenance_complaint_serialization() -> None:
    record = MaintenanceComplaint(
        id=1,
        complaint="The conveyor belt is making unusual noises.",
        category="Mechanical",
        priority="Medium",
        created_at="2026-12-26T05:45:00Z",
    )
    output = record.to_output_dict()
    assert output == {
        "id": 1,
        "complaint": "The conveyor belt is making unusual noises.",
        "category": "Mechanical",
        "priority": "Medium",
        "created_at": "2026-12-26T05:45:00Z",
    }
    assert list(output.keys())[:4] == ["id", "complaint", "category", "priority"]


@pytest.mark.parametrize("bad_category", ["electrical", "Hydraulic", "Fire", "", None])
def test_maintenance_complaint_rejects_invalid_category(bad_category: object) -> None:
    with pytest.raises(ValidationError):
        MaintenanceComplaint(
            complaint="Power supply failed.",
            category=bad_category,  # type: ignore[arg-type]
            priority="High",
        )


@pytest.mark.parametrize("bad_priority", ["high", "Critical", "Urgent", "", None])
def test_maintenance_complaint_rejects_invalid_priority(bad_priority: object) -> None:
    with pytest.raises(ValidationError):
        MaintenanceComplaint(
            complaint="Power supply failed.",
            category="Electrical",
            priority=bad_priority,  # type: ignore[arg-type]
        )


def test_maintenance_complaint_rejects_invalid_id_and_timestamp() -> None:
    with pytest.raises(ValidationError):
        MaintenanceComplaint(
            id=0,
            complaint="Short circuit in panel.",
            category="Electrical",
            priority="High",
        )
    with pytest.raises(ValidationError):
        MaintenanceComplaint(
            id=True,  # type: ignore[arg-type]
            complaint="Short circuit in panel.",
            category="Electrical",
            priority="High",
        )
    with pytest.raises(ValidationError):
        MaintenanceComplaint(
            complaint="Short circuit in panel.",
            category="Electrical",
            priority="High",
            created_at="not-a-timestamp",
        )


def test_maintenance_complaint_rejects_empty_text_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        MaintenanceComplaint(
            complaint="   ",
            category="Unknown",
            priority="Low",
        )
    with pytest.raises(ValidationError):
        MaintenanceComplaint(
            complaint="Temperature sensor offline.",
            category="Sensor",
            priority="Medium",
            unknown_field="x",  # type: ignore[call-arg]
        )
