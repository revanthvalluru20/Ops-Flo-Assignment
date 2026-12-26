"""Pydantic v2 data models for validating maintenance complaints and outputs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Category = Literal["Electrical", "Mechanical", "Sensor", "Unknown"]
Priority = Literal["Low", "Medium", "High"]

VALID_CATEGORIES: tuple[Category, ...] = (
    "Electrical",
    "Mechanical",
    "Sensor",
    "Unknown",
)
VALID_PRIORITIES: tuple[Priority, ...] = (
    "Low",
    "Medium",
    "High",
)

MAX_COMPLAINT_LENGTH = 2000


def utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_complaint_text(value: str) -> str:
    """Ensure complaint text is non-empty and contains alphanumeric content."""
    if not value:
        raise ValueError("Complaint cannot be empty.")
    if not any(char.isalnum() for char in value):
        raise ValueError(
            "Complaint must contain meaningful text (letters or numbers)."
        )
    return value


class ComplaintInput(BaseModel):
    """Validates a raw natural-language maintenance complaint from the user."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        strict=True,
    )

    complaint: str = Field(
        ...,
        min_length=1,
        max_length=MAX_COMPLAINT_LENGTH,
        description="Natural-language description of the equipment issue.",
    )

    @field_validator("complaint")
    @classmethod
    def check_complaint_has_content(cls, value: str) -> str:
        """Reject whitespace-only or punctuation-only complaints."""
        return _validate_complaint_text(value)


class MaintenanceComplaint(BaseModel):
    """Validated structured representation of a classified complaint record.

    Preserves the required core JSON fields (`id`, `complaint`, `category`,
    `priority`) along with optional metadata (`created_at`, `explanation`).
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    id: int | None = Field(
        default=None,
        ge=1,
        description="Auto-incremented SQLite record ID assigned after persistence.",
    )
    complaint: str = Field(
        ...,
        min_length=1,
        max_length=MAX_COMPLAINT_LENGTH,
        description="Original validated maintenance complaint text.",
    )
    category: Category = Field(
        ...,
        description="Classified issue category.",
    )
    priority: Priority = Field(
        ...,
        description="Assigned maintenance priority level.",
    )
    created_at: str | None = Field(
        default=None,
        description="UTC ISO-8601 timestamp when the record was stored.",
    )
    explanation: str | None = Field(
        default=None,
        description="Brief transparent rationale for the classification and priority.",
    )

    @field_validator("id", mode="before")
    @classmethod
    def reject_boolean_id(cls, value: object) -> object:
        """Disallow booleans because Python treats bool as a subclass of int."""
        if isinstance(value, bool):
            raise ValueError("id must be an integer, not a boolean.")
        return value

    @field_validator("complaint")
    @classmethod
    def check_complaint_has_content(cls, value: str) -> str:
        """Reject empty or non-alphanumeric complaint strings."""
        return _validate_complaint_text(value)

    @field_validator("created_at")
    @classmethod
    def check_created_at_format(cls, value: str | None) -> str | None:
        """Validate created_at as an ISO-8601 timestamp when provided."""
        if value is None:
            return None
        normalized = value.replace("Z", "+00:00")
        try:
            datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(
                "created_at must be a valid ISO-8601 datetime string."
            ) from exc
        return value

    def to_output_dict(self, *, include_explanation: bool = True) -> dict[str, object]:
        """Serialize the record to a JSON-ready dictionary without null fields."""
        exclude: set[str] = set()
        if not include_explanation:
            exclude.add("explanation")
        return self.model_dump(mode="json", exclude_none=True, exclude=exclude)
