"""CLI entry point for the Intelligent Maintenance Agent (Task 1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from pydantic import ValidationError

from classifier import (
    ComplaintClassifier,
    LLMNotConfiguredError,
    RuleBasedClassifier,
    get_classifier,
)
from database import (
    DEFAULT_DB_PATH,
    DatabaseError,
    create_database,
    get_all_complaints,
    get_complaint_by_id,
    get_complaints_by_category,
    get_complaints_by_priority,
    save_complaint,
)
from models import (
    VALID_CATEGORIES,
    VALID_PRIORITIES,
    ComplaintInput,
    MaintenanceComplaint,
    utc_now_iso,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SAMPLE_OUTPUT_PATH = BASE_DIR / "outputs" / "sample_output.json"

_PRIORITY_LOOKUP = {value.lower(): value for value in VALID_PRIORITIES}
_CATEGORY_LOOKUP = {value.lower(): value for value in VALID_CATEGORIES}


def write_json_output(data: dict[str, object], output_path: Path = DEFAULT_SAMPLE_OUTPUT_PATH) -> Path:
    """Persist formatted JSON output safely to disk using UTF-8 encoding."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def process_complaint(
    raw_complaint: str,
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_SAMPLE_OUTPUT_PATH,
    classifier: ComplaintClassifier | None = None,
) -> MaintenanceComplaint:
    """Validate, classify, prioritize, validate output, persist, and export JSON."""
    validated_input = ComplaintInput(complaint=raw_complaint)
    active_classifier = classifier if classifier is not None else get_classifier()
    result = active_classifier.classify(validated_input.complaint)

    created_at = utc_now_iso()
    candidate = MaintenanceComplaint(
        complaint=validated_input.complaint,
        category=result.category,
        priority=result.priority,
        created_at=created_at,
        explanation=result.explanation,
    )
    record_id = save_complaint(candidate, db_path=db_path)

    saved_record = MaintenanceComplaint(
        id=record_id,
        complaint=candidate.complaint,
        category=candidate.category,
        priority=candidate.priority,
        created_at=created_at,
        explanation=result.explanation,
    )
    write_json_output(saved_record.to_output_dict(), output_path=output_path)
    return saved_record


def _format_records(records: list[MaintenanceComplaint]) -> str:
    """Format a list of complaints as readable indented JSON."""
    payload = [record.to_output_dict(include_explanation=False) for record in records]
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _format_validation_error(exc: ValidationError) -> str:
    """Extract concise human-readable messages from a Pydantic ValidationError."""
    messages = [err.get("msg", "Invalid value.") for err in exc.errors()]
    return "; ".join(messages)


def _print_menu(output_func: Callable[[str], None]) -> None:
    """Display the main terminal menu options."""
    output_func("\n=== Intelligent Maintenance Agent ===")
    output_func("1. Submit a new maintenance complaint")
    output_func("2. View all stored complaints")
    output_func("3. Search complaints by ID")
    output_func("4. Filter complaints by priority")
    output_func("5. Filter complaints by category")
    output_func("6. Exit")


def _handle_submit(
    input_func: Callable[[str], str],
    output_func: Callable[[str], None],
    db_path: Path | str,
    output_path: Path,
    classifier: ComplaintClassifier,
) -> None:
    raw_complaint = input_func("\nEnter maintenance complaint: ")
    saved = process_complaint(
        raw_complaint,
        db_path=db_path,
        output_path=output_path,
        classifier=classifier,
    )
    output_func(f"\nComplaint saved successfully (Record ID: {saved.id}).")
    output_func(json.dumps(saved.to_output_dict(), indent=2, ensure_ascii=False))
    output_func(f"Latest output written to: {output_path}")


def _handle_view_all(
    output_func: Callable[[str], None],
    db_path: Path | str,
) -> None:
    records = get_all_complaints(db_path=db_path)
    if not records:
        output_func("\nNo maintenance complaints stored yet.")
        return
    output_func(f"\nStored complaints ({len(records)}):")
    output_func(_format_records(records))


def _handle_search_by_id(
    input_func: Callable[[str], str],
    output_func: Callable[[str], None],
    db_path: Path | str,
) -> None:
    raw_id = input_func("\nEnter complaint ID: ").strip()
    try:
        complaint_id = int(raw_id)
    except ValueError:
        output_func("Invalid ID. Please enter a positive integer.")
        return

    record = get_complaint_by_id(complaint_id, db_path=db_path)
    if record is None:
        output_func(f"No complaint found with ID {complaint_id}.")
        return
    output_func("\nComplaint found:")
    output_func(
        json.dumps(
            record.to_output_dict(include_explanation=False),
            indent=2,
            ensure_ascii=False,
        )
    )


def _handle_filter_by_priority(
    input_func: Callable[[str], str],
    output_func: Callable[[str], None],
    db_path: Path | str,
) -> None:
    allowed = ", ".join(VALID_PRIORITIES)
    raw_priority = input_func(f"\nEnter priority ({allowed}): ").strip().lower()
    canonical = _PRIORITY_LOOKUP.get(raw_priority)
    if canonical is None:
        output_func(f"Invalid priority. Choose one of: {allowed}.")
        return

    records = get_complaints_by_priority(canonical, db_path=db_path)
    if not records:
        output_func(f"No complaints found with priority '{canonical}'.")
        return
    output_func(f"\nComplaints with priority '{canonical}' ({len(records)}):")
    output_func(_format_records(records))


def _handle_filter_by_category(
    input_func: Callable[[str], str],
    output_func: Callable[[str], None],
    db_path: Path | str,
) -> None:
    allowed = ", ".join(VALID_CATEGORIES)
    raw_category = input_func(f"\nEnter category ({allowed}): ").strip().lower()
    canonical = _CATEGORY_LOOKUP.get(raw_category)
    if canonical is None:
        output_func(f"Invalid category. Choose one of: {allowed}.")
        return

    records = get_complaints_by_category(canonical, db_path=db_path)
    if not records:
        output_func(f"No complaints found in category '{canonical}'.")
        return
    output_func(f"\nComplaints in category '{canonical}' ({len(records)}):")
    output_func(_format_records(records))


def run_cli(
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_SAMPLE_OUTPUT_PATH,
    input_func: Callable[[str], str] = input,
    output_func: Callable[[str], None] = print,
    classifier: ComplaintClassifier | None = None,
) -> int:
    """Run the interactive terminal interface until the user exits."""
    load_dotenv(BASE_DIR / ".env")
    try:
        resolved_db = create_database(db_path)
        active_classifier = classifier if classifier is not None else get_classifier()
    except (DatabaseError, LLMNotConfiguredError, ValueError) as exc:
        output_func(f"Startup error: {exc}")
        return 1

    backend_label = (
        "rule_based (no LLM API key required)"
        if isinstance(active_classifier, RuleBasedClassifier)
        else type(active_classifier).__name__
    )
    output_func(f"Database ready at: {resolved_db}")
    output_func(f"Active classifier backend: {backend_label}")

    while True:
        _print_menu(output_func)
        try:
            choice = input_func("\nSelect an option (1-6): ").strip()
        except (EOFError, KeyboardInterrupt):
            output_func("\nExiting Intelligent Maintenance Agent. Goodbye.")
            return 0

        try:
            if choice == "1":
                _handle_submit(
                    input_func, output_func, resolved_db, output_path, active_classifier
                )
            elif choice == "2":
                _handle_view_all(output_func, resolved_db)
            elif choice == "3":
                _handle_search_by_id(input_func, output_func, resolved_db)
            elif choice == "4":
                _handle_filter_by_priority(input_func, output_func, resolved_db)
            elif choice == "5":
                _handle_filter_by_category(input_func, output_func, resolved_db)
            elif choice == "6":
                output_func("\nExiting Intelligent Maintenance Agent. Goodbye.")
                return 0
            else:
                output_func("Invalid option. Please enter a number from 1 to 6.")
        except (EOFError, KeyboardInterrupt):
            output_func("\nOperation cancelled. Returning to exit.")
            return 0
        except ValidationError as exc:
            output_func(f"Input validation error: {_format_validation_error(exc)}")
        except (ValueError, LLMNotConfiguredError) as exc:
            output_func(f"Error: {exc}")
        except DatabaseError as exc:
            output_func(f"Database error: {exc}")
        except OSError as exc:
            output_func(f"File output error: {exc}")
        except Exception as exc:  # pragma: no cover - defensive CLI guard
            output_func(f"Unexpected error: {exc}")


def main() -> None:
    """Entry point invoked when running `python main.py`."""
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
