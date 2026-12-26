# System Architecture

This document accurately reflects the implemented **Task 1: Intelligent Maintenance Agent** architecture.

## Component Flow Diagram

```mermaid
flowchart TD
    User["User (Terminal CLI)"] --> Main["main.py (CLI Menu & Orchestration)"]
    Env[".env / Environment Vars (optional)"] -.->|"load_dotenv()"| Main

    Main --> InputVal["models.py: ComplaintInput (Pydantic v2)"]
    InputVal -->|"Validated text"| Factory["classifier.py: get_classifier()"]

    Factory -->|"Default: rule_based"| Rules["RuleBasedClassifier"]
    Factory -.->|"Disabled by default: llm"| Stub["PlaceholderLLMClassifier (raises LLMNotConfiguredError)"]
    Prompt["prompt.py (Reserved LLM Prompt Template)"] -.->|"Future provider input"| Stub

    Rules --> Cat["classify_category() (Weighted Regex + Masking + Ambiguity Policy)"]
    Rules --> Prio["assign_priority() (Safety/Downtime Precedence Rules)"]

    Cat --> Result["ClassificationResult (category, priority, explanation)"]
    Prio --> Result

    Result --> ModelVal["models.py: MaintenanceComplaint (Pydantic v2)"]
    ModelVal -->|"Validated record"| DB["database.py: save_complaint()"]
    DB -->|"Parameterized SQL + Transaction"| SQLite[("database/maintenance.db (maintenance_complaints)")]

    DB -->|"Inserted record ID"| Output["main.py: Format JSON + Display ID"]
    Output --> User
    Output --> JsonFile["outputs/sample_output.json"]

    Main -->|"Options 2-5"| Query["database.py: get_all / get_by_id / filter_by_priority / filter_by_category"]
    Query --> SQLite
    SQLite -->|"Validated MaintenanceComplaint list"| Output
```

## Sequence Diagram (Submitting a New Complaint)

```mermaid
sequenceDiagram
    participant U as User
    participant M as main.py
    participant V as models.py
    participant C as classifier.py
    participant D as database.py
    participant F as outputs/sample_output.json

    U->>M: Enter natural-language complaint (Option 1)
    M->>V: Validate via ComplaintInput
    V-->>M: Cleaned complaint text
    M->>C: classify(complaint)
    C->>C: classify_category(complaint)
    C->>C: assign_priority(complaint)
    C-->>M: ClassificationResult
    M->>V: Validate via MaintenanceComplaint
    V-->>M: Validated model
    M->>D: save_complaint(record)
    D->>D: INSERT parameterized row & commit (always closes connection)
    D-->>M: Inserted record ID
    M->>F: Write formatted JSON output
    M-->>U: Print Record ID & formatted JSON
```

## Module Responsibilities

| Module | Responsibility |
|--------|----------------|
| `main.py` | Loads optional `.env`, initializes DB and classifier backend, runs the 6-option CLI loop, orchestrates submission/querying, handles errors safely, and writes `outputs/sample_output.json`. |
| `models.py` | Defines strict Pydantic v2 models (`ComplaintInput`, `MaintenanceComplaint`), allowed `Literal` values (`Category`, `Priority`), UTC timestamp helper, and JSON serialization helper. |
| `classifier.py` | Implements independent `classify_category()` and `assign_priority()` rule engines, deterministic ambiguity handling, `ComplaintClassifier` ABC, `RuleBasedClassifier` default backend, and `PlaceholderLLMClassifier` stub. |
| `prompt.py` | Holds `SYSTEM_PROMPT`, `USER_PROMPT_TEMPLATE`, and `build_classification_prompt()` reserved for future LLM integration (unused by the baseline rule-based path). |
| `database.py` | Manages SQLite directory/table/index creation, safe connection closing via `@contextmanager`, parameterized CRUD/filter functions, `CHECK` constraints, and `DatabaseError` wrapping. |
| `tests/` | Automated pytest suite using isolated `tmp_path` databases (`test_models.py`, `test_classifier.py`, `test_database.py`). |
