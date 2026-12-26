# Intelligent Maintenance Agent (Task 1)

## Project Overview

The **Intelligent Maintenance Agent** is a modular Python CLI application built for **Task 1 (Agentic AI + SQL)** of the **OpsFlo AI Developer Intern Technical Assessment**.

It accepts natural-language industrial equipment maintenance complaints, classifies each complaint into a strict issue category, assigns a maintenance priority using an independent severity framework, validates the structured result with **Pydantic v2**, persists every processed complaint to **SQLite**, and writes the latest structured JSON output to disk.

> **Assessment Selection Note:** Per the OpsFlo Technical Assessment instructions, candidates must submit **two tasks** (one from Group 1 and one from Group 2). This project implements **Task 1 (Group 1)**; a Group 2 task (Task 4 or Task 5) should be added alongside it for the complete assessment submission.

> **Baseline Transparency:** No LLM API key is configured in this environment. The active engine is a transparent, deterministic **rule-based classifier** (`RuleBasedClassifier`), not an LLM. A modular `ComplaintClassifier` interface and `prompt.py` template are included so a real LLM provider can be plugged in later without rewriting the CLI, validation models, or database layer.

## Assessment Objective

Build a simplified maintenance complaint processing agent that:

1. Accepts a natural-language maintenance complaint.
2. Classifies it into exactly one category: `Electrical`, `Mechanical`, `Sensor`, or `Unknown`.
3. Assigns exactly one priority: `Low`, `Medium`, or `High`.
4. Returns valid structured JSON.
5. Stores every successfully processed complaint in an SQL database.

## Features

- Interactive terminal CLI with 6 operations:
  1. Submit a new maintenance complaint
  2. View all stored complaints
  3. Search complaints by ID
  4. Filter complaints by priority
  5. Filter complaints by category
  6. Exit
- Transparent weighted regex-based classification separated cleanly from priority rules.
- Safeguards against common misclassification pitfalls:
  - Bare `"motor"` does **not** automatically classify as `Electrical`.
  - Compound sensor terms (e.g., `"vibration sensor"`, `"voltage sensor"`, `"smoke detector"`) are masked so modifiers do not trigger competing categories or false `High`-priority alerts.
  - Sensor-only stoppage wording (e.g., `"temperature sensor stopped responding"`) maps to `Medium`, not equipment-downtime `High`.
  - Word-boundary regex matching prevents substring collisions (`"wire"` in `"wireless"`, `"arc"` in `"search"`, `"fuse"` in `"confuse"`).
  - Basic negation handling ignores negated hazard phrases (e.g., `"no smoke or sparks"`).
  - Deterministic ambiguity policy returns `Unknown` when evidence is insufficient or competing fault categories conflict.
- Strict **Pydantic v2** input and output validation (rejects empty/whitespace/punctuation-only inputs, wrong casing, extra fields, boolean IDs, and invalid timestamps).
- Safe **SQLite** persistence with `CHECK` constraints, indexes, parameterized SQL, explicit rollback/close context management, and automatic directory/table creation.
- Automatic JSON export of the latest submission to `outputs/sample_output.json`.
- Isolated **pytest** suite (50 tests) covering models, classification, priority, edge cases, SQL injection safety, and end-to-end persistence using temporary databases.
- LLM-ready abstract interface (`ComplaintClassifier`) and prompt templates (`prompt.py`) disabled by default.

## Technologies Used

- **Python 3.10+** (verified on Python 3.14.5)
- **Pydantic v2** (`pydantic>=2.7.0,<3.0.0`) — strict input/output schema validation
- **SQLite3** (Python standard library) — persistent local SQL storage
- **python-dotenv** (`python-dotenv>=1.0.0,<2.0.0`) — optional `.env` configuration loading
- **pytest** (`pytest>=8.0.0,<10.0.0`) — automated testing

## Project Structure

```text
intelligent-maintenance-agent/
|
|-- main.py                          # Interactive CLI entry point & orchestration
|-- classifier.py                    # Rule-based classifier, priority rules & provider ABC
|-- database.py                      # SQLite persistence layer & parameterized queries
|-- models.py                        # Pydantic v2 input/output validation models
|-- prompt.py                        # Reserved LLM system/user prompt templates
|-- requirements.txt                 # Minimal Python dependencies
|-- README.md                        # Setup, usage, methodology, and test guide
|-- .env.example                     # Example environment variables (no real secrets)
|-- .gitignore                       # Excludes .env, venvs, caches, and *.db artifacts
|
|-- database/
|   |-- .gitkeep                     # Keeps directory in Git while *.db is ignored
|   |-- maintenance.db               # Created automatically at runtime (gitignored)
|
|-- outputs/
|   |-- sample_output.json           # Latest submitted complaint JSON output
|   |-- sample_test_cases.json       # Actual classifier outputs for 12 test scenarios
|
|-- tests/
|   |-- test_classifier.py           # Category, priority, edge-case & backend tests
|   |-- test_database.py             # SQLite CRUD, filtering, safety & E2E tests
|   |-- test_models.py               # Pydantic v2 strict validation tests
|
|-- documentation/
    |-- assumptions.md               # Classification, priority, and system assumptions
    |-- tradeoffs.md                 # Engineering trade-offs and rationale
    |-- production_improvements.md   # Roadmap to production readiness
    |-- architecture.md              # Mermaid architecture & data-flow diagrams
```

## Prerequisites

- Python **3.10 or higher**
- `pip` (bundled with Python)
- Optional: Git (for version control)

No paid API service or external database server is required.

## Setup Instructions

### 1. Navigate to the project directory

```bash
cd intelligent-maintenance-agent
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Environment configuration

The application works out of the box with no `.env` file. If you want to configure environment variables explicitly, copy `.env.example` to `.env`:

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

```bash
# macOS / Linux
cp .env.example .env
```

`CLASSIFIER_BACKEND=rule_based` is the default. Setting `CLASSIFIER_BACKEND=llm` is reserved for a future provider integration and intentionally raises `LLMNotConfiguredError` until a concrete provider is implemented.

## How to Run the Application

```bash
python main.py
```

The CLI automatically creates `database/maintenance.db` and the `maintenance_complaints` table if they do not yet exist, then displays:

```text
=== Intelligent Maintenance Agent ===
1. Submit a new maintenance complaint
2. View all stored complaints
3. Search complaints by ID
4. Filter complaints by priority
5. Filter complaints by category
6. Exit
```

When you submit a complaint (Option `1`), the application:
1. Validates input via `ComplaintInput`.
2. Classifies the category and assigns priority independently via `classifier.py`.
3. Validates the structured output via `MaintenanceComplaint`.
4. Inserts the record into `maintenance_complaints` in SQLite.
5. Prints the formatted JSON with the assigned record `id`.
6. Writes the latest output to `outputs/sample_output.json`.

Filter prompts (Options `4` and `5`) accept case-insensitive user input for convenience (e.g., `high` or `Sensor`), while the underlying database functions and Pydantic models strictly enforce canonical casing.

## Sample Inputs and Outputs

All outputs below were generated directly by running `classifier.py` / `main.py` (see [outputs/sample_test_cases.json](outputs/sample_test_cases.json) for full scores and rationales across all 12 scenarios).

### Latest saved JSON (`outputs/sample_output.json`)

```json
{
  "id": 7,
  "complaint": "The pressure sensor readings are fluctuating.",
  "category": "Sensor",
  "priority": "Medium",
  "created_at": "2026-12-26T05:48:30Z",
  "explanation": "Category (Sensor): Matched Sensor signal(s): pressure sensor, readings are fluctuating (score=6). Priority (Medium): Moderate maintenance signal(s): sensor malfunction or unresponsive ('sensor readings are fluctuating')."
}
```

### Summary of Executed Test Scenarios

| # | Type | Complaint | Category | Priority |
|---|------|-----------|----------|----------|
| 1 | Normal | The electrical wiring is damaged and sparks are visible. | `Electrical` | `High` |
| 2 | Normal | The conveyor belt is producing unusual noise. | `Mechanical` | `Medium` |
| 3 | Normal | The temperature sensor is not displaying readings. | `Sensor` | `Medium` |
| 4 | Normal | The machine has stopped due to severe overheating. | `Unknown` | `High` |
| 5 | Edge | Something is wrong with the machine. | `Unknown` | `Low` |
| 6 | Normal | The bearing is vibrating excessively. | `Mechanical` | `Medium` |
| 7 | Normal | The pressure sensor readings are fluctuating. | `Sensor` | `Medium` |
| 8 | Edge | The motor is overheating and producing a burning smell. | `Unknown` | `High` |
| 9 | Edge | The conveyor belt is jammed and the electrical wiring is damaged. | `Unknown` | `High` |
| 10 | Edge | Minor rattling noise from the conveyor belt cover during startup. | `Mechanical` | `Low` |
| 11 | Edge | The vibration sensor is giving erratic readings. | `Sensor` | `Medium` |
| 12 | Edge | The temperature sensor stopped responding. | `Sensor` | `Medium` |

## Database Explanation

- **Engine:** SQLite (`sqlite3`, standard library)
- **File:** `database/maintenance.db` (path resolved relative to `database.py`, so it works regardless of the caller's working directory)
- **Table:** `maintenance_complaints`

| Column | Type | Constraints | Purpose |
|--------|------|-------------|---------|
| `id` | `INTEGER` | `PRIMARY KEY AUTOINCREMENT` | Unique sequential record ID |
| `complaint` | `TEXT` | `NOT NULL CHECK (length(trim(complaint)) > 0)` | Validated original complaint text |
| `category` | `TEXT` | `NOT NULL CHECK (category IN ('Electrical', 'Mechanical', 'Sensor', 'Unknown'))` | Classified category |
| `priority` | `TEXT` | `NOT NULL CHECK (priority IN ('Low', 'Medium', 'High'))` | Assigned priority |
| `created_at` | `DATETIME` | `NOT NULL` | UTC ISO-8601 creation timestamp |

Indexes `idx_maintenance_complaints_category` and `idx_maintenance_complaints_priority` accelerate filtering queries.

Implemented functions in `database.py`:

- `create_database(db_path)` — creates directory, DB file, table, and indexes idempotently.
- `save_complaint(record, db_path)` — inserts a validated `MaintenanceComplaint` using parameterized SQL and returns the new `id`.
- `get_all_complaints(db_path)` — retrieves all stored records ordered by ascending `id`.
- `get_complaint_by_id(complaint_id, db_path)` — retrieves a single record by positive integer ID or returns `None`.
- `get_complaints_by_priority(priority, db_path)` — strictly validates priority and returns matching records.
- `get_complaints_by_category(category, db_path)` — strictly validates category and returns matching records.

Every operation uses a custom `@contextmanager` (`_managed_connection`) that commits on success, rolls back on failure, wraps `sqlite3.Error` in `DatabaseError`, and **always closes** the SQLite connection (unlike Python's default `with sqlite3.connect(...)` block, which only handles transactions).

## Classification Methodology

`classify_category(complaint)` in `classifier.py` uses deterministic weighted regex scoring:

1. **Normalization & safe masking:** Lowercases and collapses whitespace, then masks non-hazard compound phrases (`spark plug`, `smoke detector`, `fire alarm`, `shock absorber`, `electrical noise`).
2. **Compound sensor masking:** Matches qualified sensor terms (e.g., `temperature sensor`, `pressure sensor`, `vibration sensor`, `oil level sensor`, `voltage sensor`) first with weight `3`, and masks those character spans globally so modifiers never double-count into `Mechanical` or `Electrical`.
3. **Weighted domain matching:** Scans pre-compiled word-boundary regexes for `Electrical`, `Mechanical`, and `Sensor` using per-category span masks (preventing double-counting overlapping phrases like `"conveyor belt"` + `"belt"`). Bare `"motor"` is intentionally excluded from `Electrical`.
4. **Evidence threshold & ambiguity policy:**
   - Minimum score `MIN_CATEGORY_SCORE = 2`. If the top score is `< 2`, return `Unknown`.
   - If a runner-up category also scores `>= 2` and `runner_up_score / top_score > 0.5` (`AMBIGUITY_RATIO_THRESHOLD`), return `Unknown` rather than guessing between competing fault types.
   - Otherwise, select the single dominant category deterministically (sorted by `(-score, category_name)`).

## Priority Methodology

`assign_priority(complaint)` is completely decoupled from category classification and evaluates severity in strict precedence order:

1. **High:** Equipment stopped / major downtime (with sensor-only phrases like `"sensor stopped responding"` masked out), serious overheating, smoke/fire/electrical hazards (including damaged wiring and sparks), or dangerous operating conditions. Always takes precedence over `"minor"` qualifiers.
2. **Low override:** Explicit minor, cosmetic, routine, scheduled, preventive, or no-impact phrasing for ordinary symptoms (e.g., `"minor rattling noise"`, `"routine calibration check"`) when no `High` hazard is present.
3. **Medium:** Reduced efficiency/output, unusual vibration or persistent noise, sensor malfunction/unresponsive/erratic readings, non-emergency leaks, voltage drops, or faults needing maintenance without immediate safety risk.
4. **Low (default):** Complaints with no safety, downtime, efficiency, vibration, noise, or sensor-malfunction indicators (e.g., `"Something is wrong with the machine."`).

## How to Execute Tests

From inside `intelligent-maintenance-agent/`:

```bash
python -m pytest -v
```

All tests use pytest's `tmp_path` fixture for isolated temporary SQLite databases and output files, so running tests never modifies `database/maintenance.db` or `outputs/sample_output.json`.

Latest verified run: **50 passed, 0 failed**.

## Known Limitations

- Rule-based classification cannot interpret novel phrasing, typos, slang, sarcasm, non-English complaints, or complex causal relationships (e.g., `"power loss caused the conveyor belt to stop and the sensor to go blank"`).
- Ambiguous multi-fault complaints return `Unknown` instead of producing multi-label tickets or splitting one complaint into multiple work orders.
- SQLite is single-node and unsuitable for high-concurrency multi-user production writes.
- No authentication, authorization, audit log table, or web/REST API layer is included in this CLI assessment baseline.
- `explanation` is computed at classification time and included in submission output and `outputs/sample_output.json`, while the SQLite table stores strictly the 5 required columns (`id`, `complaint`, `category`, `priority`, `created_at`).
- See [documentation/assumptions.md](documentation/assumptions.md), [documentation/tradeoffs.md](documentation/tradeoffs.md), [documentation/production_improvements.md](documentation/production_improvements.md), and [documentation/architecture.md](documentation/architecture.md) for deeper technical details.
