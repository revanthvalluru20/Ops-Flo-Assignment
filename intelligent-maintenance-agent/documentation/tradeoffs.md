# Engineering Trade-offs

This document explains the major design decisions made for **Task 1: Intelligent Maintenance Agent** and the trade-offs considered.

## Summary Matrix

| Decision | Selected Approach | Alternative Considered | Rationale |
|----------|-------------------|------------------------|-----------|
| Database | SQLite (`sqlite3`) | PostgreSQL | Zero-setup, single-file, stdlib support; ideal for local assessment |
| Classification | Deterministic rule-based baseline | Live LLM API | No API key configured; transparent, reproducible, offline-safe |
| Validation | Pydantic v2 (`Literal`, `ConfigDict`) | Manual `if/else` dict checks | Declarative strict validation, JSON serialization, future LLM schema reuse |
| Ambiguous inputs | Return `Unknown` | Force best-guess category | Avoids misleading maintenance routing and quantifies uncertainty |
| Priority engine | Separate rule evaluator | Coupled category+priority rules | Ensures `Unknown` complaints still escalate on safety/downtime hazards |

## 1. Why SQLite Instead of PostgreSQL

- **Chosen:** Python's built-in `sqlite3` library writing to `database/maintenance.db`.
- **Advantages:**
  - Zero external server installation, credentials, or Docker setup required for reviewers.
  - Full ACID transactions, `CHECK` constraints, indexes, and parameterized SQL queries.
  - Persistent across restarts and trivial to isolate in pytest using `tmp_path`.
- **Trade-offs / Downsides:**
  - Limited concurrent write throughput (database-level write locking).
  - No native network access, role-based DB users, or managed high availability.
  - Requires migration to PostgreSQL for multi-worker or multi-plant production deployments.

## 2. Why Rule-Based Classification Instead of an LLM API

- **Chosen:** A transparent, weighted regex baseline (`RuleBasedClassifier`) behind an abstract `ComplaintClassifier` interface, with `prompt.py` prepared for future LLM integration.
- **Advantages:**
  - Works completely offline with **zero API cost** and no secret management burden.
  - 100% deterministic, repeatable outputs across test runs and code reviews.
  - Sub-millisecond latency per complaint.
  - Fully auditable decisions (every output cites exact matched signals and category scores).
  - Never pretends a heuristic engine is an LLM.
- **Trade-offs / Downsides:**
  - Lower recall on paraphrases, typos, jargon, abbreviations, or indirect symptoms not listed in rule tables.
  - Weak causal understanding (cannot determine which fault is root cause vs. secondary effect in complex narratives).
  - Higher manual maintenance cost as equipment taxonomy grows.

## 3. Advantages and Disadvantages of Keyword/Regex Classification

### Advantages
- **Transparency & debuggability:** Easy to trace why a complaint received a label (`category_scores` + `matched_signals`).
- **Predictable safety gates:** Critical keywords (`sparks`, `smoke`, `fire`, `overheating`, `stopped`) guarantee deterministic escalation.
- **Zero hallucination risk:** Output strictly conforms to the allowed domain vocabulary and never fabricates facts.

### Disadvantages
- **Vocabulary brittleness:** Novel wording (e.g., `"belt looks chewed up"` or `"thermocouple readout froze at 40C"`) fails unless patterns cover synonyms.
- **Context blindness:** Negation, sarcasm, historical comparisons (`"yesterday it was sparking, today it is repaired"`), and complex multi-sentence timelines require deeper NLP.
- **Rule interaction complexity:** As rules expand, masking and precedence rules (such as compound sensor modifiers or `"sensor stopped responding"`) require careful regression testing.

## 4. Why Pydantic v2 for Validation

- **Chosen:** Strict Pydantic v2 models (`ComplaintInput` and `MaintenanceComplaint`) with `Literal` types, `extra="forbid"`, and custom validators.
- **Advantages:**
  - Single source of truth for schema constraints, runtime checks, and JSON serialization.
  - Automatically catches invalid categories, wrong casing (`"high"` vs `"High"`), empty/whitespace/punctuation-only text, boolean IDs, unexpected fields, and malformed timestamps.
  - Directly reusable for structured-output validation when integrating an LLM provider (preventing invalid or hallucinated LLM fields from entering SQLite).
- **Trade-offs / Downsides:**
  - Adds one lightweight third-party dependency (`pydantic`) compared to standard-library `dataclasses` + manual checks.
  - Strict validation is slightly more verbose to handle in CLI prompts, though cleaner error messages offset this.

## 5. Returning `Unknown` on Ambiguity vs. Forced Guessing

- **Chosen:** Return `Unknown` whenever evidence is below threshold (`< 2`) or competing categories are too close (`runner_up / top > 0.5`).
- **Advantages:** Prevents dispatching the wrong technician (e.g., sending an electrician for a bearing failure or ignoring an electrical hazard masked by a conveyor mention).
- **Trade-offs / Downsides:** Increases the share of tickets requiring manual triage, especially on vague or multi-fault complaints. In production, this is acceptable (and desirable) when paired with human-in-the-loop review and optional multi-label tagging.
