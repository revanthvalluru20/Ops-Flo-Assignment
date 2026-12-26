# Production Improvements

This document outlines how the baseline **Task 1: Intelligent Maintenance Agent** can be evolved into a production-ready industrial maintenance triage system.

## 1. LLM-Based Classification (with Hybrid Safety Net)

The repository already decouples classification behind `ComplaintClassifier` (`classifier.py`) and defines structured instructions in `prompt.py`.

- **Upgrade path:** Implement a concrete provider subclass (e.g., OpenAI, Gemini, or Anthropic) using native structured-output / JSON schema enforcement validated through `MaintenanceComplaint`.
- **Hybrid routing:** Keep deterministic safety keyword rules as a fast pre-check or guardrail (ensuring hazards like `sparks`, `smoke`, `fire`, or `electrocution` are never downgraded by an LLM) and invoke the LLM for paraphrased, ambiguous, or multi-sentence complaints.
- **Resilience:** Add request timeouts, exponential backoff retries, circuit breakers, token/cost caps, and explicit fallback tagging (`classification_source="rule_fallback"`) when the LLM API is unavailable.
- **Multi-label support:** Allow complaints mentioning both a jammed conveyor and damaged wiring to emit structured sub-tickets rather than collapsing into a single `Unknown` label.

## 2. Migration from SQLite to PostgreSQL

- Replace `sqlite3` with PostgreSQL via **SQLAlchemy 2.0** (or `psycopg` v3) and connection pooling to support concurrent API workers and multiple factory sites.
- Manage schema evolution with **Alembic** migrations instead of `CREATE TABLE IF NOT EXISTS`.
- Extend schema with `asset_id`, `plant_id`, `reported_by`, `status`, `assigned_team`, `classification_source`, `confidence`, `explanation`, and `updated_at`.
- Enforce soft deletes, automated encrypted backups, and point-in-time recovery (PITR).

## 3. Authentication and Authorization

- Expose the service behind an authenticated API (e.g., FastAPI with OAuth 2.0 / OIDC / JWT tokens).
- Implement **Role-Based Access Control (RBAC)**:
  - `operator`: submit complaints and view own submissions.
  - `technician`: view assigned work orders, update status, and confirm final root-cause labels.
  - `supervisor` / `admin`: override priority/category, approve critical shutdowns, access plant-wide analytics, and manage rules/models.
- Store API keys and database credentials in a secrets manager (e.g., AWS Secrets Manager, GCP Secret Manager, or HashiCorp Vault) rather than local `.env` files.

## 4. Audit Logging

- Record an append-only audit trail for every complaint lifecycle event:
  - Raw input submission and sanitized version (handling PII if free text includes names/emails).
  - Classifier backend name, rule-set/prompt version, model version, raw scores/response, and latency.
  - Human overrides (who changed category/priority, previous vs. new value, timestamp, and reason).
  - Database mutations and export actions.
- Never log secrets, API keys, or authorization tokens.

## 5. Human-in-the-Loop Approval for Critical Decisions

- Route all `High`-priority complaints and `Unknown`-category complaints to a mandatory supervisor review queue before triggering automated equipment shutdowns, emergency dispatch, or costly spare-parts orders.
- Capture technician corrections (predicted vs. actual category/priority) as labeled feedback data to continuously improve prompts, rules, or fine-tuned models.
- Pair notifications with SLA timers (e.g., Slack/Teams/PagerDuty alerts for unacknowledged `High` safety hazards).

## 6. Monitoring, Observability, and Error Tracking

- Add structured JSON logging with correlation/request IDs across CLI/API, classifier, and database layers.
- Emit metrics (Prometheus / OpenTelemetry): submission volume, latency percentiles (`p50`/`p95`/`p99`), category/priority distribution, `Unknown` rate, ambiguity rate, LLM error/fallback rate, and database query duration.
- Integrate error tracking (e.g., Sentry) with alerting for elevated `DatabaseError` rates, validation failures, or sudden distribution shifts (`Unknown` spike indicating new equipment terminology or data drift).

## 7. Rigorous Classification Evaluation

- Build a versioned, human-annotated golden dataset (hundreds to thousands of anonymized historical maintenance tickets) covering normal cases, typos, multi-fault complaints, negations, and rare safety hazards.
- Track:
  - Per-class **precision, recall, and macro-F1** for categories.
  - **Safety recall** (false-negative rate on `High`-priority hazards — the highest-cost error in industrial operations).
  - Confusion matrices and calibration/ambiguity coverage (`Unknown` rate vs. accuracy on answered tickets).
- Run evaluation checks automatically in CI whenever rules, prompts, or model versions change, blocking regressions before deployment.
