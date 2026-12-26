# Assumptions

This document records the explicit assumptions made while implementing **Task 1: Intelligent Maintenance Agent**.

## 1. Classification Assumptions

- **Single primary label:** Each complaint maps to exactly one of four predefined categories: `Electrical`, `Mechanical`, `Sensor`, or `Unknown`.
- **No bare `"motor"` bias:** Industrial motors fail electrically, mechanically (bearings/shafts), or via attached sensors. Bare `"motor"` is intentionally excluded from `Electrical` rules so complaints like `"The motor is overheating and producing a burning smell."` return `Unknown` rather than guessing `Electrical`.
- **Compound sensor precedence:** When a modifier describes a sensor (e.g., `"vibration sensor"`, `"voltage sensor"`, `"oil level sensor"`, `"smoke detector"`), the sensor noun is assumed to be the subject being reported unless separate independent fault evidence appears elsewhere in the sentence.
- **Word-boundary matching:** Substring matches are restricted with regex word boundaries (`\b...\b`) so unrelated words (`"wireless"`, `"search"`, `"confuse"`) never match domain terms (`"wire"`, `"arc"`, `"fuse"`).
- **Minimum evidence threshold (`MIN_CATEGORY_SCORE = 2`):** Weak single cues (e.g., bare `"noise"`, `"loose"`, `"buzzing"`, `"reading"`) score `1` and are insufficient by themselves to assign a domain category. This prevents forced guesses on vague complaints.
- **Ambiguity policy (`AMBIGUITY_RATIO_THRESHOLD = 0.5`):** When two or more categories both score `>= 2` and `runner_up_score / top_score > 0.5`, the complaint is treated as genuinely ambiguous or multi-fault and classified as `Unknown` rather than arbitrarily picking one category.
- **Negation window:** Simple preceding negation phrases within 32 characters (e.g., `"no smoke or sparks"`, `"not overheating"`) suppress positive hazard/symptom rules, while negative fault descriptions (`"no power"`, `"not displaying readings"`, `"not responding"`) are explicitly preserved.
- **Language scope:** Input complaints are assumed to be short, single-issue or short multi-clause English descriptions (1 to 2,000 characters).

## 2. Priority Assumptions

- **Independent evaluation:** Priority rules run separately from category rules so a complaint with category `Unknown` (e.g., `"The machine has stopped due to severe overheating."`) still receives `High` priority when safety or downtime signals exist.
- **Safety and downtime precedence:** `High` priority rules are evaluated first and always override `Low` qualifiers (e.g., `"Minor smoke near the power supply"` is still `High`).
- **Sensor stoppage vs. equipment stoppage:** Phrases indicating that only a sensor/display/gauge stopped working or responding are masked before checking `High`-priority equipment-downtime rules, assuming an isolated sensor readout failure is `Medium` unless the machine itself has stopped or poses a hazard.
- **Excessive vibration without danger/stoppage:** `"The bearing is vibrating excessively."` is classified as `Medium` because vibration without smoke, fire, overheating, safety danger, or stoppage indicates urgent maintenance rather than immediate emergency shutdown.
- **Minor qualifiers for ordinary symptoms:** Explicit qualifiers such as `"minor"`, `"slight"`, `"routine"`, `"scheduled"`, `"cosmetic"`, or `"no production impact"` assign `Low` priority when paired with ordinary symptoms (noise, rattling, wear, seepage, calibration checks) and no `High` hazard exists. Generic `"minor issue"` is excluded from this override so `"Minor issue with the sensor: not displaying readings"` remains `Medium`.
- **Default for unspecified complaints:** A vague complaint containing zero safety, downtime, efficiency, vibration, noise, or sensor-malfunction indicators (e.g., `"Something is wrong with the machine."`) defaults to `Low` pending human triage, rather than escalating without evidence.

## 3. Data & Operational Assumptions

- **SQLite suffices for local demonstration:** A single-file local database (`database/maintenance.db`) meets the assessment requirement without requiring PostgreSQL installation or credentials.
- **Core schema:** The `maintenance_complaints` table stores the 5 required columns (`id`, `complaint`, `category`, `priority`, `created_at`). Human-readable classification `explanation` is returned upon submission and saved to `outputs/sample_output.json`, not duplicated as an extra database column.
- **UTC timestamps:** Record creation times are stored as UTC ISO-8601 strings (`YYYY-MM-DDTHH:MM:SSZ`) for unambiguous timezone ordering.
- **No external API dependency:** The baseline operates strictly offline with deterministic rule-based classification because no LLM API key is configured.
- **Canonical casing in storage:** Database filters and Pydantic models enforce exact case (`Electrical`, `Mechanical`, `Sensor`, `Unknown`, `Low`, `Medium`, `High`). The CLI layer normalizes user filter input for ergonomics before invoking strict DB queries.
- **Git hygiene:** `.env`, virtual environments, cache directories, and runtime SQLite files (`database/*.db*`) are excluded from version control via `.gitignore`.
