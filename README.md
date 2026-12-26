# OpsFlo AI Developer Intern Technical Assessment

This repository contains my completed submissions for two required tasks from the **OpsFlo AI Developer Intern Technical Assessment** — one from **Group 1** and one from **Group 2**:

- **Group 1 — [Task 1: Intelligent Maintenance Agent](intelligent-maintenance-agent/README.md)** (`intelligent-maintenance-agent/`)
- **Group 2 — [Task 4: Maintenance RAG Assistant](rag-maintenance-assistant/README.md)** (`rag-maintenance-assistant/`)

Each project is self-contained with its own source modules, configuration template, automated `pytest` suite, sample artifacts, and technical documentation (`architecture.md`, `assumptions.md`, `tradeoffs.md`, and `production_improvements.md`).

---

## Repository Structure

```text
Ops-Flo-Assignment/
|
|-- README.md                               # Root overview (this file)
|-- .gitignore                              # Root ignore rules for secrets & runtime artifacts
|
|-- intelligent-maintenance-agent/          # Task 1 (Group 1): Agentic AI + SQL
|   |-- main.py                             # Interactive 6-option CLI
|   |-- classifier.py                       # Rule-based classifier & priority engine + ABC
|   |-- database.py                         # SQLite persistence layer (parameterized SQL)
|   |-- models.py                           # Strict Pydantic v2 validation models
|   |-- prompt.py                           # Reserved LLM prompt template
|   |-- requirements.txt
|   |-- .env.example
|   |-- .gitignore
|   |-- README.md
|   |-- database/                           # SQLite runtime DB (gitignored)
|   |-- outputs/                            # sample_output.json & sample_test_cases.json
|   |-- tests/                              # 50 automated pytest tests
|   |-- documentation/                      # architecture, assumptions, tradeoffs, improvements
|
|-- rag-maintenance-assistant/              # Task 4 (Group 2): RAG Assistant
    |-- main.py                             # Interactive 6-option CLI
    |-- config.py                           # Project-relative paths & dotenv_values settings
    |-- ingestion.py                        # PDF (PyMuPDF) & TXT ingestion + error reporting
    |-- chunking.py                         # Sentence-aware overlapping token chunking
    |-- embeddings.py                       # Local SentenceTransformer embeddings (cache-first)
    |-- vector_store.py                     # Persistent ChromaDB wrapper
    |-- retriever.py                        # Query embedding + cosine distance filtering
    |-- prompts.py                          # Grounded system prompt + injection sanitization
    |-- llm_client.py                       # Groq OpenAI-compatible SDK client
    |-- rag_pipeline.py                     # End-to-end RAG orchestration & JSONL logging
    |-- models.py                           # Pydantic v2 pipeline schemas
    |-- requirements.txt
    |-- .env.example
    |-- .gitignore
    |-- README.md
    |-- data/documents/                     # Sample PDF & TXT demonstration guides
    |-- vector_db/                          # ChromaDB runtime storage (gitignored)
    |-- logs/                               # JSONL query logs (gitignored)
    |-- outputs/                            # Runtime latest output JSON (gitignored)
    |-- tests/                              # 29 automated pytest tests
    |-- documentation/                      # architecture, assumptions, tradeoffs, improvements
```

---

## Task 1 — Intelligent Maintenance Agent (`intelligent-maintenance-agent/`)

### Overview
A modular Python CLI application that processes natural-language industrial equipment maintenance complaints, classifies each issue into exactly one category (`Electrical`, `Mechanical`, `Sensor`, or `Unknown`), assigns an independent priority (`Low`, `Medium`, or `High`), validates structured JSON via **Pydantic v2**, and persists records in **SQLite** (`maintenance_complaints`).

### Architecture
```text
User Input -> ComplaintInput (Pydantic v2)
           -> RuleBasedClassifier
                |-- classify_category()  [weighted regex + masking + ambiguity policy]
                |-- assign_priority()    [safety/downtime precedence]
           -> MaintenanceComplaint (Pydantic v2)
           -> SQLite (database/maintenance.db, parameterized SQL)
           -> Formatted JSON + outputs/sample_output.json
```

### Technologies
- Python 3.10+ (verified on Python 3.14.5)
- Pydantic v2 (`pydantic>=2.7.0,<3.0.0`)
- SQLite (`sqlite3`, standard library)
- `python-dotenv`
- `pytest`

### Key Design Highlights
- **Transparent rule-based baseline** (no LLM API key required) behind an abstract `ComplaintClassifier` interface with reserved `prompt.py` and disabled-by-default `PlaceholderLLMClassifier`.
- **Classification safeguards:** bare `"motor"` never defaults to `Electrical`; compound sensor phrases (e.g., `"vibration sensor"`, `"voltage sensor"`, `"smoke detector"`) are masked so modifiers never distort competing categories or trigger false `High` hazards; sensor-only stoppage maps to `Medium`; ambiguous multi-fault complaints return `Unknown` (`MIN_CATEGORY_SCORE = 2`, `AMBIGUITY_RATIO_THRESHOLD = 0.5`).
- **Database safety:** `CHECK` constraints, category/priority indexes, parameterized SQL, automatic directory/table creation, and a context manager that commits/rolls back and always closes connections.

See [intelligent-maintenance-agent/README.md](intelligent-maintenance-agent/README.md) and [intelligent-maintenance-agent/documentation/](intelligent-maintenance-agent/documentation/) for full details.

---

## Task 4 — Maintenance RAG Assistant (`rag-maintenance-assistant/`)

### Overview
A production-conscious **Retrieval-Augmented Generation (RAG)** CLI application over industrial maintenance documentation using local embeddings, persistent ChromaDB vector storage, grounded prompt-injection-hardened prompts, and real **Groq** LLM inference via the OpenAI Python SDK.

### Architecture
```text
Stage 1 — Ingestion:
  data/documents/ (PDF/TXT)
    -> ingestion.py (PyMuPDF + UTF-8 + validation + SHA-256 dedup)
    -> chunking.py (~500 tokens, ~100 overlap, deterministic IDs)
    -> embeddings.py (local all-MiniLM-L6-v2, 384-d normalized)
    -> vector_store.py (persistent ChromaDB: maintenance_documents, cosine)

Stage 2 — Question Answering:
  Question -> QuestionInput validation
           -> local query embedding (same all-MiniLM-L6-v2 model)
           -> retriever.py (top_k=4, max_cosine_distance=0.65)
           -> [0 accepted chunks] insufficient_context (Groq NOT called)
           -> prompts.py (system prompt + sanitized <document_context> tags)
           -> llm_client.py (OpenAI SDK -> Groq openai/gpt-oss-20b)
           -> grounded answer + citations + logs/query_logs.jsonl
```

### Technologies
- Python 3.10+ (verified on Python 3.14.5)
- **Groq API** via **OpenAI Python SDK** (`openai>=1.40.0,<3.0.0`), model `openai/gpt-oss-20b`
- **Sentence Transformers** (`sentence-transformers/all-MiniLM-L6-v2`, local 384-d embeddings)
- **ChromaDB** (`chromadb>=0.5.0,<2.0.0`, persistent local vector store)
- **PyMuPDF** (`pymupdf>=1.24.0,<2.0.0`)
- Pydantic v2, `python-dotenv`, `pytest`

### Key Design Highlights
- **Real RAG & honest failures:** Never fabricates answers when `GROQ_API_KEY` is missing/invalid or when the API fails; skips Groq completely (`insufficient_context`) when no chunk meets `distance <= 0.65`.
- **Safe `.env` handling:** `config.py` resolves `.env` explicitly relative to `BASE_DIR` using `dotenv_values()` (no global `os.environ` pollution; stale empty/placeholder shell vars never shadow a valid `.env` key). Never prints or logs secrets.
- **Included demonstration corpus:** `motor_maintenance.pdf` (4 pages -> 4 chunks), `conveyor_maintenance.pdf` (4 pages -> 5 chunks), and `preventive_maintenance.txt` (4 chunks) — **3 documents, 13 chunks** after ingestion, clearly labeled as demonstration/reference material without invented OEM limits.

See [rag-maintenance-assistant/README.md](rag-maintenance-assistant/README.md) and [rag-maintenance-assistant/documentation/](rag-maintenance-assistant/documentation/) for full details.

---

## Setup & Execution Instructions

### Prerequisites
- Python **3.10+** (verified on Python 3.14.5)
- `pip`
- A **Groq API key** (required only for live LLM generation in **Task 4**)

### Running Task 1 — Intelligent Maintenance Agent

```powershell
cd intelligent-maintenance-agent
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

*(macOS/Linux: `source venv/bin/activate`)*

### Running Task 4 — Maintenance RAG Assistant

```powershell
cd rag-maintenance-assistant
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY=<your_groq_api_key>

python main.py
```

1. Select option **`1`** (`Ingest maintenance documents`) on first run to populate local `vector_db/` (downloads `all-MiniLM-L6-v2` ~90 MB once and caches it locally).
2. Select option **`2`** (`Ask a maintenance question`) to run grounded retrieval and Groq inference with citations.

---

## Testing & Verification Results

| Project | Command | Verified Result | Notes |
|---------|---------|-----------------|-------|
| **Task 1** | `cd intelligent-maintenance-agent; python -m pytest -v` | **50 passed, 0 failed** | Isolated `tmp_path` SQLite DBs; 1 upstream `anyio` warning for pytest 10 |
| **Task 4** | `cd rag-maintenance-assistant; venv\Scripts\python.exe -m pytest -v` | **29 passed, 0 failed** | Mocked Groq (zero API credits used), isolated ChromaDB, real cached `all-MiniLM-L6-v2`; 1 upstream `chromadb` Python 3.16 deprecation warning |

### Verified Live Task 4 RAG Behavior
- **In-domain (`"What causes industrial motor overheating and how should it be checked?"`):** Retrieved 4 chunks from `motor_maintenance.pdf` (closest `distance=0.2338`, `similarity=0.7662`), called live Groq (`openai/gpt-oss-20b`), generated a grounded answer citing `motor_maintenance.pdf` Page 1, and logged `llm_status="answered"` with zero secret leakage.
- **Out-of-domain (`"Who invented the steam locomotive?"`):** Filtered out all 4 candidates above `0.65` (closest rejected `distance=0.8449`), logged `llm_status="skipped_insufficient_context"`, and returned the insufficient-context message without calling Groq.

---

## Important Implementation Decisions & Limitations

- **Task 1 uses a rule-based baseline** (no LLM API key required) rather than pretending heuristics are AI. It handles synonyms, negation, compound sensor terms, and ambiguity deterministically, but cannot understand arbitrary typos, sarcasm, non-English complaints, or deep causal phrasing until a concrete provider is plugged into `ComplaintClassifier`.
- **Task 4 uses local embeddings + ChromaDB** to avoid paid embedding APIs and keep documents private locally; however, dense cosine search alone can underperform on exact error codes/part numbers (hybrid BM25 + reranking recommended for production).
- **Scanned/image-only PDFs** are detected and flagged with `requires_ocr=True` rather than fabricating extracted text.
- **Sample documents** in Task 4 are demonstration/reference material and intentionally omit manufacturer-specific numerical limits or site-specific LOTO specs.
- **Local persistence only:** SQLite (Task 1) and local persistent ChromaDB (Task 4) are single-node stores suitable for local demonstration; production deployments should migrate to PostgreSQL / `pgvector` (or a managed vector DB) with authentication, RBAC, audit logging, and human review of safety-critical maintenance guidance.
- **Secrets & runtime artifacts excluded:** `.env`, virtual environments, caches, runtime SQLite `.db` files, ChromaDB `vector_db/` contents, and Task 4 runtime logs/outputs are excluded via `.gitignore`.
