# Maintenance RAG Assistant (Task 4)

## Project Overview

The **Maintenance RAG Assistant** is a modular, production-conscious Python CLI application built for **Task 4: Retrieval-Based AI Assistant (RAG Basics)** of the **OpsFlo AI Developer Intern Technical Assessment**.

It implements a real end-to-end **Retrieval-Augmented Generation (RAG)** pipeline:

1. Extracts page-level text and metadata from PDFs (PyMuPDF) and UTF-8 TXT files.
2. Splits documents into overlapping sentence-aligned chunks (~500 tokens, ~100 overlap) with deterministic SHA-256-suffixed IDs.
3. Generates normalized 384-dimensional embeddings locally via **Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`)** — zero paid embedding API calls.
4. Persists vectors and metadata in **ChromaDB** (`maintenance_documents` collection, cosine distance).
5. Filters retrieved chunks using a configurable relevance threshold (`MAX_COSINE_DISTANCE`).
6. Sends strictly grounded, prompt-injection-hardened prompts to **Groq** through the **OpenAI Python SDK** (`openai/gpt-oss-20b`).
7. Displays source filenames, page numbers, distances, similarities, excerpts, citations, and records structured JSONL query logs under `logs/`.

> **Task Independence:** This project lives exclusively in `rag-maintenance-assistant/` and is completely independent from Task 1 (`intelligent-maintenance-agent/`).

> **Live Groq Verification Status:** End-to-end RAG inference against the live Groq API (`openai/gpt-oss-20b`) succeeded using the configured `.env` key, grounded answers cite retrieved sources (`motor_maintenance.pdf`, Page 1), out-of-domain questions are rejected without calling Groq, and all **29 automated pytest tests** pass. No secret values are ever printed or logged.

## Assessment Objective

Build a retrieval-augmented AI assistant that:

1. Uses a small set of maintenance-related documents.
2. Implements document chunking with preserved metadata.
3. Generates vector embeddings for document chunks and queries.
4. Stores embeddings in a persistent vector database.
5. Retrieves relevant chunks based on the user's question.
6. Calls an LLM grounded strictly in retrieved context.
7. Displays and logs retrieved chunks, distances/scores, and source citations.

## Architecture

See [documentation/architecture.md](documentation/architecture.md) for the full Mermaid flowchart and sequence diagram.

```text
Stage 1 (Offline Ingestion):
data/documents/ (PDF/TXT)
  -> ingestion.py (PyMuPDF + UTF-8 + validation + SHA-256 dedup)
  -> chunking.py (~500 tokens, ~100 overlap, deterministic chunk IDs)
  -> embeddings.py (local all-MiniLM-L6-v2, 384-d normalized vectors)
  -> vector_store.py (persistent ChromaDB: maintenance_documents, cosine)

Stage 2 (Online Question Answering):
Question -> QuestionInput validation
         -> local query embedding (same all-MiniLM-L6-v2 model)
         -> ChromaDB similarity search (top_k, distance <= MAX_COSINE_DISTANCE)
         -> [If 0 accepted chunks] return insufficient_context (Groq NOT called)
         -> prompts.py (system prompt + <document_context> injection hardening)
         -> llm_client.py (OpenAI SDK -> Groq https://api.groq.com/openai/v1)
         -> grounded answer + citations + logs/query_logs.jsonl
```

## Technologies Used

- **Python 3.10+** (verified on Python 3.14.5)
- **Groq API** via **OpenAI Python SDK** (`openai>=1.40.0,<3.0.0`), default model `openai/gpt-oss-20b`
- **Sentence Transformers** (`sentence-transformers>=3.0.0,<6.0.0`), model `sentence-transformers/all-MiniLM-L6-v2` (384-d, local)
- **ChromaDB** (`chromadb>=0.5.0,<2.0.0`), persistent local vector storage
- **PyMuPDF** (`pymupdf>=1.24.0,<2.0.0`), imported via `import pymupdf`
- **Pydantic v2** (`pydantic>=2.7.0,<3.0.0`)
- **python-dotenv** (`python-dotenv>=1.0.0,<2.0.0`)
- **pytest** (`pytest>=8.0.0,<10.0.0`)

## Project Structure

```text
rag-maintenance-assistant/
|
|-- main.py                         # Interactive 6-option terminal CLI
|-- config.py                       # Project-relative paths & validated .env Settings
|-- ingestion.py                    # PDF/TXT extraction, error reporting & dedup
|-- chunking.py                     # Sentence-aware overlapping token chunking
|-- embeddings.py                   # Local SentenceTransformer wrapper (cache-first)
|-- vector_store.py                 # Persistent ChromaDB collection manager
|-- retriever.py                    # Query validation, search & distance thresholding
|-- llm_client.py                   # Groq OpenAI-compatible SDK client & typed errors
|-- prompts.py                      # Grounding prompt & prompt-injection sanitization
|-- rag_pipeline.py                 # Full RAG orchestration & JSONL query logging
|-- models.py                       # Pydantic v2 schemas for pipeline stages
|-- requirements.txt                # Dependencies
|-- .env.example                    # Placeholder environment configuration
|-- .gitignore                      # Excludes .env, venv, caches, logs, outputs, vector_db
|-- README.md                       # Complete setup, usage & technical documentation
|
|-- data/
|   |-- documents/
|       |-- motor_maintenance.pdf       # 4-page demonstration guide (motors)
|       |-- conveyor_maintenance.pdf    # 4-page demonstration guide (conveyors)
|       |-- preventive_maintenance.txt  # General PM demonstration guide
|
|-- vector_db/                      # Persistent ChromaDB storage (gitignored)
|-- logs/                           # Structured JSONL query logs (gitignored)
|-- outputs/                        # Latest RAG output JSON (gitignored)
|
|-- tests/
|   |-- test_config.py
|   |-- test_ingestion.py
|   |-- test_chunking.py
|   |-- test_embeddings.py
|   |-- test_vector_store.py
|   |-- test_retriever.py
|   |-- test_llm_client.py
|   |-- test_rag_pipeline.py
|
|-- documentation/
    |-- architecture.md
    |-- assumptions.md
    |-- tradeoffs.md
    |-- production_improvements.md
```

## Windows Installation Instructions

### 1. Open PowerShell in the Task 4 directory

```powershell
cd rag-maintenance-assistant
```

### 2. Create and activate a virtual environment

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

*(Command Prompt alternative: `venv\Scripts\activate.bat`)*

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

> **Model Download & Memory Note:** On first run, `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) is downloaded once into the local Hugging Face cache (`%USERPROFILE%\.cache\huggingface\hub`). Subsequent runs load with `local_files_only=True` first to avoid repeated network checks. Expect ~1–2 GB of available RAM during PyTorch/embedding inference.

## Groq API Configuration

1. Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

2. Add your Groq API key to `.env` (never commit `.env` or share keys):

```env
GROQ_API_KEY=your_real_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_TIMEOUT_SECONDS=30
GROQ_MAX_TOKENS=1024
```

### Environment Variables Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *(required for generation)* | Groq API key (never logged or printed) |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Configurable Groq chat model |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | Groq OpenAI-compatible base URL |
| `GROQ_TIMEOUT_SECONDS` | `30` | HTTP request timeout |
| `GROQ_MAX_TOKENS` | `1024` | Max response tokens (64–8192) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local Sentence Transformers model |
| `CHUNK_SIZE_TOKENS` | `500` | Approximate target chunk size |
| `CHUNK_OVERLAP_TOKENS` | `100` | Approximate overlap between consecutive chunks |
| `CHROMA_COLLECTION_NAME` | `maintenance_documents` | Persistent ChromaDB collection name |
| `TOP_K` | `4` | Candidate chunks retrieved per question |
| `MAX_COSINE_DISTANCE` | `0.65` | Relevance cutoff (`distance <= 0.65`, i.e., similarity `>= 0.35`) |

## Running the CLI

```powershell
venv\Scripts\python.exe main.py
```

Menu options:

```text
1. Ingest maintenance documents
2. Ask a maintenance question
3. View available documents
4. View vector database statistics
5. View recent query logs
6. Exit
```

All paths resolve relative to `rag-maintenance-assistant/` via `config.py`, so `python rag-maintenance-assistant/main.py` also works from the parent folder.

## Document Ingestion Results (Verified Run)

Running Option `1` against `data/documents/` produced:

- `conveyor_maintenance.pdf` — `4` pages -> `5` chunks (`id=conveyor_maintenance_6fbda06bc0`, `status=ingested`)
- `motor_maintenance.pdf` — `4` pages -> `4` chunks (`id=motor_maintenance_b7ff0297ae`, `status=ingested`)
- `preventive_maintenance.txt` — `1` text file -> `4` chunks (`id=preventive_maintenance_1dad26db18`, `status=ingested`)
- **Total stored in ChromaDB (`maintenance_documents`):** `3` documents, `13` chunks, `0` failures.
- Re-running ingestion without modifying files skips all 3 documents (`status=skipped_unchanged`, `0` duplicate chunks added).

Error cases explicitly handled by `ingestion.py`:
- Empty PDFs (0 bytes or 0 pages)
- Corrupted or encrypted PDFs
- Scanned/image-only PDFs (no extractable text — flagged with `requires_ocr=True` and OCR explanation)
- Empty or invalid-encoding TXT files
- Unsupported extensions (anything outside `.pdf`, `.txt`)
- Duplicate file content (SHA-256 content hash check)

## Sample Questions and Verified Retrieval Outputs

| Question | Accepted Chunks (`<= 0.65`) | Top Match (File, Page) | Cosine Distance | Cosine Similarity |
|----------|-----------------------------|------------------------|-----------------|-------------------|
| What causes industrial motor overheating and how should it be checked? | 4 | `motor_maintenance.pdf`, Page 1 | `0.2338` | `0.7662` |
| What are the signs of conveyor belt misalignment? | 4 | `conveyor_maintenance.pdf`, Page 1 | `0.3057` | `0.6943` |
| How should preventive maintenance faults be documented and reported? | 4 | `preventive_maintenance.txt`, N/A | `0.2485` | `0.7515` |
| What causes unusual vibration in a conveyor system? | 4 | `conveyor_maintenance.pdf`, Page 2 | `0.4914` | `0.5086` |
| Who invented the steam locomotive in the nineteenth century? | 0 (4 filtered) | *(rejected)* | `0.8319` | `0.1681` |
| What is the best recipe for chocolate chip cookies? | 0 (4 filtered) | *(rejected)* | `0.9757` | `0.0243` |

### Verified Out-of-Domain CLI Output (`insufficient_context`)

```text
Question: What is the best recipe for chocolate chip cookies?
Status: insufficient_context
Retrieved chunks (accepted): 0
Filtered out above distance threshold (0.65): 4 (closest rejected distance=0.9757)

--- Answer (openai/gpt-oss-20b) ---
The available maintenance documents do not contain sufficient relevant information to answer this question.
```

*(Groq API is intentionally NOT called when zero chunks pass the relevance threshold.)*

### Verified Live Groq CLI Output (`answered`)

```text
Question: What causes industrial motor overheating and how should it be checked?
Status: answered
Retrieved chunks (accepted): 4
[1] motor_maintenance.pdf | Page 1 | distance=0.2338 | similarity=0.7662
[2] motor_maintenance.pdf | Page 3 | distance=0.4944 | similarity=0.5056
[3] motor_maintenance.pdf | Page 4 | distance=0.5130 | similarity=0.4870
[4] motor_maintenance.pdf | Page 2 | distance=0.5498 | similarity=0.4502

--- Answer (openai/gpt-oss-20b) ---
Industrial motor overheating is usually caused by restricted ventilation/blocked
cooling airflow, mechanical overload, electrical supply irregularities, excessive
ambient heat or rapid start-stop cycling, or incorrect/degraded lubrication.
Checks include comparing surface temperature trends against baseline, verifying
cooling intakes/fins are unobstructed, reviewing control-panel indicators for
unusual current draw or trips, listening for abnormal noises/burning odors, and
stopping safely if overheating is severe. [Motor_maintenance.pdf, Page 1]
```

*(Note: When `GROQ_API_KEY` is missing or invalid, the CLI returns `status: llm_error` honestly without fabricating an answer.)*

## How Key Components Work

- **Chunking (`chunking.py`):** Splits paragraphs and sentences cleanly (abbreviation-aware without splitting mid-sentence), estimates tokens offline (`round(words * 1.3)`), builds ~500-token chunks with ~100-token trailing sentence overlap, preserves document/page metadata, and computes deterministic chunk IDs (`{doc_id}_{page_tag}_c{index}_{sha256_12}`).
- **Embeddings (`embeddings.py`):** Generates normalized 384-d vectors locally using `all-MiniLM-L6-v2` for both documents and queries. Validates count, uniform dimension, and finite floating-point values.
- **Vector Search (`vector_store.py`, `retriever.py`):** ChromaDB uses cosine distance (`hnsw:space = "cosine"`): `0.0` = identical, `1.0` = unrelated, `2.0` = opposite. `similarity` is reported as `1 - distance`. Chunks with `distance > MAX_COSINE_DISTANCE` (default `0.65`) are rejected before reaching the LLM.
- **Grounding & Citations (`prompts.py`):** The system prompt forbids inventing specs, procedures, or safety limits, enforces inline `[filename, Page X]` citations, and wraps retrieved text in `<document_context>` tags with embedded-tag escaping so untrusted documents cannot override system instructions.
- **Query Logging (`logs/query_logs.jsonl`):** Appends structured JSONL records containing timestamp, question, chunk IDs, source filenames, page numbers, distances, similarities, model name, execution status (`answered`, `skipped_insufficient_context`, `error`), answer, and error details — never API keys or auth headers.

## Running Automated Tests

```powershell
venv\Scripts\python.exe -m pytest -v
```

All tests use temporary directories (`tmp_path`) for vector databases and mock Groq API calls (zero API credits consumed, real `vector_db/` untouched). `test_embeddings.py` verifies real local `all-MiniLM-L6-v2` inference from cache.

Latest verified run: **29 passed, 0 failed** (1 ChromaDB upstream deprecation warning on Python 3.16 `asyncio.iscoroutinefunction`).

## Troubleshooting

- **`GROQ_API_KEY is missing or set to a placeholder value`:** Copy `.env.example` to `.env` and replace `your_groq_api_key_here` with a real Groq key.
- **Groq authentication (401) / rate-limit (429) / model-not-found (404):** Verify key validity, quota, and `GROQ_MODEL` in `.env`.
- **Embedding model load error on first run:** Ensure internet access is available once to download `sentence-transformers/all-MiniLM-L6-v2` into `%USERPROFILE%\.cache\huggingface\hub` and sufficient free RAM is available.
- **Scanned PDF fails ingestion:** Expected — OCR preprocessing (e.g., Tesseract) is required before ingesting image-only PDFs.

## Known Limitations

- Sample documents are synthetic reference guides without manufacturer-specific numerical limits or site-specific safety values.
- Dense cosine similarity alone can underperform on exact part numbers, error codes, or multi-hop tables (hybrid BM25 + reranking recommended for production).
- Token estimation uses a `1.3x` word heuristic rather than the target LLM's exact tokenizer.
- No OCR pipeline, authentication, RBAC, multi-user API server, or document version lifecycle is included in this assessment CLI.
- See [documentation/assumptions.md](documentation/assumptions.md), [documentation/tradeoffs.md](documentation/tradeoffs.md), and [documentation/production_improvements.md](documentation/production_improvements.md) for further analysis.
