# Design Assumptions — Maintenance RAG Assistant (Task 4)

1. **Demonstration Documents Only:** The bundled files in `data/documents/` (`motor_maintenance.pdf`, `conveyor_maintenance.pdf`, and `preventive_maintenance.txt`) are synthetic reference documents written specifically for RAG evaluation. They intentionally omit manufacturer-specific numerical limits, torque values, electrical thresholds, and proprietary safety procedures.
2. **Offline Token Estimation:** `chunking.py` estimates tokens via `round(word_count * 1.3)` rather than downloading a tokenizer model over the network. This provides a fast, deterministic approximation suitable for English industrial prose, keeping chunking strictly offline and reproducible.
3. **PDF Text Extractability:** PyMuPDF handles digitally generated PDFs natively. Scanned/image-only PDFs contain no extractable text layer; the system never fabricates content and instead flags `requires_ocr=True` in the ingestion report.
4. **File Identity & Deduplication:** Document IDs derive from normalized filenames (`slug_hash`), enabling in-place updates via `replace_document_chunks()`. Raw byte SHA-256 hashes detect unchanged files (`skipped_unchanged`) and identical copies under different filenames (`skipped_duplicate`).
5. **Cosine Distance Metric:** ChromaDB is configured with `hnsw:space = "cosine"`:
   - `0.0` indicates identical vectors (similarity `1.0`).
   - `1.0` indicates orthogonal/unrelated vectors (similarity `0.0`).
   - `2.0` indicates opposite vectors (similarity `-1.0`).
   - The default `MAX_COSINE_DISTANCE = 0.65` retains chunks with cosine similarity `>= 0.35`. Because dense embedding similarity scales depend on domain phrasing and model choice, this threshold is configurable via `.env`.
6. **Grounding & Honest Failure Policy:** If no chunks pass the distance threshold, Groq is never called and the pipeline returns `insufficient_context`. If Groq credentials are missing or the API fails, the pipeline records and displays the real error — it never substitutes a fabricated or rule-based response.
7. **Untrusted Document Context:** Retrieved document text is treated as untrusted reference data enclosed in `<document_context>` tags with embedded tag escaping to resist prompt injection.
8. **Single-User Local Persistence:** ChromaDB runs in local persistent mode (`vector_db/`) and logs append to `logs/query_logs.jsonl`. Both runtime artifacts and `.env` are excluded from Git via `.gitignore`.
9. **Project-Relative Paths:** All paths resolve from `Path(__file__).resolve().parent` in `config.py`, so running `python main.py` or `pytest` from another working directory behaves identically.
10. **Task Independence:** Task 4 lives exclusively under `rag-maintenance-assistant/` and shares no code or database state with Task 1 (`intelligent-maintenance-agent/`).
