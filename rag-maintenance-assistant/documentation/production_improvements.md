# Production Improvements — Maintenance RAG Assistant (Task 4)

The current `rag-maintenance-assistant/` implementation is a clean local prototype suitable for assessment and interview review. Moving it into an industrial production environment would require the following upgrades:

## 1. Authentication & Authorization
- Place the RAG pipeline behind an authenticated API (e.g., FastAPI with OAuth 2.0 / OIDC / JWT).
- Apply **Role-Based Access Control (RBAC)** and **document-level ACLs** so operators, technicians, and contractors only retrieve manuals they are authorized to view (propagating ACL tags into vector metadata filters before retrieval).
- Manage `GROQ_API_KEY` and DB secrets via a secrets manager (AWS Secrets Manager, GCP Secret Manager, or Vault) rather than local `.env` files.

## 2. Multi-User Support & Concurrent Access
- Replace single-process local CLI access with stateless horizontally scaled API workers.
- Support asynchronous ingestion queues (e.g., Celery/Redis or SQS) so uploading large PDFs never blocks live user queries.
- Enforce per-user rate limiting and LLM token budgets.

## 3. PostgreSQL + `pgvector` (and Metadata Database)
- Store document metadata, ingestion job states, user accounts, audit trails, and feedback ratings in PostgreSQL.
- Evaluate `pgvector` (or a managed vector DB such as Qdrant, Weaviate, or Milvus) so vector search, relational joins, backups, replication, and point-in-time recovery share production operational guarantees.

## 4. Hybrid Retrieval (Dense + Lexical)
- Combine dense vector similarity (`all-MiniLM-L6-v2` or a stronger technical embedding model) with **BM25 / sparse keyword search** using Reciprocal Rank Fusion (RRF).
- This directly resolves dense retrieval's weakness on exact error codes, bearing part numbers, valve tags, and equipment IDs.

## 5. Cross-Encoder Reranking
- Retrieve a broader candidate pool (e.g., `top_k = 20`) and re-score pairs with a cross-encoder reranker (e.g., `bge-reranker` or Cohere Rerank) before passing the top 3–5 chunks to the LLM.
- Reranking sharply improves top-chunk precision and reduces irrelevant context tokens sent to the LLM.

## 6. OCR & Layout-Aware Parsing for Scanned PDFs
- Integrate OCR (e.g., Tesseract, PaddleOCR, or cloud Document AI) specifically when `ingestion.py` flags `requires_ocr=True`.
- Add layout-aware table extraction for maintenance torque charts, inspection interval tables, and wiring diagrams, which plain text extraction flattens poorly.

## 7. Document Versioning & Lifecycle Management
- Track `document_version`, `effective_date`, `supersedes_id`, and `status` (`active`, `archived`, `draft`) in metadata.
- Filter retrieval strictly to `active` approved versions so obsolete safety instructions are never cited, while preserving historical versions for compliance audits.

## 8. Monitoring, Tracing & Evaluation
- Export structured OpenTelemetry traces covering embedding latency, vector search latency, distance distributions, prompt/completion token counts, and Groq error/rate-limit frequencies.
- Build a golden QA evaluation dataset with labeled ground-truth source pages and automate CI metrics:
  - Retrieval: **Recall@K**, **MRR**, and **NDCG**.
  - Generation: **groundedness/faithfulness**, **citation accuracy**, and **abstention rate** on unanswerable questions (e.g., RAGAS or custom LLM-as-judge checks).
- Trigger alerts on spikes in `insufficient_context` rates (indicating missing documentation) or `llm_error` rates.

## 9. Human Review of Critical Maintenance Guidance
- Industrial maintenance carries physical safety risk: display clear disclaimers and require qualified human/supervisor sign-off before acting on AI-generated guidance for high-voltage work, pressurized systems, lockout/tagout, or emergency shutdowns.
- Provide thumbs-up/down and citation-correction controls so technicians can flag inaccurate or outdated passages back to reliability engineering.

## 10. Production Deployment & Security Hardening
- Containerize the API and worker processes with pinned dependency lockfiles and non-root runtime users.
- Add CI/CD pipelines running automated unit tests, static analysis, secret scanning, and dependency vulnerability checks.
- Strengthen prompt-injection defenses with stricter context isolation, output verification (checking that every cited `[filename, Page X]` actually exists in `retrieved_chunks`), and automated PII redaction in query logs.
