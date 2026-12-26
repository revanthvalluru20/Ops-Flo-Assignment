# System Architecture — Maintenance RAG Assistant (Task 4)

This document describes the implemented Retrieval-Augmented Generation (RAG) architecture in `rag-maintenance-assistant/`.

## End-to-End Architecture Diagram

```mermaid
flowchart TD
    subgraph Offline["Stage 1 — Document Ingestion & Indexing"]
        Docs["data/documents/ (PDF & TXT)"] --> Ingest["ingestion.py (PyMuPDF + UTF-8 reader + validation)"]
        Ingest -->|"DocumentSegment list (filename, page, hash)"| Chunk["chunking.py (Sentence-aware ~500 tokens, ~100 overlap)"]
        Chunk -->|"DocumentChunk list (deterministic chunk IDs)"| EmbedDoc["embeddings.py (all-MiniLM-L6-v2, local, 384-d)"]
        EmbedDoc -->|"Normalized float vectors"| Chroma[("vector_db/ — ChromaDB collection: maintenance_documents")]
    end

    subgraph Online["Stage 2 — Question Answering Pipeline"]
        User["User (Terminal CLI — main.py)"] --> QVal["models.py: QuestionInput (validation)"]
        QVal --> EmbedQ["embeddings.py (same all-MiniLM-L6-v2 model)"]
        EmbedQ --> Ret["retriever.py: DocumentRetriever (top_k, cosine distance <= threshold)"]
        Chroma -->|"Nearest chunks + metadata + distance"| Ret

        Ret --> Gate{"Relevant chunks found?"}
        Gate -->|"No"| Insuff["Return insufficient_context (LLM NOT called)"]
        Gate -->|"Yes"| Prompt["prompts.py (System prompt + untrusted <document_context> tags)"]
        Prompt --> Groq["llm_client.py (OpenAI SDK -> Groq /openai/v1, openai/gpt-oss-20b)"]
        Groq -->|"Grounded answer or explicit LLMClientError"| Result["rag_pipeline.py: RAGResult + SourceCitations"]
        Insuff --> Result

        Result --> Logs["logs/query_logs.jsonl + outputs/latest_rag_output.json"]
        Result --> User
    end
```

## Sequence Diagram (Asking a Maintenance Question)

```mermaid
sequenceDiagram
    participant U as User (CLI)
    participant P as rag_pipeline.py
    participant R as retriever.py
    participant E as embeddings.py
    participant V as vector_store.py (ChromaDB)
    participant Pr as prompts.py
    participant L as llm_client.py (Groq API)
    participant Log as logs/query_logs.jsonl

    U->>P: answer_question(question)
    P->>R: retrieve(question)
    R->>E: embed_query(question)
    E-->>R: 384-d normalized vector
    R->>V: query(vector, top_k)
    V-->>R: Candidate chunks + cosine distances
    R->>R: Filter by distance <= max_cosine_distance
    R-->>P: RetrievalOutcome

    alt No accepted chunks
        P->>Log: Append status=skipped_insufficient_context
        P-->>U: insufficient_context (Groq NOT called)
    else Relevant chunks found
        P->>Pr: build_messages(question, chunks)
        Pr-->>P: System + untrusted context messages
        P->>L: generate(messages)
        L-->>P: LLMResponse (or explicit LLMClientError)
        P->>Log: Append structured JSONL entry (no secrets)
        P-->>U: Answer + excerpts + distances + citations
    end
```

## Module Responsibilities

| Module | Responsibility |
|--------|----------------|
| `config.py` | Centralizes project-relative paths and validated `.env` settings (`Settings`, `load_settings()`). Never echoes `GROQ_API_KEY`. |
| `models.py` | Defines Pydantic v2 schemas for inputs, segments, failures, chunks, retrieval results, citations, LLM responses, RAG results, and query logs. |
| `ingestion.py` | Discovers `.pdf`/`.txt` files, extracts PDF pages via PyMuPDF, rejects empty/corrupt/scanned/encrypted/unsupported files explicitly (flags OCR need), and detects duplicate content via SHA-256. |
| `chunking.py` | Splits segments into sentence-aligned overlapping chunks (~500 tokens, ~100 overlap) with deterministic SHA-256-suffixed chunk IDs. |
| `embeddings.py` | Loads `sentence-transformers/all-MiniLM-L6-v2` lazily (preferring local Hugging Face cache), produces normalized 384-d vectors, and validates dimensions/finiteness. |
| `vector_store.py` | Persistent ChromaDB wrapper (`maintenance_documents`, cosine distance) supporting upsert, hash checks, document replacement/deletion, metadata encoding, and stats. |
| `retriever.py` | Validates queries, embeds with the shared local model, queries ChromaDB, and enforces `max_cosine_distance`. |
| `prompts.py` | Grounding system prompt, `<document_context>` delimiter escaping against prompt injection, and inline citation instructions. |
| `llm_client.py` | OpenAI Python SDK configured for Groq (`https://api.groq.com/openai/v1`) with strict key validation and typed errors (auth, rate limit, model unavailable, timeout, empty output). |
| `rag_pipeline.py` | Orchestrates ingestion deduplication, retrieval gating, Groq generation, citation building, JSONL query logging, and latest output export. |
| `main.py` | Interactive 6-option CLI exposing ingestion, Q&A with full retrieval transparency, document listing, DB stats, and recent query logs. |
