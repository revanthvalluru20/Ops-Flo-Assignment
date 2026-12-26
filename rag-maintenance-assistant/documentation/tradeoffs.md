# Engineering Trade-offs — Maintenance RAG Assistant (Task 4)

## Summary Matrix

| Decision | Chosen Option | Alternative | Key Trade-off |
|----------|---------------|-------------|---------------|
| Embeddings | Local `all-MiniLM-L6-v2` (384-d) | Hosted embedding API (OpenAI/Gemini) | Free, private, offline after cache vs. smaller model & local RAM/CPU footprint |
| Vector Store | Persistent ChromaDB | Traditional SQL (`LIKE` / FTS5) | True semantic vector search vs. extra dependency & less mature enterprise ops |
| Chunking | ~500 tokens, ~100 overlap, sentence-aligned | Fixed char slices or very large chunks | Balanced context & retrieval precision vs. approximate word-based token estimate |
| LLM Inference | Groq via OpenAI SDK (`openai/gpt-oss-20b`) | Gemini API / other hosted providers | Fast OpenAI-compatible inference & low cost vs. external key/network dependency |
| Retrieval | Dense cosine similarity + threshold | Hybrid BM25 + dense + reranker | Simple, interpretable, reproducible vs. weaker exact-code/part-number matching |

## 1. Local Embeddings vs. Hosted Embeddings

- **Local (`sentence-transformers/all-MiniLM-L6-v2`):**
  - *Pros:* Zero recurring API cost; documents never leave the local machine during indexing; works offline once cached; deterministic 384-dimensional vectors.
  - *Cons:* Initial model download (~90 MB) and local RAM/CPU overhead; lower retrieval quality on highly specialized jargon, tables, or non-English text compared to larger frontier embedding models.
- **Hosted embedding APIs (e.g., Gemini, OpenAI):**
  - *Pros:* Higher accuracy on complex technical domains; zero local GPU/RAM footprint.
  - *Cons:* Requires API keys, ongoing billing, network latency, and transmitting proprietary maintenance manuals to third-party servers.

## 2. ChromaDB vs. Traditional SQL Storage

- **ChromaDB (persistent local vector DB):**
  - *Pros:* Purpose-built HNSW approximate nearest-neighbor indexing, metadata filtering, cosine distance scoring, and straightforward Python API; persists across restarts in `vector_db/`.
  - *Cons:* Not designed for multi-node distributed writes, complex relational joins, or fine-grained enterprise RBAC without additional infrastructure.
- **Traditional SQL (SQLite / PostgreSQL without `pgvector`):**
  - *Pros:* Familiar tooling, ACID joins, trivial operations.
  - *Cons:* Cannot natively perform semantic vector similarity search (keyword `LIKE` misses synonyms such as `"running hot"` vs. `"motor overheating"`).

## 3. Chunk Size (~500 Tokens) and Overlap (~100 Tokens)

- **Why ~500 tokens:** Large enough to keep a complete maintenance subsection or diagnostic checklist together so the LLM gets actionable context, yet small enough that vector embeddings stay focused on one topic rather than averaging unrelated sections.
- **Why ~100 tokens overlap (~20%):** Preserves sentence continuity and topic context across chunk boundaries without excessively inflating vector storage or returning nearly identical duplicate excerpts.
- **Trade-off:** Using sentence boundaries with a `1.3x` word-to-token heuristic occasionally creates slightly shorter or uneven final chunks on a page, which is preferable to breaking sentences mid-thought.

## 4. Groq (`openai/gpt-oss-20b`) vs. Gemini

- **Groq (via OpenAI-compatible SDK):**
  - *Pros:* Uses the standard `openai` Python SDK with only `base_url` swapped (`https://api.groq.com/openai/v1`), making future provider switching minimal; fast inference speeds; clean separation from Gemini so embeddings stay 100% local and free.
  - *Cons:* Strict free-tier rate limits (`429`) and model availability changes require explicit error handling and configurable `GROQ_MODEL`.
- **Gemini:**
  - *Pros:* Native multimodal PDF handling and generous context windows.
  - *Cons:* Provider-specific SDK semantics and separate credential management when the assessment specifies an OpenAI-compatible Groq flow.

## 5. Similarity Search Limitations

- Dense cosine similarity excels at semantic paraphrases (`"belt drifting sideways"` -> `"belt misalignment"`), but can struggle with:
  - Exact asset codes, part numbers, or error codes (e.g., `ERR-402` or `SKF-6205`).
  - Short ambiguous queries lacking technical nouns.
  - Negated phrasing (e.g., `"not overheating"` embeds close to `"overheating"`).
  - Multi-hop questions spanning several pages or comparing two separate machines.
- Threshold calibration is corpus-dependent: setting `MAX_COSINE_DISTANCE` too strict drops valid answers; setting it too loose feeds weak context to the LLM and increases hallucination risk.
