# AtlasRAG

A production-grade, **100% local** multi-tenant hybrid Retrieval-Augmented Generation (RAG) engine built with **FastAPI**, **Qdrant**, **FastEmbed** (Dense + BM25 + Cross-Encoder Reranker), **Ollama**, and a **React + TypeScript** inspection console.

Designed to demonstrate real-world **Forward Deployed Engineer (FDE)** architecture: retrieval quality, tenant/ACL isolation, idempotent ingestion, safe abstention, observability, and CI evaluation gates.

---

## Architecture

```
React + Vite UI (:5173)
  │  SSE Streaming / REST
  ▼
FastAPI Backend (:8000)
  ├── Ingestion: PDF/MD/TXT Loader -> Structure-Aware Chunker -> SHA-256 Deduplication
  ├── Security:  Tenant & ACL Group Pre-Filtering + Prompt-Injection Guardrails
  ├── Retrieval: FastEmbed Dense (bge-small-en-v1.5) + Sparse (BM25) -> Qdrant RRF (k=60)
  ├── Reranking: Cross-Encoder (bge-reranker-base) -> Confidence Gate (Abstention)
  ├── Generation: Ollama Local LLM -> Inline Citation Verifier ([1], [2])
  └── Ops:       structlog JSON Logs, Prometheus /metrics, /healthz, /readyz
```

### Key FDE Design Decisions

1. **Hybrid Search + Reciprocal Rank Fusion (RRF)**: Dense embeddings capture semantic paraphrasing while BM25 sparse vectors capture exact error codes, identifiers, and acronyms. RRF (`k=60`) merges both without brittle score normalization.
2. **Pre-Filtered Multi-Tenant ACLs**: `tenant_id` and `acl_groups` are enforced inside Qdrant's `Filter(must=[...])` *before* vector scoring. Post-filtering is avoided to prevent cross-tenant leakage and top-K recall skew.
3. **Cross-Encoder Reranking & Safe Abstention**: Top-20 RRF candidates are reranked by `BAAI/bge-reranker-base`. If the top rerank score falls below `ATLAS_MIN_RERANK_SCORE`, the pipeline abstains safely instead of hallucinating.
4. **Idempotent Ingestion**: Documents are hashed with `SHA-256`. Unchanged files are skipped; updated `source_uri`s atomically replace stale chunks for that tenant.
5. **Evaluation as a CI Gate**: `atlas-eval` measures `HitRate@K`, `Recall@K`, `MRR@K`, `NDCG@K`, and `Abstention / ACL Accuracy` against `eval/dataset.jsonl` and exits non-zero if thresholds regress.

---

## Quickstart

### Prerequisites
- Python 3.11+ and [`uv`](https://docs.astral.sh/uv/)
- Node.js 20+ (for the React console)
- [Ollama](https://ollama.com/) running locally (`ollama pull llama3.2:3b`)
- Docker (optional, for Qdrant + full stack compose)

### Run Locally (In-Memory Qdrant, Zero Docker Needed)

```bash
# 1. Install backend dependencies
uv sync

# 2. Start the FastAPI server (uses in-memory Qdrant in dev mode)
make dev-api

# 3. In another terminal, start the React console
cd frontend && npm install && npm run dev
```

Open `http://localhost:5173`, upload files from `data/sample_docs/` in the **Corpus** tab, and test queries across `public,engineering` vs `public,hr` ACL groups.

### Run with Docker Compose (Persistent Qdrant)

```bash
docker compose up --build -d
```

### Run Tests, Linting, Type-Checking & Eval Gate

```bash
make lint        # ruff check .
make typecheck   # mypy --strict backend eval
make test        # pytest with coverage (offline, mocked LLM + in-memory Qdrant)
make eval        # run retrieval + ACL + abstention eval gate against data/sample_docs/
```

---

## API Surface

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/v1/ingest` | `POST` | Multipart file upload (`.pdf`, `.md`, `.txt`) with `X-Tenant-ID` & `acl_groups` |
| `/api/v1/ingest/text` | `POST` | JSON raw text ingestion |
| `/api/v1/documents` | `GET` | List indexed documents for tenant |
| `/api/v1/documents/{doc_id}` | `DELETE` | Delete tenant-scoped document chunks |
| `/api/v1/query` | `POST` | Sync RAG query with verified citations & stage timings |
| `/api/v1/query/stream` | `POST` | SSE streaming tokens + final metadata/citations event |
| `/healthz` / `/readyz` | `GET` | Liveness & dependency readiness probes |
| `/metrics` | `GET` | Prometheus metrics (`atlas_queries_total`, `atlas_stage_duration_seconds`) |
