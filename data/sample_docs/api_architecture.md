# AtlasRAG API & Hybrid Retrieval Architecture

## Hybrid Search & Reciprocal Rank Fusion (RRF)
AtlasRAG combines dense semantic embeddings (`BAAI/bge-small-en-v1.5`, 384 dimensions) with sparse BM25 lexical vectors (`Qdrant/bm25`).
Results from both retrievers are merged using Reciprocal Rank Fusion with `rrf_k = 60`, ensuring exact error codes, identifiers, and acronyms are retrieved alongside semantic paraphrases.

## Cross-Encoder Reranking & Abstention
The top 20 RRF candidates are scored by `BAAI/bge-reranker-base`. If the highest rerank score falls below `ATLAS_MIN_RERANK_SCORE` (default `0.15`), the pipeline abstains safely instead of hallucinating.

## Idempotent Ingestion
Documents are hashed with `SHA-256`. Re-uploading an unchanged file is a no-op (`skipped_duplicate=true`). Updating an existing `source_uri` atomically replaces stale chunks for that tenant.
