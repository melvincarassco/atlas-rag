# Incident Response Runbook: Qdrant & Vector Latency

## Severity Classification
- **SEV-1**: Complete search outage or p99 latency above 5000ms for more than 5 minutes.
- **SEV-2**: Reranker degradation causing fallback to RRF-only scoring, or p99 latency above 1500ms.

## Triage Steps for Elevated p99 Latency
1. Check the `/readyz` endpoint to confirm Qdrant and Ollama connectivity.
2. Inspect Prometheus metric `atlas_stage_duration_seconds{stage="rerank"}` to isolate whether the bottleneck is the cross-encoder or Qdrant HNSW search.
3. If `rerank` exceeds 800ms per query, temporarily set `ATLAS_TOP_K_RETRIEVAL=10` or toggle `ATLAS_ENABLE_RERANKER=false` to shed CPU load.

## Escalation Policy
Page the on-call Platform FDE via PagerDuty channel `#fde-oncall` if SEV-1 persists beyond 15 minutes.
