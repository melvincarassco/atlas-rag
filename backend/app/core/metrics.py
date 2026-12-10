from prometheus_client import Counter, Histogram

QUERIES_TOTAL = Counter(
    "atlas_queries_total",
    "Total number of RAG queries processed",
    labelnames=("tenant_id", "status"),
)

STAGE_DURATION_SECONDS = Histogram(
    "atlas_stage_duration_seconds",
    "Latency of individual RAG pipeline stages in seconds",
    labelnames=("stage",),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0),
)

INGESTED_CHUNKS_TOTAL = Counter(
    "atlas_ingested_chunks_total",
    "Total chunks ingested into the vector store",
    labelnames=("tenant_id", "doc_type"),
)
