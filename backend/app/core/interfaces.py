from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field


class SparseVector(BaseModel):
    """Sparse lexical vector representation (indices + weights)."""

    indices: list[int]
    values: list[float]


class DocumentChunk(BaseModel):
    """Atomic indexed unit with multi-tenant ACL metadata."""

    chunk_id: str
    doc_id: str
    doc_hash: str
    tenant_id: str
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    source_uri: str
    doc_type: str
    title: str
    section_header: str | None = None
    page_number: int | None = None
    chunk_index: int
    text: str


class DocumentSummary(BaseModel):
    """Metadata summary of an indexed document for a tenant."""

    doc_id: str
    doc_hash: str
    tenant_id: str
    acl_groups: list[str]
    source_uri: str
    doc_type: str
    title: str
    chunk_count: int


class SearchResult(BaseModel):
    """Retrieved chunk with per-stage scoring telemetry."""

    chunk: DocumentChunk
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class Citation(BaseModel):
    """Verified inline citation linking generated text back to a retrieved chunk."""

    index: int
    chunk_id: str
    doc_id: str
    title: str
    source_uri: str
    section_header: str | None = None
    page_number: int | None = None
    excerpt: str
    score: float


class StageTimings(BaseModel):
    """Per-stage latency breakdown in milliseconds."""

    embed_ms: float = 0.0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    generate_ms: float = 0.0
    total_ms: float = 0.0


class QueryResponse(BaseModel):
    """Full structured response returned by the RAG query pipeline."""

    request_id: str
    query: str
    tenant_id: str
    answer: str
    abstained: bool = False
    abstention_reason: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    citation_coverage: float = 0.0
    retrieved_chunks: list[SearchResult] = Field(default_factory=list)
    timings: StageTimings = Field(default_factory=StageTimings)


@runtime_checkable
class EmbedderProtocol(Protocol):
    """Produces dense and sparse embeddings for documents and queries."""

    def embed_dense(self, texts: list[str]) -> list[list[float]]: ...

    def embed_sparse(self, texts: list[str]) -> list[SparseVector]: ...


@runtime_checkable
class RerankerProtocol(Protocol):
    """Cross-encoder reranker scoring (query, chunk) pairs."""

    def rerank(
        self, query: str, results: list[SearchResult], top_n: int
    ) -> list[SearchResult]: ...


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """Tenant-isolated hybrid vector store."""

    def ensure_collection(self) -> None: ...

    def document_exists(self, tenant_id: str, doc_hash: str) -> bool: ...

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVector],
    ) -> None: ...

    def delete_document_by_source(self, tenant_id: str, source_uri: str) -> int: ...

    def delete_document_by_id(self, tenant_id: str, doc_id: str) -> int: ...

    def list_documents(self, tenant_id: str) -> list[DocumentSummary]: ...

    def hybrid_search(
        self,
        query_dense: list[float],
        query_sparse: SparseVector,
        tenant_id: str,
        user_groups: list[str],
        top_k: int,
    ) -> list[SearchResult]: ...


@runtime_checkable
class LLMClientProtocol(Protocol):
    """Local LLM generation interface."""

    async def is_healthy(self) -> bool: ...

    async def generate(self, system_prompt: str, user_prompt: str) -> str: ...

    def stream_generate(
        self, system_prompt: str, user_prompt: str
    ) -> AsyncIterator[str]: ...
