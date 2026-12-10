from pydantic import BaseModel

from backend.app.core.config import Settings
from backend.app.core.interfaces import EmbedderProtocol, VectorStoreProtocol
from backend.app.core.logging import get_logger
from backend.app.core.metrics import INGESTED_CHUNKS_TOTAL
from backend.app.ingestion.chunker import chunk_document, compute_doc_hash, compute_doc_id
from backend.app.ingestion.loaders import load_document_bytes

logger = get_logger(__name__)


class IngestResult(BaseModel):
    """Outcome of an idempotent document ingestion request."""

    doc_id: str
    doc_hash: str
    title: str
    source_uri: str
    tenant_id: str
    acl_groups: list[str]
    chunks_created: int
    skipped_duplicate: bool


class IngestionService:
    """Coordinates loading, hashing, chunking, embedding, and tenant-scoped upserts."""

    def __init__(
        self,
        embedder: EmbedderProtocol,
        vector_store: VectorStoreProtocol,
        settings: Settings,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._settings = settings

    def ingest_bytes(
        self,
        filename: str,
        content: bytes,
        tenant_id: str,
        acl_groups: list[str] | None = None,
        source_uri: str | None = None,
    ) -> IngestResult:
        """Ingest a document idempotently for a given tenant and ACL group list."""
        groups = sorted(set(acl_groups or ["public"]))
        uri = source_uri or filename
        doc_hash = compute_doc_hash(content)
        doc_id = compute_doc_id(tenant_id=tenant_id, source_uri=uri)

        if self._vector_store.document_exists(tenant_id=tenant_id, doc_hash=doc_hash):
            logger.info(
                "ingestion_skipped_duplicate",
                tenant_id=tenant_id,
                source_uri=uri,
                doc_hash=doc_hash,
            )
            loaded = load_document_bytes(filename=filename, content=content, source_uri=uri)
            return IngestResult(
                doc_id=doc_id,
                doc_hash=doc_hash,
                title=loaded.title,
                source_uri=uri,
                tenant_id=tenant_id,
                acl_groups=groups,
                chunks_created=0,
                skipped_duplicate=True,
            )

        loaded = load_document_bytes(filename=filename, content=content, source_uri=uri)
        chunks = chunk_document(
            doc=loaded,
            tenant_id=tenant_id,
            acl_groups=groups,
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
        )

        # Remove any stale versions of this source_uri before upserting new chunks
        removed = self._vector_store.delete_document_by_source(
            tenant_id=tenant_id, source_uri=uri
        )
        if removed > 0:
            logger.info(
                "ingestion_replaced_stale_chunks",
                tenant_id=tenant_id,
                source_uri=uri,
                removed_chunks=removed,
            )

        if chunks:
            texts = [c.text for c in chunks]
            dense_vecs = self._embedder.embed_dense(texts)
            sparse_vecs = self._embedder.embed_sparse(texts)
            self._vector_store.upsert_chunks(
                chunks=chunks,
                dense_vectors=dense_vecs,
                sparse_vectors=sparse_vecs,
            )
            INGESTED_CHUNKS_TOTAL.labels(tenant_id=tenant_id, doc_type=loaded.doc_type).inc(
                len(chunks)
            )

        logger.info(
            "ingestion_completed",
            tenant_id=tenant_id,
            source_uri=uri,
            doc_id=doc_id,
            chunks_created=len(chunks),
        )
        return IngestResult(
            doc_id=doc_id,
            doc_hash=doc_hash,
            title=loaded.title,
            source_uri=uri,
            tenant_id=tenant_id,
            acl_groups=groups,
            chunks_created=len(chunks),
            skipped_duplicate=False,
        )
