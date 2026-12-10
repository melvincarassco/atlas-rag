from qdrant_client import QdrantClient, models

from backend.app.core.interfaces import (
    DocumentChunk,
    DocumentSummary,
    SearchResult,
    SparseVector,
    VectorStoreProtocol,
)
from backend.app.core.logging import get_logger

logger = get_logger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


class QdrantHybridStore(VectorStoreProtocol):
    """Qdrant vector store with named dense+sparse vectors and strict tenant/ACL pre-filtering."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        dense_dimension: int = 384,
        rrf_k: int = 60,
    ) -> None:
        self._client = client
        self._collection = collection_name
        self._dense_dim = dense_dimension
        self._rrf_k = rrf_k

    def is_healthy(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception:
            return False

    def ensure_collection(self) -> None:
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection in existing:
            return

        logger.info("creating_qdrant_collection", collection=self._collection)
        self._client.create_collection(
            collection_name=self._collection,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=self._dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )
        # Payload indexes accelerate multi-tenant pre-filtering
        for field_name in ("tenant_id", "acl_groups", "doc_hash", "source_uri", "doc_id"):
            self._client.create_payload_index(
                collection_name=self._collection,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )

    def document_exists(self, tenant_id: str, doc_hash: str) -> bool:
        self.ensure_collection()
        points, _ = self._client.scroll(
            collection_name=self._collection,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="tenant_id", match=models.MatchValue(value=tenant_id)
                    ),
                    models.FieldCondition(
                        key="doc_hash", match=models.MatchValue(value=doc_hash)
                    ),
                ]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        return len(points) > 0

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[SparseVector],
    ) -> None:
        self.ensure_collection()
        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector={
                    DENSE_VECTOR_NAME: dense,
                    SPARSE_VECTOR_NAME: models.SparseVector(
                        indices=sparse.indices,
                        values=sparse.values,
                    ),
                },
                payload=chunk.model_dump(),
            )
            for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True)
        ]
        self._client.upsert(collection_name=self._collection, points=points, wait=True)

    def delete_document_by_source(self, tenant_id: str, source_uri: str) -> int:
        return self._delete_by_filter(
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="tenant_id", match=models.MatchValue(value=tenant_id)
                    ),
                    models.FieldCondition(
                        key="source_uri", match=models.MatchValue(value=source_uri)
                    ),
                ]
            )
        )

    def delete_document_by_id(self, tenant_id: str, doc_id: str) -> int:
        return self._delete_by_filter(
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="tenant_id", match=models.MatchValue(value=tenant_id)
                    ),
                    models.FieldCondition(
                        key="doc_id", match=models.MatchValue(value=doc_id)
                    ),
                ]
            )
        )

    def _delete_by_filter(self, flt: models.Filter) -> int:
        self.ensure_collection()
        count_before = self._client.count(
            collection_name=self._collection, count_filter=flt, exact=True
        ).count
        if count_before == 0:
            return 0
        self._client.delete(
            collection_name=self._collection,
            points_selector=models.FilterSelector(filter=flt),
            wait=True,
        )
        return count_before

    def list_documents(self, tenant_id: str) -> list[DocumentSummary]:
        self.ensure_collection()
        docs: dict[str, DocumentSummary] = {}
        offset: models.ExtendedPointId | None = None

        while True:
            points, next_offset = self._client.scroll(
                collection_name=self._collection,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="tenant_id", match=models.MatchValue(value=tenant_id)
                        )
                    ]
                ),
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                doc_id = str(payload.get("doc_id", ""))
                if not doc_id:
                    continue
                if doc_id not in docs:
                    docs[doc_id] = DocumentSummary(
                        doc_id=doc_id,
                        doc_hash=str(payload.get("doc_hash", "")),
                        tenant_id=str(payload.get("tenant_id", tenant_id)),
                        acl_groups=list(payload.get("acl_groups", ["public"])),
                        source_uri=str(payload.get("source_uri", "")),
                        doc_type=str(payload.get("doc_type", "")),
                        title=str(payload.get("title", "")),
                        chunk_count=1,
                    )
                else:
                    docs[doc_id].chunk_count += 1

            if next_offset is None:
                break
            offset = next_offset

        return sorted(docs.values(), key=lambda d: d.title)

    def hybrid_search(
        self,
        query_dense: list[float],
        query_sparse: SparseVector,
        tenant_id: str,
        user_groups: list[str],
        top_k: int,
    ) -> list[SearchResult]:
        """Execute tenant+ACL pre-filtered dense and sparse search, fused with RRF."""
        self.ensure_collection()
        effective_groups = sorted(set(user_groups or ["public"]))
        acl_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="tenant_id", match=models.MatchValue(value=tenant_id)
                ),
                models.FieldCondition(
                    key="acl_groups", match=models.MatchAny(any=effective_groups)
                ),
            ]
        )

        prefetch_limit = max(top_k * 2, 20)
        dense_hits = self._client.query_points(
            collection_name=self._collection,
            query=query_dense,
            using=DENSE_VECTOR_NAME,
            query_filter=acl_filter,
            limit=prefetch_limit,
            with_payload=True,
        ).points

        sparse_hits = self._client.query_points(
            collection_name=self._collection,
            query=models.SparseVector(
                indices=query_sparse.indices,
                values=query_sparse.values,
            ),
            using=SPARSE_VECTOR_NAME,
            query_filter=acl_filter,
            limit=prefetch_limit,
            with_payload=True,
        ).points

        return fuse_rrf(
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            rrf_k=self._rrf_k,
            top_k=top_k,
        )


def fuse_rrf(
    dense_hits: list[models.ScoredPoint],
    sparse_hits: list[models.ScoredPoint],
    rrf_k: int = 60,
    top_k: int = 20,
) -> list[SearchResult]:
    """Reciprocal Rank Fusion preserving per-retriever scores for inspection."""
    merged: dict[str, SearchResult] = {}

    for rank, point in enumerate(dense_hits, start=1):
        chunk = DocumentChunk.model_validate(point.payload)
        merged[chunk.chunk_id] = SearchResult(
            chunk=chunk,
            dense_score=float(point.score),
            rrf_score=1.0 / (rrf_k + rank),
        )

    for rank, point in enumerate(sparse_hits, start=1):
        chunk = DocumentChunk.model_validate(point.payload)
        rrf_contrib = 1.0 / (rrf_k + rank)
        if chunk.chunk_id in merged:
            existing = merged[chunk.chunk_id]
            existing.sparse_score = float(point.score)
            existing.rrf_score = (existing.rrf_score or 0.0) + rrf_contrib
        else:
            merged[chunk.chunk_id] = SearchResult(
                chunk=chunk,
                sparse_score=float(point.score),
                rrf_score=rrf_contrib,
            )

    ranked = sorted(
        merged.values(),
        key=lambda item: item.rrf_score or 0.0,
        reverse=True,
    )
    return ranked[:top_k]
