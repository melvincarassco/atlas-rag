from dataclasses import dataclass

from fastapi import Header
from qdrant_client import QdrantClient

from backend.app.core.config import Settings, get_settings
from backend.app.core.interfaces import (
    EmbedderProtocol,
    LLMClientProtocol,
    RerankerProtocol,
    VectorStoreProtocol,
)
from backend.app.generation.ollama_client import OllamaClient
from backend.app.generation.pipeline import RAGPipeline
from backend.app.ingestion.service import IngestionService
from backend.app.retrieval.embedder import FastEmbedClient
from backend.app.retrieval.qdrant_store import QdrantHybridStore
from backend.app.retrieval.reranker import FastEmbedReranker


@dataclass(frozen=True)
class TenantContext:
    """Multi-tenant identity and group membership extracted from request headers."""

    tenant_id: str
    user_groups: list[str]


def get_tenant_context(
    x_tenant_id: str = Header(default="acme-corp", alias="X-Tenant-ID"),
    x_user_groups: str = Header(default="public,engineering", alias="X-User-Groups"),
) -> TenantContext:
    groups = [g.strip() for g in x_user_groups.split(",") if g.strip()]
    return TenantContext(
        tenant_id=x_tenant_id.strip() or "acme-corp",
        user_groups=groups or ["public"],
    )


class AppContainer:
    """Dependency container holding singleton clients for the FastAPI app."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: EmbedderProtocol | None = None,
        vector_store: VectorStoreProtocol | None = None,
        reranker: RerankerProtocol | None = None,
        llm: LLMClientProtocol | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder: EmbedderProtocol = embedder or FastEmbedClient(
            dense_model=self.settings.dense_model,
            sparse_model=self.settings.sparse_model,
        )
        if vector_store is not None:
            self.vector_store: VectorStoreProtocol = vector_store
        else:
            qdrant_client = (
                QdrantClient(":memory:")
                if self.settings.qdrant_in_memory
                else QdrantClient(url=self.settings.qdrant_url)
            )
            self.vector_store = QdrantHybridStore(
                client=qdrant_client,
                collection_name=self.settings.qdrant_collection,
                dense_dimension=self.settings.dense_dimension,
                rrf_k=self.settings.rrf_k,
            )

        self.reranker: RerankerProtocol | None = (
            reranker
            if reranker is not None
            else (
                FastEmbedReranker(model_name=self.settings.reranker_model)
                if self.settings.enable_reranker
                else None
            )
        )
        self.llm: LLMClientProtocol = llm or OllamaClient(
            base_url=self.settings.ollama_base_url,
            model=self.settings.ollama_model,
            timeout_seconds=self.settings.ollama_timeout_seconds,
        )
        self.ingestion_service = IngestionService(
            embedder=self.embedder,
            vector_store=self.vector_store,
            settings=self.settings,
        )
        self.rag_pipeline = RAGPipeline(
            embedder=self.embedder,
            vector_store=self.vector_store,
            reranker=self.reranker,
            llm=self.llm,
            settings=self.settings,
        )
