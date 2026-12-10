from collections.abc import AsyncIterator

import pytest
from qdrant_client import QdrantClient

from backend.app.api.dependencies import AppContainer
from backend.app.core.config import Settings
from backend.app.core.interfaces import (
    EmbedderProtocol,
    LLMClientProtocol,
    RerankerProtocol,
    SearchResult,
    SparseVector,
)
from backend.app.retrieval.qdrant_store import QdrantHybridStore


class FakeEmbedder(EmbedderProtocol):
    """Deterministic keyword-hashed embedder for fast offline CI tests."""

    def __init__(self, dim: int = 16) -> None:
        self._dim = dim

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dim
            for token in text.lower().split():
                idx = sum(ord(ch) for ch in token) % self._dim
                vec[idx] += 1.0
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            vectors.append([x / norm for x in vec])
        return vectors

    def embed_sparse(self, texts: list[str]) -> list[SparseVector]:
        vectors: list[SparseVector] = []
        for text in texts:
            counts: dict[int, float] = {}
            for token in text.lower().split():
                clean = token.strip(".,!?:;()[]{}\"'")
                if not clean:
                    continue
                idx = sum(ord(ch) * (i + 1) for i, ch in enumerate(clean)) % 10000
                counts[idx] = counts.get(idx, 0.0) + 1.0
            indices = sorted(counts.keys())
            values = [counts[i] for i in indices]
            vectors.append(SparseVector(indices=indices, values=values))
        return vectors


class FakeReranker(RerankerProtocol):
    """Deterministic lexical overlap reranker for testing score thresholds."""

    def rerank(
        self, query: str, results: list[SearchResult], top_n: int
    ) -> list[SearchResult]:
        q_tokens = set(query.lower().split())
        scored: list[SearchResult] = []
        for res in results:
            d_tokens = set(res.chunk.text.lower().split())
            overlap = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
            scored.append(res.model_copy(update={"rerank_score": round(overlap, 4)}))
        scored.sort(key=lambda item: item.rerank_score or 0.0, reverse=True)
        return scored[:top_n]


class FakeLLM(LLMClientProtocol):
    """Deterministic LLM stub returning grounded citations."""

    def __init__(
        self,
        response_text: str = "Based on the policy, escalate to #fde-oncall [1].",
    ) -> None:
        self.response_text = response_text
        self.calls: int = 0

    async def is_healthy(self) -> bool:
        return True

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls += 1
        return self.response_text

    async def stream_generate(
        self, system_prompt: str, user_prompt: str
    ) -> AsyncIterator[str]:
        self.calls += 1
        for word in self.response_text.split(" "):
            yield word + " "


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        env="test",
        qdrant_in_memory=True,
        dense_dimension=16,
        chunk_size=300,
        chunk_overlap=50,
        min_rerank_score=0.20,
        enable_reranker=True,
    )


@pytest.fixture()
def test_container(test_settings: Settings) -> AppContainer:
    store = QdrantHybridStore(
        client=QdrantClient(":memory:"),
        collection_name="test_chunks",
        dense_dimension=test_settings.dense_dimension,
        rrf_k=test_settings.rrf_k,
    )
    return AppContainer(
        settings=test_settings,
        embedder=FakeEmbedder(dim=test_settings.dense_dimension),
        vector_store=store,
        reranker=FakeReranker(),
        llm=FakeLLM(),
    )
