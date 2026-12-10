import re
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

from backend.app.core.config import Settings
from backend.app.core.interfaces import (
    EmbedderProtocol,
    LLMClientProtocol,
    QueryResponse,
    RerankerProtocol,
    SearchResult,
    StageTimings,
    VectorStoreProtocol,
)
from backend.app.core.logging import get_logger, request_id_ctx, tenant_id_ctx
from backend.app.core.metrics import QUERIES_TOTAL, STAGE_DURATION_SECONDS
from backend.app.generation.citations import SYSTEM_PROMPT, build_user_prompt, verify_citations

logger = get_logger(__name__)

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?system\s+prompt", re.IGNORECASE),
)

ABSTENTION_NO_DOCS = (
    "I do not have enough information in the authorized documents to answer this question."
)


class GuardrailViolationError(ValueError):
    """Raised when an input query violates length or prompt-injection guardrails."""


@dataclass(frozen=True)
class StreamEvent:
    """Typed event yielded during SSE streaming."""

    event: str  # "token" | "metadata" | "error"
    data: dict[str, object]


class RAGPipeline:
    """End-to-end multi-tenant hybrid RAG orchestrator."""

    def __init__(
        self,
        embedder: EmbedderProtocol,
        vector_store: VectorStoreProtocol,
        reranker: RerankerProtocol | None,
        llm: LLMClientProtocol,
        settings: Settings,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._reranker = reranker
        self._llm = llm
        self._settings = settings

    def _validate_query(self, query: str) -> str:
        cleaned = query.strip()
        if not cleaned:
            raise GuardrailViolationError("Query cannot be empty.")
        if len(cleaned) > 2000:
            raise GuardrailViolationError("Query exceeds maximum length of 2000 characters.")
        for pattern in _INJECTION_PATTERNS:
            if pattern.search(cleaned):
                raise GuardrailViolationError("Query triggered prompt-injection guardrail.")
        return cleaned

    def retrieve(
        self,
        query: str,
        tenant_id: str,
        user_groups: list[str],
    ) -> tuple[list[SearchResult], StageTimings]:
        """Execute hybrid retrieval + optional cross-encoder reranking with stage timings."""
        timings = StageTimings()

        t0 = time.perf_counter()
        dense_vec = self._embedder.embed_dense([query])[0]
        sparse_vec = self._embedder.embed_sparse([query])[0]
        embed_sec = time.perf_counter() - t0
        timings.embed_ms = round(embed_sec * 1000, 2)
        STAGE_DURATION_SECONDS.labels(stage="embed").observe(embed_sec)

        t1 = time.perf_counter()
        candidates = self._vector_store.hybrid_search(
            query_dense=dense_vec,
            query_sparse=sparse_vec,
            tenant_id=tenant_id,
            user_groups=user_groups,
            top_k=self._settings.top_k_retrieval,
        )
        retrieve_sec = time.perf_counter() - t1
        timings.retrieve_ms = round(retrieve_sec * 1000, 2)
        STAGE_DURATION_SECONDS.labels(stage="retrieve").observe(retrieve_sec)

        if not candidates:
            return [], timings

        if self._settings.enable_reranker and self._reranker is not None:
            t2 = time.perf_counter()
            reranked = self._reranker.rerank(
                query=query,
                results=candidates,
                top_n=self._settings.top_k_rerank,
            )
            rerank_sec = time.perf_counter() - t2
            timings.rerank_ms = round(rerank_sec * 1000, 2)
            STAGE_DURATION_SECONDS.labels(stage="rerank").observe(rerank_sec)
            return reranked, timings

        return candidates[: self._settings.top_k_rerank], timings

    def _should_abstain(self, results: list[SearchResult]) -> str | None:
        if not results:
            return "no_authorized_chunks"
        if self._settings.enable_reranker and self._reranker is not None:
            top_score = max((r.rerank_score or 0.0) for r in results)
            if top_score < self._settings.min_rerank_score:
                return (
                    f"low_rerank_confidence ({top_score:.3f} < {self._settings.min_rerank_score})"
                )
        return None

    async def query(
        self,
        query: str,
        tenant_id: str,
        user_groups: list[str] | None = None,
    ) -> QueryResponse:
        req_id = str(uuid.uuid4())
        request_id_ctx.set(req_id)
        tenant_id_ctx.set(tenant_id)
        t_start = time.perf_counter()

        cleaned_query = self._validate_query(query)
        groups = user_groups or ["public"]

        results, timings = self.retrieve(
            query=cleaned_query,
            tenant_id=tenant_id,
            user_groups=groups,
        )

        abstention_reason = self._should_abstain(results)
        if abstention_reason is not None:
            timings.total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            QUERIES_TOTAL.labels(tenant_id=tenant_id, status="abstained").inc()
            logger.info("query_abstained", reason=abstention_reason, results_count=len(results))
            return QueryResponse(
                request_id=req_id,
                query=cleaned_query,
                tenant_id=tenant_id,
                answer=ABSTENTION_NO_DOCS,
                abstained=True,
                abstention_reason=abstention_reason,
                citations=[],
                citation_coverage=0.0,
                retrieved_chunks=results,
                timings=timings,
            )

        user_prompt = build_user_prompt(query=cleaned_query, results=results)
        t_gen = time.perf_counter()
        answer = await self._llm.generate(system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt)
        gen_sec = time.perf_counter() - t_gen
        timings.generate_ms = round(gen_sec * 1000, 2)
        timings.total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        STAGE_DURATION_SECONDS.labels(stage="generate").observe(gen_sec)

        citations, coverage = verify_citations(answer=answer, results=results)
        QUERIES_TOTAL.labels(tenant_id=tenant_id, status="answered").inc()
        logger.info(
            "query_completed",
            citations_count=len(citations),
            citation_coverage=coverage,
            total_ms=timings.total_ms,
        )

        return QueryResponse(
            request_id=req_id,
            query=cleaned_query,
            tenant_id=tenant_id,
            answer=answer,
            abstained=False,
            citations=citations,
            citation_coverage=coverage,
            retrieved_chunks=results,
            timings=timings,
        )

    async def stream_query(
        self,
        query: str,
        tenant_id: str,
        user_groups: list[str] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        req_id = str(uuid.uuid4())
        request_id_ctx.set(req_id)
        tenant_id_ctx.set(tenant_id)
        t_start = time.perf_counter()

        cleaned_query = self._validate_query(query)
        groups = user_groups or ["public"]

        results, timings = self.retrieve(
            query=cleaned_query,
            tenant_id=tenant_id,
            user_groups=groups,
        )

        abstention_reason = self._should_abstain(results)
        if abstention_reason is not None:
            timings.total_ms = round((time.perf_counter() - t_start) * 1000, 2)
            QUERIES_TOTAL.labels(tenant_id=tenant_id, status="abstained").inc()
            yield StreamEvent(event="token", data={"token": ABSTENTION_NO_DOCS})
            resp = QueryResponse(
                request_id=req_id,
                query=cleaned_query,
                tenant_id=tenant_id,
                answer=ABSTENTION_NO_DOCS,
                abstained=True,
                abstention_reason=abstention_reason,
                citations=[],
                citation_coverage=0.0,
                retrieved_chunks=results,
                timings=timings,
            )
            yield StreamEvent(event="metadata", data=resp.model_dump())
            return

        user_prompt = build_user_prompt(query=cleaned_query, results=results)
        t_gen = time.perf_counter()
        chunks_buf: list[str] = []
        async for token in self._llm.stream_generate(
            system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt
        ):
            chunks_buf.append(token)
            yield StreamEvent(event="token", data={"token": token})

        gen_sec = time.perf_counter() - t_gen
        timings.generate_ms = round(gen_sec * 1000, 2)
        timings.total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        STAGE_DURATION_SECONDS.labels(stage="generate").observe(gen_sec)

        full_answer = "".join(chunks_buf).strip()
        citations, coverage = verify_citations(answer=full_answer, results=results)
        QUERIES_TOTAL.labels(tenant_id=tenant_id, status="answered").inc()

        resp = QueryResponse(
            request_id=req_id,
            query=cleaned_query,
            tenant_id=tenant_id,
            answer=full_answer,
            abstained=False,
            citations=citations,
            citation_coverage=coverage,
            retrieved_chunks=results,
            timings=timings,
        )
        yield StreamEvent(event="metadata", data=resp.model_dump())
