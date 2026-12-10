import json
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from backend.app.api.dependencies import AppContainer, TenantContext, get_tenant_context
from backend.app.core.interfaces import DocumentSummary, QueryResponse
from backend.app.generation.pipeline import GuardrailViolationError
from backend.app.ingestion.service import IngestResult
from backend.app.retrieval.qdrant_store import QdrantHybridStore

router = APIRouter()


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)


class TextIngestRequest(BaseModel):
    filename: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    source_uri: str | None = None


def get_container(request: Request) -> AppContainer:
    return request.app.state.container  # type: ignore[no-any-return]


@router.get("/healthz", tags=["ops"])
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz", tags=["ops"])
async def readyz(container: Annotated[AppContainer, Depends(get_container)]) -> Response:
    qdrant_ok = (
        container.vector_store.is_healthy()
        if isinstance(container.vector_store, QdrantHybridStore)
        else True
    )
    ollama_ok = await container.llm.is_healthy()
    status_code = 200 if (qdrant_ok and ollama_ok) else 503
    body = json.dumps(
        {
            "status": "ready" if status_code == 200 else "degraded",
            "dependencies": {
                "qdrant": "up" if qdrant_ok else "down",
                "ollama": "up" if ollama_ok else "down",
            },
        }
    )
    return Response(content=body, media_type="application/json", status_code=status_code)


@router.get("/metrics", tags=["ops"])
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.post("/api/v1/ingest", response_model=IngestResult, tags=["ingestion"])
async def ingest_file(
    container: Annotated[AppContainer, Depends(get_container)],
    tenant: Annotated[TenantContext, Depends(get_tenant_context)],
    file: UploadFile = File(...),  # noqa: B008
    acl_groups: str = Form(default="public"),
) -> IngestResult:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    groups = [g.strip() for g in acl_groups.split(",") if g.strip()] or ["public"]
    try:
        return container.ingestion_service.ingest_bytes(
            filename=file.filename or "document.txt",
            content=raw_bytes,
            tenant_id=tenant.tenant_id,
            acl_groups=groups,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/v1/ingest/text", response_model=IngestResult, tags=["ingestion"])
async def ingest_text(
    payload: TextIngestRequest,
    container: Annotated[AppContainer, Depends(get_container)],
    tenant: Annotated[TenantContext, Depends(get_tenant_context)],
) -> IngestResult:
    try:
        return container.ingestion_service.ingest_bytes(
            filename=payload.filename,
            content=payload.content.encode("utf-8"),
            tenant_id=tenant.tenant_id,
            acl_groups=payload.acl_groups,
            source_uri=payload.source_uri,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/v1/documents", response_model=list[DocumentSummary], tags=["documents"])
async def list_documents(
    container: Annotated[AppContainer, Depends(get_container)],
    tenant: Annotated[TenantContext, Depends(get_tenant_context)],
) -> list[DocumentSummary]:
    return container.vector_store.list_documents(tenant_id=tenant.tenant_id)


@router.delete("/api/v1/documents/{doc_id}", tags=["documents"])
async def delete_document(
    doc_id: str,
    container: Annotated[AppContainer, Depends(get_container)],
    tenant: Annotated[TenantContext, Depends(get_tenant_context)],
) -> dict[str, int | str]:
    deleted = container.vector_store.delete_document_by_id(
        tenant_id=tenant.tenant_id, doc_id=doc_id
    )
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found for tenant.")
    return {"doc_id": doc_id, "chunks_deleted": deleted}


@router.post("/api/v1/query", response_model=QueryResponse, tags=["query"])
async def query_rag(
    payload: QueryRequest,
    container: Annotated[AppContainer, Depends(get_container)],
    tenant: Annotated[TenantContext, Depends(get_tenant_context)],
) -> QueryResponse:
    try:
        return await container.rag_pipeline.query(
            query=payload.query,
            tenant_id=tenant.tenant_id,
            user_groups=tenant.user_groups,
        )
    except GuardrailViolationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/v1/query/stream", tags=["query"])
async def stream_query_rag(
    payload: QueryRequest,
    container: Annotated[AppContainer, Depends(get_container)],
    tenant: Annotated[TenantContext, Depends(get_tenant_context)],
) -> StreamingResponse:
    async def event_generator() -> AsyncIterator[str]:
        try:
            async for ev in container.rag_pipeline.stream_query(
                query=payload.query,
                tenant_id=tenant.tenant_id,
                user_groups=tenant.user_groups,
            ):
                yield f"event: {ev.event}\ndata: {json.dumps(ev.data)}\n\n"
        except GuardrailViolationError as exc:
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
