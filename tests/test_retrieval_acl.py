from qdrant_client import models

from backend.app.api.dependencies import AppContainer
from backend.app.core.interfaces import DocumentChunk
from backend.app.retrieval.qdrant_store import fuse_rrf


def test_tenant_and_acl_pre_filtering_isolation(test_container: AppContainer) -> None:
    svc = test_container.ingestion_service
    svc.ingest_bytes(
        filename="hr_comp.md",
        content=b"# Compensation\nL5 salary band is $185,000 to $220,000.",
        tenant_id="acme",
        acl_groups=["hr"],
    )
    svc.ingest_bytes(
        filename="other_tenant.md",
        content=b"# Secret\nTenant Beta salary band is $300,000.",
        tenant_id="beta-corp",
        acl_groups=["public"],
    )

    # Unauthorized group in same tenant gets 0 chunks
    res_eng, _ = test_container.rag_pipeline.retrieve(
        query="salary band L5",
        tenant_id="acme",
        user_groups=["engineering"],
    )
    assert res_eng == []

    # Authorized group in same tenant retrieves the HR doc
    res_hr, _ = test_container.rag_pipeline.retrieve(
        query="salary band L5",
        tenant_id="acme",
        user_groups=["hr"],
    )
    assert len(res_hr) == 1
    assert res_hr[0].chunk.source_uri == "hr_comp.md"

    # Cross-tenant isolation: acme cannot see beta-corp even with "public"
    res_cross, _ = test_container.rag_pipeline.retrieve(
        query="Tenant Beta salary",
        tenant_id="acme",
        user_groups=["public", "hr", "engineering"],
    )
    assert all(r.chunk.tenant_id == "acme" for r in res_cross)


def test_rrf_fusion_boosts_dual_retriever_matches() -> None:
    c1 = DocumentChunk(
        chunk_id="1",
        doc_id="d1",
        doc_hash="h1",
        tenant_id="t",
        source_uri="a.md",
        doc_type="md",
        title="A",
        chunk_index=0,
        text="alpha",
    ).model_dump()
    c2 = DocumentChunk(
        chunk_id="2",
        doc_id="d2",
        doc_hash="h2",
        tenant_id="t",
        source_uri="b.md",
        doc_type="md",
        title="B",
        chunk_index=0,
        text="beta",
    ).model_dump()

    dense_hits = [
        models.ScoredPoint(id="1", version=1, score=0.9, payload=c1),
        models.ScoredPoint(id="2", version=1, score=0.8, payload=c2),
    ]
    sparse_hits = [
        models.ScoredPoint(id="2", version=1, score=5.0, payload=c2),
    ]

    fused = fuse_rrf(dense_hits=dense_hits, sparse_hits=sparse_hits, rrf_k=60, top_k=5)
    # Chunk 2 appears in both dense (rank 2) and sparse (rank 1), so its RRF score is higher
    assert fused[0].chunk.chunk_id == "2"
    assert fused[0].dense_score == 0.8
    assert fused[0].sparse_score == 5.0
