from backend.app.api.dependencies import AppContainer
from backend.app.ingestion.chunker import chunk_document
from backend.app.ingestion.loaders import load_document_bytes


def test_markdown_chunking_is_deterministic() -> None:
    md = (
        b"# Runbook\n\n## Triage\nCheck /readyz and Prometheus metrics.\n\n"
        b"## Escalation\nPage #fde-oncall."
    )
    doc = load_document_bytes("runbook.md", md)
    chunks_a = chunk_document(
        doc, tenant_id="acme", acl_groups=["engineering"], chunk_size=120, chunk_overlap=20
    )
    chunks_b = chunk_document(
        doc, tenant_id="acme", acl_groups=["engineering"], chunk_size=120, chunk_overlap=20
    )

    assert len(chunks_a) >= 2
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert chunks_a[0].section_header == "Triage"


def test_idempotent_ingestion_and_stale_replacement(test_container: AppContainer) -> None:
    svc = test_container.ingestion_service
    content_v1 = b"# Policy\nAll services require TLS 1.3."

    first = svc.ingest_bytes("policy.md", content_v1, tenant_id="acme", acl_groups=["public"])
    assert first.skipped_duplicate is False
    assert first.chunks_created == 1

    # Re-ingesting identical bytes must be skipped
    dup = svc.ingest_bytes("policy.md", content_v1, tenant_id="acme", acl_groups=["public"])
    assert dup.skipped_duplicate is True
    assert dup.chunks_created == 0

    # Updating content for same source_uri replaces stale chunks
    content_v2 = b"# Policy\nAll services require mTLS and TLS 1.3."
    updated = svc.ingest_bytes("policy.md", content_v2, tenant_id="acme", acl_groups=["public"])
    assert updated.skipped_duplicate is False
    assert updated.doc_hash != first.doc_hash

    docs = test_container.vector_store.list_documents(tenant_id="acme")
    assert len(docs) == 1
    assert docs[0].doc_hash == updated.doc_hash
