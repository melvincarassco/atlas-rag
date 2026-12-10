import hashlib
import uuid

from backend.app.core.interfaces import DocumentChunk
from backend.app.ingestion.loaders import LoadedDocument

_NAMESPACE = uuid.UUID("7a4c9f8b-2d13-4b6e-9f11-88c1e7a2b401")


def compute_doc_hash(raw_bytes: bytes) -> str:
    """Compute deterministic SHA-256 content hash."""
    return hashlib.sha256(raw_bytes).hexdigest()


def compute_doc_id(tenant_id: str, source_uri: str) -> str:
    """Compute stable document ID scoped to (tenant_id, source_uri)."""
    return str(uuid.uuid5(_NAMESPACE, f"{tenant_id}:{source_uri}"))


def compute_chunk_id(doc_hash: str, chunk_index: int) -> str:
    """Compute deterministic chunk UUID from content hash and position."""
    return str(uuid.uuid5(_NAMESPACE, f"{doc_hash}:{chunk_index}"))


def chunk_document(
    doc: LoadedDocument,
    tenant_id: str,
    acl_groups: list[str],
    chunk_size: int = 750,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Split a LoadedDocument into overlapping, structure-aware DocumentChunks."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly less than chunk_size")

    doc_hash = compute_doc_hash(doc.raw_bytes)
    doc_id = compute_doc_id(tenant_id=tenant_id, source_uri=doc.source_uri)
    normalized_acl = sorted(set(acl_groups)) or ["public"]

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for section in doc.sections:
        for piece in _split_text(section.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            prefix = f"[{section.section_header}]\n" if section.section_header else ""
            full_text = f"{prefix}{piece}".strip()
            if not full_text:
                continue

            chunks.append(
                DocumentChunk(
                    chunk_id=compute_chunk_id(doc_hash=doc_hash, chunk_index=chunk_index),
                    doc_id=doc_id,
                    doc_hash=doc_hash,
                    tenant_id=tenant_id,
                    acl_groups=normalized_acl,
                    source_uri=doc.source_uri,
                    doc_type=doc.doc_type,
                    title=doc.title,
                    section_header=section.section_header,
                    page_number=section.page_number,
                    chunk_index=chunk_index,
                    text=full_text,
                )
            )
            chunk_index += 1

    return chunks


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Recursive boundary-aware splitter preferring paragraphs, lines, then sentences."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    separators = ["\n\n", "\n", ". ", " "]
    results: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            best_split = -1
            for sep in separators:
                candidate = cleaned.rfind(sep, start + chunk_size // 3, end)
                if candidate != -1:
                    best_split = candidate + len(sep)
                    break
            if best_split != -1:
                end = best_split

        segment = cleaned[start:end].strip()
        if segment:
            results.append(segment)

        if end >= text_len:
            break
        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return results
