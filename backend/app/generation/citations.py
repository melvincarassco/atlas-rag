import re

from backend.app.core.interfaces import Citation, SearchResult

SYSTEM_PROMPT = """You are AtlasRAG, a precise enterprise knowledge assistant.
Answer the user's question using ONLY the numbered context passages below.
Rules:
1. Cite every factual claim inline using bracketed numbers like [1] or [2].
2. Never invent information, URLs, or numbers not present in the context.
3. If the context does not contain enough information to answer, reply exactly:
"I do not have enough information in the authorized documents to answer this question."
4. Keep answers concise, structured, and directly grounded in the sources."""

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def build_user_prompt(query: str, results: list[SearchResult]) -> str:
    """Format retrieved chunks as numbered context blocks for citation grounding."""
    context_blocks: list[str] = []
    for idx, res in enumerate(results, start=1):
        c = res.chunk
        meta_parts = [f"Source: {c.source_uri}"]
        if c.section_header:
            meta_parts.append(f"Section: {c.section_header}")
        if c.page_number is not None:
            meta_parts.append(f"Page: {c.page_number}")
        meta = " | ".join(meta_parts)
        context_blocks.append(f"[{idx}] ({meta})\n{c.text}")

    joined_context = "\n\n---\n\n".join(context_blocks)
    return f"Context:\n{joined_context}\n\nQuestion: {query}\n\nAnswer:"


def verify_citations(answer: str, results: list[SearchResult]) -> tuple[list[Citation], float]:
    """Extract [n] markers from the answer, validate against chunks, and score coverage."""
    raw_indices = [int(match) for match in _CITATION_PATTERN.findall(answer)]
    if not raw_indices:
        return [], 0.0

    seen: set[int] = set()
    citations: list[Citation] = []
    valid_count = 0

    for idx in raw_indices:
        if 1 <= idx <= len(results):
            valid_count += 1
            if idx not in seen:
                seen.add(idx)
                res = results[idx - 1]
                score = (
                    res.rerank_score
                    if res.rerank_score is not None
                    else (res.rrf_score or res.dense_score or 0.0)
                )
                excerpt = res.chunk.text[:240].strip()
                if len(res.chunk.text) > 240:
                    excerpt += "..."
                citations.append(
                    Citation(
                        index=idx,
                        chunk_id=res.chunk.chunk_id,
                        doc_id=res.chunk.doc_id,
                        title=res.chunk.title,
                        source_uri=res.chunk.source_uri,
                        section_header=res.chunk.section_header,
                        page_number=res.chunk.page_number,
                        excerpt=excerpt,
                        score=round(float(score), 4),
                    )
                )

    coverage = valid_count / len(raw_indices)
    return citations, round(coverage, 4)
