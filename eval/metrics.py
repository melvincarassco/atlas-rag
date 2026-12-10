import math


def hit_rate_at_k(retrieved_sources: list[str], expected_sources: list[str], k: int) -> float:
    """1.0 if any expected source appears in top-k retrieved sources, else 0.0."""
    if not expected_sources:
        return 1.0
    top_k = set(retrieved_sources[:k])
    return 1.0 if any(exp in top_k for exp in expected_sources) else 0.0


def recall_at_k(retrieved_sources: list[str], expected_sources: list[str], k: int) -> float:
    """Fraction of expected sources found in top-k unique retrieved sources."""
    if not expected_sources:
        return 1.0
    top_k = set(retrieved_sources[:k])
    hits = sum(1 for exp in expected_sources if exp in top_k)
    return hits / len(expected_sources)


def mrr_at_k(retrieved_sources: list[str], expected_sources: list[str], k: int) -> float:
    """Mean Reciprocal Rank of the first relevant source within top-k."""
    if not expected_sources:
        return 1.0
    expected_set = set(expected_sources)
    for rank, src in enumerate(retrieved_sources[:k], start=1):
        if src in expected_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_sources: list[str], expected_sources: list[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k with binary relevance."""
    if not expected_sources:
        return 1.0
    expected_set = set(expected_sources)
    seen: set[str] = set()
    dcg = 0.0
    for rank, src in enumerate(retrieved_sources[:k], start=1):
        if src in expected_set and src not in seen:
            seen.add(src)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(expected_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0
