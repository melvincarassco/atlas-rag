from pathlib import Path

from eval.metrics import hit_rate_at_k, mrr_at_k, ndcg_at_k, recall_at_k
from eval.runner import load_eval_dataset


def test_retrieval_metrics() -> None:
    retrieved = ["doc_a.md", "doc_b.md", "doc_c.md"]
    expected = ["doc_b.md"]

    assert hit_rate_at_k(retrieved, expected, k=2) == 1.0
    assert hit_rate_at_k(retrieved, expected, k=1) == 0.0
    assert recall_at_k(retrieved, expected, k=2) == 1.0
    assert mrr_at_k(retrieved, expected, k=3) == 0.5
    assert 0.6 < ndcg_at_k(retrieved, expected, k=3) < 0.7


def test_sample_eval_dataset_parses() -> None:
    cases = load_eval_dataset(Path("eval/dataset.jsonl"))
    assert len(cases) >= 8
    assert any(c.should_abstain for c in cases)
