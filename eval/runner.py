import json
from pathlib import Path

import typer
from pydantic import BaseModel
from qdrant_client import QdrantClient
from rich.console import Console
from rich.table import Table

from backend.app.core.config import get_settings
from backend.app.generation.ollama_client import OllamaClient
from backend.app.generation.pipeline import RAGPipeline
from backend.app.ingestion.service import IngestionService
from backend.app.retrieval.embedder import FastEmbedClient
from backend.app.retrieval.qdrant_store import QdrantHybridStore
from backend.app.retrieval.reranker import FastEmbedReranker
from eval.metrics import hit_rate_at_k, mrr_at_k, ndcg_at_k, recall_at_k

app = typer.Typer(help="AtlasRAG retrieval & abstention evaluation harness (CI quality gate).")
console = Console()


class EvalCase(BaseModel):
    id: str
    query: str
    tenant_id: str = "acme-corp"
    user_groups: list[str]
    expected_sources: list[str]
    should_abstain: bool = False


class EvalSummary(BaseModel):
    total_cases: int
    answerable_cases: int
    abstention_cases: int
    hit_rate_at_k: float
    recall_at_k: float
    mrr_at_k: float
    ndcg_at_k: float
    abstention_accuracy: float


def load_eval_dataset(path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            cases.append(EvalCase.model_validate_json(stripped))
    return cases


def _ingest_sample_corpus(ingestion: IngestionService, docs_dir: Path) -> None:
    for file_path in sorted(docs_dir.iterdir()):
        if not file_path.is_file():
            continue
        acl = ["hr"] if "restricted" in file_path.name else ["public", "engineering"]
        ingestion.ingest_bytes(
            filename=file_path.name,
            content=file_path.read_bytes(),
            tenant_id="acme-corp",
            acl_groups=acl,
            source_uri=file_path.name,
        )


@app.command()
def run(
    dataset: Path = typer.Option(Path("eval/dataset.jsonl"), help="Path to JSONL eval dataset"),  # noqa: B008
    docs_dir: Path = typer.Option(Path("data/sample_docs"), help="Sample corpus directory"),  # noqa: B008
    k: int = typer.Option(5, help="Top-K cutoff for retrieval metrics"),
    min_recall: float = typer.Option(0.80, help="CI gate minimum Recall@K"),
    min_mrr: float = typer.Option(0.65, help="CI gate minimum MRR@K"),
    min_abstention_acc: float = typer.Option(0.80, help="CI gate minimum abstention accuracy"),
) -> None:
    """Run offline retrieval + ACL + abstention evaluation against an in-memory Qdrant index."""
    settings = get_settings()
    embedder = FastEmbedClient(
        dense_model=settings.dense_model,
        sparse_model=settings.sparse_model,
    )
    store = QdrantHybridStore(
        client=QdrantClient(":memory:"),
        collection_name="eval_chunks",
        dense_dimension=settings.dense_dimension,
        rrf_k=settings.rrf_k,
    )
    reranker = (
        FastEmbedReranker(model_name=settings.reranker_model)
        if settings.enable_reranker
        else None
    )
    ingestion = IngestionService(embedder=embedder, vector_store=store, settings=settings)
    _ingest_sample_corpus(ingestion=ingestion, docs_dir=docs_dir)

    pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=store,
        reranker=reranker,
        llm=OllamaClient(base_url=settings.ollama_base_url, model=settings.ollama_model),
        settings=settings,
    )

    cases = load_eval_dataset(dataset)
    hits: list[float] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    abstention_correct: list[float] = []

    for case in cases:
        results, _ = pipeline.retrieve(
            query=case.query,
            tenant_id=case.tenant_id,
            user_groups=case.user_groups,
        )
        retrieved_sources = [r.chunk.source_uri for r in results]
        abstained = pipeline._should_abstain(results) is not None

        if case.should_abstain:
            abstention_correct.append(1.0 if abstained else 0.0)
        else:
            abstention_correct.append(0.0 if abstained else 1.0)
            hits.append(hit_rate_at_k(retrieved_sources, case.expected_sources, k))
            recalls.append(recall_at_k(retrieved_sources, case.expected_sources, k))
            mrrs.append(mrr_at_k(retrieved_sources, case.expected_sources, k))
            ndcgs.append(ndcg_at_k(retrieved_sources, case.expected_sources, k))

    summary = EvalSummary(
        total_cases=len(cases),
        answerable_cases=len(hits),
        abstention_cases=sum(1 for c in cases if c.should_abstain),
        hit_rate_at_k=round(sum(hits) / len(hits), 4) if hits else 0.0,
        recall_at_k=round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        mrr_at_k=round(sum(mrrs) / len(mrrs), 4) if mrrs else 0.0,
        ndcg_at_k=round(sum(ndcgs) / len(ndcgs), 4) if ndcgs else 0.0,
        abstention_accuracy=(
            round(sum(abstention_correct) / len(abstention_correct), 4)
            if abstention_correct
            else 0.0
        ),
    )

    table = Table(title=f"AtlasRAG Evaluation Report (Top-{k})")
    table.add_column("Metric", style="cyan")
    table.add_column("Score", style="green")
    table.add_column("Threshold", style="yellow")
    table.add_row(f"HitRate@{k}", f"{summary.hit_rate_at_k:.3f}", "-")
    table.add_row(f"Recall@{k}", f"{summary.recall_at_k:.3f}", f">= {min_recall:.2f}")
    table.add_row(f"MRR@{k}", f"{summary.mrr_at_k:.3f}", f">= {min_mrr:.2f}")
    table.add_row(f"NDCG@{k}", f"{summary.ndcg_at_k:.3f}", "-")
    table.add_row(
        "Abstention / ACL Acc",
        f"{summary.abstention_accuracy:.3f}",
        f">= {min_abstention_acc:.2f}",
    )
    console.print(table)
    console.print_json(json.dumps(summary.model_dump()))

    if (
        summary.recall_at_k < min_recall
        or summary.mrr_at_k < min_mrr
        or summary.abstention_accuracy < min_abstention_acc
    ):
        console.print("[red]CI Evaluation Gate FAILED.[/red]")
        raise typer.Exit(code=1)

    console.print("[green]CI Evaluation Gate PASSED.[/green]")


if __name__ == "__main__":
    app()
