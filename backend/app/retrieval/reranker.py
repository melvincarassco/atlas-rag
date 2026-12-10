from fastembed.rerank.cross_encoder import TextCrossEncoder

from backend.app.core.interfaces import RerankerProtocol, SearchResult
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


class FastEmbedReranker(RerankerProtocol):
    """Cross-encoder reranker via FastEmbed ONNX."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        self._model_name = model_name
        self._model: TextCrossEncoder | None = None

    def _get_model(self) -> TextCrossEncoder:
        if self._model is None:
            logger.info("loading_cross_encoder_reranker", model=self._model_name)
            self._model = TextCrossEncoder(model_name=self._model_name)
        return self._model

    def rerank(
        self, query: str, results: list[SearchResult], top_n: int
    ) -> list[SearchResult]:
        if not results:
            return []

        model = self._get_model()
        documents = [r.chunk.text for r in results]
        scores = list(model.rerank(query, documents))

        reranked: list[SearchResult] = []
        for result, score in zip(results, scores, strict=True):
            updated = result.model_copy(update={"rerank_score": float(score)})
            reranked.append(updated)

        reranked.sort(key=lambda item: item.rerank_score or 0.0, reverse=True)
        return reranked[:top_n]
