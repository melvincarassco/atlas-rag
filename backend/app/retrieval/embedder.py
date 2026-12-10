from fastembed import SparseTextEmbedding, TextEmbedding

from backend.app.core.interfaces import EmbedderProtocol, SparseVector
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


class FastEmbedClient(EmbedderProtocol):
    """Local ONNX dense + BM25 sparse embedder via FastEmbed."""

    def __init__(self, dense_model: str, sparse_model: str) -> None:
        self._dense_model_name = dense_model
        self._sparse_model_name = sparse_model
        self._dense: TextEmbedding | None = None
        self._sparse: SparseTextEmbedding | None = None

    def _get_dense(self) -> TextEmbedding:
        if self._dense is None:
            logger.info("loading_dense_embedder", model=self._dense_model_name)
            self._dense = TextEmbedding(model_name=self._dense_model_name)
        return self._dense

    def _get_sparse(self) -> SparseTextEmbedding:
        if self._sparse is None:
            logger.info("loading_sparse_embedder", model=self._sparse_model_name)
            self._sparse = SparseTextEmbedding(model_name=self._sparse_model_name)
        return self._sparse

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_dense()
        return [vec.tolist() for vec in model.embed(texts)]

    def embed_sparse(self, texts: list[str]) -> list[SparseVector]:
        if not texts:
            return []
        model = self._get_sparse()
        return [
            SparseVector(
                indices=vec.indices.tolist(),
                values=vec.values.tolist(),
            )
            for vec in model.embed(texts)
        ]
