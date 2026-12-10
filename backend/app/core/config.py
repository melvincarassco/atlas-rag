from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables with ATLAS_ prefix."""

    model_config = SettingsConfigDict(
        env_prefix="ATLAS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["dev", "prod", "test"] = "dev"
    log_level: str = "INFO"

    # Qdrant vector store
    qdrant_url: str = "http://localhost:6333"
    qdrant_in_memory: bool = False
    qdrant_collection: str = "atlas_chunks"

    # Local embeddings & reranker (FastEmbed ONNX)
    dense_model: str = "BAAI/bge-small-en-v1.5"
    dense_dimension: int = 384
    sparse_model: str = "Qdrant/bm25"
    reranker_model: str = "BAAI/bge-reranker-base"
    enable_reranker: bool = True

    # Local LLM (Ollama)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_timeout_seconds: float = 120.0

    # Chunking & retrieval parameters
    chunk_size: int = 750
    chunk_overlap: int = 120
    top_k_retrieval: int = 20
    top_k_rerank: int = 5
    rrf_k: int = 60
    min_rerank_score: float = 0.15


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
